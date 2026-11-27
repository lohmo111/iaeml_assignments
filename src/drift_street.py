"""Evaluate a bend or city PPO checkpoint on the three original taxi maps."""

import argparse
import csv
import hashlib
import json
from functools import partial
from pathlib import Path
from typing import NamedTuple

import imageio_ffmpeg
import jax
import jax.numpy as jnp
import numpy as np

from algorithms.drift_ppo import policy_action
from algorithms.ppo import load_checkpoint
from env.drift_course import LOOKAHEAD, driving_observation, left_of
from env.robotaxi import RoboTaxiEnv
from env.tire_dynamics import TireMotion, rear_slip_angle
from record import FRAME_SIZE, interpolate_motion, render_frame

HZ = 10
HORIZON = 360
SMOOTHING_M = 1.25
TURN_CURVATURE = 0.05
ACTIVE_HANDBRAKE = 0.2
CURVATURE_LOOKAHEAD = jnp.array([0.0, 3.0, 8.0], jnp.float32)
MAP_IDS = (0, 1, 2)
CITY_CHECKPOINT = Path(__file__).resolve().parents[1] / "artifacts/drift_policy/city/ppo_drift.npz"


class StreetRoute(NamedTuple):
    points: jax.Array
    arc: jax.Array
    tangents: jax.Array
    curvature: jax.Array


def prepare_route(path, arclength):
    """Suppress grid stair-steps at a fixed physical scale before differentiating."""
    path, arclength = np.asarray(path, float), np.asarray(arclength, float)
    keep = np.r_[True, np.diff(arclength) > 1e-6]
    points, arc = path[keep], arclength[keep]
    if len(points) < 2:
        raise ValueError("a street route needs two distinct points")

    s = np.linspace(0.0, arc[-1], 256)
    offsets = np.linspace(-3 * SMOOTHING_M, 3 * SMOOTHING_M, 31)
    weights = np.exp(-0.5 * (offsets / SMOOTHING_M) ** 2)
    samples = s[:, None] + offsets
    # Continue the endpoint tangents beyond the route so a straight stays straight.
    first = (points[1] - points[0]) / (arc[1] - arc[0])
    last = (points[-1] - points[-2]) / (arc[-1] - arc[-2])
    axes = []
    for dimension in range(2):
        values = np.interp(samples, arc, points[:, dimension])
        values += np.minimum(samples, 0) * first[dimension]
        values += np.maximum(samples - arc[-1], 0) * last[dimension]
        axes.append(np.average(values, axis=1, weights=weights))
    smooth = np.column_stack(axes)
    smooth[[0, -1]] = points[[0, -1]]
    smooth_arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(smooth, axis=0), axis=1))]
    s = np.linspace(0.0, smooth_arc[-1], len(s))
    smooth = np.column_stack([np.interp(s, smooth_arc, axis) for axis in smooth.T])
    velocity = np.gradient(smooth, s, axis=0)
    tangents = velocity / np.linalg.norm(velocity, axis=1)[:, None]
    curvature = np.gradient(np.unwrap(np.arctan2(tangents[:, 1], tangents[:, 0])), s)
    return StreetRoute(
        *(jnp.asarray(v, jnp.float32) for v in (smooth, s, tangents, curvature))
    )


def route_coordinates(position, route):
    """Project onto the smoothed centreline, returning arc length, offset and heading."""
    edges = jnp.diff(route.points, axis=0)
    relative = position - route.points[:-1]
    fraction = jnp.clip(
        jnp.sum(relative * edges, axis=1)
        / jnp.maximum(jnp.sum(edges**2, axis=1), 1e-8),
        0,
        1,
    )
    residuals = relative - fraction[:, None] * edges
    segment = jnp.argmin(jnp.sum(residuals**2, axis=1))
    frac = fraction[segment]
    s = route.arc[segment] + frac * (route.arc[segment + 1] - route.arc[segment])
    tangent = route.tangents[segment] + frac * (
        route.tangents[segment + 1] - route.tangents[segment]
    )
    tangent = tangent / jnp.maximum(jnp.linalg.norm(tangent), 1e-7)
    cross_track = residuals[segment] @ left_of(tangent)
    return s, cross_track, tangent


def street_observation(state, route):
    """Construct exactly the bend actor's 17 observations from the actual taxi route."""
    s, cross_track, tangent = route_coordinates(state.agent_pos, route)
    targets = jnp.stack(
        [
            jnp.interp(s + LOOKAHEAD, route.arc, route.points[:, axis])
            for axis in (0, 1)
        ],
        axis=-1,
    )
    curvatures = jnp.interp(s + CURVATURE_LOOKAHEAD, route.arc, route.curvature)
    motion = TireMotion(
        state.agent_pos,
        state.agent_forward_dir,
        state.speed,
        state.steering,
        state.lateral_speed,
        state.yaw_rate,
    )
    return driving_observation(
        motion, cross_track, tangent, targets, curvatures
    ), curvatures[0]


def street_policy_observation(state, route, native_observation, width):
    observation, curvature = street_observation(state, route)
    if width == 33:
        observation = jnp.concatenate((observation, native_observation[8:24]))
    elif width != 17:
        raise ValueError(
            "street evaluation supports a 17-input transfer or a 33-input city actor"
        )
    return observation, curvature


def actor_step(
    weights, state, route, params, key, enable_handbrake, native_observation=None
):
    width = weights["actor_0_weight"].shape[0]
    if width == 33 and native_observation is None:
        native_observation = RoboTaxiEnv.get_observation(state, params)
    observation, curvature = street_policy_observation(
        state, route, native_observation, width
    )
    action = policy_action(weights, observation)
    action = action.at[2].set(jnp.where(enable_handbrake, action[2], 0.0))
    native_obs, following, reward, done, info = RoboTaxiEnv.step(
        key, state, action, params
    )
    return following, native_obs, reward, done, info, action, curvature


def case_start(template, params, map_id, seed):
    case_key = jax.random.fold_in(jax.random.PRNGKey(seed), map_id)
    reset_key, dynamics_key, _ = jax.random.split(case_key, 3)
    obs, state = RoboTaxiEnv.reset(reset_key, params, template)
    return state, obs, dynamics_key


class Totals(NamedTuple):
    done: jax.Array
    success: jax.Array
    collision: jax.Array
    timeout: jax.Array
    turn_steps: jax.Array
    straight_steps: jax.Array
    turn_brake: jax.Array
    straight_brake: jax.Array
    peak_moving_rear_slip_deg: jax.Array
    min_clearance_m: jax.Array
    consecutive_slip_steps: jax.Array
    sustained_slide: jax.Array
    recovered: jax.Array


def make_episode(params):
    def run(weights, template, route, map_id, seed, enable_handbrake):
        initial, native_obs, dynamics_key = case_start(template, params, map_id, seed)
        zero, no = jnp.int32(0), jnp.bool_(False)
        totals = Totals(
            no,
            no,
            no,
            no,
            zero,
            zero,
            zero,
            zero,
            jnp.float32(0),
            jnp.float32(jnp.inf),
            zero,
            no,
            no,
        )
        initial_s, _, _ = route_coordinates(initial.agent_pos, route)

        def drive(carry):
            state, current_obs, previous_s, total = carry
            key = jax.random.fold_in(dynamics_key, state.time)
            after, next_obs, _, done, info, action, curvature = actor_step(
                weights, state, route, params, key, enable_handbrake, current_obs
            )
            turn = jnp.abs(curvature) >= TURN_CURVATURE
            brake = action[2] > ACTIVE_HANDBRAKE
            speed = jnp.hypot(after.speed, after.lateral_speed)
            slip = jnp.rad2deg(
                rear_slip_angle(
                    after.speed, after.lateral_speed, after.yaw_rate, params
                )
            )
            following_s, _, heading = route_coordinates(after.agent_pos, route)
            following_curvature = jnp.interp(following_s, route.arc, route.curvature)
            following_turn = jnp.abs(following_curvature) >= TURN_CURVATURE
            sign = jnp.sign(following_curvature)
            body_slip = jnp.rad2deg(
                jnp.arctan2(after.lateral_speed, jnp.maximum(after.speed, 0.05))
            )
            sliding = (
                following_turn
                & (-sign * slip >= 18)
                & (-sign * slip < 65)
                & (-sign * body_slip >= 6)
                & (sign * after.yaw_rate > 0.18)
                & (speed >= 3)
                & (following_s - previous_s > 0.13)
            )
            sequence = jnp.where(sliding, total.consecutive_slip_steps + 1, 0)
            sustained = total.sustained_slide | (sequence >= 3)
            aligned = after.agent_forward_dir @ heading > 0.9
            recovery = (
                sustained
                & ~following_turn
                & (jnp.abs(slip) <= 6)
                & (jnp.abs(body_slip) <= 8)
                & aligned
                & (speed >= 3)
                & ~info["collision"]
            )
            return (
                after,
                next_obs,
                following_s,
                Totals(
                    done,
                    info["success"],
                    info["collision"],
                    info["truncated"],
                    total.turn_steps + turn,
                    total.straight_steps + ~turn,
                    total.turn_brake + (turn & brake),
                    total.straight_brake + (~turn & brake),
                    jnp.maximum(
                        total.peak_moving_rear_slip_deg,
                        jnp.where(speed >= 3, jnp.abs(slip), 0),
                    ),
                    jnp.minimum(total.min_clearance_m, info["clearance"]),
                    sequence,
                    sustained,
                    total.recovered | recovery,
                ),
            )

        # Stop exactly on the first contact, arrival or time limit.
        _, _, _, final = jax.lax.while_loop(
            lambda carry: ~carry[3].done,
            drive,
            (initial, native_obs, initial_s, totals),
        )
        return final

    return run


def summarize(rows):
    groups = []
    for mode in ("policy", "handbrake_off"):
        for map_id in (*MAP_IDS, "all"):
            cases = [
                r
                for r in rows
                if r["mode"] == mode and (map_id == "all" or r["map_id"] == map_id)
            ]
            summary = {"mode": mode, "map_id": map_id, "episodes": len(cases)}
            for outcome in ("success", "collision", "timeout"):
                summary[outcome] = sum(r[outcome] for r in cases)
            summary["sustained_slides"] = sum(r["sustained_slide"] for r in cases)
            summary["moving_recoveries"] = sum(r["recovered"] for r in cases)
            summary["success_after_recovery"] = sum(
                r["success"] and r["recovered"] for r in cases
            )
            for sector in ("turn", "straight"):
                steps = sum(r[f"{sector}_steps"] for r in cases)
                brake = sum(r[f"{sector}_brake"] for r in cases)
                summary[f"{sector}_steps"] = steps
                summary[f"{sector}_brake_steps"] = brake
                summary[f"{sector}_brake_fraction"] = brake / steps if steps else None
            summary["mean_peak_moving_rear_slip_deg"] = float(
                np.mean([r["peak_moving_rear_slip_deg"] for r in cases])
            )
            groups.append(summary)
    return groups


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def video_frame(params, state, native_obs, action, trail, map_id, seed, status):
    image = render_frame(
        params,
        state,
        native_obs,
        action,
        [*trail, state.agent_pos],
        label="PPO · городские карты",
        map_id=map_id,
        seed=seed,
        outcome=status,
        control_hint="Тягу, руль и ручник выбирает PPO.  Жёлтая стрелка показывает скорость кузова.",
    )
    return image.tobytes()


def write_video(path, weights, maps, seeds, rows):
    """Show the first predeclared seed on each map, including its actual outcome."""
    seed = int(seeds[0])
    expected = {
        r["map_id"]: r for r in rows if r["seed"] == seed and r["mode"] == "policy"
    }
    fps = 20
    writer = imageio_ffmpeg.write_frames(
        str(path),
        FRAME_SIZE,
        fps=fps,
        codec="libx264",
        pix_fmt_out="yuv420p",
        macro_block_size=1,
        quality=7,
        output_params=["-movflags", "+faststart", "-threads", "2"],
    )
    writer.send(None)
    physics = maps[0][0]

    def step_one(w, state, route, key, obs):
        return actor_step(
            w, state, route, physics, jax.random.fold_in(key, state.time), True, obs
        )

    # Match the evaluation batch so XLA uses the same matrix products for the actor.
    step = jax.jit(jax.vmap(step_one, in_axes=(None, 0, None, 0, 0)))
    try:
        for map_id, (params, template, route) in enumerate(maps):
            states, observations, keys = jax.vmap(
                partial(case_start, template, params, map_id)
            )(seeds)
            state, obs = jax.device_get(
                jax.tree.map(lambda a: a[0], (states, observations))
            )
            trail = [np.asarray(state.agent_pos)]
            opening = video_frame(
                params, state, obs, np.zeros(3), trail, map_id, seed, "Running"
            )
            for _ in range(fps // 2):
                writer.send(opening)
            for _ in range(HORIZON):
                states, observations, _, dones, infos, actions, _ = step(
                    weights, states, route, keys, observations
                )
                after, native_obs, finished, info, action = jax.device_get(
                    jax.tree.map(
                        lambda a: a[0], (states, observations, dones, infos, actions)
                    )
                )
                status = (
                    "Goal reached"
                    if info["success"]
                    else "Collision"
                    if info["collision"]
                    else "Time limit"
                )
                for fraction in (0.5, 1.0):
                    view, sensors = interpolate_motion(
                        state, after, obs, native_obs, fraction
                    )
                    frame = video_frame(
                        params,
                        view,
                        sensors,
                        action,
                        trail,
                        map_id,
                        seed,
                        status if finished and fraction == 1 else "Running",
                    )
                    writer.send(frame)
                trail.append(np.asarray(after.agent_pos))
                state, obs = after, native_obs
                if finished:
                    row = expected[map_id]
                    if (
                        int(state.time) != row["turn_steps"] + row["straight_steps"]
                        or bool(info["success"]) != row["success"]
                        or bool(info["collision"]) != row["collision"]
                        or bool(info["truncated"]) != row["timeout"]
                    ):
                        raise RuntimeError(
                            f"video replay disagrees with evaluation on map {map_id}, seed {seed}"
                        )
                    for _ in range(fps):
                        writer.send(frame)
                    break
            else:
                raise RuntimeError(
                    f"missing terminal state on map {map_id}, seed {seed}"
                )
    finally:
        writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CITY_CHECKPOINT)
    parser.add_argument("--seed-start", type=int, default=54000)
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/drift/streets"))
    parser.add_argument(
        "--video",
        action="store_true",
        help="Record the first evaluation seed on each map",
    )
    args = parser.parse_args()
    if args.seeds < 1 or args.seed_start < 0 or args.seed_start + args.seeds > 2**32:
        parser.error("choose at least one seed within the uint32 range")
    weights, _ = load_checkpoint(args.checkpoint)
    width = weights["actor_0_weight"].shape[0]
    if width not in (17, 33) or weights["actor_2_bias"].shape != (3,):
        parser.error("the checkpoint must have 17 or 33 inputs and three controls")
    maps = []
    for map_id in MAP_IDS:
        params, template = RoboTaxiEnv.init_params(
            jax.random.PRNGKey(0),
            map_id=map_id,
            tire_dynamics=True,
            fps=HZ,
            max_steps=HORIZON,
        )
        maps.append(
            (
                params,
                template,
                prepare_route(template.path_array, template.path_arclength),
            )
        )
    batch = jax.jit(
        jax.vmap(make_episode(maps[0][0]), in_axes=(None, None, None, None, 0, None))
    )
    seeds = np.arange(args.seed_start, args.seed_start + args.seeds, dtype=np.uint32)
    rows = []
    for map_id, (_, template, route) in enumerate(maps):
        for mode in ("policy", "handbrake_off"):
            stats = jax.device_get(
                batch(weights, template, route, map_id, seeds, mode == "policy")
            )
            for i, seed in enumerate(seeds):
                row = {"map_id": map_id, "seed": int(seed), "mode": mode}
                row.update(
                    {
                        k: v[i].item()
                        for k, v in stats._asdict().items()
                        if k not in ("done", "consecutive_slip_steps")
                    }
                )
                rows.append(row)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(args.output_dir / "episodes.csv", rows)
    groups = summarize(rows)
    write_rows(args.output_dir / "summary.csv", groups)
    paired = {(r["map_id"], r["seed"], r["mode"]): r["success"] for r in rows}
    enabled = np.array([paired[m, s, "policy"] for m in MAP_IDS for s in seeds])
    disabled = np.array([paired[m, s, "handbrake_off"] for m in MAP_IDS for s in seeds])
    details = {
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "map_ids": list(MAP_IDS),
        "seed_start": args.seed_start,
        "seeds_per_map": args.seeds,
        "control_hz": HZ,
        "time_limit_s": HORIZON / HZ,
        "smoothing_sigma_m": SMOOTHING_M,
        "turn_min_abs_curvature_per_m": TURN_CURVATURE,
        "handbrake_active_above": ACTIVE_HANDBRAKE,
        "sector_metric": "Absolute curvature at the taxi's projected position before each action.",
        "handbrake_fractions": "Applied pressure above threshold divided by executed steps in that sector.",
        "sustained_slide": "At least 3 successive 0.10 s turning steps, with rear slip 18–65 degrees and body slip >=6 degrees out of the turn, yaw rate into it >0.18 rad/s, ground speed >=3 m/s and positive route advance >0.13 m per step.",
        "moving_recovery": "After a sustained slide, a straight step with <=6 degrees rear slip, <=8 degrees body slip, heading dot route tangent >0.9, speed >=3 m/s, and no collision on that step.",
        "actor_inputs": width,
        "observation": (
            "17 motion/route inputs plus the current 16 normalized city lidar ranges."
            if width == 33
            else "Same 17 motion/route inputs as dedicated bend training. The actor sees no lidar or traffic."
        ),
        "intervention": "Set only the actor's third output to zero immediately before every street physics step.",
        "paired_successes": {
            "both": int(np.sum(enabled & disabled)),
            "policy_only": int(np.sum(enabled & ~disabled)),
            "handbrake_off_only": int(np.sum(~enabled & disabled)),
            "neither": int(np.sum(~enabled & ~disabled)),
        },
        "video_seed": args.seed_start if args.video else None,
    }
    (args.output_dir / "protocol.json").write_text(
        json.dumps(details, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    if args.video:
        write_video(args.output_dir / "city.mp4", weights, maps, seeds, rows)
    for group in groups:
        if group["map_id"] == "all":
            print(json.dumps(group), flush=True)


if __name__ == "__main__":
    main()
