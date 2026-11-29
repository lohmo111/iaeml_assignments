"""Measure body sideslip during verified drifts on paired complete city trips."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from algorithms.ppo import load_checkpoint
from drift_street import (
    ACTIVE_HANDBRAKE,
    HORIZON,
    HZ,
    MAP_IDS,
    actor_step,
    case_start,
    route_coordinates,
    write_rows,
)
from env.robotaxi import RoboTaxiEnv
from env.tire_dynamics import rear_slip_angle
from evaluate import reference_action
from evaluate_drift_duration import (
    BOOTSTRAP_REPEATS,
    BOOTSTRAP_SEED,
    DURATION_CHECKPOINT,
    MIN_RUN_TICKS,
    PROJECT,
    advance_clock,
    average,
    duration_sample,
    iter_city_episodes,
    paired_interval,
    paired_starts,
)

FIRST_ANGLE_SEED = 88300
SEEDS_PER_MAP = 64
ANGLE_CHECKPOINT = PROJECT / "artifacts/drift_angle/ppo_drift.npz"


def city_driver_step(weights, state, route, params, key, native_obs):
    """Run one city tick with a PPO checkpoint or the built-in Pure Pursuit driver."""
    if weights is None:
        # The reference driver uses the pedal and steering and leaves the handbrake off.
        action = jnp.append(reference_action(native_obs, params), jnp.float32(0.0))
        following_obs, following, _, done, info = RoboTaxiEnv.step(key, state, action, params)
    else:
        following, following_obs, _, done, info, action, _ = actor_step(
            weights, state, route, params, key, True, native_obs
        )
    return following, following_obs, done, info, action


def angle_sample(after, route, params, previous_arc, collision=False):
    """Measure outward chassis and rear axle angles against the road's local turn."""
    next_arc, physical_slide, _ = duration_sample(
        after, route, params, previous_arc, collision
    )
    sign = jnp.sign(jnp.interp(next_arc, route.arc, route.curvature))
    beta = jnp.rad2deg(jnp.arctan2(after.lateral_speed, after.speed))
    outward_body = -sign * beta
    outward_rear = -sign * jnp.rad2deg(
        rear_slip_angle(after.speed, after.lateral_speed, after.yaw_rate, params)
    )
    qualifies = physical_slide & (after.speed > 0) & (outward_body >= 6.0)
    return next_arc, qualifies, outward_body, outward_rear


def advance_angle_sum(previous_run_ticks, pending_sum, qualifies, current_value):
    """Retroactively release the actual values of ticks one and two at confirmation."""
    length, credit = advance_clock(previous_run_ticks, qualifies)
    credited = jnp.where(
        credit == MIN_RUN_TICKS,
        pending_sum + current_value,
        jnp.where(credit == 1, current_value, 0.0),
    )
    pending = jnp.where(
        qualifies & (length < MIN_RUN_TICKS), pending_sum + current_value, 0.0
    )
    return length, pending, credit, credited


class AngleEpisode(NamedTuple):
    steps: jax.Array
    success: jax.Array
    collision: jax.Array
    timeout: jax.Array
    drift_ticks: jax.Array
    longest_ticks: jax.Array
    body_angle_sum_deg: jax.Array
    rear_angle_sum_deg: jax.Array
    above_30_ticks: jax.Array
    above_40_ticks: jax.Array
    overspin_ticks: jax.Array
    peak_moving_body_deg: jax.Array
    path_m: jax.Array
    route_backtrack_m: jax.Array
    handbrake_steps: jax.Array


def make_episode(params):
    def run(weights, template, route, map_id, seed):
        state, native_obs, key = case_start(template, params, map_id, seed)
        start_arc, _, _ = route_coordinates(state.agent_pos, route)
        zero, no, fzero = jnp.int32(0), jnp.bool_(False), jnp.float32(0)
        initial = AngleEpisode(
            steps=zero,
            success=no,
            collision=no,
            timeout=no,
            drift_ticks=zero,
            longest_ticks=zero,
            body_angle_sum_deg=fzero,
            rear_angle_sum_deg=fzero,
            above_30_ticks=zero,
            above_40_ticks=zero,
            overspin_ticks=zero,
            peak_moving_body_deg=fzero,
            path_m=fzero,
            route_backtrack_m=fzero,
            handbrake_steps=zero,
        )

        def driving(carry):
            stats = carry[-1]
            return ~(stats.success | stats.collision | stats.timeout)

        def tick(carry):
            state, native_obs, arc, length, pending, stats = carry
            after, native_obs, _, info, action = city_driver_step(
                weights,
                state,
                route,
                params,
                jax.random.fold_in(key, state.time),
                native_obs,
            )
            next_arc, qualifies, body, rear = angle_sample(
                after, route, params, arc, info["collision"]
            )
            measurements = jnp.array([body, rear, body >= 30, body >= 40], jnp.float32)
            length, pending, ticks, confirmed = advance_angle_sum(
                length, pending, qualifies, measurements
            )
            moving = jnp.hypot(after.speed, after.lateral_speed) >= 3.0
            absolute_beta = jnp.abs(
                jnp.rad2deg(jnp.arctan2(after.lateral_speed, after.speed))
            )
            updated = AngleEpisode(
                stats.steps + 1,
                info["success"],
                info["collision"],
                info["truncated"],
                stats.drift_ticks + ticks,
                jnp.maximum(stats.longest_ticks, jnp.where(ticks > 0, length, 0)),
                stats.body_angle_sum_deg + confirmed[0],
                stats.rear_angle_sum_deg + confirmed[1],
                stats.above_30_ticks + confirmed[2].astype(jnp.int32),
                stats.above_40_ticks + confirmed[3].astype(jnp.int32),
                stats.overspin_ticks + (moving & (absolute_beta > 60.0)),
                jnp.maximum(
                    stats.peak_moving_body_deg, jnp.where(moving, absolute_beta, 0)
                ),
                stats.path_m + jnp.linalg.norm(after.agent_pos - state.agent_pos),
                stats.route_backtrack_m + jnp.maximum(arc - next_arc, 0.0),
                stats.handbrake_steps + (action[2] > ACTIVE_HANDBRAKE),
            )
            return after, native_obs, next_arc, length, pending, updated

        return jax.lax.while_loop(
            driving,
            tick,
            (state, native_obs, start_arc, zero, jnp.zeros(4, jnp.float32), initial),
        )[-1]

    return run


def collect_rows(models, first_seed, count):
    rows = []
    for name, map_id, seed, stats in iter_city_episodes(
        models, first_seed, count, make_episode
    ):
        ticks = stats.drift_ticks
        mean_body = stats.body_angle_sum_deg / ticks if ticks else 0.0
        rows.append(
            {
                "policy": name,
                "map_id": map_id,
                "seed": seed,
                **stats._asdict(),
                "trip_s": stats.steps / HZ,
                "drift_s": ticks / HZ,
                "longest_drift_s": stats.longest_ticks / HZ,
                "drift_fraction": ticks / stats.steps,
                "mean_body_angle_deg": mean_body,
                "mean_rear_angle_deg": stats.rear_angle_sum_deg / ticks
                if ticks
                else 0.0,
                "scored_body_angle_deg": mean_body if stats.success else 0.0,
                "body_angle_integral_deg_s": stats.body_angle_sum_deg / HZ,
                "above_30_s": stats.above_30_ticks / HZ,
                "above_40_s": stats.above_40_ticks / HZ,
                "overspin_s": stats.overspin_ticks / HZ,
                "trip_speed_m_s": stats.path_m * HZ / stats.steps,
                "handbrake_fraction": stats.handbrake_steps / stats.steps,
            }
        )
    return rows


def summarize(rows):
    groups = []
    for policy in dict.fromkeys(row["policy"] for row in rows):
        for map_id in (*MAP_IDS, "all"):
            cases = [
                r
                for r in rows
                if r["policy"] == policy and (map_id == "all" or r["map_id"] == map_id)
            ]
            successes = [r for r in cases if r["success"]]
            group = {
                "policy": policy,
                "map_id": map_id,
                "episodes": len(cases),
                "goals": len(successes),
                "collisions": sum(r["collision"] for r in cases),
                "timeouts": sum(r["timeout"] for r in cases),
                "finishes_without_drift": sum(r["drift_ticks"] == 0 for r in successes),
                "mean_scored_body_angle_deg_all_starts": average(
                    cases, "scored_body_angle_deg"
                ),
                "trips_with_overspin_all_starts": sum(
                    r["overspin_ticks"] > 0 for r in cases
                ),
                "mean_overspin_s_all_starts": average(cases, "overspin_s"),
            }
            for field in (
                "mean_body_angle_deg",
                "mean_rear_angle_deg",
                "drift_s",
                "longest_drift_s",
                "drift_fraction",
                "body_angle_integral_deg_s",
                "above_30_s",
                "above_40_s",
                "trip_s",
                "path_m",
                "trip_speed_m_s",
                "route_backtrack_m",
                "peak_moving_body_deg",
            ):
                label = field.removeprefix("mean_")
                group[f"mean_{label}_on_finishes"] = average(successes, field)
            groups.append(group)
    return groups


def paired_analysis(rows):
    groups = []
    for map_id, pairs in paired_starts(rows, "duration", "angle"):
        joint = [(a, b) for a, b in pairs if a["success"] and b["success"]]
        differences = [
            b["mean_body_angle_deg"] - a["mean_body_angle_deg"] for a, b in joint
        ]
        gain, low, high = paired_interval(pairs, "scored_body_angle_deg")
        groups.append(
            {
                "map_id": map_id,
                "pairs": len(pairs),
                "both_finished": len(joint),
                "duration_only_finished": sum(
                    a["success"] and not b["success"] for a, b in pairs
                ),
                "angle_only_finished": sum(
                    b["success"] and not a["success"] for a, b in pairs
                ),
                "neither_finished": sum(
                    not a["success"] and not b["success"] for a, b in pairs
                ),
                "mean_scored_gain_deg_all_starts": gain,
                "scored_gain_deg_95ci_low": low,
                "scored_gain_deg_95ci_high": high,
                "mean_gain_deg_both_finished": float(np.mean(differences))
                if differences
                else None,
                "both_finished_with_larger_angle": sum(d > 0 for d in differences),
                "both_finished_equal_angle": sum(d == 0 for d in differences),
                "both_finished_with_smaller_angle": sum(d < 0 for d in differences),
                "mean_drift_change_s_both_finished": float(
                    np.mean([b["drift_s"] - a["drift_s"] for a, b in joint])
                )
                if joint
                else None,
            }
        )
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=DURATION_CHECKPOINT)
    parser.add_argument("--checkpoint", type=Path, default=ANGLE_CHECKPOINT)
    parser.add_argument("--seed-start", type=int, default=FIRST_ANGLE_SEED)
    parser.add_argument("--seeds", type=int, default=SEEDS_PER_MAP)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("runs/drift-angle/evaluation")
    )
    args = parser.parse_args()
    if args.seeds < 1 or not 0 <= args.seed_start <= 2**32 - args.seeds:
        parser.error("choose a positive count within the uint32 seed range")
    models, hashes = {}, {}
    for name, path in (("duration", args.baseline), ("angle", args.checkpoint)):
        weights, _ = load_checkpoint(path)
        if weights["actor_0_weight"].shape[0] != 33 or weights[
            "actor_2_bias"
        ].shape != (3,):
            parser.error(
                f"{path} must be a city actor with 33 inputs and three controls"
            )
        models[name] = weights
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = collect_rows(models, args.seed_start, args.seeds)
    groups, paired = summarize(rows), paired_analysis(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(args.output_dir / "episodes.csv", rows)
    write_rows(args.output_dir / "summary.csv", groups)
    write_rows(args.output_dir / "paired.csv", paired)
    details = {
        "map_ids": list(MAP_IDS),
        "seed_start": args.seed_start,
        "seeds_per_map": args.seeds,
        "predeclared_test_seed_start": FIRST_ANGLE_SEED,
        "predeclared_seeds_per_map": SEEDS_PER_MAP,
        "development_seed_range": [46200, 46231],
        "checkpoint_sha256": hashes,
        "jax": jax.__version__,
        "platform": jax.default_backend(),
        "control_hz": HZ,
        "max_ticks": HORIZON,
        "cases": "Native full reset with matched map, seed, traffic and initial conditions; both deterministic actors use the same powered tire dynamics.",
        "physical_slide": "Measure after each step. Require |curvature|>=0.05/m, strictly forward longitudinal speed, ground speed >=3 m/s, "
        "route advance >0.13 m, yaw into the turn >0.18 rad/s, outward rear slip >=18 and <65 degrees and outward body slip >=6 degrees. "
        "Exclude collision ticks; count every tick of each uninterrupted run of at least three qualifying ticks.",
        "body_angle": "Outward body angle = -sign(local route curvature) * degrees(atan2(lateral, longitudinal COM velocity)). "
        "This is the angle between the taxi heading and its actual centre-of-mass velocity. Rear axle slip is recorded separately.",
        "reference": "Primary score: unweighted mean over starts of the trip-wise mean of outward body angle on confirmed ticks. "
        "Failed trips and trips with no confirmed drift score zero. Raw quantities also include trips that failed.",
        "secondary": "Integral is the sum of outward body angle times 0.1 s over confirmed ticks. 30/40 degree durations include every "
        "confirmed tick reaching the respective threshold. Overspin counts all moving ticks (ground speed >=3 m/s) with "
        "absolute COM body angle >60 degrees, including straight segments, reverse motion and collisions.",
        "interval": "Paired 95% percentile bootstrap on score differences, resampling seed IDs with all maps held together.",
        "bootstrap_repeats": BOOTSTRAP_REPEATS,
        "bootstrap_seed": BOOTSTRAP_SEED,
    }
    (args.output_dir / "protocol.json").write_text(
        json.dumps(details, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    for group in (*groups, *paired):
        if group["map_id"] == "all":
            print(json.dumps(group), flush=True)


if __name__ == "__main__":
    main()
