"""Evaluate continuous-control policies on identical, independently seeded taxi trips."""

import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict
from operator import itemgetter
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from env.robotaxi import RoboTaxiEnv, ray_angles

CHECKPOINT = Path("artifacts/ppo_checkpoint.npz")
TEST_SEED = 10000
MAP_IDS = (0, 1, 2)
POLICIES = ("random", "reference", "ppo")
LIDAR_ABLATION = "ppo_no_lidar"


def reference_action(observation, params):
    """Track the route with pure pursuit, checking reachable space with lidar."""
    forward, left = observation[:2]
    lookahead = observation[7] * params.perception_radius
    # The body centre starts at (a, 0) in the rear-axle frame. A turn about
    # (0, 1/k) puts it at (rear_x, rear_y) when both points have the same radius.
    rear_x = forward * lookahead + params.rear_axle_offset
    rear_y = left * lookahead
    chord_term = rear_x**2 + rear_y**2 - params.rear_axle_offset**2
    curvature = 2.0 * rear_y / jnp.maximum(chord_term, 0.25)
    steering = jnp.arctan(params.wheelbase * curvature)
    heading_error = jnp.arctan2(rear_y, rear_x)
    steering = jnp.where(rear_x < 0.0, jnp.sign(heading_error) * params.max_steer, steering)
    speed = observation[5] * params.max_speed
    cruise_speed = 4.0 - 1.7 * jnp.minimum(jnp.abs(heading_error), 1.0)
    distances = observation[8:] * params.perception_radius
    angles = ray_angles(params)
    hits = distances[:, None] * jnp.stack((jnp.cos(angles), jnp.sin(angles)), axis=1)
    # The route can turn towards a nearby obstacle even when another arc is open.
    # Compare the requested wheel angle with straight, half-lock and full-lock turns.
    # Start turning away from close front-quarter hits before they lie on the
    # nominal arc. Equal returns on both sides cancel, including in a corridor.
    front_quarters = jnp.maximum(jnp.cos(angles), 0.0) * jnp.sin(angles)
    clearance = distances - params.vehicle_radius
    pressure = front_quarters * jnp.clip(1.0 - clearance / 3.0, 0.0, 1.0)
    avoidance = jnp.max(pressure) + jnp.min(pressure)
    # Tracking gain compensates for the finite steering-rate response in turns.
    nominal_steering = jnp.clip(1.3 * steering - 1.2 * avoidance, -params.max_steer, params.max_steer)
    angles_to_try = jnp.concatenate(
        (nominal_steering[None], jnp.linspace(-params.max_steer, params.max_steer, 5))
    )
    arc_lengths = jnp.arange(0.25, 5.25, 0.25)
    yaw = (jnp.tan(angles_to_try) / params.wheelbase)[:, None] * arc_lengths
    chord = arc_lengths * jnp.sinc(yaw / (2.0 * jnp.pi))
    centres = chord[..., None] * jnp.stack((jnp.cos(yaw / 2), jnp.sin(yaw / 2)), axis=-1)
    centres += params.rear_axle_offset * jnp.stack((jnp.cos(yaw) - 1, jnp.sin(yaw)), axis=-1)
    # Each return is a surface point. Sweep the full taxi radius past it and
    # keep a 22 cm buffer wherever available. A close side return can recede.
    safe_distance = jnp.clip(distances, params.vehicle_radius, params.vehicle_radius + 0.22)
    nearby = jnp.linalg.norm(centres[:, :, None, :] - hits, axis=-1) < safe_distance
    blocked = jnp.any(nearby & (distances < params.perception_radius - 1e-3), axis=-1)
    free_paths = jnp.min(jnp.where(blocked, arc_lengths, 6.0), axis=1)
    braking_deceleration = 2.5
    stopping_margin = 0.55
    stopping_distance = stopping_margin + speed**2 / (2.0 * braking_deceleration)
    safe_progress = jnp.minimum(free_paths, stopping_distance)
    # Prefer pure pursuit whenever it leaves enough room to stop. If all paths
    # are short, take the longest and brake according to its available distance.
    deviation = jnp.abs(angles_to_try - nominal_steering)
    best = jnp.argmin(jnp.where(safe_progress == jnp.max(safe_progress), deviation, jnp.inf))
    steering, free_path = angles_to_try[best], free_paths[best]
    stopping_room = jnp.maximum(free_path - stopping_margin, 0.0)
    braking_speed = jnp.sqrt(2.0 * braking_deceleration * stopping_room)
    target = jnp.minimum(cruise_speed, braking_speed)
    acceleration = jnp.clip(0.65 * (target - speed), -1.0, 1.0)
    return jnp.array([acceleration, jnp.clip(steering / params.max_steer, -1.0, 1.0)])


def get_policy(name, params, checkpoint=CHECKPOINT):
    """Return a function of one observation and an independent policy key."""
    if name == "reference":
        return lambda observation, key: reference_action(observation, params)
    if name == "random":
        return lambda observation, key: jax.random.uniform(key, (2,), minval=-1.0, maxval=1.0)
    if name in ("ppo", LIDAR_ABLATION):
        from algorithms.ppo import deterministic_action, load_checkpoint

        weights, _ = load_checkpoint(checkpoint)
        if name == LIDAR_ABLATION:
            return lambda observation, key: deterministic_action(
                weights, observation.at[8:].set(1.0)
            )
        return lambda observation, key: deterministic_action(weights, observation)
    raise ValueError(f"Unknown policy: {name}")


class EpisodeResult(NamedTuple):
    steps: jax.Array
    return_: jax.Array
    path_length: jax.Array
    initial_distance: jax.Array
    final_distance: jax.Array
    min_clearance: jax.Array
    success: jax.Array
    collision: jax.Array
    truncated: jax.Array


class Trace(NamedTuple):
    states: object
    observations: jax.Array
    actions: jax.Array
    returns: jax.Array


def make_episode(params, policy, *, record=False):
    """Build one raw episode. Keep a terminal transition exactly once."""
    horizon = params.max_steps_in_episode

    def run(template, map_id, seed):
        case_key = jax.random.fold_in(jax.random.PRNGKey(seed), map_id)
        reset_key, dynamics_key, policy_key = jax.random.split(case_key, 3)
        initial_obs, initial_state = RoboTaxiEnv.reset(reset_key, params, template)
        initial_distance = jnp.linalg.norm(initial_state.goal_pos - initial_state.agent_pos)
        initial_result = EpisodeResult(
            jnp.int32(0),
            jnp.float32(0),
            jnp.float32(0),
            initial_distance,
            initial_distance,
            jnp.float32(jnp.inf),
            jnp.bool_(False),
            jnp.bool_(False),
            jnp.bool_(False),
        )

        def step(carry, t):
            def advance(active_carry):
                state, obs, result = active_carry
                action = policy(obs, jax.random.fold_in(policy_key, t))
                next_obs, next_state, reward, _, info = RoboTaxiEnv.step(
                    jax.random.fold_in(dynamics_key, t), state, action, params
                )
                result = EpisodeResult(
                    result.steps + 1,
                    result.return_ + reward,
                    result.path_length + jnp.linalg.norm(next_state.agent_pos - state.agent_pos),
                    result.initial_distance,
                    jnp.linalg.norm(next_state.goal_pos - next_state.agent_pos),
                    jnp.minimum(result.min_clearance, info["clearance"]),
                    info["success"],
                    info["collision"],
                    info["truncated"],
                )
                return (next_state, next_obs, result), action

            result = carry[2]
            finished = result.success | result.collision | result.truncated
            carry, action = jax.lax.cond(
                finished, lambda c: (c, jnp.zeros(2, jnp.float32)), advance, carry
            )
            state, obs, result = carry
            output = Trace(state, obs, action, result.return_) if record else None
            return carry, output

        (_, _, final), trace = jax.lax.scan(
            step, (initial_state, initial_obs, initial_result), jnp.arange(horizon)
        )
        if record:
            return final, initial_state, initial_obs, trace
        return final

    return run


def outcome_name(result):
    flags = (bool(result.success), bool(result.collision), bool(result.truncated))
    if sum(flags) != 1:
        raise ValueError(f"Expected exactly one episode outcome, received {flags}")
    return ("success", "collision", "timeout")[flags.index(True)]


def wilson_interval(count, n):
    """95% Wilson interval for a within-map success probability."""
    z = 1.959963984540054
    p = count / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def summarize(rows):
    groups = []
    for policy in dict.fromkeys(row["policy"] for row in rows):
        selected = [row for row in rows if row["policy"] == policy]
        for map_id in [*dict.fromkeys(row["map_id"] for row in selected), "all"]:
            group = selected if map_id == "all" else [r for r in selected if r["map_id"] == map_id]
            n = len(group)
            counts = {
                name: sum(r["outcome"] == name for r in group)
                for name in ("success", "collision", "timeout")
            }
            # Each individual map has i.i.d. starts. The pooled row is a fixed map mixture.
            lo, hi = ("", "") if map_id == "all" else wilson_interval(counts["success"], n)
            completed = [r for r in group if r["outcome"] == "success"]
            groups.append(
                {
                    "policy": policy,
                    "map_id": map_id,
                    "episodes": n,
                    "successes": counts["success"],
                    "collisions": counts["collision"],
                    "timeouts": counts["timeout"],
                    "success_rate": counts["success"] / n,
                    "collision_rate": counts["collision"] / n,
                    "timeout_rate": counts["timeout"] / n,
                    "success_95_low": lo,
                    "success_95_high": hi,
                    "mean_success_steps": float(np.mean([r["steps"] for r in completed]))
                    if completed
                    else "",
                    **{
                        f"mean_{column}": float(np.mean([r[column] for r in group]))
                        for column in (
                            "return",
                            "steps",
                            "path_length",
                            "final_distance",
                            "min_clearance",
                        )
                    },
                }
            )
    return groups


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument(
        "--policies", nargs="+", choices=(*POLICIES, LIDAR_ABLATION), default=POLICIES
    )
    parser.add_argument("--map-ids", nargs="+", type=int, choices=MAP_IDS, default=MAP_IDS)
    parser.add_argument("--seed-start", type=int, default=TEST_SEED)
    parser.add_argument("--n-seeds", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=240)
    parser.add_argument("--drift", action="store_true", help="Evaluate with experimental tire forces")
    parser.add_argument(
        "--legacy-powertrain", action="store_true", help="Use the original 6 m/s rear-drive tire experiment"
    )
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    if args.legacy_powertrain and not args.drift:
        parser.error("--legacy-powertrain requires --drift")
    if args.out_dir is None:
        args.out_dir = Path("runs/drift/evaluation" if args.drift else "artifacts/evaluation")
    if args.n_seeds < 1 or args.max_steps < 1 or args.seed_start < 0:
        parser.error("The seed count and horizon must be positive and the first seed nonnegative.")
    if args.seed_start + args.n_seeds > 2**32:
        parser.error("The requested seeds exceed the unsigned 32-bit JAX seed range.")
    if len(set(args.map_ids)) != len(args.map_ids) or len(set(args.policies)) != len(args.policies):
        parser.error("Each map and policy should be included only once.")
    envs = [
        RoboTaxiEnv.init_params(
            jax.random.PRNGKey(0), map_id=m, max_steps=args.max_steps, tire_dynamics=args.drift
        )
        for m in args.map_ids
    ]
    params = envs[0][0]
    if args.legacy_powertrain:
        params = params.legacy_powertrain()
    seeds = np.arange(args.seed_start, args.seed_start + args.n_seeds, dtype=np.uint32)
    rows = []
    for policy_name in args.policies:
        policy = get_policy(policy_name, params, args.checkpoint)
        batch = jax.jit(jax.vmap(make_episode(params, policy), in_axes=(None, None, 0)))
        for map_id, (_, template) in zip(args.map_ids, envs):
            results = jax.device_get(batch(template, jnp.int32(map_id), seeds))
            for i, seed in enumerate(seeds):
                result = jax.tree.map(itemgetter(i), results)
                rows.append(
                    {
                        "policy": policy_name,
                        "map_id": int(map_id),
                        "seed": int(seed),
                        "outcome": outcome_name(result),
                        "steps": int(result.steps),
                        "return": float(result.return_),
                        "path_length": float(result.path_length),
                        "initial_distance": float(result.initial_distance),
                        "final_distance": float(result.final_distance),
                        "min_clearance": float(result.min_clearance),
                    }
                )
    groups = summarize(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "episodes.csv", rows)
    write_csv(args.out_dir / "summary.csv", groups)
    environment = asdict(params)
    if args.legacy_powertrain:
        # The original transfer protocol predates selectable drive distribution.
        environment.pop("front_drive_share")
    protocol = {
        "environment": environment,
        "maps": list(args.map_ids),
        "seed_start": args.seed_start,
        "seeds_per_map": args.n_seeds,
        "max_steps": args.max_steps,
        "policies": list(args.policies),
        "case_key": "fold_in(PRNGKey(seed), map_id); split into reset, dynamics and policy keys",
        "template_key": 0,
        "step_keys": "fold_in(stream_key, step_index) with index starting at zero",
        "random_policy": "Independent uniform longitudinal and steering commands on [-1,1] at each step.",
        "reference_policy": (
            "Observation-only pure pursuit of a body-centre waypoint with rear-axle kinematics. "
            "Front-quarter lidar biases steering away from nearby surfaces. The controller "
            "checks candidate arcs using the taxi radius and brakes according to the free path."
        ),
        "ppo_policy": "Deterministic tanh of the actor's Gaussian mean.",
        "returns": "Undiscounted sum, including the terminal transition.",
        "min_clearance": "Minimum signed taxi-to-obstacle or taxi-to-wall surface gap, swept per step.",
        "intervals": "Wilson 95% per map; variability over reset seeds for one policy checkpoint.",
        "distance_unit": "m",
        "jax": jax.__version__,
        "backend": jax.default_backend(),
    }
    if any(p in args.policies for p in ("ppo", LIDAR_ABLATION)):
        protocol["checkpoint_sha256"] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if args.drift:
        protocol["tire_experiment"] = (
            "Transfer to planar tire dynamics with the same 24 observations and two control inputs. "
            "The optional rear handbrake stays released."
        )
    if LIDAR_ABLATION in args.policies:
        protocol["ppo_no_lidar"] = (
            "Same frozen PPO parameters and dynamics. At inference replace all 16 normalized lidar "
            "ranges (observation indices 8 through 23) with 1.0, the maximum perception range."
        )
    (args.out_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    for row in groups:
        if row["map_id"] == "all":
            print(
                f"{row['policy']:10s}  success {row['successes']:3d}/{row['episodes']}"
                f"  collisions {row['collisions']:3d}  timeouts {row['timeouts']:3d}"
                f"  mean return {row['mean_return']:.2f}"
            )


if __name__ == "__main__":
    main()
