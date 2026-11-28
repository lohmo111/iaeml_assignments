"""Compare time spent drifting on paired full trips through the three taxi maps."""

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
    CITY_CHECKPOINT,
    HORIZON,
    HZ,
    MAP_IDS,
    TURN_CURVATURE,
    actor_step,
    case_start,
    prepare_route,
    route_coordinates,
    write_rows,
)
from env.robotaxi import RoboTaxiEnv
from env.tire_dynamics import rear_slip_angle

PROJECT = Path(__file__).resolve().parents[1]
DURATION_CHECKPOINT = PROJECT / "artifacts/sustained_drift/ppo_drift.npz"
FIRST_TEST_SEED = 78000
SEEDS_PER_MAP = 64
MIN_RUN_TICKS = 3
BOOTSTRAP_SEED = 793
BOOTSTRAP_REPEATS = 10000


def duration_sample(after, route, params, previous_arc, collision=False):
    """Classify a physical transition using the direction of the road at its end."""
    next_arc, _, _ = route_coordinates(after.agent_pos, route)
    curvature = jnp.interp(next_arc, route.arc, route.curvature)
    turn_sign = jnp.sign(curvature)
    rear = -turn_sign * jnp.rad2deg(
        rear_slip_angle(after.speed, after.lateral_speed, after.yaw_rate, params)
    )
    body = -turn_sign * jnp.rad2deg(
        jnp.arctan2(after.lateral_speed, jnp.maximum(after.speed, 0.05))
    )
    qualifies = (
        ~jnp.asarray(collision, dtype=jnp.bool_)
        & (jnp.abs(curvature) >= TURN_CURVATURE)
        & (jnp.hypot(after.speed, after.lateral_speed) >= 3.0)
        & (turn_sign * after.yaw_rate > 0.18)
        & (next_arc - previous_arc > 0.13)
        & (rear >= 18.0)
        & (rear < 65.0)
        & (body >= 6.0)
    )
    return next_arc, qualifies, qualifies & (rear >= 25.0) & (body >= 10.0)


def advance_clock(previous_run_ticks, qualifies):
    """Credit the complete run when it first lasts 0.3 s, then add one tick at a time."""
    length = jnp.where(qualifies, previous_run_ticks + 1, 0)
    credit = jnp.where(
        length == MIN_RUN_TICKS,
        MIN_RUN_TICKS,
        (length > MIN_RUN_TICKS).astype(jnp.int32),
    )
    return length, credit


class EpisodeTotals(NamedTuple):
    steps: jax.Array
    success: jax.Array
    collision: jax.Array
    timeout: jax.Array
    drift_ticks: jax.Array
    longest_ticks: jax.Array
    strict_ticks: jax.Array
    path_m: jax.Array
    route_backtrack_m: jax.Array
    handbrake_steps: jax.Array
    turn_steps: jax.Array
    handbrake_turn_steps: jax.Array


def make_episode(params):
    """Run from the native randomized reset to the first actual terminal state."""

    def run(weights, template, route, map_id, seed):
        state, native, key = case_start(template, params, map_id, seed)
        start_arc, _, _ = route_coordinates(state.agent_pos, route)
        zero, no = jnp.int32(0), jnp.bool_(False)
        initial = EpisodeTotals(
            steps=zero,
            success=no,
            collision=no,
            timeout=no,
            drift_ticks=zero,
            longest_ticks=zero,
            strict_ticks=zero,
            path_m=jnp.float32(0),
            route_backtrack_m=jnp.float32(0),
            handbrake_steps=zero,
            turn_steps=zero,
            handbrake_turn_steps=zero,
        )

        def driving(carry):
            stats = carry[-1]
            return ~(stats.success | stats.collision | stats.timeout)

        def tick(carry):
            state, native, arc, run_ticks, strict_run_ticks, stats = carry
            after, native, _, _, info, action, before_curvature = actor_step(
                weights,
                state,
                route,
                params,
                jax.random.fold_in(key, state.time),
                True,
                native,
            )
            next_arc, qualifies, strict = duration_sample(
                after, route, params, arc, info["collision"]
            )
            run_ticks, credit = advance_clock(run_ticks, qualifies)
            strict_run_ticks, strict_credit = advance_clock(strict_run_ticks, strict)
            handbrake = action[2] > ACTIVE_HANDBRAKE
            turn = jnp.abs(before_curvature) >= TURN_CURVATURE
            updated = EpisodeTotals(
                stats.steps + 1,
                info["success"],
                info["collision"],
                info["truncated"],
                stats.drift_ticks + credit,
                jnp.maximum(stats.longest_ticks, jnp.where(credit > 0, run_ticks, 0)),
                stats.strict_ticks + strict_credit,
                stats.path_m + jnp.linalg.norm(after.agent_pos - state.agent_pos),
                stats.route_backtrack_m + jnp.maximum(arc - next_arc, 0.0),
                stats.handbrake_steps + handbrake,
                stats.turn_steps + turn,
                stats.handbrake_turn_steps + (handbrake & turn),
            )
            return after, native, next_arc, run_ticks, strict_run_ticks, updated

        return jax.lax.while_loop(
            driving, tick, (state, native, start_arc, zero, zero, initial)
        )[-1]

    return run


def iter_city_episodes(models, first_seed, count, episode_factory):
    """Evaluate frozen actors on the same full native starts at each map."""
    seeds = np.arange(first_seed, first_seed + count, dtype=np.uint32)
    batch = None
    for map_id in MAP_IDS:
        params, initial = RoboTaxiEnv.init_params(
            jax.random.PRNGKey(0),
            map_id=map_id,
            tire_dynamics=True,
            fps=HZ,
            max_steps=HORIZON,
        )
        if batch is None:
            batch = jax.jit(
                jax.vmap(episode_factory(params), in_axes=(None, None, None, None, 0))
            )
        route = prepare_route(initial.path_array, initial.path_arclength)
        for name, weights in models.items():
            stats = jax.device_get(batch(weights, initial, route, map_id, seeds))
            for i, seed in enumerate(seeds):
                episode = jax.tree.map(lambda a, index=i: a[index].item(), stats)
                if sum((episode.success, episode.collision, episode.timeout)) != 1:
                    raise RuntimeError(
                        f"invalid end state on map {map_id}, seed {seed}"
                    )
                yield name, map_id, int(seed), episode


def collect_rows(models, first_seed, count):
    rows = []
    for name, map_id, seed, episode in iter_city_episodes(
        models, first_seed, count, make_episode
    ):
        rows.append(
            {
                "policy": name,
                "map_id": map_id,
                "seed": seed,
                **episode._asdict(),
                "trip_s": episode.steps / HZ,
                "drift_s": episode.drift_ticks / HZ,
                "strict_drift_s": episode.strict_ticks / HZ,
                "longest_drift_s": episode.longest_ticks / HZ,
                "drift_fraction": episode.drift_ticks / episode.steps,
                "trip_speed_m_s": episode.path_m * HZ / episode.steps,
                "handbrake_fraction": episode.handbrake_steps / episode.steps,
                "turn_handbrake_fraction": episode.handbrake_turn_steps
                / episode.turn_steps
                if episode.turn_steps
                else None,
                "scored_drift_s": episode.drift_ticks / HZ if episode.success else 0.0,
            }
        )
    return rows


def average(rows, key):
    return float(np.mean([row[key] for row in rows])) if rows else None


def summarize(rows):
    result = []
    for name in dict.fromkeys(row["policy"] for row in rows):
        for map_id in (*MAP_IDS, "all"):
            group = [
                r
                for r in rows
                if r["policy"] == name and (map_id == "all" or r["map_id"] == map_id)
            ]
            successes = [r for r in group if r["success"]]
            steps = sum(r["steps"] for r in group)
            turns = sum(r["turn_steps"] for r in group)
            summary = {
                "policy": name,
                "map_id": map_id,
                "episodes": len(group),
                "goals": len(successes),
                "collisions": sum(r["collision"] for r in group),
                "timeouts": sum(r["timeout"] for r in group),
                "mean_scored_drift_s_all_starts": average(group, "scored_drift_s"),
                "handbrake_fraction_all_steps": sum(r["handbrake_steps"] for r in group)
                / steps
                if steps
                else None,
                "handbrake_fraction_turn_steps": sum(
                    r["handbrake_turn_steps"] for r in group
                )
                / turns
                if turns
                else None,
            }
            for key in (
                "drift_s",
                "longest_drift_s",
                "strict_drift_s",
                "drift_fraction",
                "trip_s",
                "path_m",
                "trip_speed_m_s",
                "route_backtrack_m",
            ):
                summary[f"mean_{key}_on_finishes"] = average(successes, key)
            result.append(summary)
    return result


def paired_starts(rows, baseline_name, trained_name):
    """Group complete matched starts by map and across the fixed map panel."""
    policies = {
        name: {(r["map_id"], r["seed"]): r for r in rows if r["policy"] == name}
        for name in (baseline_name, trained_name)
    }
    original, sustained = policies[baseline_name], policies[trained_name]
    if set(original) != set(sustained) or len(rows) != 2 * len(original):
        raise ValueError(
            "expected exactly one result per policy on every matched start"
        )
    for map_id in (*MAP_IDS, "all"):
        keys = sorted(key for key in original if map_id == "all" or key[0] == map_id)
        if not keys:
            continue
        yield map_id, [(original[key], sustained[key]) for key in keys]


def paired_interval(pairs, field):
    """Resample complete seed groups, retaining map weights and the underlying pairs."""
    differences = {}
    for a, b in pairs:
        differences.setdefault(a["seed"], []).append(b[field] - a[field])
    if len({len(values) for values in differences.values()}) != 1:
        raise ValueError("expected a complete map panel for every seed")
    seed_gains = np.array([np.mean(values) for values in differences.values()])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample = rng.choice(
        seed_gains, size=(BOOTSTRAP_REPEATS, len(seed_gains)), replace=True
    )
    low, high = np.percentile(sample.mean(axis=1), (2.5, 97.5))
    return float(seed_gains.mean()), float(low), float(high)


def paired_analysis(rows):
    """Keep both policies on the same start when measuring changes and uncertainty."""
    result = []
    for map_id, pairs in paired_starts(rows, "original", "sustained"):
        joint = [(a, b) for a, b in pairs if a["success"] and b["success"]]
        gains = np.array([b["drift_ticks"] - a["drift_ticks"] for a, b in joint]) / HZ
        gain, low, high = paired_interval(pairs, "scored_drift_s")
        result.append(
            {
                "map_id": map_id,
                "pairs": len(pairs),
                "both_finished": len(joint),
                "original_only_finished": sum(
                    a["success"] and not b["success"] for a, b in pairs
                ),
                "sustained_only_finished": sum(
                    b["success"] and not a["success"] for a, b in pairs
                ),
                "neither_finished": sum(
                    not a["success"] and not b["success"] for a, b in pairs
                ),
                "mean_scored_gain_s_all_starts": gain,
                "scored_gain_s_95ci_low": float(low),
                "scored_gain_s_95ci_high": float(high),
                "mean_gain_s_both_finished": float(gains.mean())
                if len(gains)
                else None,
                "both_finished_with_more_drift": int(np.sum(gains > 0)),
                "both_finished_equal_drift": int(np.sum(gains == 0)),
                "both_finished_with_less_drift": int(np.sum(gains < 0)),
            }
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=CITY_CHECKPOINT)
    parser.add_argument("--checkpoint", type=Path, default=DURATION_CHECKPOINT)
    parser.add_argument("--seed-start", type=int, default=FIRST_TEST_SEED)
    parser.add_argument("--seeds", type=int, default=SEEDS_PER_MAP)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("runs/sustained-drift/evaluation")
    )
    args = parser.parse_args()
    if args.seeds < 1 or not 0 <= args.seed_start <= 2**32 - args.seeds:
        parser.error("choose a positive count within the uint32 seed range")
    models, hashes = {}, {}
    for name, path in (("original", args.baseline), ("sustained", args.checkpoint)):
        weights, _ = load_checkpoint(path)
        if weights["actor_0_weight"].shape[0] != 33 or weights[
            "actor_2_bias"
        ].shape != (3,):
            parser.error(
                f"{path} must be a city policy with 33 observations and three actions"
            )
        models[name] = weights
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = collect_rows(models, args.seed_start, args.seeds)
    groups = summarize(rows)
    paired = paired_analysis(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(args.output_dir / "episodes.csv", rows)
    write_rows(args.output_dir / "summary.csv", groups)
    write_rows(args.output_dir / "paired.csv", paired)
    protocol = {
        "map_ids": list(MAP_IDS),
        "seed_start": args.seed_start,
        "seeds_per_map": args.seeds,
        "predeclared_test_seed_start": FIRST_TEST_SEED,
        "predeclared_seeds_per_map": SEEDS_PER_MAP,
        "checkpoint_sha256": hashes,
        "jax_version": jax.__version__,
        "device_platform": jax.default_backend(),
        "handbrake_use": "Applied pressure above 20%, as a share of all executed steps or "
        "of steps with |curvature|>=0.05/m before the action. This metric "
        "does not enter either duration score.",
        "control_hz": HZ,
        "max_ticks": HORIZON,
        "starts": "Native full reset; paired map, folded seed, obstacle motion and initial pose.",
        "policy": "Deterministic three-action actor with 33 inputs; shared powered tire dynamics.",
        "measurement": "After each step, project onto the smoothed city centreline. Require |curvature|>=0.05/m, "
        "outward rear slip >=18 and <65 degrees, outward body slip >=6 degrees, yaw rate into "
        "the turn >0.18 rad/s, ground speed >=3 m/s and route advance >0.13 m.",
        "duration": "Count all ticks of every uninterrupted qualifying run of at least 3 ticks, through "
        "the first terminal tick. A collision tick cannot qualify; a successful terminal tick can. "
        "Strict mode independently requires rear >=25 and body >=10 degrees.",
        "scoring": "Primary: average physical drift seconds with zero credit for a failed trip. Also report "
        "unadjusted seconds for each episode, successful-trip means and changes on mutual finishes.",
        "uncertainty": "Percentile 95% interval for paired primary mean change. Resample seed IDs with "
        "replacement, retaining original/sustained pairs and the same three fixed maps.",
        "bootstrap_repeats": BOOTSTRAP_REPEATS,
        "bootstrap_seed": BOOTSTRAP_SEED,
    }
    (args.output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    for group in (*groups, *paired):
        if group["map_id"] == "all":
            print(json.dumps(group), flush=True)


if __name__ == "__main__":
    main()
