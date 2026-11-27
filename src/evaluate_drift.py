"""Paired deterministic evaluation of a frozen drift policy on unseen bends."""

import argparse
import hashlib
import json
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from algorithms.drift_ppo import policy_action
from algorithms.ppo import load_checkpoint
from env import drift_course as course
from evaluate import write_csv

CHECKPOINT = Path("artifacts/drift_policy/ppo_drift.npz")
KINDS = ("tight", "gentle", "straight")
FIRST_SEED = 91000


class Sample(NamedTuple):
    live: jax.Array
    progress: jax.Array
    delta: jax.Array
    rear: jax.Array
    body: jax.Array
    yaw: jax.Array
    speed: jax.Array
    handbrake: jax.Array
    aligned: jax.Array
    finish: jax.Array
    off_course: jax.Array


def rollout(weights, seed, kind, direction, disable_handbrake):
    state, observation = course.reset(jax.random.PRNGKey(seed), kind, direction)

    def tick(carry, _):
        state, observation, live = carry
        action = policy_action(weights, observation)
        action = action.at[2].set(jnp.where(disable_handbrake, 0.0, action[2]))
        following, observation, _, done, info = course.step(state, action)
        m = following.motion
        rear = jnp.degrees(
            jnp.arctan2(
                m.lateral_speed - course.PARAMS.rear_axle_offset * m.yaw_rate,
                jnp.maximum(jnp.abs(m.speed), 1e-5),
            )
        )
        body = jnp.degrees(jnp.arctan2(m.lateral_speed, jnp.maximum(m.speed, 0.05)))
        _, tangent, _ = course.path_at(state.bend, following.progress)
        sample = Sample(
            live,
            following.progress,
            following.progress - state.progress,
            -direction * rear,
            -direction * body,
            direction * m.yaw_rate,
            jnp.hypot(m.speed, m.lateral_speed),
            action[2],
            m.forward @ tangent,
            info["success"],
            info["off_course"],
        )
        return (following, observation, live & ~done), sample

    # Every downstream measurement drops padding after the first termination.
    _, trace = jax.lax.scan(
        tick, (state, observation, jnp.bool_(True)), None, length=course.HORIZON
    )
    return state.bend, trace


def longest_run(mask):
    return max(
        (sum(1 for _ in block) for value, block in groupby(mask) if value), default=0
    )


def followed_by_recovery(slide, exit_grip):
    if len(slide) < 4:
        return False
    four_ticks = np.flatnonzero(
        np.convolve(slide.astype(int), np.ones(4, dtype=int), mode="valid") == 4
    )
    return bool(four_ticks.size and longest_run(exit_grip[four_ticks[0] + 4 :]) >= 3)


def episode_metrics(bend, sample):
    n = int(np.count_nonzero(sample.live))
    s = jax.tree.map(lambda x: np.asarray(x)[:n], sample)
    inside = (s.progress >= bend.entry) & (s.progress < bend.arc_end)
    near_turn = (
        (bend.kind != 2)
        & (s.progress >= bend.entry - 1.5)
        & (s.progress < bend.arc_end)
    )
    clear_straight = (
        (bend.kind == 2)
        | (s.progress < bend.entry - 2.0)
        | (s.progress > bend.arc_end + 2.0)
    )
    forward_slide = (
        inside & (s.yaw > 0.18) & (s.speed >= 3.0) & (s.delta > 0.13) & (s.rear < 65.0)
    )
    slide = forward_slide & (s.rear >= 18.0) & (s.body >= 6.0)
    strong = forward_slide & (s.rear >= 25.0) & (s.body >= 10.0)
    exit_grip = (
        (s.progress >= bend.arc_end)
        & (np.abs(s.rear) <= 6.0)
        & (np.abs(s.body) <= 8.0)
        & (s.aligned > 0.9)
        & (s.speed >= 3.0)
        & (s.delta > 0.13)
    )
    finish = bool(s.finish[-1])
    slide_ticks, strong_ticks = longest_run(slide), longest_run(strong)
    hb = s.handbrake >= 0.42
    measured = inside if bend.kind != 2 else np.ones(n, dtype=bool)
    return {
        "finished": int(finish),
        "off_course": int(s.off_course[-1]),
        "time_s": n / course.HZ,
        "peak_ground_m_s": float(s.speed.max()),
        "final_ground_m_s": float(s.speed[-1]),
        "peak_rear_deg": float(np.max(np.abs(s.rear[measured]), initial=0)),
        "peak_body_deg": float(np.max(np.abs(s.body[measured]), initial=0)),
        "longest_slide_s": slide_ticks / course.HZ,
        "longest_strong_slide_s": strong_ticks / course.HZ,
        "controlled_slide": int(finish and followed_by_recovery(slide, exit_grip)),
        "strong_controlled_slide": int(
            finish and followed_by_recovery(strong, exit_grip)
        ),
        "meaningful_corner_brake": int(np.any(hb & near_turn)),
        "corner_pressure_peak": float(np.max(s.handbrake[near_turn], initial=0)),
        "corner_brake_ticks": int(np.sum(hb & near_turn)),
        "corner_ticks": int(near_turn.sum()),
        "straight_brake_ticks": int(np.sum(hb & clear_straight)),
        "straight_ticks": int(clear_straight.sum()),
    }


def summarize(rows):
    out = []
    for name in KINDS:
        for mode in ("actor", "handbrake_disabled"):
            cases = [r for r in rows if r["course"] == name and r["mode"] == mode]

            def values(field, group=cases):
                return [r[field] for r in group]

            total_straight = sum(values("straight_ticks"))
            out.append(
                {
                    "course": name,
                    "mode": mode,
                    "episodes": len(cases),
                    "finishes": sum(values("finished")),
                    "off_course": sum(values("off_course")),
                    "controlled_slides": sum(values("controlled_slide")),
                    "strong_controlled_slides": sum(values("strong_controlled_slide")),
                    "used_corner_handbrake": sum(values("meaningful_corner_brake")),
                    "median_longest_slide_s": float(
                        np.median(values("longest_slide_s"))
                    ),
                    "mean_peak_rear_deg": float(np.mean(values("peak_rear_deg"))),
                    "mean_peak_body_deg": float(np.mean(values("peak_body_deg"))),
                    "mean_peak_ground_m_s": float(np.mean(values("peak_ground_m_s"))),
                    "mean_time_s": float(np.mean(values("time_s"))),
                    "straight_brake_fraction": sum(values("straight_brake_ticks"))
                    / max(total_straight, 1),
                }
            )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--first-seed", type=int, default=FIRST_SEED)
    parser.add_argument(
        "--seeds", type=int, default=64, help="Cases per course kind and turn direction"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("runs/drift_policy/evaluation")
    )
    args = parser.parse_args()
    if args.seeds < 1 or not 0 <= args.first_seed <= 2**32 - args.seeds:
        parser.error("expected a positive count in the unsigned 32-bit seed range")
    weights, metadata = load_checkpoint(args.checkpoint)
    seeds = np.arange(args.first_seed, args.first_seed + args.seeds, dtype=np.uint32)
    run = jax.jit(jax.vmap(rollout, in_axes=(None, 0, None, None, None)))
    rows = []
    for kind, course_name in enumerate(KINDS):
        for direction in (1, -1) if course_name != "straight" else (1,):
            for disable in (False, True):
                bends, samples = jax.device_get(
                    run(weights, seeds, kind, direction, disable)
                )
                for i, seed in enumerate(seeds):
                    bend, sample = jax.tree.map(itemgetter(i), (bends, samples))
                    rows.append(
                        dict(
                            course=course_name,
                            direction=direction,
                            seed=int(seed),
                            mode="handbrake_disabled" if disable else "actor",
                            **episode_metrics(bend, sample),
                        )
                    )
    groups = summarize(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "episodes.csv", rows)
    write_csv(args.output_dir / "summary.csv", groups)
    protocol = {
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "learned_checkpoint": metadata,
        "first_seed": args.first_seed,
        "seeds": args.seeds,
        "step_s": course.PARAMS.step_size,
        "horizon": course.HORIZON,
        "jax": jax.__version__,
        "cases": "The same key fixes geometry, starting speed and pose for both members of each pair.",
        "ablation": "Only applied rear brake is overwritten to zero. The actor recomputes all actions on its own evolving observations.",
        "controlled_slide": "Finished within bounds; in the bend at least four successive 0.10 s ticks with signed rear slip 18 to <65 deg, body slip >=6 deg, yaw into corner >0.18 rad/s, ground speed >=3 m/s and forward progress >0.13 m/tick. Then three successive exit ticks with |rear slip|<=6 deg, |body slip|<=8 deg, body-to-path alignment >0.9, speed >=3 and progress >0.13.",
        "strong_controlled_slide": "Same independent criterion with rear slip >=25 deg and body slip >=10 deg.",
        "brake_threshold": 0.42,
        "straight_mask": "Pure straight or more than 2 m before/after a bend.",
    }
    (args.output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    for group in groups:
        print(group)


if __name__ == "__main__":
    main()
