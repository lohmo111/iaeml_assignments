"""Compare Pure Pursuit and the final drift PPO on the same powered taxi and starts."""

import argparse
from pathlib import Path

from algorithms.ppo import load_checkpoint
from drift_street import MAP_IDS, write_rows
from evaluate_drift_angle import (
    ANGLE_CHECKPOINT, FIRST_ANGLE_SEED, SEEDS_PER_MAP, collect_rows,
)
from evaluate_drift_duration import average, paired_starts
from watch_drift_duration import Comparison, collect_trips, save_video, verify_trips


def paired_finish_times(rows):
    """Count every start and compare elapsed time on starts whose drivers both finish."""
    summaries = []
    for map_id, pairs in paired_starts(rows, "pure_pursuit", "angle"):
        joint = [(a, b) for a, b in pairs if a["success"] and b["success"]]
        reference = [a for a, _ in joint]
        ppo = [b for _, b in joint]
        reference_time = average(reference, "trip_s")
        ppo_time = average(ppo, "trip_s")
        summary = {
            "map_id": map_id,
            "starts": len(pairs),
            "pure_pursuit_finishes": sum(a["success"] for a, _ in pairs),
            "ppo_finishes": sum(b["success"] for _, b in pairs),
            "both_finished": len(joint),
            "pure_pursuit_mean_s_both_finished": reference_time,
            "ppo_mean_s_both_finished": ppo_time,
            "mean_seconds_saved_by_ppo": reference_time - ppo_time if joint else None,
            "percent_less_time": 100 * (1 - ppo_time / reference_time) if joint else None,
            "pure_pursuit_mean_speed_m_s_both_finished": average(reference, "trip_speed_m_s"),
            "ppo_mean_speed_m_s_both_finished": average(ppo, "trip_speed_m_s"),
        }
        summaries.append(summary)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/pure-pursuit-comparison"))
    output = parser.parse_args().output_dir

    weights, _ = load_checkpoint(ANGLE_CHECKPOINT)
    drivers = {"pure_pursuit": None, "angle": weights}
    rows = collect_rows(drivers, FIRST_ANGLE_SEED, SEEDS_PER_MAP)
    summaries = paired_finish_times(rows)
    video_rows = {
        (row["policy"], row["map_id"], row["seed"]): row
        for row in rows
        if row["seed"] == FIRST_ANGLE_SEED
    }

    segments = []
    for map_id in MAP_IDS:
        params, trips = collect_trips(
            drivers.values(), map_id, FIRST_ANGLE_SEED, measure_angle=True
        )
        verify_trips(
            trips, map_id, FIRST_ANGLE_SEED, video_rows, angle=True, names=tuple(drivers)
        )
        segments.append(
            Comparison(params, trips, map_id, FIRST_ANGLE_SEED, angle=True, compare_finish=True)
        )
        print(f"Verified both replays on map {map_id}", flush=True)

    save_video(output / "all-maps.mp4", segments)
    write_rows(output / "episodes.csv", rows)
    write_rows(output / "paired.csv", summaries)
    print(output, flush=True)


if __name__ == "__main__":
    main()
