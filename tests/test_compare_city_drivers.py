import pytest

from compare_city_drivers import paired_finish_times


def test_finish_time_and_speed_use_only_joint_finishes():
    def row(policy, map_id, seed, finished, seconds, speed):
        return dict(
            policy=policy, map_id=map_id, seed=seed, success=finished,
            trip_s=seconds, trip_speed_m_s=speed,
        )

    rows = [
        row("pure_pursuit", 0, 1, True, 20, 3),
        row("angle", 0, 1, True, 12, 5),
        row("pure_pursuit", 1, 1, False, 2, 1),
        row("angle", 1, 1, True, 30, 2),
    ]
    _, failed_map, overall = paired_finish_times(rows)
    assert failed_map["both_finished"] == 0
    assert failed_map["percent_less_time"] is None
    assert overall["pure_pursuit_finishes"] == 1
    assert overall["ppo_finishes"] == 2
    assert overall["mean_seconds_saved_by_ppo"] == 8
    assert overall["percent_less_time"] == pytest.approx(40)
    assert overall["pure_pursuit_mean_speed_m_s_both_finished"] == 3
    assert overall["ppo_mean_speed_m_s_both_finished"] == 5
