from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from drift_street import StreetRoute
from evaluate_drift_duration import advance_clock, duration_sample, paired_analysis


def test_clock_counts_complete_runs_including_a_run_ending_on_the_final_step():
    qualifies = jnp.array([1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1], dtype=bool)
    _, credits = jax.lax.scan(advance_clock, jnp.int32(0), qualifies)
    np.testing.assert_array_equal(credits, [0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 3, 1])
    assert credits.sum() == 7


@pytest.mark.parametrize("direction", [-1, 1])
def test_measurement_checks_outward_motion_in_each_direction(direction):
    def sample(
        *, curve=0.1, forward=5.0, sideways=-2.0, yaw=0.65, advance=0.6, collision=False
    ):
        state = SimpleNamespace(
            agent_pos=jnp.array([4.0, 0.0]),
            speed=forward,
            lateral_speed=direction * sideways,
            yaw_rate=direction * yaw,
        )
        route = StreetRoute(
            jnp.array([[0.0, 0.0], [10.0, 0.0]]),
            jnp.array([0.0, 10.0]),
            jnp.array([[1.0, 0.0], [1.0, 0.0]]),
            jnp.full((2,), direction * curve),
        )
        arc, qualifies, strong = duration_sample(
            state,
            route,
            SimpleNamespace(rear_axle_offset=1.6),
            4.0 - advance,
            collision,
        )
        assert arc == 4.0
        return bool(qualifies), bool(strong)

    assert sample() == (True, True)
    assert sample(sideways=-0.65, yaw=0.8) == (True, False)
    for conditions in (
        {"curve": 0.03},
        {"curve": -0.1},
        {"forward": 1.0, "sideways": -0.5},
        {"sideways": 1.5},
        {"yaw": -0.6},
        {"advance": 0.10},
        {"advance": -0.50},
        {"sideways": -13.0},
        {"collision": True},
    ):
        assert sample(**conditions) == (False, False)


def test_paired_scores_include_failed_starts_and_keep_both_models_on_the_same_seed():
    def row(policy, seed, ticks, success):
        return {
            "policy": policy,
            "map_id": 0,
            "seed": seed,
            "drift_ticks": ticks,
            "success": success,
            "scored_drift_s": ticks / 10 if success else 0.0,
        }

    rows = [
        row("sustained", 3, 34, False),
        row("original", 4, 9, False),
        row("sustained", 2, 14, True),
        row("original", 3, 8, True),
        row("sustained", 4, 4, True),
        row("original", 2, 10, True),
    ]
    total = paired_analysis(rows)[-1]
    assert total["pairs"] == 3 and total["both_finished"] == 1
    assert total["original_only_finished"] == total["sustained_only_finished"] == 1
    assert total["both_finished_with_more_drift"] == 1
    assert total["mean_gain_s_both_finished"] == pytest.approx(0.4)
    assert total["mean_scored_gain_s_all_starts"] == pytest.approx(0.0)
    assert total["scored_gain_s_95ci_low"] < 0 < total["scored_gain_s_95ci_high"]
    with pytest.raises(ValueError, match="matched start"):
        paired_analysis(rows[:-1])
