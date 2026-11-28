from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from drift_street import StreetRoute
from evaluate_drift_angle import (
    advance_angle_sum,
    angle_sample,
    paired_analysis,
    summarize,
)


def test_confirmed_angle_integrates_actual_individual_ticks_and_drops_short_runs():
    valid = jnp.array([1, 1, 0, 1, 1, 1, 1, 0, 1, 1], dtype=bool)
    angles = jnp.array([90, 80, 0, 22, 41, 35, 16, 0, 55, 55], dtype=jnp.float32)
    values = jnp.stack([angles, angles >= 30.0, angles >= 40.0], axis=1)

    def tick(carry, sample):
        run, pending, total_ticks, total_values = carry
        run, pending, credit, actual = advance_angle_sum(run, pending, *sample)
        return (run, pending, total_ticks + credit, total_values + actual), actual[0]

    (_, _, count, total), history = jax.lax.scan(
        tick, (jnp.int32(0), jnp.zeros(3), jnp.int32(0), jnp.zeros(3)), (valid, values)
    )
    assert count == 4
    np.testing.assert_array_equal(total, [114, 2, 1])
    np.testing.assert_array_equal(history, [0, 0, 0, 0, 0, 98, 16, 0, 0, 0])


@pytest.mark.parametrize("direction", [-1, 1])
def test_body_angle_uses_centre_of_mass_velocity_instead_of_rear_axle_speed(direction):
    route = StreetRoute(
        jnp.array([[0.0, 0.0], [10.0, 0.0]]),
        jnp.array([0.0, 10.0]),
        jnp.array([[1.0, 0.0], [1.0, 0.0]]),
        jnp.full((2,), 0.1 * direction),
    )
    params = SimpleNamespace(rear_axle_offset=1.6)
    state = SimpleNamespace(
        agent_pos=jnp.array([4.0, 0.0]),
        speed=5.0,
        lateral_speed=-2.0 * direction,
        yaw_rate=0.6 * direction,
    )
    arc, eligible, body, rear = angle_sample(state, route, params, 3.5)
    # Independently recover the angle using the vehicle and velocity vectors in world coordinates.
    heading = np.array([0.6, 0.8])
    left = np.array([-heading[1], heading[0]])
    world_velocity = state.speed * heading + state.lateral_speed * left
    expected = np.rad2deg(
        np.arctan2(
            heading[0] * world_velocity[1] - heading[1] * world_velocity[0],
            heading @ world_velocity,
        )
    )
    assert arc == 4 and eligible
    assert float(body) == pytest.approx(-direction * expected, abs=1e-5)
    assert float(rear) == pytest.approx(
        np.rad2deg(np.arctan2(2.0 + 0.6 * 1.6, 5.0)), abs=1e-5
    )
    assert not angle_sample(state, route, params, 3.5, collision=True)[1]
    state.speed = -5.0
    _, reverse_is_valid, reverse_body, _ = angle_sample(state, route, params, 3.5)
    assert not reverse_is_valid and reverse_body > 90


def test_primary_averages_trips_equally_and_sets_failed_or_driftless_trips_to_zero():
    def row(policy, seed, seconds, angle, success):
        row = dict.fromkeys(
            (
                "timeout",
                "overspin_ticks",
                "overspin_s",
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
                "mean_rear_angle_deg",
            ),
            0,
        )
        row.update(
            policy=policy,
            map_id=0,
            seed=seed,
            drift_ticks=int(10 * seconds),
            drift_s=seconds,
            mean_body_angle_deg=angle,
            scored_body_angle_deg=angle if success and seconds else 0.0,
            success=success,
            collision=not success,
        )
        return row

    rows = [
        row("duration", 10, 0.3, 40, True),
        row("angle", 10, 2, 50, False),
        row("duration", 11, 3, 20, True),
        row("angle", 11, 1, 30, True),
        row("duration", 12, 0, 0, True),
        row("angle", 12, 0, 0, True),
    ]
    groups = {r["policy"]: r for r in summarize(rows) if r["map_id"] == "all"}
    assert groups["duration"]["mean_scored_body_angle_deg_all_starts"] == 20
    assert groups["angle"]["mean_scored_body_angle_deg_all_starts"] == 10
    assert groups["duration"]["finishes_without_drift"] == 1
    paired = paired_analysis(rows)[-1]
    assert paired["mean_scored_gain_deg_all_starts"] == -10
    assert paired["mean_gain_deg_both_finished"] == 5
