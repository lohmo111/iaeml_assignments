from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from env.robotaxi import RoboTaxiParams, TireTaxiParams
from env.tire_dynamics import (
    FRICTION,
    FRONT_STIFFNESS,
    GRAVITY,
    MASS,
    TireMotion,
    _rolling_tire_force,
    advance_tire_vehicle,
    rear_slip_angle,
)

PARAMS = RoboTaxiParams(step_size=0.025)


def start(speed=0.0, lateral=0.0):
    return TireMotion(
        jnp.zeros(2),
        jnp.array([1.0, 0.0]),
        jnp.float32(speed),
        jnp.float32(0),
        jnp.float32(lateral),
        jnp.float32(0),
    )


@partial(jax.jit, static_argnums=2)
def drive(initial, actions, params=PARAMS):
    def step(state, a):
        next_state = advance_tire_vehicle(*state, a[:2], params, a[2])
        return next_state, next_state

    return jax.lax.scan(step, initial, actions)[1]


def test_rolling_axle_respects_friction_circle_and_finite_gradients():
    load = MASS * GRAVITY / 2
    limit = FRICTION * load
    demands = jnp.array(
        [-2 * limit, -limit, -0.6 * limit, 0, 0.6 * limit, limit, 2 * limit]
    )
    lateral_speed = jnp.array([-4.0, 0.0, 4.0])[:, None]
    fx, fy = _rolling_tire_force(6.0, lateral_speed, demands, load, FRONT_STIFFNESS)
    assert np.all(np.hypot(fx, fy) <= limit * (1 + 1e-6))
    assert np.all(np.asarray(fy * lateral_speed) <= 0.0)
    np.testing.assert_array_equal(fy[:, [0, 1, 5, 6]], 0.0)
    derivative = jax.grad(
        lambda x: _rolling_tire_force(6.0, 1.0, x, load, FRONT_STIFFNESS)[1]
    )
    assert np.isfinite(jax.vmap(derivative)(demands)).all()


@pytest.mark.parametrize("sign", (-1.0, 1.0))
def test_opposite_pedal_reaches_exact_rest_before_changing_direction(sign):
    stopped = advance_tire_vehicle(*start(0.04 * sign), [-sign, 0], PARAMS)
    assert stopped.speed == 0 and stopped.yaw_rate == 0 and stopped.lateral_speed == 0
    assert stopped.position[0] * sign > 0
    opposite = advance_tire_vehicle(*stopped, [-sign, 0], PARAMS)
    assert opposite.speed * sign < 0
    held = advance_tire_vehicle(*stopped, [1, 1], PARAMS, handbrake=1.0)
    np.testing.assert_array_equal(held.position, stopped.position)
    assert held.speed == 0 and held.yaw_rate == 0 and held.steering > 0


def test_steering_and_tire_forces_retain_reverse_and_world_momentum():
    controls = jnp.tile(jnp.array([0.0, 0.4, 0.0]), (12, 1))
    forward, reverse = drive(start(3), controls), drive(start(-1.6), controls)
    assert forward.yaw_rate[-1] > 0 and reverse.yaw_rate[-1] < 0
    displaced = advance_tire_vehicle(*start(4.0, lateral=1.5), [0, 0], PARAMS)
    assert displaced.position[1] > 0 and 0 < displaced.lateral_speed < 1.5


def test_rear_lock_breaks_traction_in_a_turn_and_release_recovers():
    actions = np.repeat(
        [[0.8, 0.8, 0], [0.15, 0.8, 1], [0.2, -0.5, 0], [0.3, 0, 0]],
        [12, 20, 12, 36],
        axis=0,
    )
    rolling_actions = actions.copy()
    rolling_actions[:, 2] = 0.0
    locked = drive(start(5.8), jnp.asarray(actions))
    rolling = drive(start(5.8), jnp.asarray(rolling_actions))

    def slip_degrees(states):
        return np.degrees(
            rear_slip_angle(states.speed, states.lateral_speed, states.yaw_rate, PARAMS)
        )

    at_release = 31
    assert abs(slip_degrees(locked)[at_release]) > 20
    assert abs(slip_degrees(rolling)[at_release]) < 10
    assert locked.yaw_rate[at_release] > rolling.yaw_rate[at_release]
    assert abs(slip_degrees(locked)[-1]) < 1 and locked.speed[-1] > 2

    # Repeating the same manoeuvre with mirrored steering checks the signs of
    # both tire lever arms and the body-to-world transformation.
    mirrored = drive(start(5.8), jnp.asarray(actions) * jnp.array([1.0, -1.0, 1.0]))
    np.testing.assert_allclose(
        mirrored.position, locked.position * jnp.array([1.0, -1.0]), atol=1e-5
    )
    np.testing.assert_allclose(mirrored.yaw_rate, -locked.yaw_rate, atol=1e-5)


def test_keyboard_and_environment_ticks_agree_for_the_same_timed_inputs():
    coarse_actions = np.repeat(
        [[0.8, 0.8, 0], [0.15, 0.8, 1], [0.2, -0.5, 0], [0.3, 0, 0]],
        [2, 3, 2, 6],
        axis=0,
    )
    coarse = drive(
        start(5.8), jnp.asarray(coarse_actions), RoboTaxiParams(step_size=0.15)
    )
    fine = drive(start(5.8), jnp.asarray(np.repeat(coarse_actions, 6, axis=0)), PARAMS)
    np.testing.assert_allclose(fine.position[5::6], coarse.position, atol=0.02)
    np.testing.assert_allclose(fine.yaw_rate[5::6], coarse.yaw_rate, atol=0.025)


def test_powered_car_reaches_its_higher_governor_and_accelerates_faster():
    upgraded = TireTaxiParams(step_size=0.025)
    legacy = upgraded.legacy_powertrain()
    full_pedal = jnp.tile(jnp.array([1.0, 0.0, 0.0]), (240, 1))
    old = drive(start(), full_pedal, legacy)
    new = drive(start(), full_pedal, upgraded)
    np.testing.assert_allclose(old.speed[-80:], 6, atol=1e-4)
    np.testing.assert_allclose(new.speed[-80:], 11, atol=1e-4)

    def seconds_to_six(speeds):
        first = np.flatnonzero(np.asarray(speeds) >= 6 - 1e-4)[0]
        return (first + 1) * upgraded.step_size

    assert seconds_to_six(new.speed) == pytest.approx(1.125, abs=0.025)
    assert seconds_to_six(old.speed) == pytest.approx(2.125, abs=0.025)
    assert upgraded.front_drive_share == 0.4 and legacy.front_drive_share == 0.0
    np.testing.assert_array_equal(new.position[:, 1], 0.0)


def test_powered_handbrake_disconnects_drive_and_stops_only_on_the_rear_axle():
    params = TireTaxiParams(step_size=0.025)
    handbrake = jnp.tile(jnp.array([0.0, 0.0, 1.0]), (160, 1))
    locked = drive(start(params.max_speed), handbrake, params)
    throttle_locked = drive(start(params.max_speed), handbrake.at[:, 0].set(1.0), params)
    np.testing.assert_allclose(locked.speed, throttle_locked.speed, rtol=0, atol=1e-6)
    assert locked.speed[-1] == 0.0
    np.testing.assert_allclose(locked.position[-1], [11.62, 0.0], atol=0.03)

    # Compare the distance up to the first stop. Holding the opposite pedal
    # for additional ticks selects reverse, while a held handbrake stays parked.
    service_action = jnp.tile(jnp.array([-1.0, 0.0, 0.0]), (160, 1))
    service = drive(start(params.max_speed), service_action, params)
    first_stop = np.flatnonzero(service.speed == 0)[0]
    np.testing.assert_allclose(service.position[first_stop], [8.52, 0.0], atol=0.03)
    assert first_stop < np.flatnonzero(locked.speed == 0)[0]
