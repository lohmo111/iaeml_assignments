import jax
import jax.numpy as jnp
import numpy as np
import pytest

from algorithms.drift_ppo import policy_action
from algorithms.ppo import load_checkpoint
from env import drift_city_training as city
from env.tire_dynamics import body_slip_angle, rear_slip_angle
from evaluate_drift_duration import DURATION_CHECKPOINT


def test_body_angle_uses_ground_velocity_at_the_centre_of_mass():
    u, v, yaw_rate = 5.839, 2.986, -1.172
    beta = body_slip_angle(u, v)
    rear = rear_slip_angle(u, v, yaw_rate, city.PARAMS)
    assert np.rad2deg(float(beta)) == pytest.approx(27.08, abs=0.02)
    assert np.rad2deg(float(rear)) == pytest.approx(39.8, abs=0.03)
    assert float(body_slip_angle(u, -v)) == pytest.approx(-float(beta))
    assert float(body_slip_angle(-1.0, 1.0)) == pytest.approx(3.0 * np.pi / 4.0)


def test_only_outward_motion_in_the_controlled_angle_range_earns_the_bonus():
    degrees = jnp.array([-45, 0, 6, 10, 27.5, 45, 50, 55, 60, 65, 90, 180])
    weights = city.angle_weight(jnp.deg2rad(degrees))
    np.testing.assert_allclose(
        weights, [0, 0, 0, 0, 0.5, 1, 1, 1, 0.5, 0, 0, 0], rtol=1e-5, atol=1e-6
    )


def test_each_sample_uses_its_own_angle_and_short_series_are_discarded():
    confirmation_ticks = jnp.array([1, 2, 0, 1, 2, 3, 4, 0, 1, 2, 3])
    weights = jnp.array([1, 1, 1, 0.2, 0.4, 0.9, 0.5, 1, 0.8, 0.5, 0.1])
    _, paid = jax.lax.scan(
        lambda pending, x: city.angle_credit(x[0], pending, x[1], 0.1),
        jnp.float32(0),
        (confirmation_ticks, weights),
    )
    np.testing.assert_allclose(
        paid, [0, 0, 0, 0, 0, 0.15, 0.05, 0, 0, 0, 0.14], rtol=1e-5
    )


def test_bonus_is_added_to_the_existing_reward_only_on_fresh_sustained_slides():
    city.prepare()
    key = jax.random.key(37123)
    angled, obs = city.angle_reset(key, map_id=1, full_start=True)
    timed, baseline_obs = city.duration_reset(key, map_id=1, full_start=True)
    np.testing.assert_array_equal(obs, baseline_obs)
    with_angle = jax.jit(city.angle_step)
    time_only = jax.jit(city.duration_step)
    stopped, _, _, _, info = with_angle(angled, jnp.array([0.0, 0.0, 1.0]))
    assert float(info["angle_bonus"]) == float(stopped.pending_angle_weight) == 0.0

    weights, _ = load_checkpoint(DURATION_CHECKPOINT)
    act = jax.jit(lambda observation: policy_action(weights, observation))
    pending_weights = []
    checked_ticks = set()
    for _ in range(city.HORIZON):
        before = angled
        action = act(obs)
        angled, obs, reward, done, info = with_angle(angled, action)
        timed, baseline_obs, baseline_reward, _, _ = time_only(timed, action)
        np.testing.assert_allclose(obs, baseline_obs, atol=1e-5)
        ticks = int(angled.city.slide_ticks)
        outward = float(np.rad2deg(info["outward_body_angle_rad"]))
        weight = np.interp(outward, [10.0, 45.0, 55.0, 65.0], [0, 1, 1, 0])
        if ticks:
            pending_weights.append(weight)
        else:
            pending_weights.clear()
        due = sum(pending_weights) if ticks == 3 else (weight if ticks > 3 else 0.0)
        extra = due * city.PARAMS.step_size * city.ANGLE_REWARD_PER_SECOND
        assert float(info["angle_bonus"]) == pytest.approx(extra, abs=3e-5)
        assert float(reward - baseline_reward) == pytest.approx(extra, abs=3e-5)
        if extra > 0:
            checked_ticks.add(ticks)
        if 3 in checked_ticks and 4 in checked_ticks:
            past = before.city._replace(furthest_s=before.city.furthest_s + 100.0)
            _, _, _, _, past_info = with_angle(before._replace(city=past), action)
            assert bool(past_info["drift"])
            assert float(past_info["angle_bonus"]) == 0.0
            assert float(past_info["credited_time_s"]) == 0.0
            break
        assert not bool(done), "the reference trip must reach a confirmed forward slide"
    assert {3, 4} <= checked_ticks
