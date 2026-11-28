from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from algorithms.drift_ppo import policy_action
from algorithms.ppo import load_checkpoint
from drift_street import CITY_CHECKPOINT
from env import drift_city_training as city
from env.robotaxi import RoboTaxiEnv, _route_cue


def test_only_sustained_series_earn_their_full_duration():
    mask = jnp.array([1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1], dtype=bool)
    _, credits = jax.lax.scan(
        lambda ticks, ok: city.duration_credit(ticks, ok, 0.1), jnp.int32(0), mask
    )
    np.testing.assert_allclose(credits, [0, 0, 0, 0, 0, 0.3, 0.1, 0, 0, 0, 0.3])


def test_holding_handbrake_at_rest_does_not_earn_drift_time():
    params, *_ = city.prepare()
    key = jax.random.key(37120)
    state, obs = city.duration_reset(key, map_id=1, full_start=True)
    original, old_obs = city.reset(key, map_id=1, full_start=True)
    np.testing.assert_array_equal(obs, old_obs)
    assert float(state.route_s) == float(state.furthest_s)
    action = jnp.array([0.0, 0.0, 1.0])
    nxt, obs, _, done, flags = jax.jit(city.duration_step)(state, action)
    native_obs, native_state, _, native_done, _ = RoboTaxiEnv.step(
        key, original.taxi, action, params
    )
    np.testing.assert_array_equal(nxt.taxi.agent_pos, native_state.agent_pos)
    np.testing.assert_array_equal(obs[-16:], native_obs[8:24])
    assert not bool(flags["drift"]) and flags["credited_time_s"] == 0
    assert bool(done) == bool(native_done)


@pytest.mark.parametrize(
    ("outcome", "terminal_points"), [("success", 55.0), ("collision", -45.0)]
)
def test_terminal_points_still_dominate_a_stationary_step(outcome, terminal_points):
    params, *_ = city.prepare()
    state, _ = city.duration_reset(jax.random.key(37122), map_id=0, full_start=True)
    taxi = state.taxi
    position = (
        taxi.goal_pos
        if outcome == "success"
        else taxi.static_obstacles[np.argmax(taxi.static_mask)]
    )
    _, potential = _route_cue(position, taxi.path_array, taxi.path_arclength)
    state = state._replace(
        taxi=replace(taxi, agent_pos=position, route_potential=potential)
    )
    action = jnp.zeros(3)
    _, _, reward, done, flags = jax.jit(city.duration_step)(state, action)
    _, _, _, _, info = RoboTaxiEnv.step(jax.random.key(0), state.taxi, action, params)
    clearance = float(info["clearance"])
    other_costs = 0.02 + 0.08 * np.clip(1 - clearance / 0.8, 0, 1)
    other_costs += 0.18 * np.clip(1 - clearance, 0, 1.5) ** 2
    assert bool(done) and bool(flags[outcome]) and not bool(flags["drift"])
    assert float(reward + other_costs) == pytest.approx(terminal_points)


def test_revisiting_a_corner_preserves_measured_slip_but_cannot_earn_it_twice():
    city.prepare()
    weights, _ = load_checkpoint(CITY_CHECKPOINT)
    state, obs = city.duration_reset(jax.random.key(37121), map_id=0, full_start=True)
    act = jax.jit(lambda observation: policy_action(weights, observation))
    advance = jax.jit(city.duration_step)
    for _ in range(city.HORIZON):
        action = act(obs)
        nxt, obs, reward, done, flags = advance(state, action)
        if float(flags["credited_time_s"]) > 0:
            break
        assert not bool(done), "the fixed city reference must reach a sustained slide"
        state = nxt
    else:
        pytest.fail("the fixed city reference did not produce a sustained slide")

    passed = state._replace(furthest_s=state.furthest_s + 100.0)
    revisited, _, revisit_reward, _, revisit_flags = advance(passed, action)
    np.testing.assert_array_equal(nxt.taxi.agent_pos, revisited.taxi.agent_pos)
    assert bool(flags["drift"]) and bool(revisit_flags["drift"])
    assert float(flags["credited_time_s"]) == pytest.approx(0.3)
    assert float(revisit_flags["credited_time_s"]) == 0.0
    assert float(reward - revisit_reward) == pytest.approx(
        city.DRIFT_REWARD_PER_SECOND * 0.3
    )
