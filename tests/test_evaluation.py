from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from algorithms import ppo
from env.robotaxi import RoboTaxiEnv
from evaluate import get_policy, make_episode, outcome_name


def test_recorder_and_scorer_stop_at_the_first_terminal_transition():
    params, template = RoboTaxiEnv.init_params(jax.random.PRNGKey(0), map_id=0, max_steps=4)
    # Every allowed reset lies inside this goal. The very first transition ends the trip.
    template = replace(template, goal_pos=template.agent_pos)
    policy = get_policy("random", params)
    final, start, obs, trace = make_episode(params, policy, record=True)(template, 0, 41)
    scored = make_episode(params, policy)(template, 0, 41)
    np.testing.assert_array_equal(final, scored)
    assert int(final.steps) == 1
    assert outcome_name(final) == "success"
    np.testing.assert_array_equal(trace.states.time, np.ones(4))
    np.testing.assert_allclose(trace.returns, np.full(4, final.return_))
    np.testing.assert_array_equal(trace.actions[1:], np.zeros((3, 2)))

    case = jax.random.fold_in(jax.random.PRNGKey(41), 0)
    reset_key, dynamics_key, policy_key = jax.random.split(case, 3)
    expected_obs, expected_start = RoboTaxiEnv.reset(reset_key, params, template)
    np.testing.assert_array_equal(start.agent_pos, expected_start.agent_pos)
    np.testing.assert_array_equal(obs, expected_obs)
    action = policy(expected_obs, jax.random.fold_in(policy_key, 0))
    _, _, reward, done, _ = RoboTaxiEnv.step(
        jax.random.fold_in(dynamics_key, 0), expected_start, action, params
    )
    assert bool(done)
    np.testing.assert_allclose(reward, final.return_)


def test_lidar_ablation_is_the_frozen_actor_with_only_ranges_set_to_maximum(tmp_path):
    checkpoint = tmp_path / "actor.npz"
    weights = ppo.init_weights(jax.random.PRNGKey(2), 24, hidden_size=12)
    ppo.save_checkpoint(checkpoint, weights, {})
    ablation = get_policy("ppo_no_lidar", None, checkpoint)
    obs = jnp.linspace(-0.7, 0.9, 24)
    expected = ppo.deterministic_action(weights, jnp.concatenate((obs[:8], jnp.ones(16))))
    np.testing.assert_allclose(ablation(obs, jax.random.PRNGKey(0)), expected)
    np.testing.assert_allclose(ablation(obs.at[8:].set(0), jax.random.PRNGKey(1)), expected)
