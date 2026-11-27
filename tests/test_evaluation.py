from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from algorithms import ppo
from env.base import RADIUS
from env.robotaxi import RoboTaxiEnv
from evaluate import get_policy, make_episode, outcome_name, reference_action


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


def test_reference_leaves_a_close_side_obstacle_and_brakes_for_a_blocked_front():
    key = jax.random.key(0)
    params, template = RoboTaxiEnv.init_params(key)
    centre = jnp.array([20.0, 10.0])
    target = jnp.array([3.0, 1.2])  # The route asks for a left turn.
    distance = jnp.linalg.norm(target)
    template = replace(
        template,
        agent_pos=centre,
        agent_forward_dir=jnp.array([1.0, 0.0]),
        static_mask=jnp.zeros_like(template.static_mask).at[0].set(True),
        kinematic_mask=jnp.zeros_like(template.kinematic_mask),
    )

    def drive_with_obstacle(relative_centre, speed):
        obstacle = centre + jnp.array(relative_centre)
        state = replace(
            template,
            static_obstacles=template.static_obstacles.at[0].set(obstacle),
            speed=jnp.float32(speed),
        )
        obs = RoboTaxiEnv.get_observation(state, params)
        obs = obs.at[:2].set(target / distance).at[7].set(distance / params.perception_radius)
        action = reference_action(obs, params)
        _, following, _, _, info = RoboTaxiEnv.step(key, state, action, params)
        return action, following, info

    near_contact = params.vehicle_radius + RADIUS + 0.1
    clear, _, _ = drive_with_obstacle([0.0, 8.0], 0.0)
    side, moving, info = drive_with_obstacle([0.1, near_contact], 0.0)
    assert side[0] > 0 and side[1] < clear[1]
    assert moving.speed > 0 and info["clearance"] > 0
    front, stopped, _ = drive_with_obstacle([near_contact, 0.0], 0.0)
    assert front[0] == 0 and stopped.speed == 0
    braking, slower, info = drive_with_obstacle([near_contact, 0.0], 0.5)
    assert braking[0] < 0 and slower.speed < 0.5
    assert info["clearance"] > 0


def test_reference_steers_away_from_either_front_quarter_before_contact():
    params, _ = RoboTaxiEnv.init_params(jax.random.key(0))
    obs = jnp.zeros(24).at[0].set(1.0).at[7].set(0.5).at[8:].set(1.0)
    # The ray at 45 degrees misses a straight swept body on either side. An
    # approaching front-quarter surface still calls for an early correction.
    distance = (params.vehicle_radius + 1.5) / params.perception_radius
    left_ray, right_ray = 8 + 2, 8 + params.num_ray_sensors - 2
    left = reference_action(obs.at[left_ray].set(distance), params)
    right = reference_action(obs.at[right_ray].set(distance), params)
    both = reference_action(obs.at[jnp.array([left_ray, right_ray])].set(distance), params)
    assert left[0] > 0 and left[1] < 0 < right[1]
    np.testing.assert_allclose(left, right * jnp.array([1, -1]), atol=1e-5)
    np.testing.assert_allclose(both[1], 0.0, atol=1e-5)
