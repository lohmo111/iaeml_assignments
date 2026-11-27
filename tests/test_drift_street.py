from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from algorithms import drift_ppo
from drift_street import (
    actor_step,
    prepare_route,
    street_observation,
    street_policy_observation,
)
from env.drift_course import LOOKAHEAD, driving_observation
from env.robotaxi import RoboTaxiEnv
from env.tire_dynamics import TireMotion


def test_straight_padded_city_route_matches_analytic_policy_inputs():
    key = jax.random.key(1)
    params, template = RoboTaxiEnv.init_params(
        key, map_id=0, tire_dynamics=True, fps=10
    )
    _, state = RoboTaxiEnv.reset(key, params, template)
    state = replace(
        state, agent_pos=jnp.array([8.5, 0.6]), agent_forward_dir=jnp.array([1.0, 0.0])
    )
    path = np.array([[0, 0], [10, 0], [30, 0], [30, 0]])
    route = prepare_route(path, [0, 10, 30, 30])
    obs, curvature = street_observation(state, route)
    targets = jnp.stack((8.5 + LOOKAHEAD, jnp.zeros(3)), axis=-1)
    motion = TireMotion(
        state.agent_pos,
        state.agent_forward_dir,
        state.speed,
        state.steering,
        state.lateral_speed,
        state.yaw_rate,
    )
    expected = driving_observation(
        motion, 0.6, state.agent_forward_dir, targets, jnp.zeros(3)
    )
    np.testing.assert_allclose(obs, expected, atol=1e-6)
    assert abs(float(curvature)) < 1e-7


def test_smoothed_corner_and_mirror_keep_endpoints_and_opposite_curvature():
    path = np.array([[0, 0], [10, 0], [10, 10], [10, 10]])
    arc = [0, 10, 20, 20]
    route = prepare_route(path, arc)
    mirror = prepare_route(path * [1, -1], arc)
    np.testing.assert_allclose(route.points[[0, -1], :], path[[0, -1]], atol=1e-6)
    np.testing.assert_allclose(route.curvature, -mirror.curvature, atol=1e-6)
    assert np.isfinite(route.curvature).all() and np.max(route.curvature) > 0.05


def test_street_intervention_clamps_only_the_actors_third_output():
    key = jax.random.key(7)
    params, template = RoboTaxiEnv.init_params(
        key, map_id=0, tire_dynamics=True, fps=10
    )
    _, state = RoboTaxiEnv.reset(key, params, template)
    route = prepare_route(template.path_array, template.path_arclength)
    weights = drift_ppo.init_weights(key, 17, 8)
    weights["actor_2_bias"] = jnp.array([0.55, -0.25, 0.9])
    _, _, _, _, _, applied, _ = actor_step(weights, state, route, params, key, True)
    _, _, _, _, _, disabled, _ = actor_step(weights, state, route, params, key, False)
    expected = drift_ppo.policy_action(weights, street_observation(state, route)[0])
    np.testing.assert_allclose(applied, expected)
    np.testing.assert_array_equal(disabled[:2], applied[:2])
    assert disabled[2] == 0 and applied[2] > 0.2


def test_city_actor_appends_the_current_native_lidar_in_ray_order():
    key = jax.random.key(7)
    params, template = RoboTaxiEnv.init_params(
        key, map_id=2, tire_dynamics=True, fps=10
    )
    native, state = RoboTaxiEnv.reset(key, params, template)
    route = prepare_route(template.path_array, template.path_arclength)
    base, curvature = street_observation(state, route)
    city, city_curvature = street_policy_observation(state, route, native, 33)
    assert city.shape == (33,) and city_curvature == curvature
    np.testing.assert_array_equal(city[:17], base)
    np.testing.assert_array_equal(city[17:], native[8:24])
