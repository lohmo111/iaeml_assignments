from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from env.base import BaseEnv
from env.robotaxi import TRAFFIC_AMPLITUDE, RoboTaxiEnv, advance_vehicle

KEY = jax.random.PRNGKey(73)


@pytest.fixture(scope="module")
def maps():
    return tuple(RoboTaxiEnv.init_params(KEY, map_id=i) for i in range(3))


def _empty_fixture(params, template):
    _, state = RoboTaxiEnv.reset(KEY, params, template)
    return replace(
        state,
        agent_pos=jnp.array([20.0, 10.0]),
        agent_forward_dir=jnp.array([1.0, 0.0]),
        goal_pos=jnp.array([48.0, 3.0]),
        static_mask=jnp.zeros_like(state.static_mask),
        kinematic_mask=jnp.zeros_like(state.kinematic_mask),
    )


def test_seeded_reset_shapes_and_clearance(maps):
    assert issubclass(RoboTaxiEnv, BaseEnv)
    assert maps[0][0] == maps[1][0] == maps[2][0]
    shapes = [jax.tree.map(lambda a: (a.shape, a.dtype), t) for _, t in maps]
    assert shapes[0] == shapes[1] == shapes[2]
    for params, template in maps:
        obs, state = RoboTaxiEnv.reset(KEY, params, template)
        same_obs, same = RoboTaxiEnv.reset(KEY, params, template)
        np.testing.assert_array_equal(obs, same_obs)
        np.testing.assert_array_equal(state.kinematic_obstacles, same.kinematic_obstacles)
        assert obs.shape == (24,)
        assert obs.dtype == np.float32
        assert np.all(np.isfinite(obs)) and np.max(np.abs(obs)) <= 1.000001
        np.testing.assert_allclose(obs, RoboTaxiEnv.get_observation(state, params), atol=1e-6)
        samples = jax.vmap(RoboTaxiEnv.reset_state, in_axes=(0, None, None))(
            jax.random.split(KEY, 32), params, template
        )
        positions = np.asarray(samples.agent_pos)
        assert np.ptp(positions[:, 0]) > 0.5
        assert np.ptp(np.asarray(samples.traffic_phase)[:, 0]) > 3.0
        statics = np.asarray(template.static_obstacles)[np.asarray(template.static_mask)]
        movers = np.asarray(samples.kinematic_obstacles)[:, np.asarray(template.kinematic_mask)]
        assert np.linalg.norm(positions[:, None] - statics, axis=-1).min() >= 2.5 - 1e-6
        assert np.linalg.norm(positions[:, None] - movers, axis=-1).min() >= 2.5 - 1e-6
        assert np.min(np.minimum(positions, np.asarray(template.bounds) - positions)) >= 1.5


@pytest.mark.parametrize("map_id,traffic_gap", [(0, 0.04), (1, 0.04), (2, 1.04)])
def test_route_reaches_goal_and_clears_full_traffic_tracks(maps, map_id, traffic_gap):
    _, s = maps[map_id]
    route = np.asarray(s.path_array)
    np.testing.assert_array_equal(route[0], s.agent_pos)
    np.testing.assert_array_equal(route[-1], s.goal_pos)
    assert np.all(np.diff(np.asarray(s.path_arclength)) >= 0)
    # Evaluate the edge interiors as well as the Bellman grid vertices. Take
    # the closest point on every mover's full track, independent of its phase.
    t = np.linspace(0, 1, 101)[None, :, None]
    positions = (route[:-1, None] + t * np.diff(route, axis=0)[:, None]).reshape(-1, 2)
    static = np.asarray(s.static_obstacles)[np.asarray(s.static_mask)]
    static_gap = np.linalg.norm(positions[:, None] - static, axis=-1).min() - 2
    wall_gap = np.min(np.minimum(positions, np.asarray(s.bounds) - positions)) - 1
    assert static_gap > 0.80 and wall_gap >= 2.0
    mask = np.asarray(s.kinematic_mask)
    axes = np.asarray(s.moving_axes)[mask]
    relative = positions[:, None] - np.asarray(s.moving_centres)[mask]
    along = np.clip(np.sum(relative * axes, axis=-1), -TRAFFIC_AMPLITUDE, TRAFFIC_AMPLITUDE)
    mover_gap = np.linalg.norm(relative - along[..., None] * axes, axis=-1).min() - 2
    print(
        f"map={map_id} route={s.path_arclength[-1]:.3f} m | minimum clearance in metres "
        f"static={static_gap:.3f}  traffic={mover_gap:.3f}  wall={wall_gap:.3f}"
    )
    assert mover_gap > traffic_gap


def test_longitudinal_control_and_stationary_steering(maps):
    params, _ = maps[0]
    position = jnp.array([0.0, 0.0])
    forward = jnp.array([1.0, 0.0])

    def update(speed, action):
        return advance_vehicle(position, forward, speed, 0.0, jnp.asarray(action), params)

    stationary, direction, speed, steering = update(0.0, [-1.0, 1.0])
    np.testing.assert_array_equal(stationary, position)
    np.testing.assert_array_equal(direction, forward)
    assert speed == 0 and steering == pytest.approx(params.step_size * params.max_steer_rate)
    assert update(0.0, [1.0, 0.0])[2] > 0
    assert 0 < update(3.0, [-1.0, 0.0])[2] < update(3.0, [0.0, 0.0])[2] < 3.0
    assert update(params.max_speed, [10.0, 0.0])[2] == params.max_speed
    np.testing.assert_allclose(update(3.0, [4.0, 2.0])[0], update(3.0, [1.0, 1.0])[0])


def test_steady_bicycle_matches_circular_arc(maps):
    params, _ = maps[0]
    speed, steering = 3.0, 0.4
    throttle = (params.rolling_resistance + params.drag * speed**2) / params.max_accel
    radius = params.wheelbase / np.tan(steering)
    angle = speed * params.step_size / radius
    position, forward, next_speed, wheel = advance_vehicle(
        jnp.zeros(2),
        jnp.array([1.0, 0.0]),
        speed,
        steering,
        jnp.array([throttle, steering / params.max_steer]),
        params,
    )
    np.testing.assert_allclose(
        position, radius * np.array([np.sin(angle), 1 - np.cos(angle)]), atol=1e-6
    )
    np.testing.assert_allclose(forward, [np.cos(angle), np.sin(angle)], atol=1e-6)
    assert next_speed == pytest.approx(speed) and wheel == pytest.approx(steering)


def test_swept_contact_uses_both_radii_and_checks_the_transition(maps):
    params, template = maps[0]
    s = _empty_fixture(params, template)
    # Both endpoints miss the radius-two contact disc. The segment between
    # them grazes it at the midpoint, so endpoint-only contact would fail.
    centre = np.array([20.45, 11.98])
    assert np.linalg.norm(centre - [20.00, 10.0]) > 2
    assert np.linalg.norm(centre - [20.90, 10.0]) > 2
    s = replace(
        s,
        speed=jnp.array(6.0),
        static_mask=s.static_mask.at[0].set(True),
        static_obstacles=s.static_obstacles.at[0].set(centre),
    )
    _, _, _, done, info = RoboTaxiEnv.step(KEY, s, jnp.array([1.0, 0.0]), params)
    assert done and info["collision"] and not info["success"] and not info["truncated"]
    assert info["clearance"] == pytest.approx(-0.02, abs=2e-5)
    safe = replace(s, static_obstacles=s.static_obstacles.at[0, 1].set(12.02))
    assert not RoboTaxiEnv.step(KEY, safe, jnp.array([1.0, 0.0]), params)[3]


def test_moving_obstacle_can_hit_a_stopped_vehicle(maps):
    params, template = maps[0]
    s = _empty_fixture(params, template)
    start = s.agent_pos + jnp.array([2.06, 0.0])
    s = replace(
        s,
        traffic_phase=jnp.array([jnp.pi, 0.0]),
        moving_centres=s.moving_centres.at[0].set(start),
        moving_axes=s.moving_axes.at[0].set(jnp.array([1.0, 0.0])),
        kinematic_obstacles=s.kinematic_obstacles.at[0].set(start),
        kinematic_mask=s.kinematic_mask.at[0].set(True),
    )
    _, after, _, done, info = RoboTaxiEnv.step(KEY, s, jnp.zeros(2), params)
    np.testing.assert_array_equal(after.agent_pos, s.agent_pos)
    assert after.kinematic_obstacles[0, 0] < start[0]
    assert done and info["collision"] and info["clearance"] < 0


def test_three_map_batch_can_reset_and_step_inside_one_compilation(maps):
    params = maps[0][0]
    templates = jax.tree.map(lambda *arrays: jnp.stack(arrays), *(template for _, template in maps))
    keys = jax.random.split(KEY, 3)

    @jax.jit
    def rollout(keys, templates):
        _, states = jax.vmap(RoboTaxiEnv.reset, in_axes=(0, None, 0))(keys, params, templates)

        def tick(current, _):
            obs, following, _, done, _ = jax.vmap(RoboTaxiEnv.step, in_axes=(0, 0, None, None))(
                keys, current, jnp.array([1.0, 0.0]), params
            )
            return following, (obs, done)

        return jax.lax.scan(tick, states, length=3)

    states, (observations, done) = rollout(keys, templates)
    assert observations.shape == (3, 3, 24) and np.isfinite(observations).all()
    np.testing.assert_array_equal(states.time, [3, 3, 3])
    assert np.all(np.asarray(states.speed) > 0) and not np.asarray(done).any()


def test_exclusive_terminal_flags_and_exact_time_limit(maps):
    params, template = maps[0]
    params = replace(params, max_steps_in_episode=2)
    s = _empty_fixture(params, template)
    action = jnp.zeros(2)
    _, first, _, done, _ = RoboTaxiEnv.step(KEY, s, action, params)
    assert not done and first.time == 1
    _, last, _, done, info = RoboTaxiEnv.step(KEY, first, action, params)
    assert done and last.time == 2
    assert info["truncated"] and not info["collision"] and not info["success"]
    # Goal contact occurs during the second transition.
    arrival = replace(first, speed=jnp.array(6.0), goal_pos=first.agent_pos + jnp.array([2.5, 0.0]))
    _, _, _, done, info = RoboTaxiEnv.step(KEY, arrival, jnp.array([1.0, 0.0]), params)
    assert done and info["success"] and not info["collision"] and not info["truncated"]
    # Simultaneous contact with the wall overrides delivery and timeout.
    wall = replace(first, agent_pos=jnp.array([1.0, 10.0]), goal_pos=jnp.array([1.5, 10.0]))
    _, _, _, done, info = RoboTaxiEnv.step(KEY, wall, action, params)
    assert done and info["collision"] and not info["success"] and not info["truncated"]


def test_lidar_measures_body_surface_and_walls_in_the_ego_frame(maps):
    params, template = maps[0]
    s = _empty_fixture(params, template)
    s = replace(
        s,
        agent_pos=jnp.array([3.0, 5.0]),
        static_obstacles=s.static_obstacles.at[0].set(jnp.array([8.0, 5.0])),
        static_mask=s.static_mask.at[0].set(True),
    )
    obs = np.asarray(RoboTaxiEnv.get_observation(s, params))
    # Front hits the circle surface at 4 m, back the wall at 3 m, right at 5 m.
    np.testing.assert_allclose(obs[[8, 16, 20]], [0.4, 0.3, 0.5], atol=1e-6)
    rotated = replace(s, agent_forward_dir=jnp.array([0.0, 1.0]))
    assert RoboTaxiEnv.get_observation(rotated, params)[20] == pytest.approx(0.4, abs=1e-6)


def test_legacy_init_arguments_and_short_unreachable_plan():
    params, s = RoboTaxiEnv.init_params(
        KEY,
        map_id=1,
        max_steps=100,
        path_length=80,
        discretization_scale=1,
        perception_radius=8.0,
        num_ray_sensors=8,
        fov=np.pi / 2,
        fps=20,
    )
    assert params.step_size == 0.05 and RoboTaxiEnv.get_observation(s, params).shape == (16,)
    with pytest.raises(ValueError, match="no complete grid route"):
        RoboTaxiEnv.init_params(KEY, map_id=1, path_length=3)
