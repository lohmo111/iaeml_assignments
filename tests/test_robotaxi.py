from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from env.base import RADIUS, BaseEnv
from env.robotaxi import (
    START_POSITION_JITTER,
    TRAFFIC_AMPLITUDE,
    RoboTaxiEnv,
    advance_vehicle,
)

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
        contact = params.vehicle_radius + RADIUS
        assert np.linalg.norm(positions[:, None] - statics, axis=-1).min() >= contact + 0.5 - 1e-6
        assert np.linalg.norm(positions[:, None] - movers, axis=-1).min() >= contact + 0.5 - 1e-6
        wall_distance = np.min(np.minimum(positions, np.asarray(template.bounds) - positions))
        assert wall_distance >= params.vehicle_radius + 0.5


@pytest.mark.parametrize("map_id", range(3))
def test_whole_start_square_clears_obstacles_at_every_traffic_phase(maps, map_id):
    params, s = maps[map_id]
    centre = np.asarray(s.agent_pos)
    statics = np.asarray(s.static_obstacles)[s.static_mask]
    mover_anchors = np.asarray(s.moving_centres)[s.kinematic_mask]
    mover_axes = np.asarray(s.moving_axes)[s.kinematic_mask]
    # Distance from the start square to each static centre and axis-aligned track.
    assert START_POSITION_JITTER == 0.5
    for anchors, extent in ((statics, 0.0), (mover_anchors, TRAFFIC_AMPLITUDE * abs(mover_axes))):
        gaps = np.maximum(abs(centre - anchors) - START_POSITION_JITTER - extent, 0.0)
        assert np.linalg.norm(gaps, axis=1).min() >= params.vehicle_radius + RADIUS + 0.5
    wall = np.minimum(centre, np.asarray(s.bounds) - centre).min() - START_POSITION_JITTER
    assert wall >= params.vehicle_radius + 0.5


def _point_segment_distance(point, start, end):
    segment = end - start
    fraction = np.sum((point - start) * segment, axis=-1) / np.sum(segment**2, axis=-1)
    closest = start + np.clip(fraction, 0.0, 1.0)[..., None] * segment
    return np.linalg.norm(point - closest, axis=-1)


def _segment_distance(a, b, c, d):
    def cross(v, w):
        return v[..., 0] * w[..., 1] - v[..., 1] * w[..., 0]

    cross_ab = cross(b - a, c - a) * cross(b - a, d - a) < 0
    cross_cd = cross(d - c, a - c) * cross(d - c, b - c) < 0
    nearest = np.minimum.reduce(
        [_point_segment_distance(point, start, end) for point, start, end in
         ((a, c, d), (b, c, d), (c, a, b), (d, a, b))]
    )
    return np.where(cross_ab & cross_cd, 0.0, nearest)


@pytest.mark.parametrize("map_id", range(3))
def test_route_reaches_goal_and_clears_full_traffic_tracks(maps, map_id):
    params, s = maps[map_id]
    route = np.asarray(s.path_array)
    np.testing.assert_array_equal(route[0], s.agent_pos)
    np.testing.assert_array_equal(route[-1], s.goal_pos)
    assert np.all(np.diff(np.asarray(s.path_arclength)) >= 0)
    nonempty = np.any(route[:-1] != route[1:], axis=1)
    a, b = route[:-1][nonempty, None, :], route[1:][nonempty, None, :]
    static = np.asarray(s.static_obstacles)[s.static_mask]
    contact = params.vehicle_radius + RADIUS
    static_gap = _point_segment_distance(static, a, b).min() - contact
    wall_gap = np.min(np.minimum(route, np.asarray(s.bounds) - route)) - params.vehicle_radius
    mask = np.asarray(s.kinematic_mask)
    anchors = np.asarray(s.moving_centres)[mask]
    extent = TRAFFIC_AMPLITUDE * np.asarray(s.moving_axes)[mask]
    mover_gap = _segment_distance(a, b, anchors - extent, anchors + extent).min() - contact
    print(
        f"map={map_id} route={s.path_arclength[-1]:.3f} m | minimum clearance in metres "
        f"static={static_gap:.3f}  traffic={mover_gap:.3f}  wall={wall_gap:.3f}"
    )
    assert static_gap > 0.8 and wall_gap >= 1.0 and mover_gap >= 0.049


def test_longitudinal_control_and_stationary_steering(maps):
    params, _ = maps[0]
    position = jnp.array([0.0, 0.0])
    forward = jnp.array([1.0, 0.0])

    def update(speed, action):
        return advance_vehicle(position, forward, speed, 0.0, jnp.asarray(action), params)

    stationary, direction, speed, steering = update(0.0, [0.0, 1.0])
    np.testing.assert_array_equal(stationary, position)
    np.testing.assert_array_equal(direction, forward)
    assert speed == 0 and steering == pytest.approx(params.step_size * params.max_steer_rate)
    assert update(0.0, [1.0, 0.0])[2] > 0
    assert update(0.0, [-1.0, 0.0])[2] == pytest.approx(
        -params.step_size * (params.max_reverse_accel - params.rolling_resistance)
    )
    assert 0 < update(3.0, [-1.0, 0.0])[2] < update(3.0, [0.0, 0.0])[2] < 3.0
    assert update(params.max_speed, [10.0, 0.0])[2] == params.max_speed
    assert update(-params.max_reverse_speed, [-10.0, 0.0])[2] == -params.max_reverse_speed
    np.testing.assert_allclose(update(3.0, [4.0, 2.0])[0], update(3.0, [1.0, 1.0])[0])


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_braking_to_zero_before_reversing_and_coasting_to_rest(maps, sign):
    params, template = maps[0]
    s = replace(_empty_fixture(params, template), speed=jnp.float32(sign * 0.01))
    neutral = jnp.zeros(2)
    opposite = jnp.array([-sign, 0])
    for first_action in (neutral, opposite):
        _, stopped, _, _, _ = RoboTaxiEnv.step(KEY, s, first_action, params)
        assert stopped.speed == 0
        assert sign * (stopped.agent_pos[0] - s.agent_pos[0]) > 0
        _, parked, _, _, _ = RoboTaxiEnv.step(KEY, stopped, neutral, params)
        np.testing.assert_array_equal(parked.agent_pos, stopped.agent_pos)
        assert parked.speed == 0

    observation, reverse, _, done, _ = RoboTaxiEnv.step(KEY, stopped, opposite, params)
    assert not done
    assert sign * reverse.speed < 0 and sign * (reverse.agent_pos[0] - stopped.agent_pos[0]) < 0
    assert observation[5] == pytest.approx(float(reverse.speed) / params.max_speed)


def test_steering_rack_moves_progressively_and_reaches_both_stops_while_parked(maps):
    params, template = maps[0]
    s = replace(_empty_fixture(params, template), agent_forward_dir=jnp.array([0.6, 0.8]))
    centre, heading = s.agent_pos, s.agent_forward_dir
    assert params.max_steer_rate == 2.4 and params.max_steer == 0.65
    assert params.step_size == 0.15
    commands = [1.0] * 2 + [-1.0] * 4 + [0.0] * 2
    expected = [0.36, 0.65, 0.29, -0.07, -0.43, -0.65, -0.29, 0.0]
    for command, angle in zip(commands, expected, strict=True):
        _, s, _, _, _ = RoboTaxiEnv.step(KEY, s, jnp.array([0.0, command]), params)
        assert s.steering == pytest.approx(angle, abs=1e-6)
        np.testing.assert_array_equal(s.agent_pos, centre)
        np.testing.assert_array_equal(s.agent_forward_dir, heading)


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


@pytest.mark.parametrize("speed,steering", [(3.0, 0.4), (-1.25, 0.4), (-1.25, -0.4)])
def test_body_centre_and_both_axles_share_the_turn_centre(maps, speed, steering):
    params, template = maps[0]
    assert params.front_axle_offset == params.rear_axle_offset == 1.6
    assert params.wheelbase == 3.2 and params.track_width == 1.48
    assert params.vehicle_radius == 2.0 and RADIUS == 1.0
    # An asymmetric body reference also has to rotate rigidly about the rear axle's ICR.
    params = replace(params, rear_axle_offset=1.3)
    before = replace(
        _empty_fixture(params, template),
        agent_forward_dir=jnp.array([0.6, 0.8]),
        speed=jnp.float32(speed),
        steering=jnp.float32(steering),
    )
    drive_limit = params.max_accel if speed > 0 else params.max_reverse_accel
    pedal = np.sign(speed) * (params.rolling_resistance + params.drag * speed**2) / drive_limit
    action = jnp.array([pedal, steering / params.max_steer])
    _, after, _, done, _ = RoboTaxiEnv.step(KEY, before, action, params)
    assert not done and after.speed == pytest.approx(speed)

    heading = np.asarray(before.agent_forward_dir)
    left = np.array([-heading[1], heading[0]])
    radius = params.wheelbase / np.tan(steering)
    turn_centre = np.asarray(before.agent_pos) - params.rear_axle_offset * heading + radius * left
    angle = speed * params.step_size / radius
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    np.testing.assert_allclose(after.agent_forward_dir, rotation @ heading, atol=3e-6)
    for offset in (-params.rear_axle_offset, 0.0, params.front_axle_offset):
        point = np.asarray(before.agent_pos) + offset * heading
        moved = np.asarray(after.agent_pos) + offset * np.asarray(after.agent_forward_dir)
        np.testing.assert_allclose(moved, turn_centre + rotation @ (point - turn_centre), atol=3e-6)


def test_swept_contact_uses_both_radii_and_checks_the_transition(maps):
    params, template = maps[0]
    s = _empty_fixture(params, template)
    # Both endpoints miss the radius-three contact disc. The segment between
    # them grazes it at the midpoint, so endpoint-only contact would fail.
    centre = np.array([20.45, 12.98])
    assert np.linalg.norm(centre - [20.00, 10.0]) > 3
    assert np.linalg.norm(centre - [20.90, 10.0]) > 3
    s = replace(
        s,
        speed=jnp.array(6.0),
        static_mask=s.static_mask.at[0].set(True),
        static_obstacles=s.static_obstacles.at[0].set(centre),
    )
    _, _, _, done, info = RoboTaxiEnv.step(KEY, s, jnp.array([1.0, 0.0]), params)
    assert done and info["collision"] and not info["success"] and not info["truncated"]
    assert info["clearance"] == pytest.approx(-0.02, abs=2e-5)
    safe = replace(s, static_obstacles=s.static_obstacles.at[0, 1].set(13.02))
    assert not RoboTaxiEnv.step(KEY, safe, jnp.array([1.0, 0.0]), params)[3]


def test_tire_model_keeps_the_policy_interface_and_clears_motion_at_reset(maps):
    params, template = RoboTaxiEnv.init_params(KEY, map_id=0, tire_dynamics=True)
    obs, initial = RoboTaxiEnv.reset(KEY, params, template)
    baseline_obs, _ = RoboTaxiEnv.reset(KEY, *maps[0])
    np.testing.assert_array_equal(obs, baseline_obs)
    moving = replace(
        initial, speed=jnp.float32(4), lateral_speed=jnp.float32(1), yaw_rate=jnp.float32(-0.4)
    )
    action = jnp.array([0.6, -0.3])
    two = RoboTaxiEnv.step(KEY, moving, action, params)
    three = RoboTaxiEnv.step(KEY, moving, jnp.append(action, 0.0), params)
    for left, right in zip(jax.tree.leaves(two), jax.tree.leaves(three), strict=True):
        np.testing.assert_array_equal(left, right)
    repeated_obs, restored = RoboTaxiEnv.reset(KEY, params, two[1])
    np.testing.assert_array_equal(repeated_obs, obs)
    assert restored.speed == restored.lateral_speed == restored.yaw_rate == 0.0


def test_sliding_taxi_can_hit_a_wall_sideways_while_its_nose_points_parallel():
    params, template = RoboTaxiEnv.init_params(KEY, map_id=0, fps=40, tire_dynamics=True)
    state = replace(
        _empty_fixture(params, template),
        agent_pos=jnp.array([20.0, params.vehicle_radius + 0.04]),
        speed=jnp.float32(3.0),
        lateral_speed=jnp.float32(-3.0),
    )
    _, slid, _, done, info = RoboTaxiEnv.step(KEY, state, jnp.zeros(3), params)
    assert slid.agent_pos[1] < params.vehicle_radius
    assert done and info["collision"] and info["clearance"] < 0
    gripping = replace(state, lateral_speed=jnp.float32(0.0))
    assert not RoboTaxiEnv.step(KEY, gripping, jnp.zeros(3), params)[3]


@pytest.mark.parametrize("gap", [-0.01, 0.0, 0.01])
def test_contact_boundaries_at_all_four_walls_obstacle_and_goal(maps, gap):
    params, template = maps[0]
    s = _empty_fixture(params, template)
    parked = jnp.zeros(2)
    contact = gap <= 0
    width, height = np.asarray(s.bounds)
    wall_distance = 2.0 + gap
    for centre in (
        [wall_distance, 10.0], [width - wall_distance, 10.0],
        [20.0, wall_distance], [20.0, height - wall_distance],
    ):
        at_wall = replace(s, agent_pos=jnp.asarray(centre))
        _, _, _, done, info = RoboTaxiEnv.step(KEY, at_wall, parked, params)
        assert bool(done) == bool(info["collision"]) == contact
        assert not info["success"] and not info["truncated"]
        assert info["clearance"] == pytest.approx(gap, abs=3e-6)

    centre = s.agent_pos + jnp.array([3.0 + gap, 0.0])
    by_obstacle = replace(
        s,
        static_obstacles=s.static_obstacles.at[0].set(centre),
        static_mask=s.static_mask.at[0].set(True),
    )
    _, _, _, done, info = RoboTaxiEnv.step(KEY, by_obstacle, parked, params)
    assert bool(done) == bool(info["collision"]) == contact
    assert not info["success"] and not info["truncated"]
    assert info["clearance"] == pytest.approx(gap, abs=3e-6)

    _, _, _, done, info = RoboTaxiEnv.step(KEY, replace(s, goal_pos=centre), parked, params)
    assert bool(done) == bool(info["success"]) == contact
    assert not info["collision"] and not info["truncated"]


def test_moving_obstacle_can_hit_a_stopped_vehicle(maps):
    params, template = maps[0]
    s = _empty_fixture(params, template)
    start = s.agent_pos + jnp.array([3.06, 0.0])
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
    arrival = replace(first, speed=jnp.array(6.0), goal_pos=first.agent_pos + jnp.array([3.5, 0.0]))
    _, _, _, done, info = RoboTaxiEnv.step(KEY, arrival, jnp.array([1.0, 0.0]), params)
    assert done and info["success"] and not info["collision"] and not info["truncated"]
    # Simultaneous contact with the wall overrides delivery and timeout.
    wall = replace(first, agent_pos=jnp.array([2.0, 10.0]), goal_pos=jnp.array([2.5, 10.0]))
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
    np.testing.assert_array_equal(
        obs[8:], RoboTaxiEnv.get_observation(s, replace(params, vehicle_radius=1.0))[8:]
    )
    rotated = replace(s, agent_forward_dir=jnp.array([0.0, 1.0]))
    assert RoboTaxiEnv.get_observation(rotated, params)[20] == pytest.approx(0.4, abs=1e-6)


def test_lidar_reverse_derivative_matches_forward_on_a_smooth_pose(maps):
    params, template = maps[0]
    s = _empty_fixture(params, template)
    s = replace(
        s,
        agent_pos=jnp.array([3.0, 5.0]),
        static_obstacles=s.static_obstacles.at[0].set(jnp.array([8.0, 5.0])),
        static_mask=s.static_mask.at[0].set(True),
    )

    def readings(position):
        return RoboTaxiEnv.get_observation(replace(s, agent_pos=position), params)[8:]

    reverse = jax.jacrev(readings)(s.agent_pos)
    assert np.isfinite(reverse).all()
    np.testing.assert_allclose(reverse, jax.jacfwd(readings)(s.agent_pos), atol=1e-6)
    # Moving toward the front obstacle by one metre shortens its reading by 1/R.
    np.testing.assert_allclose(reverse[0], [-1.0 / params.perception_radius, 0.0], atol=1e-6)
    offset = jnp.array([0.01, 0.0])
    difference = (readings(s.agent_pos + offset) - readings(s.agent_pos - offset)) / 0.02
    np.testing.assert_allclose(reverse[:, 0], difference, atol=1e-4)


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


def test_course_and_previous_keyword_names_match_positional_calls(maps):
    params, initial = maps[0]
    # Recreate the same episode for each calling convention.
    expected = RoboTaxiEnv.reset(jax.random.key(71), params, initial)
    course = RoboTaxiEnv.reset(key=jax.random.key(71), env_params=params, init_state=initial)
    previous = RoboTaxiEnv.reset(key=jax.random.key(71), params=params, template=initial)
    observation, state = expected
    action = jnp.array([0.6, -0.3])
    first_step = RoboTaxiEnv.step(KEY, state, action, params)
    comparisons = (
        (expected, course),
        (expected, previous),
        (observation, RoboTaxiEnv.get_observation(env_state=state, env_params=params)),
        (observation, RoboTaxiEnv.get_observation(state=state, params=params)),
        (first_step, RoboTaxiEnv.step(key=KEY, env_state=state, action=action, env_params=params)),
        (first_step, RoboTaxiEnv.step(key=KEY, state=state, action=action, params=params)),
    )
    for baseline, result in comparisons:
        assert jax.tree.structure(baseline) == jax.tree.structure(result)
        for left, right in zip(jax.tree.leaves(baseline), jax.tree.leaves(result), strict=True):
            np.testing.assert_array_equal(left, right)
    with pytest.raises(TypeError, match="multiple values.*env_params"):
        RoboTaxiEnv.reset(KEY, params, initial, params=params)
    with pytest.raises(TypeError, match="missing required argument 'action'"):
        RoboTaxiEnv.step(key=KEY, env_state=state, env_params=params)
