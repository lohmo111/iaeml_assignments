import math
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from env.robotaxi import RoboTaxiEnv, RoboTaxiParams
from record import interpolate_motion, render_frame
from utils.vehicle_drawing import draw_taxi, fitted_taxi_scale, wheel_poses


def test_visible_wheels_share_the_physical_axles_and_turn_centre():
    params = RoboTaxiParams()
    for steering in (0.0, params.max_steer, -params.max_steer):
        wheels = np.array(wheel_poses(params, steering))
        np.testing.assert_allclose(wheels[:2, 0], -params.rear_axle_offset)
        np.testing.assert_allclose(wheels[2:, 0], params.front_axle_offset)
        np.testing.assert_allclose(wheels[2, 0] - wheels[0, 0], 3.2)
        np.testing.assert_allclose(wheels[:, 1], [0.74, -0.74, 0.74, -0.74])
        np.testing.assert_array_equal(wheels[:2, 2], 0.0)
        if steering == 0:
            np.testing.assert_array_equal(wheels[:, 2], 0.0)
            continue
        # All four wheel velocities are tangent to circles around the same centre.
        centre = [-params.rear_axle_offset, params.wheelbase / math.tan(steering)]
        tangents = np.column_stack((np.cos(wheels[:, 2]), np.sin(wheels[:, 2])))
        np.testing.assert_allclose(
            np.sum((wheels[:, :2] - centre) * tangents, axis=1), 0, atol=1e-8
        )
        inner, outer = (
            (wheels[2, 2], wheels[3, 2])
            if steering > 0
            else (wheels[3, 2], wheels[2, 2])
        )
        assert abs(inner) > abs(steering) > abs(outer)


def test_drawn_car_fits_the_course_collision_disc():
    params = RoboTaxiParams()
    scale = 100
    radius_px = params.vehicle_radius * scale
    half = math.ceil(radius_px) + 20
    y, x = np.ogrid[-half : half + 1, -half : half + 1]
    outside = x * x + y * y > (radius_px + 1) ** 2
    for yaw, steering in (
        (0, params.max_steer),
        (0.86, 0.35),
        (-1.4, -params.max_steer),
    ):
        image = Image.new("RGB", (2 * half + 1, 2 * half + 1))
        draw_taxi(image, (half, half), scale, yaw, steering, params, show_axles=True)
        ink = np.asarray(image).max(axis=2) > 32
        assert ink.any() and not ink[outside].any()


def test_double_size_changes_map_footprint_and_keeps_inset_within_its_slot():
    large = RoboTaxiParams()
    small = replace(large, wheelbase=1.6, rear_axle_offset=0.8, track_width=0.74, vehicle_radius=1.0)
    assert large.vehicle_radius == 2 * small.vehicle_radius
    wheels = np.array(wheel_poses(large, large.max_steer))
    old_wheels = np.array(wheel_poses(small, small.max_steer))
    np.testing.assert_allclose(wheels[:, :2], 2 * old_wheels[:, :2])
    np.testing.assert_allclose(wheels[:, 2], old_wheels[:, 2])

    def extent(params, scale):
        image = Image.new("RGB", (241, 241))
        draw_taxi(image, (120, 120), scale, math.pi / 2, params.max_steer, params)
        y, x = np.nonzero(np.asarray(image).max(axis=2) > 32)
        return np.array([np.ptp(y) + 1, np.ptp(x) + 1])

    np.testing.assert_allclose(extent(large, 40), 2 * extent(small, 40), atol=2)
    for params in (small, large):
        length, width = extent(params, fitted_taxi_scale(params, 112, 76))
        assert 105 <= length <= 114 and 46 <= width <= 78


def test_both_views_render_actual_wheel_angle_even_at_rest():
    params, initial = RoboTaxiEnv.init_params(jax.random.key(0), map_id=0)
    obs, state = RoboTaxiEnv.reset(jax.random.key(73), params, initial)
    trail = [state.agent_pos]

    def frame(angle, input_angle):
        pose = replace(state, steering=jnp.asarray(angle))
        return np.asarray(
            render_frame(
                params,
                pose,
                obs,
                (0, input_angle),
                trail,
                label="Keyboard",
                map_id=0,
                seed=73,
            )
        )

    turn = jnp.array([0., 1.])
    key = jax.random.key(42)
    _, partial_left, _, _, _ = RoboTaxiEnv.step(key, state, turn, params)
    _, full_left, _, _, _ = RoboTaxiEnv.step(key, partial_left, turn, params)
    np.testing.assert_array_equal(full_left.agent_pos, state.agent_pos)
    np.testing.assert_allclose([partial_left.steering, full_left.steering], [0.36, params.max_steer])
    straight, turning = frame(0, 0), frame(partial_left.steering, 1)
    left, other_input = frame(full_left.steering, 0), frame(full_left.steering, -1)
    for box in ((slice(110, 497), slice(35, 815)), (slice(156, 276), slice(995, 1090))):
        assert np.any(straight[box] != turning[box]) and np.any(turning[box] != left[box])
        np.testing.assert_array_equal(left[box], other_input[box])
    # In the nose-up inset both front tyres turn while the two rear tyres stay fixed.
    scale = fitted_taxi_scale(params, 112, 76)
    for axle, offset in (("front", params.front_axle_offset), ("rear", -params.rear_axle_offset)):
        cy = round(216 - scale * offset)
        for side in (-1, 1):
            cx = round(1044 + side * params.track_width * scale / 2)
            box = (slice(cy - 8, cy + 9), slice(cx - 8, cx + 9))
            assert bool(np.any(straight[box] != left[box])) == (axle == "front")


def test_display_interpolation_preserves_ticks_and_takes_short_yaw_arc():
    _, initial = RoboTaxiEnv.init_params(jax.random.key(0), map_id=0)
    left = math.radians(179)
    previous = replace(
        initial, agent_forward_dir=np.array([math.cos(left), math.sin(left)])
    )
    next_state = replace(
        previous,
        time=previous.time + 1,
        agent_pos=previous.agent_pos + np.array([2.0, 4.0]),
        agent_forward_dir=np.array([math.cos(-left), math.sin(-left)]),
        speed=2.0,
        steering=-0.4,
        kinematic_obstacles=previous.kinematic_obstacles + 2.0,
    )
    obs0, obs1 = np.zeros(24), np.ones(24)
    for t, expected_state, expected_obs in ((0, previous, obs0), (1, next_state, obs1)):
        state, obs = interpolate_motion(previous, next_state, obs0, obs1, t)
        assert state is expected_state and obs is expected_obs
    state, obs = interpolate_motion(previous, next_state, obs0, obs1, 0.5)
    np.testing.assert_allclose(state.agent_forward_dir, [-1.0, 0.0], atol=1e-7)
    np.testing.assert_allclose(
        state.agent_pos, previous.agent_pos + np.array([1.0, 2.0])
    )
    np.testing.assert_allclose(
        state.kinematic_obstacles, previous.kinematic_obstacles + 1.0
    )
    np.testing.assert_allclose(
        (state.time, state.speed, state.steering), (0.5, 1.0, -0.2)
    )
    np.testing.assert_allclose(obs, 0.5)
