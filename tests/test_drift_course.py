import jax
import jax.numpy as jnp
import numpy as np
import pytest

from env import drift_city_training as city
from env import drift_course as course
from env.robotaxi import RoboTaxiEnv
from env.tire_dynamics import advance_tire_vehicle
from evaluate_drift import followed_by_recovery


@pytest.mark.parametrize("kind,direction", [(0, 1), (0, -1), (1, 1), (2, 1)])
def test_reference_geometry_projects_back_to_the_same_arc_length(kind, direction):
    state, obs = course.reset(jax.random.key(19), kind, direction)
    bend = state.bend
    s = jnp.linspace(0.0, bend.length, 33)
    xy, tangent, curvature = course.path_at(bend, s)
    np.testing.assert_allclose(jnp.linalg.norm(tangent, axis=1), 1.0, atol=1e-6)
    projected, offsets, _, _ = jax.vmap(lambda p: course.projection(bend, p))(xy)
    np.testing.assert_allclose(projected, s, atol=1e-5)
    np.testing.assert_allclose(offsets, 0, atol=2e-6)
    assert obs.shape == (17,) and np.isfinite(obs).all()
    if kind == 2:
        np.testing.assert_array_equal(curvature, jnp.zeros_like(s))
    else:
        assert np.max(curvature * direction) == pytest.approx(1.0 / float(bend.radius))


def test_course_applies_all_three_network_outputs_to_the_real_tire_model():
    state, _ = course.reset(jax.random.key(2), 0, -1)
    motion = state.motion._replace(
        speed=jnp.float32(5.0), yaw_rate=jnp.float32(-0.35), steering=jnp.float32(-0.25)
    )
    state = state._replace(motion=motion)
    action = jnp.array([0.62, -0.50, 0.77])
    following, obs, _, _, _ = jax.jit(course.step)(state, action)
    direct = advance_tire_vehicle(*motion, action[:2], course.PARAMS, action[2])
    for actual, expected in zip(following.motion, direct, strict=True):
        np.testing.assert_allclose(actual, expected, atol=1e-6)
    assert np.isfinite(obs).all() and not bool(following.brake_slide)
    released = jax.jit(course.step)(state, action.at[2].set(0.0))[0]
    assert abs(float(released.motion.speed - following.motion.speed)) > 0.05


def test_a_slide_must_precede_moving_recovery():
    slip = np.array([0, 0, 0, 1, 1, 1, 1, 0, 0, 0], bool)
    recovered = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1], bool)
    assert followed_by_recovery(slip, recovered)
    assert not followed_by_recovery(slip, recovered[::-1])
    assert not followed_by_recovery(slip[:-1], recovered[:-1])


def test_city_full_reset_and_transition_match_the_interactive_environment():
    city.prepare()
    reset_key = jax.random.key(703)
    state, obs = city.reset(reset_key, map_id=1, full_start=True)
    params, template = RoboTaxiEnv.init_params(
        jax.random.key(0),
        map_id=1,
        tire_dynamics=True,
        fps=city.HZ,
        max_steps=city.HORIZON,
    )
    original_obs, original = RoboTaxiEnv.reset(reset_key, params, template)
    np.testing.assert_array_equal(obs[-16:], original_obs[8:24])
    assert obs.shape == (33,)
    np.testing.assert_array_equal(state.taxi.agent_pos, original.agent_pos)
    action = jnp.array([0.8, 0.4, 0.65])
    after, obs, _, done, flags = jax.jit(city.step)(state, action)
    native, physical, _, expected_done, info = RoboTaxiEnv.step(
        reset_key, original, action, params
    )
    np.testing.assert_allclose(after.taxi.agent_pos, physical.agent_pos, atol=1e-6)
    np.testing.assert_allclose(obs[-16:], native[8:24], atol=1e-6)
    assert bool(done) == bool(expected_done) and bool(flags["collision"]) == bool(
        info["collision"]
    )
