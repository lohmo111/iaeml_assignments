"""Route-following PPO practice on the actual three taxi maps with live traffic."""

from dataclasses import replace
from functools import lru_cache
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from drift_street import (
    HORIZON,
    HZ,
    MAP_IDS,
    TURN_CURVATURE,
    prepare_route,
    route_coordinates,
    street_policy_observation,
)
from env.robotaxi import (
    RADIUS,
    TRAFFIC_AMPLITUDE,
    RoboTaxiEnv,
    TireTaxiParams,
    TireTaxiState,
    _route_cue,
)
from env.tire_dynamics import body_slip_angle, rear_slip_angle

OBSERVATION_SIZE = 33
PARAMS = TireTaxiParams(step_size=1 / HZ, max_steps_in_episode=HORIZON)
DRIFT_REWARD_PER_SECOND = 18.0
ANGLE_REWARD_PER_SECOND = 36.0
MIN_SLIDE_TICKS = 3
MIN_SLIDE_ADVANCE_M = 0.13


class CityState(NamedTuple):
    taxi: TireTaxiState
    map_id: jax.Array
    curvature: jax.Array
    slide_ticks: jax.Array
    had_slide: jax.Array
    recovered: jax.Array
    brake_window: jax.Array
    brake_slide: jax.Array


class DurationCityState(NamedTuple):
    taxi: TireTaxiState
    map_id: jax.Array
    route_s: jax.Array
    furthest_s: jax.Array
    slide_ticks: jax.Array


class AngleCityState(NamedTuple):
    city: DurationCityState
    pending_angle_weight: jax.Array


@lru_cache(maxsize=1)
def prepare():
    """Prepare constant native maps, smoothed routes and safe practice positions on the host."""
    templates, guides, practice = [], [], []
    for map_id in MAP_IDS:
        params, template = RoboTaxiEnv.init_params(
            jax.random.PRNGKey(0),
            map_id=map_id,
            fps=HZ,
            max_steps=HORIZON,
            tire_dynamics=True,
        )
        guide = prepare_route(template.path_array, template.path_arclength)
        points = np.asarray(guide.points)
        statics = np.asarray(template.static_obstacles)[
            np.asarray(template.static_mask)
        ]
        anchors = np.asarray(template.moving_centres)[
            np.asarray(template.kinematic_mask)
        ]
        span = TRAFFIC_AMPLITUDE * np.abs(
            np.asarray(template.moving_axes)[np.asarray(template.kinematic_mask)]
        )
        static_distance = np.linalg.norm(points[:, None] - statics, axis=-1).min(axis=1)
        moving_distance = np.linalg.norm(
            np.maximum(np.abs(points[:, None] - anchors) - span, 0), axis=-1
        ).min(axis=1)
        wall_distance = np.min(
            np.minimum(points, np.asarray(template.bounds) - points), axis=1
        )
        gap = (
            np.minimum(
                np.minimum(moving_distance, static_distance) - RADIUS, wall_distance
            )
            - params.vehicle_radius
        )
        available = np.flatnonzero(
            (gap > 0.65)
            & (np.asarray(guide.arc) > 4)
            & (np.asarray(guide.arc) < guide.arc[-1] - 6)
        )
        if not len(available):
            raise ValueError(f"No clear practice start on map {map_id}")
        practice.append(available[np.linspace(0, len(available) - 1, 64).astype(int)])
        templates.append(template)
        guides.append(guide)
    stack = lambda *xs: jnp.stack(xs)
    return (
        params,
        jax.tree.map(stack, *templates),
        jax.tree.map(stack, *guides),
        jnp.asarray(np.stack(practice)),
    )


def reset(key, map_id=None, full_start=False):
    params, templates, guides, practice = prepare()
    u = jax.random.uniform(jax.random.fold_in(key, 801), (6,))
    map_id = (
        jax.random.randint(jax.random.fold_in(key, 802), (), 0, 3)
        if map_id is None
        else jnp.int32(map_id)
    )
    template, guide = jax.tree.map(lambda a: a[map_id], (templates, guides))
    taxi = RoboTaxiEnv.reset_state(key, params, template)
    if not full_start:

        def practice_start(t):
            index = practice[map_id, jnp.minimum((64 * u[1]).astype(jnp.int32), 63)]
            tangent = guide.tangents[index]
            normal = jnp.array([-tangent[1], tangent[0]])
            position = guide.points[index] + (u[2] - 0.5) * 0.3 * normal
            heading = (u[3] - 0.5) * 0.28
            _, potential = _route_cue(position, t.path_array, t.path_arclength)
            return replace(
                t,
                agent_pos=position,
                agent_forward_dir=jnp.cos(heading) * tangent
                + jnp.sin(heading) * normal,
                speed=2.5 + u[4] * 4.0,
                route_potential=potential,
            )

        taxi = jax.lax.cond(u[0] < 0.35, practice_start, lambda t: t, taxi)
    native = RoboTaxiEnv.get_observation(taxi, params)
    obs, curv = street_policy_observation(taxi, guide, native, width=OBSERVATION_SIZE)
    return CityState(
        taxi,
        map_id,
        curv,
        jnp.int32(0),
        jnp.bool_(False),
        jnp.bool_(False),
        jnp.float32(0.0),
        jnp.bool_(False),
    ), obs


def step(state, action):
    params, _, guides, _ = prepare()
    guide = jax.tree.map(lambda a: a[state.map_id], guides)
    native, after, base, done, info = RoboTaxiEnv.step(
        jax.random.PRNGKey(0), state.taxi, action, params
    )
    obs, curv = street_policy_observation(after, guide, native, width=OBSERVATION_SIZE)
    delta = after.route_potential - state.taxi.route_potential
    speed = jnp.hypot(after.speed, after.lateral_speed)
    direction = jnp.sign(state.curvature)
    rear_angle = rear_slip_angle(
        after.speed, after.lateral_speed, after.yaw_rate, params
    )
    rear = -direction * rear_angle
    body_angle = jnp.arctan2(after.lateral_speed, jnp.maximum(after.speed, 0.05))
    body = -direction * body_angle
    corner = jnp.abs(state.curvature) >= TURN_CURVATURE
    clearance = info["clearance"]
    room = corner & (clearance > 0.55) & (delta > 0.10) & (speed > 3.0)
    slip = (
        room
        & (direction * after.yaw_rate > 0.18)
        & (rear >= jnp.deg2rad(18.0))
        & (rear < jnp.deg2rad(65.0))
        & (body >= jnp.deg2rad(6.0))
    )
    slide_ticks = jnp.where(slip, state.slide_ticks + 1, 0)
    had_slide = state.had_slide | (slide_ticks >= 3)
    hb = jnp.clip(action[2], 0, 1)
    brake_window = jnp.where(
        room & (hb >= 0.40), 0.65, jnp.maximum(state.brake_window - params.step_size, 0)
    )
    brake_slide = state.brake_slide | ((slide_ticks >= 3) & (brake_window > 0))
    grip = (
        (jnp.abs(rear_angle) < jnp.deg2rad(6.0))
        & (jnp.abs(body_angle) < jnp.deg2rad(8.0))
        & (speed >= 3.0)
        & (delta > 0.13)
        & (clearance > 0.35)
    )
    recovered = state.recovered | (had_slide & grip & ~slip)
    # Arriving at the destination and maintaining clearance take priority on these streets.
    reward = base + 0.35 * delta + 13 * info["success"] - 15 * info["collision"]
    reward -= 0.18 * jnp.clip(1.0 - clearance, 0.0, 2.0) ** 2
    reward -= jnp.where(room, 0.025, 0.25) * hb
    reward += jnp.maximum(delta, 0) * room * (0.65 * slip + 0.30 * hb * slip)
    reward += 2.5 * (brake_slide & ~state.brake_slide) + (2.5 + brake_slide * 2) * (
        recovered & ~state.recovered
    )
    following = CityState(
        after,
        state.map_id,
        curv,
        slide_ticks,
        had_slide,
        recovered,
        brake_window,
        brake_slide,
    )
    flags = {
        "success": info["success"],
        "collision": info["collision"],
        "off_course": info["collision"],
        "truncated": info["truncated"],
        "corner": corner,
        "drift": slip,
        "recovered": recovered,
    }
    return following, obs, reward, done, flags


def duration_reset(key, map_id=None, full_start=False):
    """Start the same city trip, with zero drift credit and its initial route position."""
    original, obs = reset(key, map_id=map_id, full_start=full_start)
    _, _, guides, _ = prepare()
    guide = jax.tree.map(lambda a: a[original.map_id], guides)
    s, _, _ = route_coordinates(original.taxi.agent_pos, guide)
    return DurationCityState(original.taxi, original.map_id, s, s, jnp.int32(0)), obs


def duration_credit(previous_ticks, eligible, step_seconds):
    """Confirm a slide on tick three, credit the first three ticks, then pay per tick."""
    ticks = jnp.where(eligible, previous_ticks + 1, 0)
    credited_ticks = jnp.where(
        ticks == MIN_SLIDE_TICKS, MIN_SLIDE_TICKS, ticks > MIN_SLIDE_TICKS
    )
    return ticks, credited_ticks * step_seconds


def duration_step(state, action):
    """Reward time spent sliding while making new progress toward the destination."""
    return _advance_drift(state, action, forward_only=False)


def _advance_drift(state, action, *, forward_only):
    """Advance the shared city dynamics, progress counter and duration reward."""
    params, _, guides, _ = prepare()
    guide = jax.tree.map(lambda a: a[state.map_id], guides)
    native, after, base, done, info = RoboTaxiEnv.step(
        jax.random.PRNGKey(0), state.taxi, action, params
    )
    obs, curvature = street_policy_observation(
        after, guide, native, width=OBSERVATION_SIZE
    )
    s, _, _ = route_coordinates(after.agent_pos, guide)
    direction = jnp.sign(curvature)
    rear = -direction * rear_slip_angle(
        after.speed, after.lateral_speed, after.yaw_rate, params
    )
    longitudinal = after.speed if forward_only else jnp.maximum(after.speed, 0.05)
    body = -direction * body_slip_angle(longitudinal, after.lateral_speed)
    corner = jnp.abs(curvature) >= TURN_CURVATURE
    sliding = (
        corner
        & (rear >= jnp.deg2rad(18.0))
        & (rear < jnp.deg2rad(65.0))
        & (body >= jnp.deg2rad(6.0))
        & (direction * after.yaw_rate > 0.18)
        & (jnp.hypot(after.speed, after.lateral_speed) >= 3.0)
        & (s - state.route_s > MIN_SLIDE_ADVANCE_M)
        & ~info["collision"]
    )
    if forward_only:
        sliding &= after.speed > 0
    # A spin or a second visit to the same bend cannot earn more time.
    new_ground = s - state.furthest_s > MIN_SLIDE_ADVANCE_M
    ticks, seconds = duration_credit(
        state.slide_ticks, sliding & new_ground, params.step_size
    )
    reward = base + DRIFT_REWARD_PER_SECOND * seconds
    reward += 0.20 * (after.route_potential - state.taxi.route_potential)
    reward += 40.0 * info["success"] - 33.0 * info["collision"]
    reward -= 0.18 * jnp.clip(1.0 - info["clearance"], 0.0, 1.5) ** 2
    following = DurationCityState(
        after, state.map_id, s, jnp.maximum(state.furthest_s, s), ticks
    )
    flags = {
        "success": info["success"],
        "collision": info["collision"],
        "off_course": info["collision"],
        "truncated": info["truncated"],
        "corner": corner,
        "drift": sliding,
        "credited_time_s": seconds,
    }
    if forward_only:
        flags["outward_body_angle_rad"] = body
    return following, obs, reward, done, flags


def angle_reset(key, map_id=None, full_start=False):
    """Start an angle-reward trip with no unconfirmed sideslip samples."""
    city, obs = duration_reset(key, map_id=map_id, full_start=full_start)
    return AngleCityState(city, jnp.float32(0)), obs


def angle_weight(outward_angle_rad):
    """Gain up to 45 degrees, hold through 55, taper to zero at 65 degrees."""
    degrees = jnp.rad2deg(outward_angle_rad)
    gain = jnp.clip((degrees - 10.0) / 35.0, 0.0, 1.0)
    taper = jnp.clip((65.0 - degrees) / 10.0, 0.0, 1.0)
    return gain * taper


def angle_credit(ticks, pending_weight, current_weight, step_seconds):
    """Release the actual weights of the first three samples once a slide is confirmed."""
    earned = jnp.where(
        ticks == MIN_SLIDE_TICKS,
        pending_weight + current_weight,
        jnp.where(ticks > MIN_SLIDE_TICKS, current_weight, 0.0),
    )
    pending = jnp.where(
        (ticks > 0) & (ticks < MIN_SLIDE_TICKS), pending_weight + current_weight, 0.0
    )
    return pending, earned * step_seconds


def angle_step(state, action):
    """Add an angle-dependent rate to the sustained-drift city reward."""
    city, obs, reward, done, flags = _advance_drift(
        state.city, action, forward_only=True
    )
    weight = angle_weight(flags["outward_body_angle_rad"])
    pending, weighted_seconds = angle_credit(
        city.slide_ticks, state.pending_angle_weight, weight, PARAMS.step_size
    )
    bonus = ANGLE_REWARD_PER_SECOND * weighted_seconds
    flags["angle_bonus"] = bonus
    return AngleCityState(city, pending), obs, reward + bonus, done, flags
