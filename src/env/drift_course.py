"""Randomized left/right bends and straights for learning tire-slip control."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from env.robotaxi import TireTaxiParams
from env.tire_dynamics import TireMotion, advance_tire_vehicle, rear_slip_angle

PARAMS = TireTaxiParams(step_size=0.10)
HZ = 10
HORIZON = 105
LOOKAHEAD = jnp.array([3.0, 6.0, 10.0], dtype=jnp.float32)
OBSERVATION_SIZE = 17


class Bend(NamedTuple):
    entry: jax.Array
    radius: jax.Array
    angle: jax.Array
    direction: jax.Array
    exit_length: jax.Array
    allowance: jax.Array  # room for the body centre after allowing for the 2 m radius
    kind: jax.Array       # 0 tight, 1 sweeping, 2 straight

    @property
    def arc_end(self):
        return self.entry + self.radius * self.angle

    @property
    def length(self):
        return self.arc_end + self.exit_length


class CourseState(NamedTuple):
    bend: Bend
    motion: TireMotion
    progress: jax.Array
    tick: jax.Array
    slide_ticks: jax.Array
    had_slide: jax.Array
    recovered: jax.Array
    brake_window: jax.Array
    brake_slide: jax.Array


def left_of(direction):
    return jnp.stack((-direction[..., 1], direction[..., 0]), axis=-1)


def path_at(bend, progress):
    """Centreline position, unit tangent and signed curvature at an arc length."""
    s = jnp.clip(progress, 0.0, bend.length)
    theta = jnp.clip((s - bend.entry) / bend.radius, 0.0, bend.angle)
    heading = bend.direction * theta
    tangent = jnp.stack((jnp.cos(heading), jnp.sin(heading)), axis=-1)
    x = jnp.minimum(s, bend.entry) + bend.radius * jnp.sin(theta)
    y = bend.direction * bend.radius * (1.0 - jnp.cos(theta))
    position = jnp.stack((x, y), axis=-1) + jnp.maximum(s - bend.arc_end, 0.0)[..., None] * tangent
    curvature = jnp.where((s >= bend.entry) & (s < bend.arc_end), bend.direction / bend.radius, 0.0)
    return position, tangent, curvature


def projection(bend, position):
    """Nearest point on the two finite straights and their joining circular arc."""
    x, y = position
    angle = jnp.arctan2(x - bend.entry, bend.radius - bend.direction * y)
    arc = bend.entry + bend.radius * jnp.clip(angle, 0.0, bend.angle)
    endpoint, exit_tangent, _ = path_at(bend, bend.arc_end)
    exit_s = bend.arc_end + jnp.clip((position - endpoint) @ exit_tangent, 0.0, bend.exit_length)
    candidates = jnp.stack((jnp.clip(x, 0.0, bend.entry), arc, exit_s))
    points, tangents, _ = path_at(bend, candidates)
    deltas = position - points
    sq_dist = jnp.sum(deltas**2, axis=-1)
    best = jnp.argmin(sq_dist)
    tangent = tangents[best]
    return candidates[best], deltas[best] @ left_of(tangent), tangent, sq_dist[best]


def driving_observation(motion, cross_track, tangent, targets, curvature):
    """Ego-frame route samples and measured tire motion, shared with the street adapter."""
    left = left_of(motion.forward)
    local = (targets - motion.position) @ jnp.stack((motion.forward, left), axis=1)
    rear = rear_slip_angle(motion.speed, motion.lateral_speed, motion.yaw_rate, PARAMS)
    base = jnp.stack((
        motion.speed / PARAMS.max_speed, motion.lateral_speed / 6.0, motion.yaw_rate / 2.0,
        motion.steering / PARAMS.max_steer, rear, cross_track / 4.0,
        motion.forward @ tangent, left @ tangent,
    ))
    return jnp.clip(jnp.concatenate((base, (local / LOOKAHEAD[:, None]).ravel(), 5.0 * curvature)), -3.0, 3.0)


def _observe(bend, motion, progress, cross_track, tangent):
    targets, _, _ = path_at(bend, progress + LOOKAHEAD)
    _, _, curvatures = path_at(bend, progress + jnp.array([0.0, 3.0, 8.0]))
    return driving_observation(motion, cross_track, tangent, targets, curvatures)


def reset(key, kind=None, direction=None):
    """Sample course geometry, initial steering direction, offset and approach speed."""
    u = jax.random.uniform(key, (11,), dtype=jnp.float32)
    if kind is None:
        kind = jnp.where(u[0] < 0.76, 0, jnp.where(u[0] < 0.91, 1, 2))
    kind = jnp.asarray(kind, jnp.int32)
    sign = jnp.where(u[1] < 0.5, -1.0, 1.0) if direction is None else jnp.float32(direction)
    sharp = kind == 0
    angle = jnp.deg2rad(jnp.where(sharp, 77.0 + 32.0 * u[3], 38.0 + 24.0 * u[3]))
    bend = Bend(12.0 + 6.0 * u[4], jnp.where(sharp, 5.8 + 2.5 * u[2], 15.0 + 5.0 * u[2]),
                jnp.where(kind == 2, 0.0, angle), sign, 8.5 + 4.0 * u[5],
                3.0 + 0.8 * u[6], kind)
    offset, yaw = 1.0 * (u[7] - 0.5), 0.22 * (u[8] - 0.5)
    speed = jnp.where(u[9] < 0.3, 0.0, 3.0 + 3.0 * u[10])
    zero = jnp.float32(0.0)
    motion = TireMotion(jnp.stack((zero, offset)), jnp.stack((jnp.cos(yaw), jnp.sin(yaw))),
                        speed, zero, zero, zero)
    state = CourseState(bend, motion, zero, jnp.int32(0), jnp.int32(0), jnp.bool_(False),
                        jnp.bool_(False), zero, jnp.bool_(False))
    return state, _observe(bend, motion, zero, offset, jnp.array([1.0, 0.0]))


def step(state, action):
    """Advance the same tire model as manual driving; actions are never overwritten."""
    bend = state.bend
    motion = advance_tire_vehicle(*state.motion, action[:2], PARAMS, handbrake=action[2])
    s, error, tangent, distance_sq = projection(bend, motion.position)
    delta = s - state.progress
    corner = (s >= bend.entry) & (s < bend.arc_end)
    tight = (bend.kind == 0) & corner
    exit_section = s >= bend.arc_end
    speed = jnp.hypot(motion.speed, motion.lateral_speed)
    rear = -bend.direction * rear_slip_angle(motion.speed, motion.lateral_speed, motion.yaw_rate, PARAMS)
    body = -bend.direction * jnp.arctan2(motion.lateral_speed, jnp.maximum(motion.speed, 0.05))
    yaw_into_turn = bend.direction * motion.yaw_rate
    slip = (tight & (rear >= jnp.deg2rad(18.0)) & (rear < jnp.deg2rad(65.0))
            & (body >= jnp.deg2rad(6.0)) & (yaw_into_turn > 0.18) & (speed >= 3.0) & (delta > 0.13))
    slide_ticks = jnp.where(slip, state.slide_ticks + 1, 0)
    had_slide = state.had_slide | (slide_ticks >= 3)
    aligned = motion.forward @ tangent
    recovery = (had_slide & exit_section & (jnp.abs(rear) <= jnp.deg2rad(6.0))
                & (jnp.abs(body) <= jnp.deg2rad(8.0)) & (aligned > 0.9) & (speed >= 3.0))
    recovered = state.recovered | recovery
    off_course = distance_sq > bend.allowance**2
    success = (s >= bend.length - 0.30) & ~off_course
    tick = state.tick + 1
    done = success | off_course | (tick >= HORIZON)

    # The requested manoeuvre is a brief rear-brake entry followed by a moving recovery.
    # A brake command earns its event bonus only if actual tire and body slip follows.
    hb = jnp.clip(action[2], 0.0, 1.0)
    entry = ((bend.kind == 0) & (s >= bend.entry - 0.7)
             & (s < bend.entry + 0.6 * (bend.arc_end - bend.entry)))
    loaded = entry & (speed > 4.1) & (yaw_into_turn > 0.15) & (delta > 0.15)
    brake_window = jnp.where(loaded & (hb >= 0.42), 0.65, jnp.maximum(state.brake_window - PARAMS.step_size, 0.0))
    brake_slide = state.brake_slide | ((slide_ticks >= 3) & (brake_window > 0.0))
    slip_score = jnp.exp(-((rear - 0.58) / 0.31)**2) * jnp.clip((body + 0.015) / 0.15, 0.0, 1.0)
    reward = delta * (1.0 + tight * slip_score * (1.4 + 1.6 * (brake_window > 0.0)))
    reward += delta * loaded * jnp.minimum(hb / 0.65, 1.0) * 1.2
    reward -= 0.045 + 0.055 * (error / bend.allowance)**2 + 0.10 * (1.0 - aligned)
    reward -= jnp.where(entry, 0.035, 0.55) * hb
    reward += 1.5 * (had_slide & ~state.had_slide) + 5.5 * (brake_slide & ~state.brake_slide)
    reward += (2.5 + 4.5 * brake_slide) * (recovered & ~state.recovered)
    reward += 5.0 * success + 3.0 * (success & recovered & brake_slide) - 10.0 * off_course
    next_state = CourseState(bend, motion, s, tick, slide_ticks, had_slide, recovered, brake_window, brake_slide)
    info = dict(success=success, off_course=off_course, corner=corner, drift=slip, recovered=recovered)
    return next_state, _observe(bend, motion, s, error, tangent), reward, done, info


def expert_action(state):
    """Optional initial demonstration; feedback from course geometry and measured slip."""
    bend, motion, s = state.bend, state.motion, state.progress
    target, _, _ = path_at(bend, s + 4.0)
    to_target = target - motion.position
    rear_x = to_target @ motion.forward + PARAMS.rear_axle_offset
    rear_y = to_target @ left_of(motion.forward)
    steer = jnp.arctan2(2.0 * PARAMS.wheelbase * rear_y, jnp.maximum(rear_x**2 + rear_y**2 - PARAMS.rear_axle_offset**2, 1.0))
    corner = (bend.kind == 0) & (s >= bend.entry - 0.4) & (s < bend.arc_end)
    rear = -bend.direction * rear_slip_angle(motion.speed, motion.lateral_speed, motion.yaw_rate, PARAMS)
    hb = jnp.where(corner & (s < bend.entry + 0.70 * (bend.arc_end - bend.entry)) & (motion.speed > 4.8),
                   jnp.clip((0.67 - rear) * 2.6, 0.0, 1.0), 0.0)
    steer = steer + bend.direction * jnp.where(corner, 0.22 - 0.64 * jnp.maximum(rear - 0.20, 0), 0.0)
    target_speed = jnp.where(corner, 6.4, jnp.where(bend.kind == 0, 8.4, 9.2))
    pedal = jnp.clip((target_speed - motion.speed) * 0.5, -1.0, 1.0)
    return jnp.array([pedal, jnp.clip(steer / PARAMS.max_steer, -1.0, 1.0), hb])
