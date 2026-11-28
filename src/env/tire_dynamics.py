"""Experimental planar single-track model. Local axes point forward and left.

The shared force limit is motivated by Goh et al., AVEC 2018:
https://ddl.stanford.edu/sites/g/files/sbiybj25996/files/media/file/marty_avec2018_fullpaper_0.pdf
The rolling-tire curve and constants below describe a synthetic vehicle and surface.
"""

from math import ceil
from typing import NamedTuple

import jax
import jax.numpy as jnp

MASS = 1450.0  # kg
YAW_INERTIA = 2500.0  # kg m^2
GRAVITY = 9.81  # m/s^2
FRICTION = 0.75  # peak tire/road coefficient
SLIDING_FRICTION = 0.65  # fully locked rear tires
FRONT_STIFFNESS = 58_000.0  # N/rad, entire axle
REAR_STIFFNESS = 65_000.0
FRONT_BRAKE_SHARE = 0.60
SLIP_REGULARIZATION = 0.8  # m/s, finite rolling-tire stiffness near rest
MAX_SUBSTEP = 0.008  # s


class TireMotion(NamedTuple):
    position: jax.Array
    forward: jax.Array
    speed: jax.Array  # longitudinal velocity at the centre of mass
    steering: jax.Array
    lateral_speed: jax.Array  # lateral velocity at the centre of mass
    yaw_rate: jax.Array


def body_slip_angle(speed, lateral_speed):
    """Signed angle from the nose to the centre-of-mass ground velocity, in radians."""
    return jnp.arctan2(lateral_speed, speed)


def rear_slip_angle(speed, lateral_speed, yaw_rate, params):
    """Signed rear contact velocity angle relative to its rolling line, in radians."""
    cross_speed = lateral_speed - params.rear_axle_offset * yaw_rate
    return jnp.arctan2(cross_speed, jnp.maximum(jnp.abs(speed), 1e-5))


def _rolling_tire_force(along, across, requested_drive, normal_load, stiffness):
    """Wheel-frame forces in newtons, with the lateral force opposing cross slip."""
    peak = FRICTION * normal_load
    drive = jnp.clip(requested_drive, -peak, peak)
    reserve_squared = (peak - jnp.abs(drive)) * (peak + jnp.abs(drive))
    # A positive floor inside sqrt also keeps reverse-mode derivatives finite.
    reserve = jnp.where(
        reserve_squared > 1e-4, jnp.sqrt(jnp.maximum(reserve_squared, 1e-4)), 0.0
    )
    angle = jnp.arctan2(across, jnp.sqrt(along**2 + SLIP_REGULARIZATION**2))
    lateral = -reserve * jnp.tanh(stiffness * angle / jnp.maximum(reserve, 1e-2))
    return drive, lateral


def _left(direction):
    return jnp.stack((-direction[1], direction[0]))


def advance_tire_vehicle(
    position,
    forward,
    speed,
    steering,
    lateral_speed,
    yaw_rate,
    action,
    params,
    handbrake=0.0,
):
    """Integrate translation of the mass centre and independent yaw for one control tick.

    The pedal and steering target are each in [-1, 1]. The rear handbrake is in
    [0, 1]. At full application the rear axle slides with zero wheel rotation.
    The ordinary pedal requests drive torque or applies the service brake to both
    axles. The front drive fraction selects the powertrain. At full handbrake the
    front drive is disconnected while the rear wheels are locked.
    """
    # The integrator's loop carry keeps one floating dtype for every substep,
    # including callers that supply integer initial coordinates or zero rates.
    dtype = jnp.result_type(
        *(
            jnp.asarray(x)
            for x in (position, forward, speed, steering, lateral_speed, yaw_rate)
        ),
        jnp.float32,
    )
    forward = jnp.asarray(forward, dtype=dtype)
    pedal, wheel_target = jnp.clip(jnp.asarray(action, dtype=dtype), -1.0, 1.0)
    handbrake = jnp.clip(jnp.asarray(handbrake, dtype=dtype), 0.0, 1.0)
    service_brake = pedal * speed < 0.0
    braking_force = MASS * params.max_brake * jnp.abs(pedal) * service_brake
    drive_accel = jnp.where(pedal < 0, params.max_reverse_accel, params.max_accel)
    speed_limit = jnp.where(pedal < 0, params.max_reverse_speed, params.max_speed)
    a, b = params.front_axle_offset, params.rear_axle_offset
    front_load = MASS * GRAVITY * b / params.wheelbase
    rear_load = MASS * GRAVITY * a / params.wheelbase
    front_drive_share = getattr(params, "front_drive_share", 0.0)
    n = max(1, ceil(params.step_size / MAX_SUBSTEP))
    dt = params.step_size / n

    def substep(_, state):
        pos, velocity, heading, rate, wheel = state
        long_dir = jnp.stack((jnp.cos(heading), jnp.sin(heading)))
        left_dir = _left(long_dir)
        u, v = velocity @ long_dir, velocity @ left_dir
        # The rack moves during the substep; evaluate tire forces at its midpoint.
        next_wheel = wheel + jnp.clip(
            params.max_steer * wheel_target - wheel,
            -params.max_steer_rate * dt,
            params.max_steer_rate * dt,
        )
        mid_wheel = 0.5 * (wheel + next_wheel)
        c, s = jnp.cos(mid_wheel), jnp.sin(mid_wheel)
        front_along = c * u + s * (v + a * rate)
        front_across = -s * u + c * (v + a * rate)
        rear_across = v - b * rate
        ground_speed_sq = velocity @ velocity
        resistance = params.rolling_resistance + params.drag * ground_speed_sq
        # The governor cuts drive at the limit. External tire forces can still
        # rotate an already moving car through zero longitudinal velocity.
        available_accel = jnp.maximum(
            (speed_limit - jnp.sign(pedal) * u) / dt + resistance, 0.0
        )
        traction = (
            MASS
            * jnp.sign(pedal)
            * jnp.minimum(jnp.abs(pedal) * drive_accel, available_accel)
        )
        traction = jnp.where(service_brake, 0.0, traction)
        # Blend to static braking near rest so the brakes cannot propel the car.
        front_brake = (
            -braking_force * FRONT_BRAKE_SHARE * jnp.clip(front_along / 0.12, -1.0, 1.0)
        )
        rear_brake = (
            -braking_force * (1 - FRONT_BRAKE_SHARE) * jnp.clip(u / 0.12, -1.0, 1.0)
        )
        front_drive = (1 - handbrake) * front_drive_share * traction
        rear_drive = (1 - front_drive_share) * traction
        fx_front, fy_front = _rolling_tire_force(
            front_along, front_across, front_drive + front_brake, front_load, FRONT_STIFFNESS
        )
        fx_rear, fy_rear = _rolling_tire_force(
            u, rear_across, rear_drive + rear_brake, rear_load, REAR_STIFFNESS
        )

        # A locked tire resists its entire contact velocity, in both axes.
        rear_contact_speed = jnp.sqrt(u**2 + rear_across**2 + 0.12**2)
        slide = -SLIDING_FRICTION * rear_load / rear_contact_speed
        fx_rear += handbrake * (slide * u - fx_rear)
        fy_rear += handbrake * (slide * rear_across - fy_rear)
        front_y = s * fx_front + c * fy_front
        force_x = c * fx_front - s * fy_front + fx_rear
        force_y = front_y + fy_rear

        # Integrating the velocity in world axes preserves inertial direction
        # during yaw without adding body-frame Coriolis terms explicitly.
        drag = resistance * velocity / jnp.sqrt(ground_speed_sq + 0.05**2)
        next_velocity = velocity + dt * (
            (force_x * long_dir + force_y * left_dir) / MASS - drag
        )
        next_rate = rate + dt * (a * front_y - b * fy_rear) / YAW_INERTIA
        quiet = (next_velocity @ next_velocity + (b * next_rate) ** 2) < 0.025**2
        parked = quiet & ((pedal == 0) | service_brake | (handbrake >= 1))
        next_velocity = jnp.where(parked, jnp.zeros_like(next_velocity), next_velocity)
        next_rate = jnp.where(parked, 0.0, next_rate)
        return (
            pos + 0.5 * dt * (velocity + next_velocity),
            next_velocity,
            heading + 0.5 * dt * (rate + next_rate),
            next_rate,
            next_wheel,
        )

    initial = (
        jnp.asarray(position, dtype=dtype),
        speed * forward + lateral_speed * _left(forward),
        jnp.arctan2(forward[1], forward[0]),
        jnp.asarray(yaw_rate, dtype=dtype),
        jnp.asarray(steering, dtype=dtype),
    )
    pos, velocity, heading, rate, wheel = jax.lax.fori_loop(0, n, substep, initial)
    direction = jnp.stack((jnp.cos(heading), jnp.sin(heading)))
    return TireMotion(
        pos, direction, velocity @ direction, wheel, velocity @ _left(direction), rate
    )
