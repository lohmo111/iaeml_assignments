"""A continuous-control, low-speed bicycle on the three IAEML street layouts.

Coordinates are Cartesian metres. The action is (longitudinal command, steering
command), both in [-1, 1]. Map construction is outside the simulation loop.
"""

from dataclasses import dataclass, field, replace
from functools import partial
from math import hypot, isfinite, pi
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from env.base import RADIUS, BaseEnv, BaseEnvState
from env.tasks import MAPS
from env.tire_dynamics import advance_tire_vehicle

CELL_SIZE = 3.0
# In the four-car crossing, a regular three-metre lattice leaves no route
# through the row of radius-one discs. Widen the road between the two pairs.
CROSSING_EXTRA_WIDTH = 5.0
GRID_HEIGHT, GRID_WIDTH = 28, 63
MAP_DIAGONAL = hypot(GRID_WIDTH - 1, GRID_HEIGHT - 1)
TRAFFIC_AMPLITUDE = 0.95  # metres on either side of each mover's initial cell
TRAFFIC_FREQUENCY = 0.9  # radians per second
PLANNER_MARGIN = 0.8  # extra body clearance, also covers a diagonal grid edge
START_POSITION_JITTER = 0.5  # per coordinate, in metres


@dataclass(frozen=True)
class RoboTaxiParams:
    max_steps_in_episode: int = 240
    step_size: float = 0.15
    wheelbase: float = 3.2
    max_speed: float = 6.0
    max_accel: float = 3.5
    max_brake: float = 5.0
    rolling_resistance: float = 0.18
    drag: float = 0.035
    max_steer: float = 0.65
    max_steer_rate: float = 2.4
    perception_radius: float = 10.0
    num_ray_sensors: int = 16
    agent_FOV: float = pi
    path_length: int = 96
    map_height_width: tuple[int, int] = (GRID_HEIGHT, GRID_WIDTH)
    rear_axle_offset: float = 1.6  # distance from centre of the body to rear axle
    track_width: float = 1.48
    max_reverse_speed: float = 2.0
    max_reverse_accel: float = 2.0
    vehicle_radius: float = 2.0
    tire_dynamics: ClassVar[bool] = False

    @property
    def front_axle_offset(self):
        return self.wheelbase - self.rear_axle_offset


@dataclass(frozen=True)
class TireTaxiParams(RoboTaxiParams):
    """Rear-biased all-wheel drive on the experimental tire surface."""

    max_speed: float = 11.0
    max_accel: float = 6.0
    front_drive_share: float = 0.40
    tire_dynamics: bool = field(default=True, init=False)

    def legacy_powertrain(self):
        """Reproduce the 6 m/s rear-drive taxi used for the first tire experiment."""
        return replace(self, max_speed=6.0, max_accel=3.5, front_drive_share=0.0)


class RoboTaxiState(BaseEnvState):
    """agent_pos is the body centre. speed is the signed rear-axle speed."""

    speed: jax.Array
    steering: jax.Array
    bounds: jax.Array
    static_mask: jax.Array
    kinematic_mask: jax.Array
    moving_centres: jax.Array
    moving_axes: jax.Array
    traffic_phase: jax.Array
    path_arclength: jax.Array
    route_potential: jax.Array


class TireTaxiState(RoboTaxiState):
    """Body-frame speeds at the centre of mass and yaw rate about the vertical axis."""

    lateral_speed: jax.Array = field(default_factory=lambda: jnp.float32(0))
    yaw_rate: jax.Array = field(default_factory=lambda: jnp.float32(0))


def advance_vehicle(position, forward, speed, steering, action, params):
    """Advance the rear axle. Signed pedal input brakes before changing direction."""
    throttle, steer_command = jnp.clip(action, -1.0, 1.0)
    dt = params.step_size
    direction = jnp.where(speed == 0, jnp.sign(throttle), jnp.sign(speed))
    pedal_along_motion = direction * throttle
    drive_accel = jnp.where(direction < 0, params.max_reverse_accel, params.max_accel)
    accel_limit = jnp.where(pedal_along_motion < 0, params.max_brake, drive_accel)
    pedal_accel = accel_limit * pedal_along_motion
    resistance = params.rolling_resistance + params.drag * speed**2
    magnitude = jnp.maximum(jnp.abs(speed) + dt * (pedal_accel - resistance), 0.0)
    next_speed = jnp.clip(direction * magnitude, -params.max_reverse_speed, params.max_speed)
    slew_limit = params.max_steer_rate * dt
    next_steering = steering + jnp.clip(
        steer_command * params.max_steer - steering, -slew_limit, slew_limit
    )

    distance = dt * (speed + next_speed) * 0.5
    yaw_change = distance * jnp.tan(0.5 * (steering + next_steering)) / params.wheelbase
    left = jnp.stack((-forward[1], forward[0]))
    half_yaw = 0.5 * yaw_change
    middle = jnp.cos(half_yaw) * forward + jnp.sin(half_yaw) * left
    chord = distance * jnp.sinc(yaw_change / (2.0 * jnp.pi))
    next_position = position + chord * middle
    next_forward = jnp.cos(yaw_change) * forward + jnp.sin(yaw_change) * left
    return next_position, next_forward, next_speed, next_steering


def _advance_car(state, action, params):
    if params.tire_dynamics:
        action = jnp.asarray(action)
        if action.shape not in ((2,), (3,)):
            raise ValueError("expected (pedal, steering) with an optional rear handbrake")
        handbrake = action[2] if action.shape == (3,) else 0.0
        motion = advance_tire_vehicle(
            state.agent_pos,
            state.agent_forward_dir,
            state.speed,
            state.steering,
            state.lateral_speed,
            state.yaw_rate,
            action[:2],
            params,
            handbrake=handbrake,
        )
        return replace(
            state,
            agent_pos=motion.position,
            agent_forward_dir=motion.forward,
            speed=motion.speed,
            steering=motion.steering,
            lateral_speed=motion.lateral_speed,
            yaw_rate=motion.yaw_rate,
        )

    rear_displacement, forward, speed, steering = advance_vehicle(
        jnp.zeros_like(state.agent_pos), state.agent_forward_dir, state.speed, state.steering,
        action, params,
    )
    # Body centre equals rear axle position plus the fixed offset along the heading.
    position = state.agent_pos + (
        rear_displacement + params.rear_axle_offset * (forward - state.agent_forward_dir)
    )
    return replace(
        state, agent_pos=position, agent_forward_dir=forward, speed=speed, steering=steering
    )


def _layout(map_id):
    """Place the course street layouts in metres and keep their boundary walls fixed."""
    if map_id not in range(len(MAPS)):
        raise ValueError(f"map_id must be in [0, {len(MAPS) - 1}]")
    rows = MAPS[map_id]
    height, width = len(rows), len(rows[0])
    crossing_column = next((row.index("hhhh") + 2 for row in rows if "hhhh" in row), width)

    def x_world(column):
        x = CELL_SIZE * column
        if column >= crossing_column:
            x += CROSSING_EXTRA_WIDTH
        # The two vertical lanes follow the three-car junction on maps 0 and 1.
        # Leave room for a four-metre taxi between the full traffic envelopes.
        if map_id in (0, 1) and column in (10, 12):
            x += 2.0
        return x

    # Two layouts have a solid second row. Its inside edge is the upper wall.
    first_inside = 2 if all(c == "#" for c in rows[1]) else 1
    bounds = (x_world(width - 1), CELL_SIZE * (height - first_inside))
    statics, movers, axes = [], [], []
    for row in range(first_inside, height - 1):
        for col in range(1, width - 1):
            pos = (x_world(col), CELL_SIZE * (height - 1 - row))
            cell = rows[row][col]
            if cell == "#":
                statics.append(pos)
            elif cell in ("h", "v"):
                movers.append(pos)
                axes.append((1, 0) if cell == "h" else (0, 1))
            elif cell == "S":
                # The third start is just one course cell above a parked obstacle.
                # The extra metre keeps its whole randomized start area clear.
                start = (pos[0], pos[1] + 1.0) if map_id == 2 else pos
            elif cell == "G":
                goal = pos
    return start, goal, bounds, statics, movers, axes


def _padded(points, count, fill):
    points_array = np.full((count, 2), fill, dtype=np.float32)
    points_array[: len(points)] = points
    return jnp.asarray(points_array), jnp.arange(count) < len(points)


@partial(jax.jit, static_argnames=("length",))
def _plan(start, goal, bounds, statics, static_mask, anchors, axes, moving_mask, length, vehicle_radius):
    """Solve a clearance-weighted shortest path on the fixed 1 m grid with JAX."""
    height, width = GRID_HEIGHT, GRID_WIDTH
    y, x = jnp.indices((height, width))
    cells = jnp.stack((x.ravel(), y.ravel()), axis=1)
    delta = cells[:, None, :] - statics
    static_gap = jnp.min(jnp.where(static_mask, jnp.linalg.norm(delta, axis=-1), jnp.inf), axis=1)
    wall_gap = jnp.min(jnp.minimum(cells, bounds - cells), axis=1)
    contact_distance = vehicle_radius + RADIUS
    clearance = jnp.minimum(static_gap - contact_distance, wall_gap - vehicle_radius)
    legal = clearance >= PLANNER_MARGIN

    # A moving vehicle can occupy a whole line segment at any traffic phase.
    relative = cells[:, None, :] - anchors
    along = jnp.clip(jnp.sum(relative * axes, axis=-1), -TRAFFIC_AMPLITUDE, TRAFFIC_AMPLITUDE)
    separation = jnp.linalg.norm(relative - along[..., None] * axes, axis=-1)
    traffic_gap = jnp.min(jnp.where(moving_mask, separation, jnp.inf), axis=1) - contact_distance
    legal &= traffic_gap > 0.0
    density = 1.0 + 0.40 * jax.nn.relu(2.0 - clearance) ** 2
    density += 0.85 * jax.nn.relu(2.0 - traffic_gap) ** 2

    moves = jnp.array(((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)))
    neighbours = cells[:, None, :] + moves
    inside = jnp.all((neighbours >= 0) & (neighbours < jnp.array([width, height])), axis=-1)
    indices = jnp.clip(neighbours[..., 1] * width + neighbours[..., 0], 0, width * height - 1)
    # The vertices already clear each traffic track. Also check both ends of
    # the track against the edge interior, so a diagonal cannot clip a disc.
    # A crossing of the centre lines would already put a grid vertex within
    # half a diagonal (0.71 m) of the track, closer than the obstacle radius.
    extent = TRAFFIC_AMPLITUDE * axes
    track_ends = jnp.concatenate((anchors - extent, anchors + extent))
    relative_ends = cells[:, None, None, :] - track_ends
    centre_distances = _closest_swept_distance(relative_ends, relative_ends + moves[None, :, None])
    active_ends = jnp.concatenate((moving_mask, moving_mask))
    clear_edge = jnp.all((centre_distances > contact_distance) | ~active_ends, axis=-1)
    cost = 0.5 * (density[:, None] + density[indices]) * jnp.linalg.norm(moves, axis=-1)
    cost = jnp.where(inside & legal[:, None] & legal[indices] & clear_edge, cost, jnp.inf)
    goal_cell = goal[1].astype(int) * width + goal[0].astype(int)
    start_cell = start[1].astype(int) * width + start[0].astype(int)
    value = jnp.full((height * width,), jnp.inf).at[goal_cell].set(0.0)

    def relax(_, previous):
        return jnp.minimum(previous, jnp.min(cost + previous[indices], axis=1))

    value = jax.lax.fori_loop(0, length, relax, value)

    def follow(index, _):
        best = jnp.argmin(cost[index] + value[indices[index]])
        following = jnp.where(index == goal_cell, index, indices[index, best])
        return following, cells[following]

    last, tail = jax.lax.scan(follow, start_cell, length=length - 1)
    route = jnp.concatenate((start[None, :], tail.astype(jnp.float32)))
    return route, jnp.isfinite(value[start_cell]) & (last == goal_cell)


def _route_cue(position, path, arclength):
    """Project onto the reference polyline and aim several grid edges ahead."""
    edges = path[1:] - path[:-1]
    relative = position - path[:-1]
    sq_lengths = jnp.sum(edges * edges, axis=1)
    fraction = jnp.clip(jnp.sum(relative * edges, axis=1) / jnp.maximum(sq_lengths, 1e-8), 0, 1)
    offset = relative - fraction[:, None] * edges
    sq_error = jnp.sum(offset * offset, axis=1)
    index = jnp.argmin(sq_error)
    progress = arclength[index] + fraction[index] * (arclength[index + 1] - arclength[index])
    potential = progress - 0.5 * jnp.sqrt(sq_error[index])
    target = path[jnp.minimum(index + 4, path.shape[0] - 1)]
    return target, potential


def _traffic(anchors, axes, phase, seconds):
    # Cars in the same lane share a phase, preserving their original spacing.
    angle = axes @ phase + TRAFFIC_FREQUENCY * seconds
    offset = TRAFFIC_AMPLITUDE * jnp.sin(angle)
    rate = TRAFFIC_AMPLITUDE * TRAFFIC_FREQUENCY * jnp.cos(angle)
    return anchors + axes * offset[:, None], axes * rate[:, None]


def ray_angles(params):
    """Counterclockwise lidar bearings relative to the vehicle's forward vector."""
    angles = (2.0 * jnp.pi / params.num_ray_sensors) * jnp.arange(params.num_ray_sensors)
    if params.agent_FOV < pi:
        # Keep ray zero forward, and place half the remaining fan on each side.
        angles = jnp.where(angles < jnp.pi, angles, angles - 2.0 * jnp.pi)
        angles = angles * (params.agent_FOV / pi)
    return angles


def _ray_ranges(state, params):
    angles = ray_angles(params)
    forward = state.agent_forward_dir
    left = jnp.stack((-forward[1], forward[0]))
    rays = jnp.cos(angles)[:, None] * forward + jnp.sin(angles)[:, None] * left
    centres = jnp.concatenate((state.static_obstacles, state.kinematic_obstacles))
    active = jnp.concatenate((state.static_mask, state.kinematic_mask))
    relative = centres - state.agent_pos
    projection = rays @ relative.T
    discriminant = RADIUS**2 - (jnp.sum(relative**2, axis=1) - projection**2)
    # In reverse mode even a masked sqrt(0) can produce 0 * infinity.
    crosses = discriminant > 0
    safe_discriminant = jnp.where(crosses, discriminant, 1.0)
    root = jnp.where(crosses, jnp.sqrt(safe_discriminant), 0.0)
    first, second = projection - root, projection + root
    circle_hit = jnp.where(first >= 0, first, second)
    circle_hit = jnp.where(active & (discriminant >= 0) & (circle_hit >= 0), circle_hit, jnp.inf)
    wall_delta = jnp.where(rays >= 0, state.bounds - state.agent_pos, -state.agent_pos)
    toward_wall = jnp.abs(rays) > 1e-7
    safe_direction = jnp.where(toward_wall, rays, 1.0)
    wall_hit = jnp.where(toward_wall, wall_delta / safe_direction, jnp.inf)
    wall_hit = jnp.where(wall_hit >= 0, wall_hit, jnp.inf)
    nearest = jnp.minimum(jnp.min(circle_hit, axis=1), jnp.min(wall_hit, axis=1))
    return jnp.minimum(nearest / params.perception_radius, 1.0)


def _observation(state, params, target):
    relative = jnp.stack((target - state.agent_pos, state.goal_pos - state.agent_pos))
    lengths = jnp.linalg.norm(relative, axis=1)
    directions = relative / jnp.maximum(lengths[:, None], 1e-7)
    forward = state.agent_forward_dir
    left = jnp.stack((-forward[1], forward[0]))
    local = directions @ jnp.stack((forward, left), axis=1)
    scalars = jnp.stack(
        (
            jnp.minimum(lengths[1] / MAP_DIAGONAL, 1.0),
            state.speed / params.max_speed,
            state.steering / params.max_steer,
            jnp.minimum(lengths[0] / params.perception_radius, 1.0),
        )
    )
    return jnp.concatenate((local.ravel(), scalars, _ray_ranges(state, params)))


def _closest_swept_distance(start_relative, end_relative):
    """Closest centre separation for two centres linearly swept over this step."""
    delta = end_relative - start_relative
    denom = jnp.sum(delta * delta, axis=-1)
    t = jnp.clip(-jnp.sum(start_relative * delta, axis=-1) / jnp.maximum(denom, 1e-10), 0, 1)
    closest = start_relative + t[..., None] * delta
    return jnp.linalg.norm(closest, axis=-1)


def _required_argument(name, value, alias):
    """Accept the course keyword or the spelling used by earlier robo-taxi callers."""
    if value is None:
        if alias is None:
            raise TypeError(f"missing required argument {name!r}")
        return alias
    if alias is not None:
        raise TypeError(f"multiple values for argument {name!r}")
    return value


class RoboTaxiEnv(BaseEnv):
    """Vectorizable episode API. Every map shares the same array shapes."""

    @staticmethod
    def init_params(
        key,
        map_id=0,
        max_steps=240,
        path_length=96,
        discretization_scale=1,
        perception_radius=10.0,
        num_ray_sensors=16,
        fov=pi,
        fps=None,
        tire_dynamics=False,
    ):
        """Build the map and route once. Use reset(key, params, template) per episode."""
        del key  # Map templates are deterministic; episode variation belongs in reset.
        if max_steps < 1 or path_length < 2:
            raise ValueError("max_steps must be positive and path_length must be at least two")
        if discretization_scale != 1:
            raise ValueError("the navigation grid uses one sample per metre")
        if (
            not isfinite(perception_radius)
            or perception_radius <= 0
            or int(num_ray_sensors) != num_ray_sensors
            or num_ray_sensors < 1
        ):
            raise ValueError(
                "perception_radius must be positive and num_ray_sensors a positive integer"
            )
        if not isfinite(fov) or not 0 < fov <= pi:
            raise ValueError("fov is a half angle in radians in the interval (0, pi]")
        if fps is not None and (not isfinite(fps) or fps <= 0):
            raise ValueError("fps must be positive")
        params_type = TireTaxiParams if tire_dynamics else RoboTaxiParams
        params = params_type(
            max_steps_in_episode=max_steps,
            path_length=path_length,
            step_size=0.15 if fps is None else 1.0 / fps,
            num_ray_sensors=int(num_ray_sensors),
            perception_radius=float(perception_radius),
            agent_FOV=float(fov),
        )
        start, goal, bounds, statics, movers, axes = _layout(map_id)
        # The reset position is uniform in a square. Each obstacle may occupy
        # its entire axis-aligned track even before the first simulated step.
        wall_gap = np.min(np.minimum(start, np.subtract(bounds, start))) - START_POSITION_JITTER
        centres = np.asarray(statics + movers)
        extents = np.concatenate((np.zeros((len(statics), 2)), TRAFFIC_AMPLITUDE * np.abs(axes)))
        gaps = np.maximum(np.abs(centres - start) - extents - START_POSITION_JITTER, 0.0)
        minimum_separation = np.min(np.linalg.norm(gaps, axis=1))
        if wall_gap <= params.vehicle_radius or minimum_separation <= params.vehicle_radius + RADIUS:
            raise ValueError(f"starting area on map {map_id} touches a wall or obstacle")
        start, goal, bounds = (jnp.asarray(v, jnp.float32) for v in (start, goal, bounds))
        # The largest course map has 24 interior static objects and seven movers.
        static, static_mask = _padded(statics, 32, -1000)
        anchors, moving_mask = _padded(movers, 7, -1000)
        axes, _ = _padded(axes, 7, 0)
        path, reached = _plan(
            start,
            goal,
            bounds,
            static,
            static_mask,
            anchors,
            axes,
            moving_mask,
            path_length,
            params.vehicle_radius,
        )
        if not bool(reached):
            raise ValueError(
                f"no complete grid route on map {map_id} with path_length={path_length}"
            )
        arclength = jnp.concatenate(
            (jnp.zeros(1), jnp.cumsum(jnp.linalg.norm(jnp.diff(path, axis=0), axis=1)))
        )
        target, potential = _route_cue(start, path, arclength)
        forward = (target - start) / jnp.linalg.norm(target - start)
        phase = jnp.zeros(2, jnp.float32)
        moving, velocities = _traffic(anchors, axes, phase, 0.0)
        state_type = TireTaxiState if tire_dynamics else RoboTaxiState
        state = state_type(
            time=jnp.array(0, jnp.int32),
            goal_pos=goal,
            agent_pos=start,
            agent_forward_dir=forward,
            static_obstacles=static,
            kinematic_obstacles=moving,
            kinematic_obst_velocities=velocities,
            path_array=path,
            speed=jnp.array(0.0),
            steering=jnp.array(0.0),
            bounds=bounds,
            static_mask=static_mask,
            kinematic_mask=moving_mask,
            moving_centres=anchors,
            moving_axes=axes,
            traffic_phase=phase,
            path_arclength=arclength,
            route_potential=potential,
        )
        return params, state

    @staticmethod
    @partial(jax.jit, static_argnames=("params",))
    def reset_state(key, params, template):
        """Sample a nearby start, route-relative heading and two traffic phases."""
        samples = jax.random.uniform(key, (5,), minval=-1.0, maxval=1.0)
        position = template.path_array[0] + START_POSITION_JITTER * samples[:2]
        target, potential = _route_cue(position, template.path_array, template.path_arclength)
        aim = target - position
        yaw = jnp.arctan2(aim[1], aim[0]) + 0.40 * samples[2]
        phase = jnp.pi * samples[3:]
        moving, velocity = _traffic(template.moving_centres, template.moving_axes, phase, 0.0)
        if params.tire_dynamics:
            template = replace(template, lateral_speed=jnp.float32(0), yaw_rate=jnp.float32(0))
        return replace(
            template,
            time=jnp.array(0, jnp.int32),
            agent_pos=position,
            agent_forward_dir=jnp.stack((jnp.cos(yaw), jnp.sin(yaw))),
            speed=jnp.array(0.0),
            steering=jnp.array(0.0),
            route_potential=potential,
            traffic_phase=phase,
            kinematic_obstacles=moving,
            kinematic_obst_velocities=velocity,
        )

    @staticmethod
    @partial(jax.jit, static_argnames=("env_params", "params"))
    def reset(key, env_params=None, init_state=None, *, params=None, template=None):
        params = _required_argument("env_params", env_params, params)
        template = _required_argument("init_state", init_state, template)
        state = RoboTaxiEnv.reset_state(key, params, template)
        return RoboTaxiEnv.get_observation(state, params), state

    @staticmethod
    @partial(jax.jit, static_argnames=("env_params", "params"))
    def get_observation(env_state=None, env_params=None, *, state=None, params=None):
        """Return local target/goal bearings, four scalars, then normalized lidar.

        A bearing is (forward, left). Scalars are goal distance, speed, steer
        angle and waypoint distance, divided by their respective scales.
        Ray zero faces forward; increasing ray indices rotate counterclockwise.
        """
        state = _required_argument("env_state", env_state, state)
        params = _required_argument("env_params", env_params, params)
        target, _ = _route_cue(state.agent_pos, state.path_array, state.path_arclength)
        return _observation(state, params, target)

    @staticmethod
    @partial(jax.jit, static_argnames=("env_params", "params"))
    def step(key, env_state=None, action=None, env_params=None, *, state=None, params=None):
        """Advance one transition. A collision takes precedence over goal contact.

        The caller resets on done. A pure time-limit truncation retains the last
        state and observation so a value estimate can bootstrap from them.
        """
        del key  # Conditional on the episode's initial phase, dynamics are deterministic.
        state = _required_argument("env_state", env_state, state)
        params = _required_argument("env_params", env_params, params)
        if action is None:
            raise TypeError("missing required argument 'action'")
        moved = _advance_car(state, action, params)
        position = moved.agent_pos
        time = state.time + 1
        moving, velocity = _traffic(
            state.moving_centres,
            state.moving_axes,
            state.traffic_phase,
            time * params.step_size,
        )
        previous_obstacles = jnp.concatenate((state.static_obstacles, state.kinematic_obstacles))
        obstacles = jnp.concatenate((state.static_obstacles, moving))
        active = jnp.concatenate((state.static_mask, state.kinematic_mask))
        distances = _closest_swept_distance(
            state.agent_pos - previous_obstacles, position - obstacles
        )
        contact_distance = params.vehicle_radius + RADIUS
        obstacle_clearance = jnp.min(jnp.where(active, distances, jnp.inf)) - contact_distance
        positions = jnp.stack((state.agent_pos, position))
        wall_clearance = (
            jnp.min(jnp.minimum(positions, state.bounds - positions)) - params.vehicle_radius
        )
        clearance = jnp.minimum(obstacle_clearance, wall_clearance)
        collision = clearance <= 0
        goal_distance = _closest_swept_distance(
            state.agent_pos - state.goal_pos, position - state.goal_pos
        )
        success = (goal_distance <= contact_distance) & ~collision
        truncated = (time >= params.max_steps_in_episode) & ~(success | collision)
        done = success | collision | truncated

        target, potential = _route_cue(position, state.path_array, state.path_arclength)
        # Potential differences reward following a detour before the goal is visible.
        reward = 0.6 * (potential - state.route_potential) - 0.02
        reward -= 0.08 * jnp.clip(1.0 - clearance / 0.8, 0.0, 1.0)
        reward -= 0.005 * jnp.abs(moved.steering - state.steering) / params.max_steer
        reward += 15.0 * success - 12.0 * collision
        following = replace(
            moved,
            time=time,
            kinematic_obstacles=moving,
            kinematic_obst_velocities=velocity,
            route_potential=potential,
        )
        info = {
            "time": time,
            "success": success,
            "collision": collision,
            "truncated": truncated,
            "clearance": clearance,
        }
        return _observation(following, params, target), following, reward, done, info
