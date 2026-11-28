"""A continuous-control, low-speed bicycle on the three IAEML street layouts.

Coordinates are Cartesian metres. The action is (longitudinal command, steering
command), both in [-1, 1]. Map construction is outside the simulation loop.
"""

from dataclasses import dataclass, replace
from functools import partial
from math import hypot, isfinite, pi

import jax
import jax.numpy as jnp
import numpy as np

from env.base import RADIUS, BaseEnv, BaseEnvState
from env.tasks import MAPS

CELL_SIZE = 3.0
# In the four-car crossing, a regular three-metre lattice leaves no route
# through the row of radius-one discs. Widen the road between the two pairs.
CROSSING_EXTRA_WIDTH = 5.0
GRID_HEIGHT, GRID_WIDTH = 28, 63
MAP_DIAGONAL = hypot(GRID_WIDTH - 1, GRID_HEIGHT - 1)
TRAFFIC_AMPLITUDE = 0.95  # metres on either side of each mover's initial cell
TRAFFIC_FREQUENCY = 0.9  # radians per second
PLANNER_MARGIN = 0.8  # extra body clearance, also covers a diagonal grid edge


@dataclass(frozen=True)
class RoboTaxiParams:
    max_steps_in_episode: int = 240
    step_size: float = 0.15
    wheelbase: float = 1.6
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


class RoboTaxiState(BaseEnvState):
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


def advance_vehicle(position, forward, speed, steering, action, params):
    """Integrate the rear-axle bicycle over one step using midpoint controls."""
    throttle, steer_command = jnp.clip(action, -1.0, 1.0)
    dt = params.step_size
    wheel_accel = jnp.where(throttle >= 0, params.max_accel, params.max_brake) * throttle
    resistance = params.rolling_resistance + params.drag * speed**2
    next_speed = jnp.clip(speed + dt * (wheel_accel - resistance), 0.0, params.max_speed)
    slew_limit = params.max_steer_rate * dt
    next_steering = steering + jnp.clip(
        steer_command * params.max_steer - steering, -slew_limit, slew_limit
    )

    distance = dt * (speed + next_speed) * 0.5
    yaw_change = distance * jnp.tan(0.5 * (steering + next_steering)) / params.wheelbase
    yaw = jnp.arctan2(forward[1], forward[0])
    middle = yaw + 0.5 * yaw_change
    chord = distance * jnp.sinc(yaw_change / (2.0 * jnp.pi))
    next_position = position + chord * jnp.stack((jnp.cos(middle), jnp.sin(middle)))
    next_yaw = yaw + yaw_change
    next_forward = jnp.stack((jnp.cos(next_yaw), jnp.sin(next_yaw)))
    return next_position, next_forward, next_speed, next_steering


def _layout(map_id):
    """Use course cell centres for all interior objects and walls for the rim."""
    if map_id not in range(len(MAPS)):
        raise ValueError(f"map_id must be in [0, {len(MAPS) - 1}]")
    rows = MAPS[map_id]
    height, width = len(rows), len(rows[0])
    crossing_column = next((row.index("hhhh") + 2 for row in rows if "hhhh" in row), width)

    def x_world(column):
        return CELL_SIZE * column + (CROSSING_EXTRA_WIDTH if column >= crossing_column else 0.0)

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
                start = pos
            elif cell == "G":
                goal = pos
    return start, goal, bounds, statics, movers, axes


def _padded(points, count, fill):
    points_array = np.full((count, 2), fill, dtype=np.float32)
    points_array[: len(points)] = points
    return jnp.asarray(points_array), jnp.arange(count) < len(points)


@partial(jax.jit, static_argnames=("length",))
def _plan(start, goal, bounds, statics, static_mask, anchors, axes, moving_mask, length):
    """Solve a clearance-weighted shortest path on the fixed 1 m grid with JAX."""
    height, width = GRID_HEIGHT, GRID_WIDTH
    y, x = jnp.indices((height, width))
    cells = jnp.stack((x.ravel(), y.ravel()), axis=1)
    delta = cells[:, None, :] - statics
    static_gap = jnp.min(jnp.where(static_mask, jnp.linalg.norm(delta, axis=-1), jnp.inf), axis=1)
    wall_gap = jnp.min(jnp.minimum(cells, bounds - cells), axis=1)
    clearance = jnp.minimum(static_gap - 2 * RADIUS, wall_gap - RADIUS)
    legal = clearance >= PLANNER_MARGIN

    # A moving vehicle can occupy a whole line segment. Treat its envelope as
    # a soft cost so traffic cannot turn a connected map into a dead end.
    relative = cells[:, None, :] - anchors
    along = jnp.clip(jnp.sum(relative * axes, axis=-1), -TRAFFIC_AMPLITUDE, TRAFFIC_AMPLITUDE)
    separation = jnp.linalg.norm(relative - along[..., None] * axes, axis=-1)
    traffic_gap = jnp.min(jnp.where(moving_mask, separation, jnp.inf), axis=1) - 2 * RADIUS
    density = 1.0 + 0.40 * jax.nn.relu(2.0 - clearance) ** 2
    density += 0.85 * jax.nn.relu(2.0 - traffic_gap) ** 2

    moves = jnp.array(((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)))
    neighbours = cells[:, None, :] + moves
    inside = jnp.all((neighbours >= 0) & (neighbours < jnp.array([width, height])), axis=-1)
    indices = jnp.clip(neighbours[..., 1] * width + neighbours[..., 0], 0, width * height - 1)
    cost = 0.5 * (density[:, None] + density[indices]) * jnp.linalg.norm(moves, axis=-1)
    cost = jnp.where(inside & legal[:, None] & legal[indices], cost, jnp.inf)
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
    root = jnp.sqrt(jnp.maximum(discriminant, 0))
    first, second = projection - root, projection + root
    circle_hit = jnp.where(first >= 0, first, second)
    circle_hit = jnp.where(active & (discriminant >= 0) & (circle_hit >= 0), circle_hit, jnp.inf)
    wall_delta = jnp.where(rays >= 0, state.bounds - state.agent_pos, -state.agent_pos)
    wall_hit = jnp.where(jnp.abs(rays) > 1e-7, wall_delta / rays, jnp.inf)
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
        params = RoboTaxiParams(
            max_steps_in_episode=max_steps,
            path_length=path_length,
            step_size=0.15 if fps is None else 1.0 / fps,
            num_ray_sensors=int(num_ray_sensors),
            perception_radius=float(perception_radius),
            agent_FOV=float(fov),
        )
        start, goal, bounds, statics, movers, axes = _layout(map_id)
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
        state = RoboTaxiState(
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
        del params
        samples = jax.random.uniform(key, (5,), minval=-1.0, maxval=1.0)
        position = template.path_array[0] + 0.50 * samples[:2]
        target, potential = _route_cue(position, template.path_array, template.path_arclength)
        aim = target - position
        yaw = jnp.arctan2(aim[1], aim[0]) + 0.40 * samples[2]
        phase = jnp.pi * samples[3:]
        moving, velocity = _traffic(template.moving_centres, template.moving_axes, phase, 0.0)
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
    @partial(jax.jit, static_argnames=("params",))
    def reset(key, params, template):
        state = RoboTaxiEnv.reset_state(key, params, template)
        return RoboTaxiEnv.get_observation(state, params), state

    @staticmethod
    @partial(jax.jit, static_argnames=("params",))
    def get_observation(state, params):
        """Return local target/goal bearings, four scalars, then normalized lidar.

        A bearing is (forward, left). Scalars are goal distance, speed, steer
        angle and waypoint distance, divided by their respective scales.
        Ray zero faces forward; increasing ray indices rotate counterclockwise.
        """
        target, _ = _route_cue(state.agent_pos, state.path_array, state.path_arclength)
        return _observation(state, params, target)

    @staticmethod
    @partial(jax.jit, static_argnames=("params",))
    def step(key, state, action, params):
        """Advance one transition. A collision takes precedence over goal contact.

        The caller resets on done. A pure time-limit truncation retains the last
        state and observation so a value estimate can bootstrap from them.
        """
        del key  # Conditional on the episode's initial phase, dynamics are deterministic.
        position, forward, speed, steering = advance_vehicle(
            state.agent_pos,
            state.agent_forward_dir,
            state.speed,
            state.steering,
            action,
            params,
        )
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
        obstacle_clearance = jnp.min(jnp.where(active, distances, jnp.inf)) - 2 * RADIUS
        positions = jnp.stack((state.agent_pos, position))
        wall_clearance = jnp.min(jnp.minimum(positions, state.bounds - positions)) - RADIUS
        clearance = jnp.minimum(obstacle_clearance, wall_clearance)
        collision = clearance <= 0
        goal_distance = _closest_swept_distance(
            state.agent_pos - state.goal_pos, position - state.goal_pos
        )
        success = (goal_distance <= 2 * RADIUS) & ~collision
        truncated = (time >= params.max_steps_in_episode) & ~(success | collision)
        done = success | collision | truncated

        target, potential = _route_cue(position, state.path_array, state.path_arclength)
        # Potential differences reward following a detour before the goal is visible.
        reward = 0.6 * (potential - state.route_potential) - 0.02
        reward -= 0.08 * jnp.clip(1.0 - clearance / 0.8, 0.0, 1.0)
        reward -= 0.005 * jnp.abs(steering - state.steering) / params.max_steer
        reward += 15.0 * success - 12.0 * collision
        following = replace(
            state,
            time=time,
            agent_pos=position,
            agent_forward_dir=forward,
            speed=speed,
            steering=steering,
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
