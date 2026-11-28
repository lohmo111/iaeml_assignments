"""Record real, headless episodes as an H.264 MP4 at simulation speed."""

import argparse
import math
from dataclasses import replace
from functools import lru_cache
from itertools import pairwise
from operator import itemgetter
from pathlib import Path

import imageio_ffmpeg
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from env.robotaxi import RoboTaxiEnv, TireTaxiState, ray_angles
from env.tire_dynamics import body_slip_angle, rear_slip_angle
from evaluate import (
    CHECKPOINT,
    MAP_IDS,
    POLICIES,
    TEST_SEED,
    get_policy,
    make_episode,
    outcome_name,
)
from utils.vehicle_drawing import PAINT, draw_taxi, fitted_taxi_scale

FRAME_SIZE = (1120, 592)
BACK = "#111c28"
SURFACE = "#192937"
GRID = "#243b4c"
EDGE = "#47606d"
TEXT = "#f4f7f5"
MUTED = "#b4c6cc"
RAY = "#3d6271"
ROUTE = "#7299b8"
STATIC = "#70838e"
MOVING = "#f09a63"
GOAL = "#8ce2a4"
TAXI = PAINT
COLLISION = "#ff9d91"
VELOCITY = "#ffdc73"
MAP_CROP = (24, 110, 820, 509)


@lru_cache(maxsize=16)
def font(size, bold=False):
    windows_font = "segoeuib.ttf" if bold else "segoeui.ttf"
    dejavu_font = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for face in (dejavu_font, Path("C:/Windows/Fonts") / windows_font):
        try:
            return ImageFont.truetype(str(face), size=size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def signed_control(draw, x, y, width, title, value):
    """Plot a normalized action with a fixed zero at the bar's center."""
    value = float(np.clip(value, -1.0, 1.0))
    draw.text((x, y), title, fill=MUTED, font=font(15))
    draw.text((x + width, y), f"{value:+.2f}", fill=TEXT, font=font(16, True), anchor="ra")
    middle = x + width / 2
    tip = middle + value * width / 2
    draw.rounded_rectangle((x, y + 29, x + width, y + 35), radius=3, fill=GRID)
    if abs(value) > 0.005:
        draw.rounded_rectangle(
            (min(middle, tip), y + 29, max(middle, tip), y + 35), radius=3, fill=TAXI
        )
    draw.line((middle, y + 26, middle, y + 38), fill=MUTED, width=1)


def velocity_arrow(draw, start, end):
    start, end = np.asarray(start), np.asarray(end)
    direction = end - start
    length = float(np.linalg.norm(direction))
    if length < 4:
        return
    unit = direction / length
    normal = np.array([-unit[1], unit[0]])
    head = min(7.0, length * 0.45)
    base = end - head * unit
    draw.line((tuple(start), tuple(end)), fill=VELOCITY, width=2)
    draw.polygon(
        [tuple(end), tuple(base + 0.5 * head * normal), tuple(base - 0.5 * head * normal)],
        fill=VELOCITY,
    )


def format_body_angle(longitudinal, lateral):
    """Signed angle from the nose to the ground velocity at the centre of mass."""
    if math.hypot(longitudinal, lateral) < 1e-3:
        return "—"
    beta = math.degrees(float(body_slip_angle(longitudinal, lateral)))
    return f"{beta:+z.1f}°"


@lru_cache(maxsize=16)
def _display_bearings(params):
    return np.asarray(ray_angles(params))


def interpolate_motion(previous_state, next_state, previous_observation, next_observation, t):
    """Interpolate display values between two physics ticks, following the shorter yaw arc."""
    if t <= 0:
        return previous_state, previous_observation
    if t >= 1:
        return next_state, next_observation

    def blend(a, b):
        a = np.asarray(a)
        return a + t * (np.asarray(b) - a)

    before = np.asarray(previous_state.agent_forward_dir)
    after = np.asarray(next_state.agent_forward_dir)
    turn = math.atan2(before[0] * after[1] - before[1] * after[0], before @ after)
    yaw = math.atan2(before[1], before[0]) + t * turn
    slip_values = {}
    if isinstance(previous_state, TireTaxiState):
        slip_values = {
            "lateral_speed": blend(previous_state.lateral_speed, next_state.lateral_speed),
            "yaw_rate": blend(previous_state.yaw_rate, next_state.yaw_rate),
        }
    state = replace(
        previous_state,
        time=blend(previous_state.time, next_state.time),
        agent_pos=blend(previous_state.agent_pos, next_state.agent_pos),
        agent_forward_dir=np.array([math.cos(yaw), math.sin(yaw)]),
        steering=blend(previous_state.steering, next_state.steering),
        speed=blend(previous_state.speed, next_state.speed),
        kinematic_obstacles=blend(previous_state.kinematic_obstacles, next_state.kinematic_obstacles),
        **slip_values,
    )
    return state, blend(previous_observation, next_observation)


def draw_city_map(image, params, state, observation, trail):
    """Draw this physical state at the standard street scale inside MAP_CROP."""
    draw = ImageDraw.Draw(image)
    width, height = np.asarray(state.bounds, dtype=float)
    scale = min(735 / width, 350 / height)
    x0 = 47 + (757 - width * scale) / 2
    y0 = 120 + (355 + height * scale) / 2

    def xy(pos):
        return x0 + pos[0] * scale, y0 - pos[1] * scale

    def circle(pos, radius, fill=None, outline=None, line_width=1):
        x, y = xy(pos)
        r = radius * scale
        draw.ellipse((x - r, y - r, x + r, y + r), fill=fill, outline=outline, width=line_width)

    left, top = xy((0, height))
    right, bottom = xy((width, 0))
    draw.rectangle((left, top, right, bottom), fill=SURFACE, outline=EDGE, width=2)
    for x in range(5, math.ceil(width), 5):
        u, _ = xy((x, 0))
        draw.line((u, top + 2, u, bottom - 2), fill=GRID)
    for y in range(5, math.ceil(height), 5):
        _, v = xy((0, y))
        draw.line((left + 2, v, right - 2, v), fill=GRID)
    for x in range(0, math.floor(width) + 1, 10):
        draw.text((xy((x, 0))[0], bottom + 6), str(x), font=font(11), fill=MUTED, anchor="ma")
    for y in range(0, math.floor(height) + 1, 10):
        draw.text((left - 7, xy((0, y))[1]), str(y), font=font(11), fill=MUTED, anchor="rm")
    draw.text((right + 2, bottom + 6), "m", font=font(11), fill=MUTED, anchor="ra")

    # Dashed line is the global navigation route. Solid cyan shows the measured motion.
    path = np.asarray(state.path_array)
    dash_distance = 0.0
    for a, b in pairwise(path):
        distance = float(np.linalg.norm(b - a))
        if distance < 1e-4:
            continue
        d = 0.0
        while d < distance - 1e-5:
            phase = dash_distance % 1.0
            is_on = phase < 0.6
            span = min(distance - d, max((0.6 if is_on else 1.0) - phase, 1e-5))
            if is_on:
                draw.line(
                    (xy(a + (b - a) * d / distance), xy(a + (b - a) * (d + span) / distance)),
                    fill=ROUTE,
                    width=2,
                )
            d += span
            dash_distance += span

    for pos in np.asarray(state.static_obstacles)[np.asarray(state.static_mask, dtype=bool)]:
        circle(pos, 1.0, STATIC, "#a1adb0")
    for pos in np.asarray(state.kinematic_obstacles)[np.asarray(state.kinematic_mask, dtype=bool)]:
        circle(pos, 1.0, MOVING, "#ffcc97", 2)
        x, y = xy(pos)
        r = scale * 0.48
        draw.line((x - r, y + r, x + r, y - r), fill="#6c4234", width=2)
    goal = np.asarray(state.goal_pos)
    circle(goal, 1.0, "#244737", GOAL, 2)
    circle(goal, 0.33, GOAL)

    points = [xy(p) for p in trail]
    if len(points) > 1:
        draw.line(points, fill=TAXI, width=3, joint="curve")
    position = np.asarray(state.agent_pos)
    direction = np.asarray(state.agent_forward_dir)
    heading = math.atan2(direction[1], direction[0])
    obs = np.asarray(observation)
    senses = obs[8 : 8 + params.num_ray_sensors] * params.perception_radius
    for bearing, distance in zip(_display_bearings(params), senses):
        angle = heading + float(bearing)
        end = position + distance * np.array([math.cos(angle), math.sin(angle)])
        end = np.clip(end, (0, 0), (width, height))
        draw.line((xy(position), xy(end)), fill=RAY, width=1)
        if distance < params.perception_radius - 0.01:
            x, y = xy(end)
            draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=ROUTE)
    steering = float(state.steering)
    speed = float(state.speed)
    draw_taxi(image, xy(position), scale, heading, steering, params, reversing=speed < 0)
    if params.tire_dynamics:
        lateral = float(state.lateral_speed)
        leftward = np.array([-direction[1], direction[0]])
        velocity = speed * direction + lateral * leftward
        # Draw 0.7 s of current velocity, shortening the arrow at a wall along its own line.
        edge = np.where(velocity >= 0, np.asarray(state.bounds) - position, position)
        horizon = np.clip(np.min(edge / np.maximum(np.abs(velocity), 1e-7)), 0, 0.7)
        velocity_arrow(draw, xy(position), xy(position + horizon * velocity))


def render_frame(
    params,
    state,
    observation,
    action,
    trail,
    *,
    label,
    map_id,
    seed,
    outcome="Running",
    episode_return=0.0,
    control_hint=None,
    drift_times=None,
    state_value=None,
    show_body_angle=False,
):
    """Render the physical state, controls and optional confirmed drift time in seconds."""
    image = Image.new("RGB", FRAME_SIZE, BACK)
    draw = ImageDraw.Draw(image)
    draw.text((34, 21), label, font=font(32, True), fill=TEXT)
    draw.text(
        (35, 69),
        f"Robo-taxi    /    Map {map_id}    /    Reset seed {seed}",
        font=font(17),
        fill=MUTED,
    )
    if drift_times is not None:
        for x, title, seconds in zip((490, 682), ("Total drift time", "Current slide"), drift_times):
            draw.text((x, 20), title, font=font(16), fill=MUTED)
            draw.text((x, 43), f"{seconds:.1f} s", font=font(30, True), fill=VELOCITY)
    if state_value is not None:
        draw.text((866, 20), "V(s)  /  Future return", font=font(16), fill=MUTED)
        draw.text((866, 43), f"{float(state_value):+.1f}", font=font(30, True), fill=TEXT)
    draw.line((32, 102, 1088, 102), fill=GRID, width=1)
    draw_city_map(image, params, state, observation, trail)
    goal, position = np.asarray(state.goal_pos), np.asarray(state.agent_pos)
    steering, speed = float(state.steering), float(state.speed)
    if params.tire_dynamics:
        lateral, yaw_rate = float(state.lateral_speed), float(state.yaw_rate)
    draw.line((826, 124, 826, 494), fill=GRID, width=1)
    left_panel, right_panel = 852, 1088
    status_color = {"Goal reached": GOAL, "Collision": COLLISION, "Time limit": MOVING}.get(
        outcome, TAXI
    )
    draw.ellipse((left_panel, 128, left_panel + 9, 137), fill=status_color)
    draw.text((left_panel + 17, 119), outcome, font=font(19, True), fill=status_color)
    travel = "Reverse" if speed < 0 else "Forward" if speed > 0 else "Stopped"
    speed_label = "Ground speed" if params.tire_dynamics else f"Speed  /  {travel}"
    shown_speed = math.hypot(speed, lateral) if params.tire_dynamics else speed
    draw.text((left_panel, 158), speed_label, font=font(14), fill=MUTED)
    draw.text((left_panel, 177), f"{shown_speed:z.1f} m/s", font=font(28, True), fill=TEXT)
    draw.text((left_panel, 220), "Wheel angle", font=font(14), fill=MUTED)
    draw.text((left_panel, 240), f"{math.degrees(steering):+.1f}°", font=font(22, True), fill=TEXT)
    # The map uses actual metres. The panel fits the whole car with its nose up.
    draw.text((1044, 144), "FRONT", font=font(11, True), fill=MUTED, anchor="ma")
    draw_taxi(
        image, (1044, 216), fitted_taxi_scale(params, 112, 76), math.pi / 2, steering, params,
        show_axles=True, reversing=speed < 0,
    )
    step = int(state.time)
    rows = (
        ("Goal distance", f"{np.linalg.norm(goal - position):.1f} m"),
        ("Simulated time", f"{float(state.time) * params.step_size:.2f} s"),
        ("Step", f"{step} / {params.max_steps_in_episode}"),
        ("Return", f"{episode_return:+.2f}"),
    )
    if params.tire_dynamics:
        rear_speed = math.hypot(speed, lateral - params.rear_axle_offset * yaw_rate)
        angle = math.degrees(float(rear_slip_angle(speed, lateral, yaw_rate, params)))
        handbrake = float(action[2]) if len(action) > 2 else 0.0
        rows = (
            ("Rear slip angle", f"{angle:+.1f}°" if rear_speed >= 0.25 else "—"),
            ("Yaw rate", f"{math.degrees(yaw_rate):+.1f}°/s"),
            ("Rear handbrake", f"{handbrake:.0%}"),
            ("Simulated time", f"{float(state.time) * params.step_size:.2f} s"),
        )
        if show_body_angle:
            rows = (("Body sideslip β", format_body_angle(speed, lateral)), *rows)
    for i, (name, value) in enumerate(rows):
        y = 274 + i * 20 if show_body_angle else 282 + i * 23
        draw.text((left_panel, y), name, font=font(15), fill=MUTED)
        draw.text((right_panel, y), value, font=font(16, True), fill=TEXT, anchor="ra")
    draw.line((left_panel, 377, right_panel, 377), fill=GRID)
    signed_control(draw, left_panel, 388, right_panel - left_panel, "Drive / brake input", action[0])
    signed_control(draw, left_panel, 443, right_panel - left_panel, "Steering input", action[1])

    draw.line((32, 512, 1088, 512), fill=GRID)
    legend = (
        ("Taxi / trail", TAXI),
        ("Goal", GOAL),
        ("Static obstacle", STATIC),
        ("Moving obstacle", MOVING),
        ("Planned route", ROUTE),
        ("Lidar", RAY),
    )
    if params.tire_dynamics:
        legend += (("Velocity", VELOCITY),)
        draw.text(
            (38, 567),
            control_hint or ("W/S  drive / reverse       A/D  steer       Space  brake       Shift  rear handbrake"
                             "       R  restart       Esc  quit"),
            font=font(14),
            fill=MUTED,
        )
    x = 38
    for title, color in legend:
        if title == "Taxi / trail":
            draw.line((x, 549, x + 20, 549), fill=TAXI, width=2)
            draw_taxi(image, (x + 11, 549), fitted_taxi_scale(params, 17, 12), 0, 0, params)
        elif title in ("Planned route", "Lidar"):
            draw.line((x, 549, x + 19, 549), fill=color, width=3)
            if title == "Planned route":
                draw.line((x + 7, 549, x + 10, 549), fill=BACK, width=3)
        elif title == "Velocity":
            velocity_arrow(draw, (x, 549), (x + 20, 549))
        else:
            draw.ellipse((x + 3, 543, x + 15, 555), fill=color)
        draw.text((x + 25, 538), title, font=font(15), fill=MUTED)
        x += 60 + draw.textlength(title, font=font(15))
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=POLICIES, required=True)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--map-ids", nargs="+", type=int, choices=MAP_IDS, default=MAP_IDS)
    parser.add_argument("--seed", type=int, default=TEST_SEED)
    parser.add_argument("--max-steps", type=int, default=240)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.max_steps < 1 or not 0 <= args.seed < 2**32:
        parser.error("The horizon must be positive and the seed an unsigned 32-bit integer.")
    name = {"reference": "Reference controller", "ppo": "PPO policy", "random": "Random policy"}
    filename = {"reference": "environment", "ppo": "ppo", "random": "random"}[args.policy]
    path = args.output or Path("artifacts/videos") / f"{filename}.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    maps = [
        RoboTaxiEnv.init_params(jax.random.PRNGKey(0), map_id=m, max_steps=args.max_steps)
        for m in args.map_ids
    ]
    params = maps[0][0]
    rollout = jax.jit(
        make_episode(params, get_policy(args.policy, params, args.checkpoint), record=True)
    )
    fps = 20
    writer = imageio_ffmpeg.write_frames(
        str(path),
        FRAME_SIZE,
        fps=fps,
        codec="libx264",
        pix_fmt_out="yuv420p",
        macro_block_size=1,
        quality=7,
        output_params=["-movflags", "+faststart", "-threads", "2"],
    )
    writer.send(None)
    try:
        for map_id, (_, template) in zip(args.map_ids, maps):
            r, start, obs, trace = jax.device_get(
                rollout(template, jnp.int32(map_id), jnp.uint32(args.seed))
            )
            end = {"success": "Goal reached", "collision": "Collision", "timeout": "Time limit"}[
                outcome_name(r)
            ]
            trail = [start.agent_pos]
            labels = {"label": name[args.policy], "map_id": map_id, "seed": args.seed}
            initial = render_frame(params, start, obs, (0, 0), trail, **labels).tobytes()
            for _ in range(fps // 2):
                writer.send(initial)
            steps = int(r.steps)
            previous_state, previous_obs, previous_return = start, obs, 0.0
            for i in range(steps):
                state = jax.tree.map(itemgetter(i), trace.states)
                current_obs = trace.observations[i]
                terminal = i + 1 == steps
                samples = round((i + 1) * params.step_size * fps) - round(i * params.step_size * fps)
                if terminal:
                    samples = max(1, samples)
                for sample in range(1, samples + 1):
                    view, view_obs = interpolate_motion(
                        previous_state, state, previous_obs, current_obs, sample / samples
                    )
                    last_sample = sample == samples
                    frame = render_frame(
                        params,
                        view,
                        view_obs,
                        trace.actions[i],
                        [*trail, view.agent_pos],
                        **labels,
                        outcome=end if terminal and last_sample else "Running",
                        episode_return=trace.returns[i] if last_sample else previous_return,
                    ).tobytes()
                    writer.send(frame)
                if terminal:
                    for _ in range(fps):
                        writer.send(frame)
                trail.append(state.agent_pos)
                previous_state, previous_obs, previous_return = state, current_obs, trace.returns[i]
            print(
                f"{name[args.policy]} / map {map_id} / seed {args.seed}: "
                f"{end}, {steps} steps, return {float(r.return_):.2f}",
                flush=True,
            )
    finally:
        writer.close()
    print(path)


if __name__ == "__main__":
    main()
