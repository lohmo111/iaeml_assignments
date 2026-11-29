"""Render two city drivers from the same reset on a shared simulation clock."""

import argparse
import csv
import math
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

import imageio_ffmpeg
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw

from algorithms.ppo import load_checkpoint
from drift_street import (
    CITY_CHECKPOINT,
    HORIZON,
    HZ,
    MAP_IDS,
    case_start,
    prepare_route,
    route_coordinates,
)
from env.robotaxi import RoboTaxiEnv, TireTaxiState
from evaluate_drift_angle import (
    ANGLE_CHECKPOINT,
    FIRST_ANGLE_SEED,
    advance_angle_sum,
    angle_sample,
    city_driver_step,
)
from evaluate_drift_duration import (
    DURATION_CHECKPOINT,
    FIRST_TEST_SEED,
    MIN_RUN_TICKS,
    SEEDS_PER_MAP,
    advance_clock,
    duration_sample,
)
from record import (
    BACK,
    COLLISION,
    GOAL,
    GRID,
    MAP_CROP,
    MUTED,
    TEXT,
    VELOCITY,
    draw_city_map,
    font,
    format_body_angle,
    interpolate_motion,
)

FPS = HZ * 2
FRAME_SIZE = (1560, 704)
MAP_SIZE = (742, 372)
OUTCOME_LABELS = {
    "goal": "Финиш",
    "collision": "Столкновение",
    "timeout": "Лимит времени",
}
POLICY_NAMES = ("original", "sustained")
ANGLE_POLICY_NAMES = ("duration", "angle")


class DriftClock(NamedTuple):
    arc: jax.Array
    run_ticks: jax.Array
    total_ticks: jax.Array
    pending_angle_deg: jax.Array = 0.0
    total_angle_deg: jax.Array = 0.0

    @classmethod
    def start(cls, state, route):
        arc, _, _ = route_coordinates(state.agent_pos, route)
        return cls(arc, jnp.int32(0), jnp.int32(0))

    def advance(self, after, route, params, collision, *, measure_angle=False):
        if measure_angle:
            arc, qualifies, outward, _ = angle_sample(
                after, route, params, self.arc, collision
            )
            run, pending, credit, angle_credit = advance_angle_sum(
                self.run_ticks, self.pending_angle_deg, qualifies, outward
            )
            return DriftClock(
                arc,
                run,
                self.total_ticks + credit,
                pending,
                self.total_angle_deg + angle_credit,
            )
        arc, qualifies, _ = duration_sample(after, route, params, self.arc, collision)
        run, credit = advance_clock(self.run_ticks, qualifies)
        return DriftClock(arc, run, self.total_ticks + credit)

    def seconds(self):
        run = int(self.run_ticks)
        return int(self.total_ticks) / HZ, (run / HZ if run >= MIN_RUN_TICKS else 0.0)

    def mean_body_angle(self):
        ticks = int(self.total_ticks)
        return float(self.total_angle_deg) / ticks if ticks else 0.0


class FrameState(NamedTuple):
    taxi: TireTaxiState
    observation: np.ndarray
    action: np.ndarray
    clock: DriftClock


class Trip(NamedTuple):
    frames: list[FrameState]
    outcome: str

    def drift_intervals(self):
        """Return confirmed intervals in physics ticks, including their first two steps."""
        intervals = []
        for tick, frame in enumerate(self.frames):
            length = int(frame.clock.run_ticks)
            if length == MIN_RUN_TICKS:
                intervals.append((tick - length, tick))
            elif length > MIN_RUN_TICKS:
                intervals[-1] = (intervals[-1][0], tick)
        return intervals


def collect_trips(weights_pair, map_id, seed, *, measure_angle=False):
    params, template = RoboTaxiEnv.init_params(
        jax.random.PRNGKey(0),
        map_id=map_id,
        tire_dynamics=True,
        fps=HZ,
        max_steps=HORIZON,
    )
    route = prepare_route(template.path_array, template.path_arclength)
    # Repeating one reset matches the evaluation's actor matrix shape for the selected clip.
    seeds = jnp.full(SEEDS_PER_MAP, seed, dtype=jnp.uint32)
    starting_states, starting_obs, keys = jax.vmap(
        partial(case_start, template, params, map_id)
    )(seeds)
    starting_clocks = jax.vmap(DriftClock.start, in_axes=(0, None))(
        starting_states, route
    )

    def take_step(weights, state, obs, key, clock):
        following, native, done, info, action = city_driver_step(
            weights,
            state,
            route,
            params,
            jax.random.fold_in(key, state.time),
            obs,
        )
        clock = clock.advance(
            following, route, params, info["collision"], measure_angle=measure_angle
        )
        return (
            following,
            native,
            clock,
            done,
            info["success"],
            info["collision"],
            action,
        )

    step = jax.jit(jax.vmap(take_step, in_axes=(None, 0, 0, 0, 0)))

    def first(*arrays):
        return jax.device_get(jax.tree.map(lambda a: a[0], arrays))

    taxi, obs, clock = first(starting_states, starting_obs, starting_clocks)
    first_frame = FrameState(taxi, obs, np.zeros(3), clock)
    trips = []
    for weights in weights_pair:
        states, observations, clocks = starting_states, starting_obs, starting_clocks
        frames = [first_frame]
        for _ in range(HORIZON):
            states, observations, clocks, dones, goals, collisions, actions = step(
                weights, states, observations, keys, clocks
            )
            taxi, obs, clock, done, goal, collision, action = first(
                states, observations, clocks, dones, goals, collisions, actions
            )
            frames.append(FrameState(taxi, obs, action, clock))
            if done:
                outcome = "goal" if goal else "collision" if collision else "timeout"
                trips.append(Trip(frames, outcome))
                break
        else:
            raise RuntimeError("City episode exceeded the native time limit")
    return params, trips


def display_seconds(value):
    return f"{value:.1f} с".replace(".", ",")


class Comparison:
    def __init__(self, params, trips, map_id, seed, *, angle=False, compare_finish=False):
        self.params = params
        self.trips = trips
        self.intervals = [trip.drift_intervals() for trip in trips]
        self.map_id, self.seed = map_id, seed
        self.angle = angle
        self.compare_finish = compare_finish
        if compare_finish:
            self.title = "Время до финиша"
            self.driver_titles = ("Pure Pursuit", "Дрифт-PPO")
        elif angle:
            self.title = "Длительность заноса и угол кузова"
            self.driver_titles = ("PPO · длительность", "PPO · длительность и угол")
        else:
            self.title = "Время в управляемом заносе"
            self.driver_titles = ("Прежняя PPO", "PPO с наградой за длительность заноса")
        self.end_tick = max(len(trip.frames) - 1 for trip in trips)
        self.frame_count = self.end_tick * (FPS // HZ) + 1 + 2 * FPS

    def panel(self, image, draw, index, shared_tick):
        trip = self.trips[index]
        last = len(trip.frames) - 1
        tick = min(shared_tick, last)
        i = int(tick)
        frame = trip.frames[i]
        previous = frame
        if tick > i:
            frame = trip.frames[i + 1]
        taxi, obs = interpolate_motion(
            previous.taxi, frame.taxi, previous.observation, frame.observation, tick - i
        )
        trail = [f.taxi.agent_pos for f in trip.frames[: i + 1]]
        if tick > i:
            trail.append(taxi.agent_pos)
        scene = Image.new("RGB", MAP_CROP[2:], BACK)
        draw_city_map(scene, self.params, taxi, obs, trail)

        x = (24, 794)[index]
        right = x + MAP_SIZE[0]
        image.paste(
            scene.crop(MAP_CROP).resize(MAP_SIZE, Image.Resampling.LANCZOS), (x, 142)
        )
        draw.text((x, 97), self.driver_titles[index], font=font(25, True), fill=TEXT)
        total, current = previous.clock.seconds()
        if tick == last:
            status = OUTCOME_LABELS[trip.outcome]
            colour = GOAL if trip.outcome == "goal" else COLLISION
        elif current:
            status, colour = "В заносе", VELOCITY
        else:
            status, colour = "В движении", MUTED
        if self.angle and not self.compare_finish:
            status = f"{status} · {display_seconds(tick / HZ)} от старта"
        draw.text((right, 105), status, font=font(17, True), fill=colour, anchor="ra")
        time_metric = (0, "Время в заносе", display_seconds(total), VELOCITY)
        speed = f"{math.hypot(taxi.speed, taxi.lateral_speed):.1f} м/с".replace(
            ".", ","
        )
        if self.compare_finish:
            beta = format_body_angle(taxi.speed, taxi.lateral_speed).replace(".", ",")
            metrics = (
                (0, "Время поездки", display_seconds(tick / HZ), TEXT),
                (197, "Скорость", speed, TEXT),
                (374, "Время в заносе", display_seconds(total), VELOCITY),
                (596, "Угол кузова β", beta, TEXT),
            )
        elif self.angle:
            beta = format_body_angle(taxi.speed, taxi.lateral_speed).replace(".", ",")
            mean = (
                f"{previous.clock.mean_body_angle():.1f}°".replace(".", ",")
                if total
                else "—"
            )
            metrics = (
                time_metric,
                (197, "Угол кузова β", beta, TEXT),
                (374, "Средний |β| в заносе", mean, VELOCITY),
                (596, "Скорость", speed, TEXT),
            )
        else:
            metrics = (
                time_metric,
                (212, "Текущая серия", display_seconds(current), TEXT),
                (409, "Скорость", speed, TEXT),
                (601, "Ручник", f"{float(frame.action[2]):.0%}", TEXT),
            )
        for offset, label, value, colour in metrics:
            draw.text((x + offset, 518), label, fill=MUTED, font=font(17))
            draw.text((x + offset, 544), value, fill=colour, font=font(31, True))

        scale = (MAP_SIZE[0] - 1) / self.end_tick
        draw.rectangle((x, 610, right - 1, 621), fill=GRID)
        for start, end in self.intervals[index]:
            if tick >= start + MIN_RUN_TICKS:
                draw.rectangle(
                    (x + start * scale, 610, x + min(tick, end) * scale, 621),
                    fill=VELOCITY,
                )
        draw.line((x + tick * scale, 606, x + tick * scale, 625), fill=TEXT, width=2)
        draw.text((x, 629), "0 с", font=font(15), fill=MUTED)
        draw.text(
            (right, 629),
            display_seconds(self.end_tick / HZ),
            font=font(15),
            fill=MUTED,
            anchor="ra",
        )
        if tick == last:
            draw.text(
                (x + MAP_SIZE[0] / 2, 629),
                f"Время поездки {display_seconds(last / HZ)}",
                font=font(15),
                fill=MUTED,
                anchor="ma",
            )

    def frame(self, index, *, show_map_title=False):
        shared_tick = min(index * HZ / FPS, self.end_tick)
        image = Image.new("RGB", FRAME_SIZE, BACK)
        draw = ImageDraw.Draw(image)
        title = self.title
        map_name = f"Карта {self.map_id}"
        caption = f"seed {self.seed}   ·   одинаковые начальные условия"
        if show_map_title:
            title = f"{map_name}   ·   {title}"
        else:
            caption = f"{map_name}   ·   {caption}"
        draw.text((24, 11), title, fill=TEXT, font=font(32, True))
        draw.text(
            (25, 59),
            caption,
            fill=MUTED,
            font=font(17),
        )
        draw.text(
            (1536, 22),
            display_seconds(shared_tick / HZ),
            fill=TEXT,
            font=font(30, True),
            anchor="ra",
        )
        draw.line((24, 87, 1536, 87), fill=GRID)
        for panel_index in range(len(self.trips)):
            self.panel(image, draw, panel_index, shared_tick)
        draw.line((24, 661, 1536, 661), fill=GRID)
        draw.rectangle((24, 680, 50, 688), fill=VELOCITY)
        draw.text(
            (61, 672),
            "Подтверждённый занос от 0,3 с при продвижении в повороте",
            fill=MUTED,
            font=font(17),
        )
        if self.angle:
            draw.text(
                (794, 672),
                "β — угол от носа к скорости центра масс, влево +",
                fill=MUTED,
                font=font(17),
            )
        return image

    def save(self, target):
        save_video(target, [self])


def save_video(target, segments):
    """Encode successive map comparisons into a single video, at the same simulation speed."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(suffix=".mp4", dir=target.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        writer = imageio_ffmpeg.write_frames(
            str(pending),
            FRAME_SIZE,
            fps=FPS,
            codec="libx264",
            pix_fmt_out="yuv420p",
            macro_block_size=1,
            quality=7,
            output_params=["-movflags", "+faststart", "-threads", "2"],
        )
        writer.send(None)
        try:
            for segment in segments:
                for frame in range(segment.frame_count):
                    writer.send(
                        segment.frame(frame, show_map_title=len(segments) > 1).tobytes()
                    )
        finally:
            writer.close()
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)


def verify_trips(trips, map_id, seed, episodes, *, angle=False, names=None):
    """Require the recorded terminal state, physical clock and duration to match the evaluation."""
    if names is None:
        names = ANGLE_POLICY_NAMES if angle else POLICY_NAMES
    for name, trip in zip(names, trips, strict=True):
        key = (name, map_id, seed)
        if key not in episodes:
            raise ValueError(f"Evaluation is missing {name}, map {map_id}, seed {seed}")
        row = episodes[key]
        expected = (
            int(row["steps"]),
            int(row["drift_ticks"]),
            row["success"] in (True, "True"),
            row["collision"] in (True, "True"),
            row["timeout"] in (True, "True"),
        )
        final = trip.frames[-1]
        recorded = (
            int(final.taxi.time),
            int(final.clock.total_ticks),
            trip.outcome == "goal",
            trip.outcome == "collision",
            trip.outcome == "timeout",
        )
        if recorded != expected or len(trip.frames) != expected[0] + 1:
            raise ValueError(
                f"Replay mismatch for {name}, map {map_id}, seed {seed}: {recorded} vs {expected}"
            )
        if angle:
            measured = (
                final.clock.mean_body_angle(),
                float(final.clock.total_angle_deg) / HZ,
            )
            expected_angles = (
                float(row["mean_body_angle_deg"]),
                float(row["body_angle_integral_deg_s"]),
            )
            if not np.allclose(measured, expected_angles, atol=0.001, rtol=1e-5):
                raise ValueError(
                    f"Body angle mismatch for {name}, map {map_id}, seed {seed}: {measured} vs {expected_angles}"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--angle",
        action="store_true",
        help="Compare the duration-only policy with the duration and body angle policy",
    )
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    maps = parser.add_mutually_exclusive_group()
    maps.add_argument(
        "--map", type=int, choices=MAP_IDS, dest="map_id", help="Record only this map"
    )
    maps.add_argument(
        "--all-maps",
        action="store_const",
        const=None,
        dest="map_id",
        help="Record maps 0, 1 and 2 in order (default)",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path, help="Write the H.264 comparison here")
    parser.add_argument(
        "--verify-episodes",
        type=Path,
        metavar="CSV",
        help="Compare each policy's terminal tick, outcome and drift time against the evaluation",
    )
    args = parser.parse_args()
    if args.angle:
        reference, candidate = DURATION_CHECKPOINT, ANGLE_CHECKPOINT
        names, default_seed, run_directory = (
            ANGLE_POLICY_NAMES,
            FIRST_ANGLE_SEED,
            "drift_angle",
        )
    else:
        reference, candidate = CITY_CHECKPOINT, DURATION_CHECKPOINT
        names, default_seed, run_directory = (
            POLICY_NAMES,
            FIRST_TEST_SEED,
            "sustained_drift",
        )
    seed = default_seed if args.seed is None else args.seed
    if not 0 <= seed < 2**32:
        parser.error("seed must be an unsigned 32-bit integer")
    models = [
        load_checkpoint(path)[0]
        for path in (args.reference or reference, args.checkpoint or candidate)
    ]
    if any(
        w["actor_0_weight"].shape[0] != 33 or w["actor_2_bias"].shape != (3,)
        for w in models
    ):
        parser.error("both city checkpoints must have 33 inputs and three controls")
    episodes = None
    if args.verify_episodes:
        with args.verify_episodes.open(encoding="utf8", newline="") as source:
            episodes = {
                (r["policy"], int(r["map_id"]), int(r["seed"])): r
                for r in csv.DictReader(source)
            }
    map_ids = MAP_IDS if args.map_id is None else (args.map_id,)
    segments = []
    for map_id in map_ids:
        params, trips = collect_trips(models, map_id, seed, measure_angle=args.angle)
        if episodes is not None:
            verify_trips(trips, map_id, seed, episodes, angle=args.angle)
        segments.append(Comparison(params, trips, map_id, seed, angle=args.angle))
        for name, trip in zip(names, trips, strict=True):
            final = trip.frames[-1].clock
            angles = (
                f", mean body angle {final.mean_body_angle():.2f} deg"
                if args.angle
                else ""
            )
            print(
                f"map {map_id} {name}: {trip.outcome}, {len(trip.frames) - 1} ticks, "
                f"{final.seconds()[0]:.1f} s drift{angles}",
                flush=True,
            )
    filename = "all-maps.mp4" if len(segments) > 1 else "city-comparison.mp4"
    output = args.output or Path("runs", run_directory) / filename
    save_video(output, segments)
    print(output)


if __name__ == "__main__":
    main()
