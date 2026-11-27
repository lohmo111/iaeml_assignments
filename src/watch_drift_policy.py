"""Replay a trained drift policy and a paired handbrake ablation on the same course."""

import argparse
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

import imageio_ffmpeg
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw

from algorithms.drift_ppo import policy_action
from algorithms.ppo import load_checkpoint
from env.drift_course import HORIZON, HZ, OBSERVATION_SIZE, PARAMS, path_at, reset, step
from record import (
    BACK,
    EDGE,
    GOAL,
    GRID,
    MOVING,
    MUTED,
    TAXI,
    TEXT,
    VELOCITY,
    font,
    velocity_arrow,
)
from utils.vehicle_drawing import draw_taxi

CHECKPOINT = Path("artifacts/drift_policy/ppo_drift.npz")
FRAME_SIZE = (1184, 704)
SCENE_SIZE = (558, 322)
FPS = 2 * HZ
KINDS = ("tight", "gentle", "straight")
DIRECTIONS = {"left": 1, "right": -1}


class Sample(NamedTuple):
    position: np.ndarray
    heading: float
    velocity: np.ndarray  # longitudinal and lateral components in the body frame
    yaw_rate: float
    steering: float
    requested: float
    handbrake: float
    sliding: bool
    recovered: bool

    @property
    def rear_slip(self):
        u, v = self.velocity
        across = v - PARAMS.rear_axle_offset * self.yaw_rate
        return math.degrees(math.atan2(across, max(abs(u), 1e-5)))


class Episode(NamedTuple):
    samples: list[Sample]
    outcome: str


@jax.jit
def _policy_tick(weights, state, observation, disable_handbrake):
    requested = policy_action(weights, observation)
    applied = requested.at[2].set(jnp.where(disable_handbrake, 0.0, requested[2]))
    state, observation, _, done, info = step(state, applied)
    return state, observation, done, info, requested[2], applied[2]


def _sample(state, requested=0.0, applied=0.0, sliding=False):
    m = state.motion
    return Sample(
        np.asarray(m.position, dtype=float),
        math.atan2(m.forward[1], m.forward[0]),
        np.array([m.speed, m.lateral_speed], dtype=float),
        float(m.yaw_rate),
        float(m.steering),
        float(requested),
        float(applied),
        bool(sliding),
        bool(state.recovered),
    )


def paired_episodes(weights, seed, kind, direction):
    """Fork only at the actuator. After divergence each actor sees its own observation."""
    initial, first_observation = reset(
        jax.random.PRNGKey(seed), KINDS.index(kind), DIRECTIONS[direction]
    )
    episodes = []
    for disable in (False, True):
        state, observation = initial, first_observation
        samples = [_sample(jax.device_get(initial))]
        for _ in range(HORIZON):
            state, observation, done, info, requested, applied = _policy_tick(
                weights, state, observation, disable
            )
            view, terminal, status, request, pressure = jax.device_get(
                (state, done, info, requested, applied)
            )
            samples.append(_sample(view, request, pressure, status["drift"]))
            if terminal:
                outcome = (
                    "Финиш"
                    if status["success"]
                    else "Выезд с трассы"
                    if status["off_course"]
                    else "Лимит времени"
                )
                episodes.append(Episode(samples, outcome))
                break
        else:
            raise RuntimeError("The course did not terminate at its horizon")
    return initial.bend, episodes


def _interpolate(samples, tick):
    i = min(int(tick), len(samples) - 1)
    a = samples[i]
    t = tick - i
    if i == len(samples) - 1 or t == 0:
        return a
    b = samples[i + 1]
    turn = b.heading - a.heading
    yaw = a.heading + t * math.atan2(math.sin(turn), math.cos(turn))
    return Sample(
        a.position + t * (b.position - a.position),
        yaw,
        a.velocity + t * (b.velocity - a.velocity),
        a.yaw_rate + t * (b.yaw_rate - a.yaw_rate),
        a.steering + t * (b.steering - a.steering),
        b.requested,
        b.handbrake,
        a.sliding,
        a.recovered,
    )


class RoadView:
    """Orthographic map with the same metres-per-pixel transform for both runs."""

    def __init__(self, bend):
        s = np.linspace(0, float(bend.length), 241)
        line, tangents, _ = path_at(bend, jnp.asarray(s))
        line, tangents = np.asarray(line), np.asarray(tangents)
        normals = np.stack((-tangents[:, 1], tangents[:, 0]), axis=1)
        radius = float(bend.allowance) + PARAMS.vehicle_radius

        def cap(i, angles):
            return line[i] + radius * (
                np.cos(angles)[:, None] * tangents[i]
                + np.sin(angles)[:, None] * normals[i]
            )

        outline = np.concatenate(
            (
                line + radius * normals,
                cap(-1, np.linspace(math.pi / 2, -math.pi / 2, 40)),
                (line - radius * normals)[::-1],
                cap(0, np.linspace(-math.pi / 2, -3 * math.pi / 2, 40)),
            )
        )
        lo, hi = outline.min(axis=0), outline.max(axis=0)
        self.scale = float(np.min((np.asarray(SCENE_SIZE) - [52, 48]) / (hi - lo)))
        self.origin = np.asarray(SCENE_SIZE) / 2 - self.scale * 0.5 * (lo + hi) * [
            1,
            -1,
        ]
        self.image = Image.new("RGB", SCENE_SIZE, "#13232d")
        draw = ImageDraw.Draw(self.image)
        polygon = [tuple(pt) for pt in self.xy(outline)]
        draw.polygon(polygon, fill="#283b46")
        draw.line([*polygon, polygon[0]], fill="#829aa0", width=2)
        pixels = self.xy(line)
        for start in np.arange(0, s[-1], 2.7):
            dash = pixels[(s >= start) & (s <= start + 1.5)]
            if len(dash) >= 2:
                draw.line([tuple(pt) for pt in dash], fill="#8398a0", width=1)
        for i, colour in ((0, EDGE), (-1, GOAL)):
            ends = self.xy(line[i] + np.array([[-1], [1]]) * radius * normals[i])
            draw.line([tuple(pt) for pt in ends], fill=colour, width=2)
        bar = self.scale * 5
        y = SCENE_SIZE[1] - 12
        draw.rectangle((7, y - 19, 20 + bar, y + 4), fill=BACK)
        draw.line((14, y - 3, 14 + bar, y - 3), fill=MUTED, width=2)
        draw.text((14 + bar / 2, y - 18), "5 м", anchor="ma", font=font(11), fill=TEXT)

    def xy(self, points):
        return self.origin + np.asarray(points) * self.scale * [1, -1]

    def draw(self, sample, trail):
        image = self.image.copy()
        draw = ImageDraw.Draw(image)
        path = self.xy(trail)
        if len(path) > 1:
            draw.line([tuple(pt) for pt in path], fill=TAXI, width=3, joint="curve")
        centre = self.xy(sample.position)
        draw_taxi(
            image,
            centre,
            self.scale,
            sample.heading,
            sample.steering,
            PARAMS,
            reversing=sample.velocity[0] < 0,
        )
        heading = np.array([math.cos(sample.heading), math.sin(sample.heading)])
        velocity = sample.velocity[0] * heading + sample.velocity[1] * np.array(
            [-heading[1], heading[0]]
        )
        velocity_arrow(draw, centre, self.xy(sample.position + 0.65 * velocity))
        return image


class Playback:
    def __init__(self, bend, episodes, seed, kind, direction):
        self.road = RoadView(bend)
        self.episodes = episodes
        shape = {
            "tight": "Крутой поворот",
            "gentle": "Плавный поворот",
            "straight": "Прямая",
        }[kind]
        side = (
            "" if kind == "straight" else " влево" if direction == "left" else " вправо"
        )
        self.caption = f"{shape}{side}  ·  seed {seed}  ·  одинаковые веса и старт"
        self.last_tick = max(len(ep.samples) - 1 for ep in episodes)
        self.frame_count = self.last_tick * (FPS // HZ) + 1 + FPS
        self.peaks = [
            np.maximum.accumulate([abs(s.rear_slip) for s in ep.samples])
            for ep in episodes
        ]

    def frame(self, index):
        tick = min(index * HZ / FPS, self.last_tick)
        output = Image.new("RGB", FRAME_SIZE, BACK)
        draw = ImageDraw.Draw(output)
        draw.text((24, 14), "Дрифт под управлением PPO", fill=TEXT, font=font(34, True))
        draw.text((24, 66), self.caption, fill=MUTED, font=font(18))
        draw.text(
            (1160, 33),
            f"{tick / HZ:.2f} с",
            fill=TEXT,
            font=font(25, True),
            anchor="ra",
        )
        draw.line((24, 101, 1160, 101), fill=GRID)
        for i, ep in enumerate(self.episodes):
            sample = _interpolate(ep.samples, tick)
            nearest = min(int(tick), len(ep.samples) - 1)
            trail = [s.position for s in ep.samples[: nearest + 1]] + [sample.position]
            x = 24 + i * 578
            w = SCENE_SIZE[0]
            title = "PPO управляет ручником" if i == 0 else "Ручник отключён"
            draw.text((x, 112), title, fill=TEXT, font=font(22, True))
            at_end = tick >= len(ep.samples) - 1
            status, status_color = "В движении", MUTED
            if at_end:
                status = ep.outcome
                status_color = GOAL if status == "Финиш" else MOVING
                if status == "Финиш" and sample.recovered:
                    status = "Финиш · занос погашен"
            elif sample.recovered:
                status, status_color = "Занос погашен", GOAL
            elif sample.sliding:
                status, status_color = "Занос", MOVING
            draw.text(
                (x + w, 119),
                status,
                fill=status_color,
                font=font(15, True),
                anchor="ra",
            )
            output.paste(self.road.draw(sample, trail), (x, 152))
            speed = np.linalg.norm(sample.velocity)
            u, v = sample.velocity
            rear_speed = math.hypot(u, v - PARAMS.rear_axle_offset * sample.yaw_rate)
            beta = math.degrees(math.atan2(v, u))
            metrics = (
                (0, "Скорость", f"{speed:.1f} м/с"),
                (
                    162,
                    "Увод задней оси",
                    f"{sample.rear_slip:+.1f}°" if rear_speed >= 0.25 else "—",
                ),
                (360, "Скорость к кузову", f"{beta:+.1f}°" if speed >= 0.25 else "—"),
            )
            for offset, label, value in metrics:
                draw.text((x + offset, 488), label, font=font(15), fill=MUTED)
                draw.text((x + offset, 509), value, font=font(25, True), fill=TEXT)
            draw.text((x, 565), "Ручник", fill=TEXT, font=font(17, True))
            draw.text(
                (x + w, 565),
                f"Команда сети {sample.requested:.0%}     На оси {sample.handbrake:.0%}",
                fill=MUTED,
                font=font(16),
                anchor="ra",
            )
            draw.rounded_rectangle((x, 595, x + w, 604), radius=4, fill=GRID)
            if sample.handbrake > 0.002:
                draw.rounded_rectangle(
                    (x, 595, x + w * sample.handbrake, 604), radius=4, fill=MOVING
                )
            draw.text(
                (x, 619),
                f"Пик увода задней оси   {self.peaks[i][nearest]:.1f}°",
                fill=MUTED,
                font=font(16),
            )
        draw.line((24, 654, 1160, 654), fill=GRID)
        for x, label, colour in (
            (24, "След такси", TAXI),
            (220, "Вектор скорости", VELOCITY),
            (463, "Финиш", GOAL),
        ):
            draw.line((x, 678, x + 22, 678), fill=colour, width=3)
            draw.text((x + 31, 666), label, fill=MUTED, font=font(16))
        return output

    def save(self, target):
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            suffix=".mp4", dir=target.parent, delete=False
        ) as pending:
            staged = Path(pending.name)
        try:
            writer = imageio_ffmpeg.write_frames(
                str(staged),
                FRAME_SIZE,
                fps=FPS,
                codec="libx264",
                pix_fmt_out="yuv420p",
                macro_block_size=1,
                quality=7,
                output_params=["-movflags", "+faststart"],
            )
            writer.send(None)
            try:
                for i in range(self.frame_count):
                    writer.send(self.frame(i).tobytes())
            finally:
                writer.close()
            os.replace(staged, target)
        finally:
            staged.unlink(missing_ok=True)

    def watch(self):
        import pygame

        pygame.display.init()
        try:
            screen = pygame.display.set_mode(FRAME_SIZE)
            pygame.display.set_caption(
                "Drift PPO | Space: pause | R: replay | Esc: close"
            )
            clock = pygame.time.Clock()
            index = 0
            last_shown = -1
            paused = False
            while True:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                    ):
                        return
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                        paused = not paused
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                        index, paused = 0, False
                if index != last_shown:
                    screen.blit(
                        pygame.image.frombuffer(
                            self.frame(index).tobytes(), FRAME_SIZE, "RGB"
                        ),
                        (0, 0),
                    )
                    pygame.display.flip()
                    last_shown = index
                clock.tick(FPS)
                if not paused:
                    index = min(index + 1, self.frame_count - 1)
        finally:
            pygame.display.quit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--seed", type=int, default=91000)
    parser.add_argument("--kind", choices=KINDS, default="tight")
    parser.add_argument("--direction", choices=tuple(DIRECTIONS), default="left")
    parser.add_argument(
        "--watch", action="store_true", help="Open interactive playback"
    )
    parser.add_argument("--output", type=Path, help="Write an H.264 MP4")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be an unsigned 32-bit integer")
    if not args.watch and args.output is None:
        args.output = Path("runs/drift_policy/watch.mp4")
    weights, _ = load_checkpoint(args.checkpoint)
    if (
        weights["actor_2_bias"].shape != (3,)
        or weights["actor_0_weight"].shape[0] != OBSERVATION_SIZE
    ):
        parser.error("the checkpoint must be a three-output drift-course policy")
    bend, episodes = paired_episodes(weights, args.seed, args.kind, args.direction)
    playback = Playback(bend, episodes, args.seed, args.kind, args.direction)
    if args.output:
        playback.save(args.output)
        print(args.output)
    if args.watch:
        playback.watch()


if __name__ == "__main__":
    main()
