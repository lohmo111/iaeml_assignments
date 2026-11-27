"""Replay a paired keyboard experiment on experimental taxi map 0 and export telemetry and video."""

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw

from env.robotaxi import RoboTaxiEnv
from env.tire_dynamics import rear_slip_angle
from keyboard_controls import DriftKeyboard
from record import BACK, GRID, MUTED, TEXT, font, render_frame

MAP_ID, SEED, HZ = 0, 10000, 40
# Ticks, W/S, A/D, optional rear handbrake. Each tick lasts 25 ms.
PROFILE = (
    (120, 1, 0, False),
    (28, 1, -1, False),
    (20, 0, -1, True),
    (12, 0, 0, True),
    (4, 0, 1, False),
    (32, 1, 0, False),
)
FRAME_SIZE = (896, 560)
CASES = ("control", "handbrake")


def record_case(params, template, reset_key, dynamics_key, case):
    """Use the same reset, input filter and transitions as interactive driving."""
    observation, state = RoboTaxiEnv.reset(reset_key, params, template)
    controls = DriftKeyboard()
    trail = [np.asarray(state.agent_pos)]
    rows, views = [], []

    def record(
        action, drive, steer, handbrake, clearance=None, collision=False, done=False
    ):
        u, v, r = float(state.speed), float(state.lateral_speed), float(state.yaw_rate)
        direction = np.asarray(state.agent_forward_dir)
        angle = float(rear_slip_angle(u, v, r, params))
        tick = int(state.time)
        rows.append(
            {
                "case": case,
                "tick": tick,
                "time_s": tick / HZ,
                "drive_key": drive,
                "steer_key": steer,
                "handbrake": int(handbrake),
                "pedal_cmd": float(action[0]),
                "steer_cmd": float(action[1]),
                "x_m": float(trail[-1][0]),
                "y_m": float(trail[-1][1]),
                "heading_deg": math.degrees(math.atan2(direction[1], direction[0])),
                "wheel_deg": math.degrees(float(state.steering)),
                "longitudinal_m_s": u,
                "lateral_m_s": v,
                "ground_speed_m_s": math.hypot(u, v),
                "yaw_rate_deg_s": math.degrees(r),
                "body_slip_deg": math.degrees(math.atan2(v, u)),
                "rear_slip_deg": math.degrees(angle),
                "clearance_m": clearance,
                "collision": int(collision),
                "done": int(done),
            }
        )
        if tick % 2 == 0:
            full = render_frame(
                params,
                state,
                observation,
                action,
                trail,
                label="Keyboard",
                map_id=MAP_ID,
                seed=SEED,
            )
            # A fixed identical view of the lower-left turn keeps both runs to scale.
            view = full.crop((32, 139, 410, 474))
            views.append(
                view.resize(
                    (428, round(428 * view.height / view.width)),
                    Image.Resampling.LANCZOS,
                )
            )

    record(np.zeros(3), 0, 0, False)
    for ticks, drive, steer, enable_brake in PROFILE:
        handbrake = case == "handbrake" and enable_brake
        for _ in range(ticks):
            command = controls.update(
                params.step_size,
                float(state.speed),
                drive=drive,
                steer=steer,
                handbrake=handbrake,
            )
            action = jnp.asarray(command, dtype=jnp.float32)
            key = jax.random.fold_in(dynamics_key, state.time)
            observation, state, _, done, info = RoboTaxiEnv.step(
                key, state, action, params
            )
            if bool(done):
                raise RuntimeError(
                    f"{case} terminated at tick {int(state.time)}: {info}"
                )
            trail.append(np.asarray(state.agent_pos))
            record(
                command,
                drive,
                steer,
                handbrake,
                float(info["clearance"]),
                bool(info["collision"]),
                bool(done),
            )
    return rows, views


def summarize(rows, release_tick):
    """First post-release sample after which rear slip stays within three degrees."""
    peak = max(rows, key=lambda row: abs(row["rear_slip_deg"]))
    outside = [
        row["tick"] for row in rows[release_tick:] if abs(row["rear_slip_deg"]) > 3
    ]
    first_recovered = max(outside) + 1 if outside else release_tick
    recovered = rows[first_recovered] if first_recovered < len(rows) else None
    return {
        "peak_abs_rear_slip_deg": abs(peak["rear_slip_deg"]),
        "rear_peak_at_s": peak["time_s"],
        "peak_abs_body_slip_deg": max(abs(row["body_slip_deg"]) for row in rows),
        "recovery_after_release_s": (first_recovered - release_tick) / HZ
        if recovered
        else None,
        "recovery_ground_speed_m_s": recovered["ground_speed_m_s"]
        if recovered
        else None,
        "end_ground_speed_m_s": rows[-1]["ground_speed_m_s"],
        "end_abs_rear_slip_deg": abs(rows[-1]["rear_slip_deg"]),
        "min_clearance_m": min(row["clearance_m"] for row in rows[1:]),
        "any_collision": any(row["collision"] for row in rows),
        "any_done": any(row["done"] for row in rows),
    }


def write_video(path, cases):
    writer = imageio_ffmpeg.write_frames(
        str(path),
        FRAME_SIZE,
        fps=HZ // 2,
        codec="libx264",
        pix_fmt_out="yuv420p",
        macro_block_size=1,
        output_params=["-crf", "19", "-movflags", "+faststart"],
    )
    writer.send(None)
    colours = ("#84d9dc", "#ffb467")
    peaks = [0.0, 0.0]
    try:
        for i, panel_pair in enumerate(zip(cases[0][1], cases[1][1], strict=True)):
            idx = i * 2
            image = Image.new("RGB", FRAME_SIZE, BACK)
            draw = ImageDraw.Draw(image)
            draw.text((15, 8), "Занос задней оси", font=font(29, True), fill=TEXT)
            draw.text(
                (880, 19),
                f"Карта 0   ·   seed {SEED}   ·   {idx / HZ:.2f} с",
                font=font(17),
                fill=MUTED,
                anchor="ra",
            )
            for k, (panel, title, colour) in enumerate(
                zip(panel_pair, ("Без ручника", "С ручником"), colours)
            ):
                x = 14 + 440 * k
                rows = cases[k][0]
                row = rows[idx]
                peaks[k] = max(
                    peaks[k],
                    *(abs(s["rear_slip_deg"]) for s in rows[max(0, idx - 1) : idx + 1]),
                )
                draw.text((x, 55), title, font=font(23, True), fill=colour)
                keys = (
                    " + ".join(
                        key
                        for key, active in (
                            ("W", row["drive_key"]),
                            ("A", row["steer_key"] > 0),
                            ("D", row["steer_key"] < 0),
                            ("Shift", row["handbrake"]),
                        )
                        if active
                    )
                    or "—"
                )
                draw.text(
                    (x + 427, 59), keys, font=font(18, True), fill=TEXT, anchor="ra"
                )
                image.paste(panel, (x, 94))
                draw.text(
                    (x, 480),
                    f"Увод задней оси   {row['rear_slip_deg']:+.1f}°",
                    font=font(21, True),
                    fill=colour,
                )
                draw.text(
                    (x, 520),
                    f"Скорость   {row['ground_speed_m_s']:.1f} м/с",
                    font=font(17),
                    fill=TEXT,
                )
                draw.text(
                    (x + 428, 520),
                    f"Пик увода   {peaks[k]:.1f}°",
                    font=font(17),
                    fill=MUTED,
                    anchor="ra",
                )
            draw.line((448, 54, 448, 538), fill=GRID)
            writer.send(image.tobytes())
    finally:
        writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/drift/demo"))
    args = parser.parse_args()
    params, initial = RoboTaxiEnv.init_params(
        jax.random.PRNGKey(0), map_id=MAP_ID, fps=HZ, max_steps=1440, tire_dynamics=True
    )
    # This recorded keyboard profile was driven with the original 6 m/s powertrain.
    params = params.legacy_powertrain()
    reset_key, dynamics_key, _ = jax.random.split(
        jax.random.fold_in(jax.random.PRNGKey(SEED), MAP_ID), 3
    )
    cases = [
        record_case(params, initial, reset_key, dynamics_key, name) for name in CASES
    ]
    release_tick = max(row["tick"] for row in cases[1][0] if row["handbrake"])
    summary = {
        "map_id": MAP_ID,
        "seed": SEED,
        "physics_hz": HZ,
        "video_fps": HZ // 2,
        "duration_s": cases[0][0][-1]["time_s"],
        "handbrake_release_s": release_tick / HZ,
        "cases": {
            name: summarize(rows, release_tick) for name, (rows, _) in zip(CASES, cases)
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as work:
        staging = Path(work)
        with (staging / "telemetry.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(
                stream, fieldnames=cases[0][0][0].keys(), lineterminator="\n"
            )
            writer.writeheader()
            for rows, _ in cases:
                writer.writerows(rows)
        (staging / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        write_video(staging / "comparison.mp4", cases)
        for name in ("comparison.mp4", "telemetry.csv", "summary.json"):
            (staging / name).replace(args.output_dir / name)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
