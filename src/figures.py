"""Rebuild the two report figures from the dynamics and the recorded experiment."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

BLUE = "#225c9c"
TEAL = "#08736a"
ORANGE = "#ad512d"


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelcolor": "#283546",
            "text.color": "#182637",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#9babb8",
            "xtick.color": "#46566a",
            "ytick.color": "#46566a",
            "legend.frameon": False,
            "figure.dpi": 100,
            "savefig.dpi": 160,
        }
    )


def dynamics_figure(output):
    import jax
    import jax.numpy as jnp

    from env.robotaxi import RoboTaxiParams, advance_vehicle

    params = RoboTaxiParams()
    dt = params.step_size
    origin = jnp.zeros(2)
    forward = jnp.array([1.0, 0.0])

    def drive(start, actions):
        def step(state, action):
            following = advance_vehicle(*state, action, params)
            return following, following

        _, history = jax.lax.scan(step, start, jnp.asarray(actions, dtype=jnp.float32))
        return tuple(
            np.concatenate(([np.asarray(x)], np.asarray(xs))) for x, xs in zip(start, history)
        )

    gas_steps, coast_steps, opposite_pedal_steps = 16, 20, 18
    gas = np.repeat([1.0, 0.0, -1.0], [gas_steps, coast_steps, opposite_pedal_steps])
    positions, _, speeds, _ = drive(
        (origin, forward, jnp.float32(0), jnp.float32(0)),
        np.column_stack((gas, np.zeros_like(gas))),
    )
    times = np.arange(len(speeds)) * dt
    brake_start = gas_steps + coast_steps
    stopped = brake_start + np.flatnonzero(speeds[brake_start:] == 0)[0]
    steering_steps = int(np.ceil(params.max_steer / (params.max_steer_rate * dt)))
    _, _, _, steer_angles = drive(
        (origin, forward, jnp.float32(0), jnp.float32(0)),
        np.tile([0.0, 1.0], (steering_steps + 1, 1)),
    )
    at_lock = np.flatnonzero(np.isclose(steer_angles, params.max_steer))[0]
    summary = {
        "time_step_s": dt,
        "wheelbase_m": params.wheelbase,
        "track_width_m": params.track_width,
        "vehicle_radius_m": params.vehicle_radius,
        "max_steer_rate_rad_s": params.max_steer_rate,
        "steering_angles_from_rest_rad": steer_angles[: at_lock + 1].tolist(),
        "time_from_centre_to_lock_s": float(at_lock * dt),
        "speed_at_lift_m_s": float(speeds[gas_steps]),
        "coasting_duration_s": coast_steps * dt,
        "speed_at_brake_m_s": float(speeds[brake_start]),
        "braking_duration_s": float((stopped - brake_start) * dt),
        "braking_distance_m": float(positions[stopped, 0] - positions[brake_start, 0]),
        "final_reverse_speed_m_s": float(speeds[-1]),
        "distance_in_reverse_m": float(positions[stopped, 0] - positions[-1, 0]),
        "turns": [],
    }

    fig, (longitudinal, turning) = plt.subplots(1, 2, figsize=(10.8, 4.7), constrained_layout=True)
    for start, end, label, color in (
        (0, gas_steps, "Разгон", BLUE),
        (gas_steps, brake_start, "Накат", TEAL),
        (brake_start, stopped, "Торможение", ORANGE),
        (stopped, len(times) - 1, "Задний ход", "#785593"),
    ):
        longitudinal.axvspan(times[start], times[end], color=color, alpha=0.055, linewidth=0)
        longitudinal.plot(
            times[start : end + 1], speeds[start : end + 1], color=color, lw=2.7, label=label
        )
    longitudinal.set(
        title="Скорость по ходу манёвра",
        xlabel="Время, с",
        ylabel="Скорость, м/с",
        xlim=(0, times[-1]),
        ylim=(-params.max_reverse_speed - 0.4, params.max_speed + 0.55),
    )
    longitudinal.axhline(0, lw=0.7, color="#82909b")
    longitudinal.grid(axis="y", alpha=0.16)
    longitudinal.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=9)

    def fitted_radius(points):
        design = np.column_stack((2 * points, np.ones(len(points))))
        cx, cy, intercept = np.linalg.lstsq(design, np.sum(points**2, axis=1), rcond=None)[0]
        return float(np.sqrt(intercept + cx**2 + cy**2))

    for angle, color in ((0.25, BLUE), (0.45, ORANGE), (params.max_steer, TEAL)):
        speed = 3.0
        radius = params.wheelbase / np.tan(angle)
        throttle = (params.rolling_resistance + params.drag * speed**2) / params.max_accel
        n = round(2 * np.pi * radius / (speed * dt))
        actions = np.tile([throttle, angle / params.max_steer], (n, 1))
        rear, headings, _, _ = drive(
            (origin, forward, jnp.float32(speed), jnp.float32(angle)), actions
        )
        centre = rear + params.rear_axle_offset * headings
        front = rear + params.wheelbase * headings
        summary["turns"].append({
            "wheel_angle_rad": angle,
            "ideal_radius_m": float(radius),
            "measured_radius_m": fitted_radius(rear),
            "ideal_body_centre_radius_m": float(np.hypot(radius, params.rear_axle_offset)),
            "measured_body_centre_radius_m": fitted_radius(centre),
            "ideal_front_axle_radius_m": float(np.hypot(radius, params.wheelbase)),
            "measured_front_axle_radius_m": fitted_radius(front),
        })
        angle_label = f"{angle:.2f}".replace(".", ",") + " рад"
        turning.plot(*rear.T, color=color, lw=2, label=angle_label + " · задняя")
        turning.plot(*front.T, color=color, lw=1.6, ls="--", label=angle_label + " · передняя")
    turning.scatter([0, params.wheelbase], [0, 0], s=18, color="#182637", zorder=3)
    turning.set(
        title="Траектории осей при повороте", xlabel="Координата x, м", ylabel="Координата y, м"
    )
    turning.set_aspect("equal", adjustable="datalim")
    turning.grid(alpha=0.16)
    turning.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8)
    fig.savefig(output / "dynamics.png")
    plt.close(fig)
    (output / "dynamics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def learning_figure(artifacts, output):
    training = read_rows(artifacts / "training.csv")
    evaluation = read_rows(artifacts / "evaluation" / "episodes.csv")
    steps = np.array([int(r["env_steps"]) for r in training]) / 1000
    wins = np.array([int(r["successes"]) for r in training])
    episodes = np.array([int(r["episodes"]) for r in training])
    window = min(10, len(training))
    kernel = np.ones(window)
    wins_window = np.convolve(wins, kernel, mode="valid")
    episodes_window = np.convolve(episodes, kernel, mode="valid")
    rates = np.divide(
        wins_window,
        episodes_window,
        out=np.full_like(wins_window, np.nan),
        where=episodes_window > 0,
    )

    fig, (learning, heldout) = plt.subplots(1, 2, figsize=(10, 4.45), constrained_layout=True)
    sampled = np.divide(wins, episodes, out=np.full(wins.shape, np.nan), where=episodes > 0)
    learning.plot(steps, sampled, color=BLUE, alpha=0.22, lw=1.0, label="Одно обновление")
    learning.plot(steps[window - 1 :], rates, color=BLUE, lw=2.4, label=f"За {window} обновлений")
    learning.set(
        title="PPO во время обучения",
        xlabel="Переходы среды, тыс. (лог. шкала)",
        ylabel="Успешные поездки",
    )
    learning.set_xscale("log")
    ticks = [n for n in (5, 10, 30, 100, 300, 1000, 2700) if steps[0] <= n <= steps[-1]]
    if ticks:
        learning.set_xticks(ticks, labels=[str(n) for n in ticks])
    learning.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=9)

    for name, label, color, shift in (
        ("reference", "Контроллер", TEAL, -0.14),
        ("ppo", "PPO", BLUE, 0.14),
    ):
        for map_id in (0, 1, 2):
            lengths = [
                int(r["steps"])
                for r in evaluation
                if r["policy"] == name and int(r["map_id"]) == map_id and r["outcome"] == "success"
            ]
            if not lengths:
                continue
            centre = map_id + shift
            jitter = np.linspace(-0.085, 0.085, len(lengths))
            heldout.scatter(
                centre + jitter,
                lengths,
                color=color,
                alpha=0.42,
                s=15,
                edgecolor="none",
                label=label if map_id == 0 else None,
            )
            heldout.hlines(np.median(lengths), centre - 0.10, centre + 0.10, color=color, lw=2.3)
    heldout.set(
        title="Поездки на отложенных стартах",
        xlabel="Карта",
        ylabel="Шаги до цели",
        xticks=[0, 1, 2],
        xlim=(-0.45, 2.45),
    )
    heldout.margins(y=0.12)
    heldout.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=9)
    learning.set_ylim(-0.055, 1.065)
    learning.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    for ax in (learning, heldout):
        ax.grid(axis="y", alpha=0.18)
    fig.savefig(output / "learning.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["dynamics", "learning", "both"], default="both")
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    output = args.artifacts / "figures"
    output.mkdir(parents=True, exist_ok=True)
    style()
    if args.only in ("both", "dynamics"):
        dynamics_figure(output)
    if args.only in ("both", "learning"):
        learning_figure(args.artifacts, output)


if __name__ == "__main__":
    main()
