"""Train and select a three-action PPO on randomized powered-car corners."""

import argparse
import csv
import hashlib
import json
import shutil
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax

from algorithms import drift_ppo, ppo
from env import drift_course
from train import Config, Runner, make_update

DEFAULTS = Config(
    seed=53,
    num_envs=128,
    rollout=64,
    updates=768,
    epochs=4,
    minibatches=16,
    hidden_size=48,
    learning_rate=0.00042,
    entropy_coefficient=0.003,
    horizon=drift_course.HORIZON,
)
VALIDATION_SEEDS = tuple(range(31000, 31008))
CITY_VALIDATION_SEEDS = tuple(range(32000, 32008))
DURATION_VALIDATION_SEEDS = tuple(range(44100, 44132))
ANGLE_VALIDATION_SEEDS = tuple(range(46200, 46232))
DURATION_TOLERANCE_S = 0.1


def training_step(key, state, action, functions):
    del key
    _, step = functions
    state, obs, reward, done, info = step(state, action)
    return (
        obs,
        state,
        reward,
        done,
        {
            "success": info["success"],
            "collision": info["off_course"],
            "truncated": done & ~(info["success"] | info["off_course"]),
        },
    )


def training_reset(key, functions, template):
    del template
    reset, _ = functions
    state, observation = reset(key)
    return observation, state


def validation_episode(weights, key, kind, direction, brake_enabled, *, env, street):
    if street:
        reset_key = jax.random.split(jax.random.fold_in(key, kind), 3)[0]
        state, obs = env.reset(reset_key, map_id=kind, full_start=True)
    else:
        state, obs = env.reset(key, kind=kind, direction=direction)

    def step(carry, unused):
        state, obs, active = carry
        action = drift_ppo.policy_action(weights, obs)
        action = action.at[2].set(jnp.where(brake_enabled, action[2], 0.0))
        state, obs, reward, done, info = env.step(state, action)
        record = (
            active,
            active & info["success"],
            active & info["corner"],
            active & info["drift"],
            active & info["recovered"],
            active & state.brake_slide,
            jnp.where(active, action[2], 0.0),
            jnp.where(active, reward, 0.0),
        )
        return (state, obs, active & ~done), record

    _, (valid, success, corner, drift, recovered, loaded_slide, pressure, reward) = (
        jax.lax.scan(
            step,
            (state, obs, jnp.asarray(True)),
            length=env.HORIZON,
        )
    )
    active_brake = pressure >= 0.25
    completed = success.any()
    controlled = completed & drift.any() & recovered.any()
    used_in_corner = (active_brake & corner).any()
    return {
        "success": completed,
        "controlled": controlled,
        "with_brake": controlled & used_in_corner,
        "with_loaded_brake": controlled & loaded_slide.any(),
        "corner_use": used_in_corner,
        "brake_duty": active_brake.sum() / jnp.maximum(valid.sum(), 1),
        "outside_corner_duty": (active_brake & ~corner).sum()
        / jnp.maximum((valid & ~corner).sum(), 1),
        "return": reward.sum(),
    }


def make_validation(env=drift_course, street=False, seeds=None):
    seeds_used = (
        (CITY_VALIDATION_SEEDS if street else VALIDATION_SEEDS)
        if seeds is None
        else seeds
    )
    directions = (0,) if street else (-1, 1)
    labels = ("map0", "map1", "map2") if street else ("sharp", "gentle", "straight")
    cases = [
        (seed, kind, sign)
        for kind in range(3)
        for sign in directions
        for seed in seeds_used
    ]
    seeds, kinds, signs = map(np.asarray, zip(*cases))
    keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds, jnp.uint32))
    one = partial(validation_episode, env=env, street=street)
    batch = jax.jit(jax.vmap(one, in_axes=(None, 0, 0, 0, None)))

    def compare(weights):
        values = {}
        for name, enabled in (("policy", True), ("disabled", False)):
            rows = jax.device_get(batch(weights, keys, kinds, signs, enabled))
            for kind, label in enumerate(labels):
                for key, val in rows.items():
                    values[f"{name}_{label}_{key}"] = float(np.mean(val[kinds == kind]))
        if street:
            goals = [values[f"policy_{m}_success"] for m in labels]
            controlled = [values[f"policy_{m}_with_brake"] for m in labels]
            outside = [values[f"policy_{m}_outside_corner_duty"] for m in labels]
            score = (
                6 * np.mean(goals)
                + 2 * min(goals)
                + 2 * np.mean(controlled)
                - np.mean(outside)
            )
            return dict(score=float(score), **values)
        score = (
            4 * values["policy_sharp_with_brake"]
            + values["policy_sharp_controlled"]
            + values["policy_sharp_success"]
            + values["policy_gentle_success"]
            + values["policy_straight_success"]
            - values["policy_straight_brake_duty"]
            - 0.35 * values["policy_gentle_brake_duty"]
            + 0.35
            * (values["policy_sharp_controlled"] - values["disabled_sharp_controlled"])
        )
        return dict(score=score, **values)

    return compare


def confirmed_drift_mask(drift):
    """Mark every tick belonging to a period of at least three consecutive ticks."""
    triples = drift[:, :-2] & drift[:, 1:-1] & drift[:, 2:]
    confirmed = np.zeros_like(drift)
    for offset in range(3):
        confirmed[:, offset : offset + triples.shape[1]] |= triples
    return confirmed


def confirmed_drift_ticks(drift):
    return confirmed_drift_mask(drift).sum(axis=1)


def duration_rank(report):
    """Prioritise arrival on all three maps before comparing drift duration."""
    return (
        report["worst_map_arrivals"],
        report["arrivals"],
        report["mean_drift_s_on_arrivals"],
    )


def angle_rank(report, duration_floor_s):
    seconds = report["mean_drift_s_on_arrivals"]
    angle = report["mean_outward_angle_deg_on_arrivals"]
    passed = seconds >= duration_floor_s
    return (
        report["worst_map_arrivals"],
        report["arrivals"],
        passed,
        angle if passed else seconds,
        report["mean_angle_time_per_trip_deg"] if passed else angle,
    )


def angle_metrics(confirmed, angles_rad, live_ticks):
    """Return one mean body slip and one angle-time share per complete trip."""
    # A successful trip with no confirmed slide contributes zero to both averages.
    degrees = np.where(confirmed, np.rad2deg(angles_rad), 0.0)
    totals = degrees.sum(axis=1, dtype=np.float64)
    return totals / np.maximum(confirmed.sum(axis=1), 1), totals / np.maximum(
        live_ticks, 1
    )


def verify_angle_phase(run, metadata):
    """Recompute a phase winner after intermediate weights have been archived."""
    first = max(1, metadata["select_after_update"])
    with (run / "validation.csv").open(encoding="utf-8", newline="") as stream:
        candidates = [
            {k: float(v) for k, v in row.items()}
            for row in csv.DictReader(stream)
            if int(row["update"]) >= first
        ]
    if not candidates:
        raise ValueError(f"Missing eligible validation rows in {run}")
    winner = max(
        candidates,
        key=lambda row: (angle_rank(row, metadata["duration_floor_s"]), row["update"]),
    )
    if int(winner["update"]) != metadata["selected_update"] or any(
        winner[k] != v for k, v in metadata["selected_validation"].items()
    ):
        raise ValueError(
            f"Published checkpoint does not match the development table in {run}"
        )


def make_duration_validation(env, seeds=DURATION_VALIDATION_SEEDS, *, angle=False):
    cases = [(map_id, seed) for map_id in (0, 1, 2) for seed in seeds]
    maps, seed_values = map(np.asarray, zip(*cases))
    reset, step = (
        (env.angle_reset, env.angle_step)
        if angle
        else (env.duration_reset, env.duration_step)
    )

    def episode(weights, map_id, seed):
        key = jax.random.fold_in(jax.random.PRNGKey(seed), map_id)
        state, obs = reset(jax.random.split(key, 3)[0], map_id=map_id, full_start=True)

        def drive(carry, _):
            state, obs, live = carry
            action = drift_ppo.policy_action(weights, obs)
            following, next_obs, reward, done, info = step(state, action)
            sample = (
                live,
                live & info["success"],
                live & info["drift"],
                jnp.where(live, reward, 0),
                obs,
            )
            if angle:
                sample += (info["outward_body_angle_rad"],)
            return (following, next_obs, live & ~done), sample

        _, samples = jax.lax.scan(
            drive, (state, obs, jnp.bool_(True)), length=env.HORIZON
        )
        return samples

    batch = jax.jit(jax.vmap(episode, in_axes=(None, 0, 0)))

    def compare(weights):
        active, goals, drift, reward, _, *angles = jax.device_get(
            batch(weights, maps, seed_values)
        )
        success = goals.any(axis=1)
        confirmed = confirmed_drift_mask(drift)
        seconds = confirmed.sum(axis=1) / env.HZ
        arrivals = int(success.sum())
        count_per_map = [int(success[maps == map_id].sum()) for map_id in (0, 1, 2)]
        report = {
            "worst_map_arrivals": min(count_per_map),
            "arrivals": arrivals,
            "mean_drift_s_on_arrivals": float(seconds[success].mean())
            if arrivals
            else 0.0,
            "mean_trip_s": float(active.sum(axis=1).mean() / env.HZ),
            "mean_return": float(reward.sum(axis=1).mean()),
        }
        if angle:
            trip_angles, integrated = angle_metrics(
                confirmed, angles[0], active.sum(axis=1)
            )
            report["mean_outward_angle_deg_on_arrivals"] = (
                float(trip_angles[success].mean()) if arrivals else 0.0
            )
            report["mean_angle_time_per_trip_deg"] = (
                float(integrated[success].mean()) if arrivals else 0.0
            )
            report["arrivals_with_drift"] = int((success & (seconds > 0)).sum())
        for map_id, count in enumerate(count_per_map):
            arrived = success & (maps == map_id)
            report[f"map{map_id}_arrivals"] = count
            report[f"map{map_id}_drift_s_on_arrivals"] = (
                float(seconds[arrived].mean()) if count else 0.0
            )
            if angle:
                report[f"map{map_id}_mean_outward_deg"] = (
                    float(trip_angles[arrived].mean()) if count else 0.0
                )
        return report

    def critic_check(before, after, gamma):
        active, goals, _, rewards, observations, *_ = jax.device_get(
            batch(after, maps, seed_values)
        )
        # Complete, successful trips have no timeout bootstrap and a known terminal return.
        active = active & goals.any(axis=1, keepdims=True)
        returns = np.zeros_like(rewards, dtype=np.float64)
        remaining = np.zeros(len(active), dtype=np.float64)
        for tick in reversed(range(rewards.shape[1])):
            remaining = rewards[:, tick] + gamma * remaining
            returns[:, tick] = remaining
        observed = returns[active]
        if not len(observed):
            return {"valid_steps": 0}
        data = {
            "valid_steps": len(observed),
            "successful_trips": int(goals.any(axis=1).sum()),
            "rollout_policy": "selected deterministic actor, fixed development starts, complete successful trips",
            "target": "realised discounted new reward from this state up to goal, including the terminal reward",
            "gamma": gamma,
            "mean_discounted_return": float(observed.mean()),
        }
        for name, weights in (("before", before), ("after", after)):
            predictions = np.asarray(ppo.critic(weights, observations[active]))
            errors = predictions - observed
            data[name] = {
                "mean_prediction": float(predictions.mean()),
                "rmse": float(np.sqrt(np.mean(errors**2))),
                "explained_variance": float(
                    1.0 - errors.var() / max(observed.var(), 1e-12)
                ),
            }
        return data

    return compare, critic_check


def select_duration_runs(output, runs, initial_checkpoint, *, angle=False):
    """Compare a chain of runs on their fixed, common development panel."""
    from env import drift_city_training as env

    initial, initial_meta = ppo.load_checkpoint(initial_checkpoint)
    initial_hash = hashlib.sha256(initial_checkpoint.read_bytes()).hexdigest()
    parent_hash = initial_hash
    best_rank, chosen = None, None
    expected_seeds = ANGLE_VALIDATION_SEEDS if angle else DURATION_VALIDATION_SEEDS
    expected_domain = "street-angle" if angle else "street-duration"
    duration_floor_s = None
    phases = []
    for run in runs:
        if run.resolve() == output.resolve():
            raise ValueError("Use separate output and phase directories")
        meta = json.loads((run / "training_run.json").read_text(encoding="utf-8"))
        if (
            meta["domain"] != expected_domain
            or tuple(meta["validation_seeds"]) != expected_seeds
        ):
            raise ValueError(
                "The phases must use the same duration objective and development starts"
            )
        path = run / "ppo_drift.npz"
        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if (
            meta["warm_start_sha256"] != parent_hash
            or file_hash != meta["selected_sha256"]
        ):
            raise ValueError(f"Checkpoint ancestry or checksum mismatch in {run}")
        parent_hash = file_hash
        phase = {
            "phase": run.name,
            "update": meta["selected_update"],
            "selected_environment_steps": meta["selected_environment_steps"],
            "transitions_collected": meta["transitions_collected"],
            "validation": meta["selected_validation"],
            "sha256": file_hash,
        }
        phases.append(phase)
        if angle:
            verify_angle_phase(run, meta)
            if duration_floor_s is None:
                duration_floor_s = meta["duration_floor_s"]
            elif meta["duration_floor_s"] != duration_floor_s:
                raise ValueError(
                    "Every angle phase must use the duration floor of the initial driver"
                )
            rank = angle_rank(phase["validation"], duration_floor_s)
        else:
            rank = duration_rank(phase["validation"])
        if best_rank is None or rank >= best_rank:
            best_rank, chosen, winner = rank, path, phase

    if chosen is None:
        raise ValueError("Provide at least one duration training phase")
    env.prepare()
    _, critic_check = make_duration_validation(env, expected_seeds, angle=angle)
    final_weights, checkpoint = ppo.load_checkpoint(chosen)
    prior_steps = initial_meta["environment_steps"]
    summary = {
        "checkpoint_rule": checkpoint["checkpoint_rule"],
        "development_seeds": expected_seeds,
        "phases": phases,
        "initial_sha256": initial_hash,
        "selected": winner,
        "transitions_collected": sum(p["transitions_collected"] for p in phases),
        "initial_environment_steps": prior_steps,
        "additional_steps_in_selected_lineage": checkpoint["environment_steps"]
        - prior_steps,
        "critic_diagnostic": critic_check(
            initial, final_weights, checkpoint["config"]["gamma"]
        ),
    }
    if angle:
        summary["duration_floor_s"] = duration_floor_s
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / "ppo_drift.npz.tmp"
    shutil.copyfile(chosen, temporary)
    temporary.replace(output / "ppo_drift.npz")
    (output / "selection.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


def select_street_checkpoint(output):
    """Use a wider development panel for the candidate chosen for publication."""
    from env import drift_city_training as env

    env.prepare()
    meta = json.loads((output / "training_run.json").read_text(encoding="utf-8"))
    if meta["domain"] != "street":
        raise ValueError("The extended city comparison requires a city training run")
    seeds = tuple(range(32100, 32132))
    validate = make_validation(env, street=True, seeds=seeds)
    winner, writer = None, None
    with (output / "street_validation.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        for path in sorted((output / "checkpoints").glob("update_*.npz")):
            weights, checkpoint = ppo.load_checkpoint(path)
            update = checkpoint["update"]
            if update < meta["select_after_update"]:
                continue
            report = validate(weights)
            labels = ("map0", "map1", "map2")
            goals = [report[f"policy_{m}_success"] for m in labels]
            joint = [report[f"policy_{m}_with_loaded_brake"] for m in labels]
            outside = [report[f"policy_{m}_outside_corner_duty"] for m in labels]
            score = float(
                6 * np.mean(goals)
                + 2 * min(goals)
                + 2 * np.mean(joint)
                - np.mean(outside)
            )
            row = dict(update=update, full_start_score=score, **report)
            writer = write_row(stream, writer, row)
            if winner is None or score >= winner["full_start_score"]:
                winner = row
                shutil.copyfile(path, output / "ppo_city.npz")
            print(
                f"candidate {update} | goals {goals}, controlled with rear brake {joint}",
                flush=True,
            )
    if winner is None:
        raise ValueError("No eligible checkpoints are present in the run directory")
    summary = {
        "development_seeds": seeds,
        "episodes": 3 * len(seeds),
        "checkpoint_rule": "6 times average map arrival rate + 2 times the lowest map arrival rate + "
        "2 times average rate of arrival after a loaded rear-brake slide and recovery "
        "- average brake duty outside mapped turns. Latest eligible snapshot wins ties.",
        "selected": winner,
        "selected_sha256": hashlib.sha256(
            (output / "ppo_city.npz").read_bytes()
        ).hexdigest(),
    }
    (output / "street_selection.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


def write_row(stream, writer, row):
    if writer is None:
        writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
        writer.writeheader()
    writer.writerow(row)
    stream.flush()
    return writer


def train_policy(
    config,
    output,
    save_every,
    warm_start=None,
    select_after=0,
    domain="course",
    training_map_weights=None,
):
    angle = domain == "street-angle"
    duration = angle or domain == "street-duration"
    street = duration or domain == "street"
    if street:
        from env import drift_city_training as env

        env.prepare()
    else:
        env = drift_course
    if angle:
        reset, step = env.angle_reset, env.angle_step
    elif duration:
        reset, step = env.duration_reset, env.duration_step
    else:
        reset, step = env.reset, env.step
    if training_map_weights is not None:
        probabilities = np.asarray(training_map_weights, dtype=float)
        if (
            not street
            or probabilities.shape != (3,)
            or not np.isfinite(probabilities).all()
            or np.any(probabilities <= 0)
        ):
            raise ValueError(
                "Map sampling requires a city domain and three positive finite weights"
            )
        probabilities = probabilities / probabilities.sum()
        map_logits = jnp.log(jnp.asarray(probabilities, jnp.float32))
        city_reset = reset

        def reset(key):
            map_id = jax.random.categorical(jax.random.fold_in(key, 621), map_logits)
            return city_reset(key, map_id=map_id)

    config = replace(config, horizon=env.HORIZON)
    if (
        min(
            config.num_envs,
            config.rollout,
            config.updates,
            config.minibatches,
            config.epochs,
            config.hidden_size,
            save_every,
        )
        < 1
        or config.learning_rate <= 0
    ):
        raise ValueError("Training dimensions and learning rate must be positive")
    transitions = config.num_envs * config.rollout
    if transitions % config.minibatches or not 0 <= select_after <= config.updates:
        raise ValueError("Use equal minibatches and a valid selection start")
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    if (output / "training.csv").exists():
        raise FileExistsError(
            f"Choose a fresh output directory for this training run: {output}"
        )
    started = perf_counter()
    init_key, reset_key, rollout_key = jax.random.split(
        jax.random.PRNGKey(config.seed), 3
    )
    states, obs = jax.jit(jax.vmap(reset))(jax.random.split(reset_key, config.num_envs))
    if warm_start:
        weights, earlier = ppo.load_checkpoint(warm_start)
        if weights["actor_0_weight"].shape[1] != config.hidden_size or weights[
            "log_std"
        ].shape != (3,):
            raise ValueError(
                "Warm-start weights use a different hidden width or action space"
            )
        weights = drift_ppo.add_sensor_inputs(weights, obs.shape[-1])
        prior_steps = int(earlier.get("environment_steps", 0))
    else:
        weights = drift_ppo.init_weights(init_key, obs.shape[-1], config.hidden_size)
        earlier = {}
        prior_steps = 0
    gradient_steps = config.updates * config.epochs * config.minibatches
    schedule = optax.linear_schedule(
        config.learning_rate, config.learning_rate * 0.15, gradient_steps
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm), optax.adam(schedule, eps=1e-5)
    )
    runner = Runner(
        weights,
        optimizer.init(weights),
        obs,
        states,
        rollout_key,
        jnp.zeros(config.num_envs, jnp.float32),
        jnp.zeros(config.num_envs, jnp.int32),
    )
    placeholders = jnp.arange(config.num_envs)
    update = make_update(
        config,
        (reset, step),
        optimizer,
        step=training_step,
        reset=training_reset,
        action_transform=drift_ppo.physical_action,
    )
    print(
        f"Compiling, {transitions * config.updates:,} PPO transitions on {jax.devices()}...",
        flush=True,
    )
    compiled = update.lower(runner, placeholders).compile()
    if duration:
        validation_seeds = (
            ANGLE_VALIDATION_SEEDS if angle else DURATION_VALIDATION_SEEDS
        )
        validate, critic_check = make_duration_validation(
            env, validation_seeds, angle=angle
        )
    else:
        validate = make_validation(env, street=street)
        validation_seeds = CITY_VALIDATION_SEEDS if street else VALIDATION_SEEDS
    ready = perf_counter()
    best, best_rank = None, None
    train_writer = validation_writer = None
    base = {
        "algorithm": "PPO-Clip on tanh Gaussian latent actions; rectified rear-brake actuator",
        "config": asdict(config),
        "action_size": 3,
        "observation_size": int(obs.shape[-1]),
        "domain": domain,
        "validation_seeds": validation_seeds,
        "select_after_update": select_after,
        "warm_start_sha256": hashlib.sha256(warm_start.read_bytes()).hexdigest()
        if warm_start
        else None,
        "prior_environment_steps": prior_steps,
        "jax_version": jax.__version__,
        "backend": jax.default_backend(),
        "tire_params": asdict(env.PARAMS),
        "control_hz": env.HZ,
        "horizon": env.HORIZON,
        "course_source_sha256": hashlib.sha256(
            Path(env.__file__).read_bytes()
        ).hexdigest(),
        "checkpoint_rule": (
            "On 32 full starts per map, maximise the worst per-map arrivals, total arrivals, then the "
            "mean physical drift seconds on successful trips, in that order. Latest eligible snapshot wins ties."
            if duration
            else "Highest score on fixed development seeds at eligible periodic snapshots, latest tie."
        ),
    }
    if angle:
        base["reward_source_lf_sha256"] = hashlib.sha256(
            Path(env.__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        base["checkpoint_rule"] = (
            "Maximise worst per-map then total arrivals on 32 starts per map. Require at least the initial "
            "driver's mean drift seconds per successful trip minus 0.1 s. Among eligible snapshots maximise "
            "mean per-trip outward body slip angle on confirmed drift ticks, then mean per-trip "
            "angle-time integral divided by trip time. Below the duration floor prefer longer drift; latest exact tie."
        )
    if training_map_weights is not None:
        base["training_map_probabilities"] = probabilities.tolist()
    with (
        (output / "training.csv").open("w", encoding="utf-8", newline="") as log,
        (output / "validation.csv").open(
            "w", encoding="utf-8", newline=""
        ) as validation_log,
    ):
        if duration:
            initial_validation = validate(weights)
            if angle:
                # Later stages carry the original floor in the warm-start metadata.
                duration_floor_s = earlier.get(
                    "duration_floor_s",
                    max(
                        0.0,
                        initial_validation["mean_drift_s_on_arrivals"]
                        - DURATION_TOLERANCE_S,
                    ),
                )
                base["duration_floor_s"] = duration_floor_s
            validation_writer = write_row(
                validation_log, validation_writer, dict(update=0, **initial_validation)
            )
            print(
                f"Initial policy on development starts: {initial_validation}",
                flush=True,
            )
        for i in range(1, config.updates + 1):
            runner, numbers = compiled(runner, placeholders)
            numbers = {
                key: np.asarray(v).item() for key, v in jax.device_get(numbers).items()
            }
            row = dict(
                update=i, environment_steps=prior_steps + i * transitions, **numbers
            )
            train_writer = write_row(log, train_writer, row)
            if i % save_every and i != config.updates:
                continue
            report = validate(runner.weights)
            validation_writer = write_row(
                validation_log, validation_writer, dict(update=i, **report)
            )
            metadata = dict(
                base,
                update=i,
                environment_steps=row["environment_steps"],
                validation=report,
            )
            file = checkpoints / f"update_{i:04d}.npz"
            ppo.save_checkpoint(file, runner.weights, metadata)
            if angle:
                rank = angle_rank(report, duration_floor_s)
            elif duration:
                rank = duration_rank(report)
            else:
                rank = (report["score"],)
            if i >= select_after and (best_rank is None or rank >= best_rank):
                best, best_rank = metadata, rank
                shutil.copyfile(file, output / "ppo_drift.npz")
            if duration:
                angle_text = (
                    f", {report['mean_outward_angle_deg_on_arrivals']:.2f} deg mean body slip"
                    if angle
                    else ""
                )
                print(
                    f"{i:4d}/{config.updates} | {report['arrivals']}/{3 * len(validation_seeds)} goals "
                    f"| {report['mean_drift_s_on_arrivals']:.3f} s of confirmed drift per arrival{angle_text}",
                    flush=True,
                )
                continue
            if street:
                print(
                    f"{i:4d}/{config.updates} city steps {i * transitions:,} | "
                    + " ".join(
                        f"{m}: goals {report[f'policy_{m}_success']:.0%}, "
                        f"braked drifts {report[f'policy_{m}_with_brake']:.0%}"
                        for m in ("map0", "map1", "map2")
                    ),
                    flush=True,
                )
                continue
            print(
                f"{i:4d}/{config.updates} steps {row['environment_steps']:,} | "
                f"successful controlled sharp turns using brake {report['policy_sharp_with_brake']:.0%}, "
                f"blocked {report['disabled_sharp_controlled']:.0%}; "
                f"goals sharp/gentle/straight {report['policy_sharp_success']:.0%}/"
                f"{report['policy_gentle_success']:.0%}/{report['policy_straight_success']:.0%}; "
                f"straight brake duty {report['policy_straight_brake_duty']:.0%}",
                flush=True,
            )
    selected = output / "ppo_drift.npz"
    if duration:
        chosen, _ = ppo.load_checkpoint(selected)
        base["initial_validation"] = initial_validation
        base["critic_diagnostic"] = critic_check(weights, chosen, config.gamma)
    summary = dict(
        **base,
        transitions_collected=transitions * config.updates,
        gradient_updates=gradient_steps,
        selected_update=best["update"],
        selected_environment_steps=best["environment_steps"],
        selected_validation=best["validation"],
        selected_sha256=hashlib.sha256(selected.read_bytes()).hexdigest(),
        setup_compile_seconds=ready - started,
        training_and_validation_seconds=perf_counter() - ready,
    )
    (output / "training_run.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/drift-ppo"))
    parser.add_argument(
        "--domain",
        choices=("course", "street", "street-duration", "street-angle"),
        default="course",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--select-city-checkpoint",
        action="store_true",
        help="Rescore completed city checkpoints on 32 development seeds per map",
    )
    selection.add_argument(
        "--select-duration-runs",
        nargs="+",
        type=Path,
        metavar="PHASE",
        help="Choose among successive duration runs in training order; --warm-start supplies the original weights",
    )
    selection.add_argument(
        "--select-angle-runs",
        nargs="+",
        type=Path,
        metavar="PHASE",
        help="Choose among successive angle runs using the original driver's duration floor",
    )
    parser.add_argument("--save-every", type=int, default=24)
    parser.add_argument("--select-after", type=int, default=0)
    parser.add_argument("--warm-start", type=Path)
    parser.add_argument(
        "--training-map-weights",
        type=float,
        nargs=3,
        metavar=("M0", "M1", "M2"),
        help="Relative sampling weights for training resets on the three city maps",
    )
    for name in (
        "seed",
        "num_envs",
        "rollout",
        "updates",
        "epochs",
        "minibatches",
        "hidden_size",
        "learning_rate",
        "entropy_coefficient",
    ):
        value = getattr(DEFAULTS, name)
        parser.add_argument(
            "--" + name.replace("_", "-"), type=type(value), default=value
        )
    args = vars(parser.parse_args())
    output = args.pop("output")
    if args.pop("select_city_checkpoint"):
        select_street_checkpoint(output)
        return
    angle_phases = args.pop("select_angle_runs")
    phases = args.pop("select_duration_runs") or angle_phases
    if phases:
        if not args["warm_start"]:
            parser.error(
                "Phase selection requires the original --warm-start checkpoint"
            )
        report = select_duration_runs(
            output, phases, args["warm_start"], angle=bool(angle_phases)
        )
        print(json.dumps(report["selected"], indent=2))
        return
    every = args.pop("save_every")
    select_after = args.pop("select_after")
    warm_start = args.pop("warm_start")
    domain = args.pop("domain")
    map_weights = args.pop("training_map_weights")
    train_policy(
        replace(DEFAULTS, **args),
        output,
        every,
        warm_start,
        select_after,
        domain,
        map_weights,
    )


if __name__ == "__main__":
    main()
