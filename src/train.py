"""Train a continuous-action PPO policy on the three robo-taxi maps."""

import argparse
import csv
import hashlib
import json
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from algorithms import ppo
from env.robotaxi import RoboTaxiEnv


@dataclass(frozen=True)
class Config:
    seed: int = 11
    num_envs: int = 48
    rollout: int = 64
    updates: int = 896
    epochs: int = 4
    minibatches: int = 8
    hidden_size: int = 48
    horizon: int = 240
    learning_rate: float = 0.0004
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coefficient: float = 0.005
    value_coefficient: float = 0.5
    max_grad_norm: float = 0.5


class Runner(NamedTuple):
    weights: dict
    opt_state: Any
    obs: jax.Array
    env_state: Any
    key: jax.Array
    episode_return: jax.Array
    episode_length: jax.Array


class Transition(NamedTuple):
    obs: jax.Array
    latent: jax.Array
    old_log_prob: jax.Array
    value: jax.Array
    reward: jax.Array
    done: jax.Array
    truncated: jax.Array
    timeout_value: jax.Array
    success: jax.Array
    collision: jax.Array
    completed_return: jax.Array
    completed_length: jax.Array


def build_tasks(config):
    # Each map accounts for exactly one third of all collected transitions.
    maps = [
        RoboTaxiEnv.init_params(jax.random.PRNGKey(0), i, max_steps=config.horizon)
        for i in range(3)
    ]
    stacked = jax.tree.map(lambda *items: jnp.stack(items), *[template for _, template in maps])
    lane_ids = jnp.arange(config.num_envs) % len(maps)
    return maps[0][0], jax.tree.map(lambda leaf: leaf[lane_ids], stacked)


def choose_lanes(mask, yes, no):
    def select(a, b):
        shape = (mask.shape[0],) + (1,) * (a.ndim - 1)
        return jnp.where(mask.reshape(shape), a, b)

    return jax.tree.map(select, yes, no)


def make_update(
    config, env_params, optimizer, *, step=RoboTaxiEnv.step, reset=RoboTaxiEnv.reset,
    action_transform=None,
):
    batch_size = config.num_envs * config.rollout
    batched_step = jax.vmap(
        lambda key, state, action: step(key, state, action, env_params)
    )
    batched_reset = jax.vmap(lambda key, template: reset(key, env_params, template))

    def update(runner, templates):
        weights = runner.weights

        def collect(carry, _):
            obs, state, key, ep_return, ep_length = carry
            key, action_key, step_key, reset_key = jax.random.split(key, 4)
            mean, log_std = ppo.actor(weights, obs)
            action, latent, log_prob = ppo.sample_action(action_key, mean, log_std)
            if action_transform is not None:
                action = action_transform(action)
            value = ppo.critic(weights, obs)
            final_obs, next_state, reward, done, info = batched_step(
                jax.random.split(step_key, config.num_envs), state, action
            )
            truncated = info["truncated"]
            timeout_value = jax.lax.cond(
                jnp.any(truncated),
                lambda: ppo.critic(weights, final_obs),
                lambda: jnp.zeros_like(value),
            )
            ep_return = ep_return + reward
            ep_length = ep_length + 1
            record = Transition(
                obs,
                latent,
                log_prob,
                value,
                reward,
                done,
                truncated,
                timeout_value,
                info["success"],
                info["collision"],
                jnp.where(done, ep_return, 0.0),
                jnp.where(done, ep_length, 0),
            )

            def reset_completed():
                fresh_obs, fresh_state = batched_reset(
                    jax.random.split(reset_key, config.num_envs), templates
                )
                return choose_lanes(done, (fresh_obs, fresh_state), (final_obs, next_state))

            next_obs, next_state = jax.lax.cond(
                jnp.any(done), reset_completed, lambda: (final_obs, next_state)
            )
            carry = (
                next_obs,
                next_state,
                key,
                jnp.where(done, 0.0, ep_return),
                jnp.where(done, 0, ep_length),
            )
            return carry, record

        carry, trajectory = jax.lax.scan(
            collect,
            (
                runner.obs,
                runner.env_state,
                runner.key,
                runner.episode_return,
                runner.episode_length,
            ),
            length=config.rollout,
        )
        next_obs, next_env_state, key, ep_return, ep_length = carry
        advantages, targets = ppo.generalized_advantages(
            trajectory.reward,
            trajectory.value,
            trajectory.done,
            trajectory.truncated,
            trajectory.timeout_value,
            ppo.critic(weights, next_obs),
            config.gamma,
            config.gae_lambda,
        )
        normalized = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        batch = ppo.TrainingBatch(
            trajectory.obs, trajectory.latent, trajectory.old_log_prob, normalized, targets
        )
        flat = jax.tree.map(lambda x: x.reshape((batch_size,) + x.shape[2:]), batch)

        def epoch(carry, _):
            current, optimizer_state, key = carry
            key, shuffle_key, entropy_key = jax.random.split(key, 3)
            indices = jax.random.permutation(shuffle_key, batch_size).reshape(
                config.minibatches, -1
            )
            entropy_keys = jax.random.split(entropy_key, config.minibatches)

            def optimize(carry, inputs):
                params, opt_state = carry
                indices, entropy_key = inputs
                mini = jax.tree.map(lambda x: x[indices], flat)
                (_, metrics), grads = jax.value_and_grad(ppo.loss, has_aux=True)(
                    params,
                    mini,
                    entropy_key,
                    config.clip_epsilon,
                    config.value_coefficient,
                    config.entropy_coefficient,
                )
                updates, opt_state = optimizer.update(grads, opt_state, params)
                return (optax.apply_updates(params, updates), opt_state), metrics

            optimized, metrics = jax.lax.scan(
                optimize, (current, optimizer_state), (indices, entropy_keys)
            )
            return (*optimized, key), metrics

        (weights, opt_state, key), losses = jax.lax.scan(
            epoch, (weights, runner.opt_state, key), length=config.epochs
        )
        metrics = jax.tree.map(jnp.mean, losses)
        metrics.update(
            {
                "episodes": trajectory.done.sum(),
                "successes": trajectory.success.sum(),
                "collisions": trajectory.collision.sum(),
                "timeouts": trajectory.truncated.sum(),
                "completed_return_sum": trajectory.completed_return.sum(),
                "completed_length_sum": trajectory.completed_length.sum(),
                "mean_step_reward": trajectory.reward.mean(),
                "explained_variance": 1.0
                - jnp.var(targets - trajectory.value) / (jnp.var(targets) + 1e-8),
            }
        )
        return Runner(
            weights, opt_state, next_obs, next_env_state, key, ep_return, ep_length
        ), metrics

    return jax.jit(update)


def train(config, output):
    if (
        min(
            config.num_envs,
            config.rollout,
            config.updates,
            config.epochs,
            config.minibatches,
            config.hidden_size,
            config.horizon,
        )
        < 1
    ):
        raise ValueError("Training dimensions must be positive")
    if config.num_envs % 3 or (config.num_envs * config.rollout) % config.minibatches:
        raise ValueError("Use an equal number of lanes per map and equally sized minibatches")
    if not 0 <= config.seed < 2**32 or config.learning_rate <= 0:
        raise ValueError("Use a 32-bit unsigned seed and a positive learning rate")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # Stage all artifacts before replacing a previously completed run.
    with TemporaryDirectory(prefix=".ppo-run-", dir=output) as directory:
        staging = Path(directory)
        throughput = _fit(config, staging)
        for name in ("training.csv", "ppo_checkpoint.npz", "training_run.json"):
            (staging / name).replace(output / name)
    print(f"Saved {output / 'ppo_checkpoint.npz'} at {throughput:.0f} steps/s.", flush=True)


def _fit(config, output):
    started = perf_counter()
    env_params, templates = build_tasks(config)
    init_key, reset_key, rollout_key = jax.random.split(jax.random.PRNGKey(config.seed), 3)
    reset_many = jax.jit(
        jax.vmap(lambda key, template: RoboTaxiEnv.reset(key, env_params, template))
    )
    obs, state = reset_many(jax.random.split(reset_key, config.num_envs), templates)
    weights = ppo.init_weights(init_key, obs.shape[-1], config.hidden_size)
    gradient_steps = config.updates * config.epochs * config.minibatches
    schedule = optax.linear_schedule(
        config.learning_rate, config.learning_rate * 0.1, gradient_steps
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm), optax.adam(schedule, eps=1e-5)
    )
    runner = Runner(
        weights,
        optimizer.init(weights),
        obs,
        state,
        rollout_key,
        jnp.zeros(config.num_envs, jnp.float32),
        jnp.zeros(config.num_envs, jnp.int32),
    )
    update = make_update(config, env_params, optimizer)
    print("Compiling collection, GAE and policy updates...", flush=True)
    compiled = update.lower(runner, templates).compile()
    jax.block_until_ready(runner)
    ready = perf_counter()
    transitions = config.num_envs * config.rollout
    print(
        f"Setup and compilation took {ready - started:.1f} s; collecting {transitions * config.updates:,} transitions.",
        flush=True,
    )
    counters = ("episodes", "successes", "collisions", "timeouts")
    totals = {name: 0 for name in counters}
    with (output / "training.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = None
        for i in range(1, config.updates + 1):
            runner, metrics = compiled(runner, templates)
            values = {name: np.asarray(x).item() for name, x in jax.device_get(metrics).items()}
            for name in counters:
                totals[name] += values[name]
            episodes = values["episodes"]
            sum_return = values.pop("completed_return_sum")
            sum_length = values.pop("completed_length_sum")
            row = {
                "update": i,
                "env_steps": i * transitions,
                "training_seconds": perf_counter() - ready,
                **values,
                "mean_episode_return": sum_return / episodes if episodes else "",
                "mean_episode_length": sum_length / episodes if episodes else "",
                "success_rate": values["successes"] / episodes if episodes else "",
            }
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            if i == 1 or i % 16 == 0 or i == config.updates:
                print(
                    f"update {i:3d}/{config.updates} | episodes {episodes} | goals {values['successes']} "
                    f"| collisions {values['collisions']} | elapsed {row['training_seconds']:.1f} s",
                    flush=True,
                )
    elapsed = perf_counter() - ready
    checkpoint_info = {
        "algorithm": "PPO with tanh Gaussian actions",
        "config": asdict(config),
        "environment": asdict(env_params),
        "maps": [0, 1, 2],
        "observation_size": int(obs.shape[-1]),
        "action_size": ppo.ACTION_DIM,
        "checkpoint_selection": "Final update of the fixed training budget",
        "environment_steps": config.updates * transitions,
        "gradient_steps": gradient_steps,
    }
    checkpoint = output / "ppo_checkpoint.npz"
    ppo.save_checkpoint(checkpoint, runner.weights, checkpoint_info)
    metadata = {
        **checkpoint_info,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "completed_episodes": totals,
        "setup_compile_seconds": ready - started,
        "training_seconds": elapsed,
        "steps_per_second": config.updates * transitions / elapsed,
        "software": {
            "python": platform.python_version(),
            "jax": jax.__version__,
            "optax": optax.__version__,
            "backend": jax.default_backend(),
        },
    }
    (output / "training_run.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return metadata["steps_per_second"]


def main():
    defaults = Config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    for field in (
        "seed",
        "num_envs",
        "rollout",
        "updates",
        "epochs",
        "minibatches",
        "horizon",
        "hidden_size",
        "learning_rate",
    ):
        default = getattr(defaults, field)
        parser.add_argument("--" + field.replace("_", "-"), type=type(default), default=default)
    args = vars(parser.parse_args())
    output = args.pop("output")
    train(Config(**args), output)


if __name__ == "__main__":
    main()
