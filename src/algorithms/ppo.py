"""Continuous-action PPO used by the robo-taxi experiment."""

import json
import math
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

ACTION_DIM = 2
LOG_2PI = math.log(2.0 * math.pi)


def init_weights(key, observation_size, hidden_size=48, *, action_size=ACTION_DIM):
    """Two independent tanh MLPs with a state-independent actor log deviation."""
    keys = iter(jax.random.split(key, 6))
    weights = {}
    for prefix, output_size, output_gain in (
        ("actor", action_size, 0.01),
        ("critic", 1, 1.0),
    ):
        sizes = (observation_size, hidden_size, hidden_size, output_size)
        for i, (n_in, n_out) in enumerate(pairwise(sizes)):
            gain = output_gain if i == 2 else math.sqrt(2.0)
            weights[f"{prefix}_{i}_weight"] = jax.nn.initializers.orthogonal(gain)(
                next(keys), (n_in, n_out), jnp.float32
            )
            weights[f"{prefix}_{i}_bias"] = jnp.zeros(n_out, dtype=jnp.float32)
    weights["log_std"] = jnp.full((action_size,), -0.4, dtype=jnp.float32)
    return weights


def _network(weights, prefix, obs):
    x = obs
    for index in (0, 1):
        x = jnp.tanh(x @ weights[f"{prefix}_{index}_weight"] + weights[f"{prefix}_{index}_bias"])
    return x @ weights[f"{prefix}_2_weight"] + weights[f"{prefix}_2_bias"]


def actor(weights, obs):
    return _network(weights, "actor", obs), jnp.clip(weights["log_std"], -4.0, 1.0)


def critic(weights, obs):
    return _network(weights, "critic", obs)[..., 0]


def deterministic_action(weights, observation):
    """Evaluate the squashed latent mean for one observation or a batch."""
    return jnp.tanh(actor(weights, observation)[0])


def gaussian_log_prob(mean, log_std, latent):
    normalized = (latent - mean) * jnp.exp(-log_std)
    return -0.5 * jnp.sum(jnp.square(normalized) + 2.0 * log_std + LOG_2PI, axis=-1)


def sample_action(key, mean, log_std):
    noise = jax.random.normal(key, mean.shape)
    latent = mean + noise * jnp.exp(log_std)
    # The tanh Jacobian is the same for old and new policies at a stored latent.
    # It cancels in PPO's ratio. Storing the latent avoids an unstable atanh.
    return jnp.tanh(latent), latent, gaussian_log_prob(mean, log_std, latent)


def squashed_entropy(key, mean, log_std):
    """One reparameterized Jacobian sample plus exact Gaussian entropy."""
    latent = mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape)
    log_jacobian = 2.0 * (math.log(2.0) - latent - jax.nn.softplus(-2.0 * latent))
    return jnp.sum(log_std + 0.5 * (1.0 + LOG_2PI) + log_jacobian, axis=-1)


def generalized_advantages(
    rewards, values, done, truncated, timeout_value, last_value, gamma, gae_lambda
):
    """GAE for an auto-reset rollout with shape [time, env].

    A clock limit bootstraps from the *pre-reset* observation, but its trace ends.
    A collision or arrival zeroes the bootstrap and ends the trace.
    """
    next_value = jnp.concatenate((values[1:], last_value[None]), axis=0)
    bootstrap = jnp.where(truncated, timeout_value, jnp.where(done, 0.0, next_value))
    delta = rewards + gamma * bootstrap - values

    def accumulate(next_advantage, transition):
        td_error, episode_done = transition
        advantage = td_error + gamma * gae_lambda * (~episode_done) * next_advantage
        return advantage, advantage

    _, advantages = jax.lax.scan(
        accumulate, jnp.zeros_like(last_value), (delta, done), reverse=True
    )
    return advantages, advantages + values


class TrainingBatch(NamedTuple):
    obs: jax.Array
    latent: jax.Array
    old_log_prob: jax.Array
    advantage: jax.Array
    target: jax.Array


def loss(weights, batch, entropy_key, clip_epsilon, value_coefficient, entropy_coefficient):
    mean, log_std = actor(weights, batch.obs)
    log_ratio = gaussian_log_prob(mean, log_std, batch.latent) - batch.old_log_prob
    ratio = jnp.exp(log_ratio)
    clipped = jnp.clip(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon)
    policy_loss = -jnp.minimum(ratio * batch.advantage, clipped * batch.advantage).mean()
    value_loss = 0.5 * jnp.square(critic(weights, batch.obs) - batch.target).mean()
    entropy = squashed_entropy(entropy_key, mean, log_std).mean()
    total = policy_loss + value_coefficient * value_loss - entropy_coefficient * entropy
    metrics = {
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "entropy": entropy,
        "approx_kl": jnp.mean((ratio - 1.0) - log_ratio),
        "clip_fraction": jnp.mean(jnp.abs(ratio - 1.0) > clip_epsilon),
    }
    return total, metrics


def save_checkpoint(path, weights, metadata):
    """Store numeric arrays and JSON, without Python object serialization."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    info = dict(metadata, schema=1)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **jax.device_get(weights), metadata=np.array(json.dumps(info)))
    temporary.replace(path)


def load_checkpoint(path):
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(saved["metadata"].item())
        if metadata.get("schema") != 1:
            raise ValueError("Unsupported robo-taxi checkpoint format")
        weights = {name: jnp.asarray(saved[name]) for name in saved.files if name != "metadata"}
    return weights, metadata
