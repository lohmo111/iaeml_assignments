"""Three learned continuous controls on the powered car's tire model."""

import jax.numpy as jnp

from algorithms import ppo


def init_weights(key, observation_size, hidden_size=48):
    weights = ppo.init_weights(key, observation_size, hidden_size, action_size=3)
    # A moderate forward bias and a released brake get the first rollouts moving.
    # Every bias and standard deviation remains trainable.
    weights["actor_2_bias"] = jnp.array([0.35, 0.0, -0.30], jnp.float32)
    weights["log_std"] = jnp.array([-0.40, -0.45, -0.08], jnp.float32)
    return weights


def physical_action(squashed):
    """Map the third latent control to brake pressure, with exact release at zero.

    PPO operates on the sampled Gaussian latents, including the negative
    latents whose physical pressure is zero. Its probability ratio is thus
    evaluated before this many-to-one actuator map.
    """
    return squashed.at[..., 2].set(jnp.maximum(squashed[..., 2], 0.0))


def policy_action(weights, observation):
    """Run just the trained actor, for a single state or a batch."""
    return physical_action(ppo.deterministic_action(weights, observation))


def add_sensor_inputs(weights, observation_size):
    """Keep the old policy and critic outputs exactly when extra sensors are appended."""
    used = weights["actor_0_weight"].shape[0]
    if used > observation_size:
        raise ValueError("A policy cannot discard input channels during transfer")
    if used == observation_size:
        return weights
    result = dict(weights)
    for prefix in ("actor", "critic"):
        key = prefix + "_0_weight"
        result[key] = jnp.pad(weights[key], ((0, observation_size - used), (0, 0)))
    # The deterministic policy is preserved; reopen exploration on the new domain.
    result["log_std"] = jnp.maximum(weights["log_std"], jnp.array([-0.8, -0.9, -0.65]))
    return result
