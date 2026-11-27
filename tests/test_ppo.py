import jax
import jax.numpy as jnp
import numpy as np
import pytest

from algorithms import ppo


def test_gae_separates_goal_timeout_and_unfinished_rollout():
    rewards = jnp.array([1.0, 3.0, 2.0, 4.0])[:, None]
    values = jnp.array([0.0, 2.0, 100.0, -3.0])[:, None]
    done = jnp.array([False, True, True, False])[:, None]
    truncated = jnp.array([False, True, False, False])[:, None]
    timeouts = jnp.array([0.0, 10.0, 0.0, 0.0])[:, None]
    advantages, returns = ppo.generalized_advantages(
        rewards, values, done, truncated, timeouts, jnp.array([5.0]), 1.0, 0.5
    )
    np.testing.assert_allclose(advantages[:, 0], [8.5, 11.0, -98.0, 12.0])
    np.testing.assert_allclose(returns[:, 0], [8.5, 13.0, 2.0, 9.0])


def test_entropy_includes_change_of_variables_and_remains_finite():
    mean = jnp.broadcast_to(jnp.array([0.4, -1.0]), (16384, 2))
    log_std = jnp.array([-0.2, 0.2])
    sample_key, entropy_key, stress_key = jax.random.split(jax.random.key(24), 3)
    action, _, latent_logp = ppo.sample_action(sample_key, mean, log_std)
    empirical = (-latent_logp + jnp.log1p(-jnp.square(action)).sum(axis=-1)).mean()
    estimate = ppo.squashed_entropy(entropy_key, mean, log_std).mean()
    np.testing.assert_allclose(empirical, estimate, atol=0.035)
    assert np.isfinite(ppo.squashed_entropy(stress_key, mean * 100, log_std)).all()


def test_checkpoint_preserves_single_and_batched_deterministic_actions(tmp_path):
    weights = ppo.init_weights(jax.random.PRNGKey(7), 9, hidden_size=12)
    obs = jnp.arange(27, dtype=jnp.float32).reshape(3, 9) / 27
    expected = ppo.deterministic_action(weights, obs)
    path = tmp_path / "policy.npz"
    ppo.save_checkpoint(path, weights, {"seed": 7})
    restored, meta = ppo.load_checkpoint(path)
    assert meta == {"seed": 7, "schema": 1}
    np.testing.assert_array_equal(ppo.deterministic_action(restored, obs), expected)
    np.testing.assert_allclose(ppo.deterministic_action(restored, obs[1]), expected[1], atol=1e-7)
    assert np.all(np.abs(expected) <= 1)


def test_failed_rerun_preserves_completed_outputs(tmp_path, monkeypatch):
    import train

    names = ("training.csv", "ppo_checkpoint.npz", "training_run.json")
    for name in names:
        (tmp_path / name).write_bytes(b"completed")

    def interrupted_fit(config, staging):
        (staging / "training.csv").write_bytes(b"partial")
        raise RuntimeError("interrupted")

    monkeypatch.setattr(train, "_fit", interrupted_fit)
    with pytest.raises(RuntimeError, match="interrupted"):
        train.train(train.Config(), tmp_path)
    assert all((tmp_path / name).read_bytes() == b"completed" for name in names)
