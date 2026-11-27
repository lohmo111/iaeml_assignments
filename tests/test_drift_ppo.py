import jax
import jax.numpy as jnp
import numpy as np

from algorithms import drift_ppo, ppo


def test_brake_has_true_release_and_continuous_pressure_without_changing_driving_channels():
    actions = jnp.array([[-0.3, 0.8, -0.2], [0.2, -0.4, 0.0], [0.8, 0.6, 0.37]])
    result = drift_ppo.physical_action(actions)
    np.testing.assert_array_equal(result[:, :2], actions[:, :2])
    np.testing.assert_allclose(result[:, 2], [0, 0, 0.37])


def test_checkpoint_restores_all_three_actor_outputs(tmp_path):
    weights = drift_ppo.init_weights(jax.random.key(7), 17)
    obs = jax.random.normal(jax.random.key(3), (8, 17))
    file = tmp_path / "drift.npz"
    ppo.save_checkpoint(file, weights, {"action_size": 3})
    saved, meta = ppo.load_checkpoint(file)
    assert meta["action_size"] == 3 and saved["log_std"].shape == (3,)
    expected = drift_ppo.physical_action(ppo.deterministic_action(weights, obs))
    np.testing.assert_array_equal(expected, drift_ppo.policy_action(saved, obs))


def test_appending_lidar_preserves_the_pretrained_policy_and_value():
    weights = drift_ppo.init_weights(jax.random.key(9), 17)
    weights["log_std"] = jnp.full((3,), -2.0)
    observations = jax.random.uniform(jax.random.key(4), (10, 33))
    expanded = drift_ppo.add_sensor_inputs(weights, 33)
    original = observations[:, :17]
    np.testing.assert_allclose(drift_ppo.policy_action(expanded, observations),
                               drift_ppo.policy_action(weights, original), atol=1e-7)
    np.testing.assert_allclose(ppo.critic(expanded, observations),
                               ppo.critic(weights, original), atol=1e-6)
    np.testing.assert_array_equal(expanded["actor_0_weight"][17:], 0.0)
    assert (expanded["log_std"] > weights["log_std"]).all()
