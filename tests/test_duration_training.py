import jax.numpy as jnp
import numpy as np

from algorithms import ppo
from env.drift_city_training import DRIFT_REWARD_PER_SECOND, duration_credit
from train_drift_policy import confirmed_drift_ticks, duration_rank


def test_confirmed_seconds_keep_the_first_two_ticks_of_a_sustained_slide():
    drift = np.array(
        [
            [1, 1, 0, 0, 0, 1, 0, 0],
            [1, 1, 1, 0, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 1, 1, 1],
        ],
        dtype=bool,
    )
    np.testing.assert_array_equal(confirmed_drift_ticks(drift), [0, 7, 3])


def test_drift_time_breaks_ties_only_after_map_and_total_arrival_counts():
    def rank(worst, total, seconds):
        return duration_rank(
            {
                "worst_map_arrivals": worst,
                "arrivals": total,
                "mean_drift_s_on_arrivals": seconds,
            }
        )

    assert rank(31, 94, 0.2) > rank(30, 94, 9.1)
    assert rank(31, 95, 0.2) > rank(31, 94, 9.1)
    assert rank(32, 96, 2.1) > rank(32, 96, 1.9)


def test_duration_reward_raises_value_target_before_the_manoeuvre_within_its_episode():
    # The first trip ends on tick 1. In the second, the car starts turning after tick 2.
    slid = [False, False, False, True, True, True, True, False]
    ticks, bonuses = 0, []
    for eligible in slid:
        ticks, seconds = duration_credit(ticks, eligible, 0.1)
        bonuses.append(float(seconds) * DRIFT_REWARD_PER_SECOND)
    done = jnp.array([False, True, False, False, False, False, False, True])[:, None]
    rewards = jnp.where(done, 55.0, 0.0)
    gamma, gae_lambda = 0.99, 0.95

    def targets(reward):
        return ppo.generalized_advantages(
            reward,
            jnp.zeros_like(rewards),
            done,
            jnp.zeros_like(done),
            jnp.zeros_like(rewards),
            jnp.zeros(1),
            gamma,
            gae_lambda,
        )

    off, on = targets(rewards), targets(rewards + jnp.array(bonuses)[:, None])
    weight = gamma * gae_lambda
    expected = DRIFT_REWARD_PER_SECOND * (0.3 * weight**3 + 0.1 * weight**4)
    for without, with_drift in zip(off, on):
        delta = np.asarray(with_drift - without)[:, 0]
        np.testing.assert_array_equal(delta[[0, 1, 7]], 0.0)
        np.testing.assert_allclose(delta[2], expected, atol=1e-5)
