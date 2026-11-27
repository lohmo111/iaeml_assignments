import jax
import jax.numpy as jnp
import numpy as np
from PIL import ImageColor

from algorithms.drift_ppo import init_weights
from env.drift_course import OBSERVATION_SIZE
from record import GRID, MOVING
from watch_drift_policy import FRAME_SIZE, Playback, paired_episodes


def test_paired_playback_uses_same_start_and_masks_only_handbrake():
    weights = init_weights(jax.random.key(7), OBSERVATION_SIZE)
    weights["actor_2_weight"] = jnp.zeros_like(weights["actor_2_weight"])
    weights["actor_2_bias"] = jnp.array([0.9, 0.55, 0.8])
    bend, (driven, masked) = paired_episodes(weights, 91000, "tight", "left")
    np.testing.assert_array_equal(driven.samples[0].position, masked.samples[0].position)
    assert driven.samples[1].requested == masked.samples[1].requested
    assert driven.samples[1].handbrake > 0.5
    assert all(s.handbrake == 0 for s in masked.samples)
    assert not np.allclose(driven.samples[3].position, masked.samples[3].position)

    playback = Playback(bend, (driven, masked), 91000, "tight", "left")
    frame = playback.frame(4)
    assert frame.size == FRAME_SIZE
    assert frame.getpixel((30, 599)) == ImageColor.getrgb(MOVING)
    assert frame.getpixel((608, 599)) == ImageColor.getrgb(GRID)
    delta = playback.road.xy(np.array([5.0, 5.0])) - playback.road.xy(np.zeros(2))
    np.testing.assert_allclose(delta, [5 * playback.road.scale, -5 * playback.road.scale])
