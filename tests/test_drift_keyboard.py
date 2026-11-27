from collections import defaultdict
from dataclasses import replace

import jax
import numpy as np
import pytest
from PIL import ImageColor

from env.robotaxi import RoboTaxiEnv
from keyboard_controls import DriftKeyboard
from main import read_driving_keys
from record import VELOCITY, interpolate_motion, render_frame


def test_drift_reads_a_tap_that_finished_between_frames(monkeypatch):
    import pygame

    held = defaultdict(bool, {pygame.K_LEFT: True})
    monkeypatch.setattr(pygame.key, "get_pressed", lambda: held)
    events = [
        pygame.event.Event(kind, key=key)
        for key in (pygame.K_w, pygame.K_RSHIFT)
        for kind in (pygame.KEYDOWN, pygame.KEYUP)
    ]
    assert read_driving_keys(events, capture_taps=True) == (1, 1, False, True)
    assert read_driving_keys(events, capture_taps=False) == (0, 1, False, False)


def test_key_duration_controls_pedal_and_steering_in_simulated_seconds():
    dt = 1 / 40
    keys = DriftKeyboard()
    tap = keys.update(dt, 0, drive=1, steer=1)
    assert tap == pytest.approx((0.05, 0.075, 0))
    for _ in range(9):
        held = keys.update(dt, 0, drive=1, steer=1)
    slower_clock = DriftKeyboard()
    for _ in range(5):
        coarser = slower_clock.update(2 * dt, 0, drive=1, steer=1)
    assert held == pytest.approx((0.50, 0.75, 0))
    assert coarser == pytest.approx(held)
    assert keys.update(dt, 0) == pytest.approx((0.40, 0.65, 0))
    for _ in range(40):
        final = keys.update(dt, 0, drive=-1, steer=-1)
    assert final == pytest.approx((-1, -1, 0))


def test_space_brakes_in_either_direction_and_shift_is_independent():
    for direction in (-1, 1):
        keys = DriftKeyboard()
        for _ in range(25):
            keys.update(0.025, direction, drive=direction)
        brake_only = keys.update(0.025, direction, drive=direction, brake=True)
        assert brake_only == pytest.approx((-direction * 0.15, 0, 0))
        both = keys.update(0.025, direction, drive=direction, brake=True, handbrake=True)
        assert both == pytest.approx((-direction * 0.30, 0, 1))
        for _ in range(12):
            parked = keys.update(0.025, 0, drive=direction, brake=True)
            assert parked == (0, 0, 0)
    assert DriftKeyboard().update(0.025, 2, drive=1, handbrake=True) == pytest.approx((0.05, 0, 1))


def test_drift_frame_draws_measured_velocity_and_rear_brake():
    params, template = RoboTaxiEnv.init_params(jax.random.key(0), tire_dynamics=True)
    obs = np.ones(24)
    moving = replace(
        template, agent_pos=np.array([27, 12]), agent_forward_dir=np.array([1, 0]),
        speed=4.0, lateral_speed=2.0, yaw_rate=0.1,
    )
    opposite = replace(moving, lateral_speed=-2.0, yaw_rate=-0.3)
    midpoint, _ = interpolate_motion(moving, opposite, obs, obs, 0.5)
    assert midpoint.lateral_speed == pytest.approx(0)
    assert midpoint.yaw_rate == pytest.approx(-0.1)

    def frame(state, action):
        image = render_frame(
            params, state, obs, action, [], label="Keyboard", seed=0, map_id=0,
        )
        return np.asarray(image)

    left, right = frame(moving, (0, 0)), frame(opposite, (0, 0))
    braked = frame(moving, (0, 0, 1))
    map_box = (slice(120, 495), slice(35, 812))
    colour = ImageColor.getrgb(VELOCITY)
    arrows = [np.nonzero(np.all(pic[map_box] == colour, axis=2)) for pic in (left, right)]
    assert arrows[0][0].mean() < arrows[1][0].mean()
    assert arrows[0][1].max() == arrows[1][1].max()
    np.testing.assert_array_equal(left[map_box], braked[map_box])
    assert np.any(left[328:350, 1000:1090] != braked[328:350, 1000:1090])
