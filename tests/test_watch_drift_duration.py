from dataclasses import replace

import jax
import numpy as np

from drift_street import HZ
from env.robotaxi import RoboTaxiEnv
from evaluate_drift_duration import advance_clock
from watch_drift_duration import Comparison, DriftClock, FrameState, Trip


def test_playback_confirms_a_slide_and_freezes_a_finished_panel():
    params, template = RoboTaxiEnv.init_params(
        jax.random.key(0), map_id=0, tire_dynamics=True, fps=HZ
    )
    observation, taxi = RoboTaxiEnv.reset(jax.random.key(11), params, template)
    run = total = 0
    frames = [FrameState(taxi, observation, np.zeros(3), DriftClock(0, run, total))]
    for tick, sliding in enumerate((True, True, True, True, False, True, True), 1):
        run, credit = advance_clock(run, sliding)
        total += int(credit)
        state = replace(
            taxi, time=tick, agent_pos=taxi.agent_pos + np.array([0.2 * tick, 0])
        )
        frames.append(
            FrameState(state, observation, np.zeros(3), DriftClock(0, run, total))
        )
    assert [f.clock.seconds()[0] for f in frames] == [0, 0, 0, 0.3, 0.4, 0.4, 0.4, 0.4]
    assert frames[-1].clock.seconds()[1] == 0
    first = Trip(frames[:4], "goal")
    second = Trip(frames, "goal")
    assert first.drift_intervals() == [(0, 3)]
    assert second.drift_intervals() == [(0, 4)]
    playback = Comparison(params, (first, second), 0, 11)
    early = np.asarray(playback.frame(6))
    late = np.asarray(playback.frame(14))
    np.testing.assert_array_equal(early[90:656, :770], late[90:656, :770])
    assert np.any(early[90:656, 794:] != late[90:656, 794:])
