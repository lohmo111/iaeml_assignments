from dataclasses import replace
from types import SimpleNamespace

import jax
import numpy as np
import pytest

import watch_drift_duration as viewer
from drift_street import HZ
from env.robotaxi import RoboTaxiEnv
from evaluate_drift_duration import advance_clock
from record import format_body_angle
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


def recorded_trip(outcome="goal"):
    frames = [
        FrameState(
            SimpleNamespace(time=tick),
            np.zeros(1),
            np.zeros(3),
            DriftClock(0, tick if tick < 4 else 0, 3 if tick >= 3 else 0),
        )
        for tick in range(5)
    ]
    return Trip(frames, outcome)


@pytest.mark.parametrize(
    ("arguments", "maps"),
    [
        ([], [0, 1, 2]),
        (["--all-maps"], [0, 1, 2]),
        (["--map", "2"], [2]),
        (["--angle"], [0, 1, 2]),
    ],
)
def test_cli_records_requested_maps_in_order(monkeypatch, arguments, maps):
    monkeypatch.setattr("sys.argv", ["watch_drift_duration.py", *arguments])
    weights = {"actor_0_weight": np.zeros((33, 1)), "actor_2_bias": np.zeros(3)}
    selected = []

    def select(path):
        selected.append(path)
        return weights, {}

    monkeypatch.setattr(viewer, "load_checkpoint", select)
    monkeypatch.setattr(
        viewer,
        "collect_trips",
        lambda models, map_id, seed, measure_angle=False: (None, [recorded_trip()] * 2),
    )
    written = []
    monkeypatch.setattr(
        viewer,
        "save_video",
        lambda target, segments: written.append(
            (
                target.name,
                [s.map_id for s in segments],
                segments[0].angle,
                segments[0].seed,
            )
        ),
    )
    viewer.main()
    angle = "--angle" in arguments
    expected_seed = viewer.FIRST_ANGLE_SEED if angle else viewer.FIRST_TEST_SEED
    assert written == [
        (
            "all-maps.mp4" if len(maps) > 1 else "city-comparison.mp4",
            maps,
            angle,
            expected_seed,
        )
    ]
    assert selected == (
        [viewer.DURATION_CHECKPOINT, viewer.ANGLE_CHECKPOINT]
        if angle
        else [viewer.CITY_CHECKPOINT, viewer.DURATION_CHECKPOINT]
    )


@pytest.mark.parametrize(
    ("field", "wrong"), [("steps", "5"), ("drift_ticks", "2"), ("success", "False")]
)
def test_recorded_trip_must_agree_with_its_policy_and_map(field, wrong):
    trips = [recorded_trip(), recorded_trip("collision")]
    goal = {
        "steps": "4",
        "drift_ticks": "3",
        "success": "True",
        "collision": "False",
        "timeout": "False",
    }
    collision = {**goal, "success": "False", "collision": "True"}
    rows = {("original", 1, 78000): goal, ("sustained", 1, 78000): collision}
    viewer.verify_trips(trips, 1, 78000, rows)
    with pytest.raises(ValueError, match="missing original, map 2"):
        viewer.verify_trips(trips, 2, 78000, rows)
    goal[field] = wrong
    with pytest.raises(ValueError, match="mismatch for original, map 1"):
        viewer.verify_trips(trips, 1, 78000, rows)


@pytest.mark.parametrize(
    ("u", "v", "expected"),
    [
        (0, 0, "—"),
        (0, 4, "+90.0°"),
        (4, 4, "+45.0°"),
        (4, -4, "-45.0°"),
        (-4, 4, "+135.0°"),
    ],
)
def test_body_angle_display_follows_ground_velocity(u, v, expected):
    assert format_body_angle(u, v) == expected


def test_angle_recording_checks_both_policy_names_and_the_measured_angles():
    trip = recorded_trip()
    trip.frames[-1] = trip.frames[-1]._replace(clock=DriftClock(0, 0, 3, 0, 90))
    stats = {
        "steps": "4",
        "drift_ticks": "3",
        "success": "True",
        "collision": "False",
        "timeout": "False",
        "mean_body_angle_deg": "30",
        "body_angle_integral_deg_s": "9",
    }
    rows = {(name, 2, 44): dict(stats) for name in ("duration", "angle")}
    viewer.verify_trips([trip, trip], 2, 44, rows, angle=True)
    rows["angle", 2, 44]["mean_body_angle_deg"] = "20"
    with pytest.raises(ValueError, match="Body angle mismatch for angle, map 2"):
        viewer.verify_trips([trip, trip], 2, 44, rows, angle=True)
