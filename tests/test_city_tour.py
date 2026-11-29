import pytest

import main


@pytest.mark.parametrize(
    ("arguments", "map_id", "all_maps"),
    [
        (["--ppo-drift-time"], 0, True),
        (["--ppo-drift-time", "--all-maps"], 0, True),
        (["--ppo-drift-time", "--map", "0"], 0, False),
        (["--ppo-drift-time", "--map", "2"], 2, False),
        (["--ppo-drift"], 0, False),
        (["--drift"], 0, False),
        (["--robotaxi"], 0, False),
    ],
)
def test_selected_maps_reach_live_driver(monkeypatch, arguments, map_id, all_maps):
    calls = []
    monkeypatch.setattr(
        main, "drive_robotaxi", lambda *args, **kwargs: calls.append((args, kwargs))
    )
    main.main([*arguments, "--seed", "78000"])
    ((args, kwargs),) = calls
    assert args == (map_id, 78000)
    assert kwargs["all_maps"] is all_maps


def test_no_arguments_starts_original_course_example(monkeypatch):
    opened = []
    monkeypatch.setattr(main, "run_course_example", lambda: opened.append(True))
    main.main([])
    assert opened == [True]


@pytest.mark.parametrize(
    ("arguments", "duration_only"),
    [
        (["--ppo-model", "duration"], True),
        (["--ppo-model", "duration-angle"], False),
        (["--ppo-drift-time"], False),
        (["--ppo-drift-time", "--duration-only"], True),
    ],
)
def test_tour_advances_after_results_and_restarts_from_map_zero(
    monkeypatch, arguments, duration_only
):
    import pygame
    from PIL import Image

    import record
    from algorithms import ppo
    from env.robotaxi import RoboTaxiEnv
    from evaluate_drift_angle import ANGLE_CHECKPOINT
    from evaluate_drift_duration import DURATION_CHECKPOINT

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setattr(main, "RESULT_HOLD_SECONDS", 0.05)
    original_step = RoboTaxiEnv.step
    original_load = ppo.load_checkpoint
    starts, terminal_frames = [], {}
    frames_polled = 0
    frame = Image.new("RGB", (32, 32))

    def load_selected(path):
        assert path == (DURATION_CHECKPOINT if duration_only else ANGLE_CHECKPOINT)
        return original_load(DURATION_CHECKPOINT)

    def finish_on_first_tick(*args):
        obs, state, reward, _, info = original_step(*args)
        return obs, state, reward, True, {**info, "success": True}

    def draw(
        params,
        state,
        obs,
        action,
        trail,
        *,
        map_id,
        seed,
        outcome,
        drift_times,
        **options,
    ):
        episode = (map_id, seed)
        assert options["show_body_angle"]
        if not starts or starts[-1] != episode:
            assert int(state.time) == 0 and drift_times == (0.0, 0.0)
            starts.append(episode)
        if outcome == "Goal reached":
            terminal_frames[episode] = terminal_frames.get(episode, 0) + 1
        return frame

    def events():
        nonlocal frames_polled
        frames_polled += 1
        if frames_polled > 50:
            return [pygame.event.Event(pygame.QUIT)]
        if starts[-1] == (0, 43):
            return [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)]
        if terminal_frames.get((2, 42), 0) == 4:
            return [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r)]
        return []

    monkeypatch.setattr(RoboTaxiEnv, "step", staticmethod(finish_on_first_tick))
    monkeypatch.setattr(ppo, "load_checkpoint", load_selected)
    monkeypatch.setattr(record, "render_frame", draw)
    monkeypatch.setattr(pygame.event, "get", events)
    main.main([*arguments, "--seed", "42"])
    assert starts == [(0, 42), (1, 42), (2, 42), (0, 43)]
    assert terminal_frames == {(0, 42): 2, (1, 42): 2, (2, 42): 4}
    assert not pygame.display.get_init()


def test_duration_only_requires_the_duration_driver():
    with pytest.raises(SystemExit):
        main.main(["--duration-only"])
