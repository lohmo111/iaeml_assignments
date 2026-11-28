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


def test_tour_advances_after_results_and_restarts_from_map_zero(monkeypatch):
    import pygame
    from PIL import Image

    import record
    from env.robotaxi import RoboTaxiEnv

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setattr(main, "RESULT_HOLD_SECONDS", 0.05)
    original_step = RoboTaxiEnv.step
    starts, terminal_frames = [], {}
    frames_polled = 0
    frame = Image.new("RGB", (32, 32))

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
    monkeypatch.setattr(record, "render_frame", draw)
    monkeypatch.setattr(pygame.event, "get", events)
    main.main(["--ppo-drift-time", "--seed", "42"])
    assert starts == [(0, 42), (1, 42), (2, 42), (0, 43)]
    assert terminal_frames == {(0, 42): 2, (1, 42): 2, (2, 42): 4}
    assert not pygame.display.get_init()
