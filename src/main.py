"""Interactive entry points for the course sandbox and the bicycle environment."""

import argparse
from functools import partial

CITY_MAPS = (0, 1, 2)
RESULT_HOLD_SECONDS = 1.5


def run_course_example():
    import jax

    from env.base import BaseEnv
    from utils.autoreset import AutoResetWrapper
    from utils.renderer import PygameFrontend

    params, initial = BaseEnv.init_params(
        key=jax.random.PRNGKey(0),
        map_id=1,
        max_steps=1000,
        discretization_scale=1,
        path_length=100,
        fps=60,
        perception_radius=5.0,
        num_ray_sensors=32,
    )
    env = AutoResetWrapper(BaseEnv, params, initial)
    PygameFrontend(env, params, initial, eval_mode=False).run()


def read_driving_keys(events, *, capture_taps):
    import pygame

    keys = pygame.key.get_pressed()
    # Keep taps that started and finished between two drift-mode frames.
    tapped = {e.key for e in events if e.type == pygame.KEYDOWN} if capture_taps else set()

    def down(*bindings):
        return any(keys[key] or key in tapped for key in bindings)

    drive = int(down(pygame.K_w, pygame.K_UP)) - int(down(pygame.K_s, pygame.K_DOWN))
    steer = int(down(pygame.K_a, pygame.K_LEFT)) - int(down(pygame.K_d, pygame.K_RIGHT))
    return drive, steer, down(pygame.K_SPACE), down(pygame.K_LSHIFT, pygame.K_RSHIFT)


def drive_robotaxi(
    map_id, seed, *, drift=False, autonomous=False, duration=False, all_maps=False, duration_only=False
):
    import jax
    import jax.numpy as jnp
    import numpy as np
    import pygame

    from env.robotaxi import RoboTaxiEnv
    from keyboard_controls import DriftKeyboard
    from record import interpolate_motion, render_frame

    autonomous = autonomous or duration
    angle = duration and not duration_only
    # At 40 Hz a quick tap reaches the tires in one 25 ms tick.
    options = {"tire_dynamics": True, "fps": 40, "max_steps": 1440} if drift else {}
    if autonomous:
        from algorithms.drift_ppo import policy_action
        from algorithms.ppo import critic, load_checkpoint
        from drift_street import (
            CITY_CHECKPOINT,
            HORIZON,
            HZ,
            prepare_route,
            street_policy_observation,
        )

        options = {"tire_dynamics": True, "fps": HZ, "max_steps": HORIZON}
    policy = None
    label = "Keyboard / Tire dynamics" if drift else "Keyboard"
    control_hint = None
    if autonomous:
        checkpoint = CITY_CHECKPOINT
        if duration:
            from evaluate_drift_angle import ANGLE_CHECKPOINT
            from evaluate_drift_duration import DURATION_CHECKPOINT
            from watch_drift_duration import DriftClock

            checkpoint = ANGLE_CHECKPOINT if angle else DURATION_CHECKPOINT
        weights, _ = load_checkpoint(checkpoint)
        observation_width = weights["actor_0_weight"].shape[0]

        @jax.jit
        def policy(taxi, native_obs, route):
            features, _ = street_policy_observation(
                taxi, route, native_obs, width=observation_width
            )
            value = critic(weights, features) if duration else None
            return policy_action(weights, features), value

        label = "PPO / Sustained drift" if duration else "PPO / Tire dynamics"
        if angle:
            label = "PPO / Drift time + angle"
        control_hint = "PPO controls the pedals, steering and rear handbrake.    R  next start    Esc  quit"
        if duration:

            @partial(jax.jit, static_argnames=("params",))
            def update_drift_clock(counter, taxi, route, params, collision):
                return counter.advance(taxi, route, params, collision, measure_angle=angle)

    map_ids = CITY_MAPS if all_maps else (map_id,)
    maps = []
    for city_id in map_ids:
        params, initial = RoboTaxiEnv.init_params(jax.random.PRNGKey(0), map_id=city_id, **options)
        route = prepare_route(initial.path_array, initial.path_arclength) if autonomous else None
        maps.append((params, initial, route))

    pygame.display.init()
    clock = pygame.time.Clock()
    screen = None
    caption = "Robo-taxi | W forward / S reverse | Space brake | A/D steer | R restart | Esc quit"
    if drift:
        caption = "Robo-taxi | Tire dynamics | Space brake | Shift rear handbrake"
    if autonomous:
        caption = "Robo-taxi | Trained PPO | R next start | Esc quit"
    map_index = 0
    try:
        while True:
            map_id = map_ids[map_index]
            params, initial, route = maps[map_index]
            frames_per_step = max(1, round(40 * params.step_size))
            display_fps = round(frames_per_step / params.step_size)
            more_maps = map_index + 1 < len(map_ids)
            if all_maps:
                transition_hint = (
                    f"Map {map_ids[map_index + 1]} follows the result"
                    if more_maps else "Final result stays on screen"
                )
                control_hint = (
                    f"Tour {map_index + 1}/{len(map_ids)}     {transition_hint}"
                    "     R  new tour / next seed     Esc  quit"
                )
                pygame.display.set_caption(f"Robo-taxi | City tour | Map {map_id} | Seed {seed}")
            else:
                pygame.display.set_caption(caption)
            case_key = jax.random.fold_in(jax.random.PRNGKey(seed), map_id)
            reset_key, dynamics_key, _ = jax.random.split(case_key, 3)
            obs, state = RoboTaxiEnv.reset(reset_key, params, initial)
            previous_drift = drift_times = None
            previous_value = state_value = None
            if policy is not None:
                next_action, state_value = policy(state, obs, route)
                previous_value = state_value
            if duration:
                counter = DriftClock.start(state, route)
                previous_drift = drift_times = counter.seconds()
            trail = [np.asarray(state.agent_pos)]
            previous_state, previous_obs = state, obs
            frame_index = frames_per_step
            controls = DriftKeyboard() if drift else None
            action = jnp.zeros(3 if params.tire_dynamics else 2, dtype=jnp.float32)
            previous_total = total = 0.0
            done = False
            result_frames = 0
            status = "Running"
            while True:
                at_tick = frame_index == frames_per_step
                view, view_obs = interpolate_motion(
                    previous_state, state, previous_obs, obs, frame_index / frames_per_step
                )
                visible_trail = trail if at_tick else [*trail[:-1], np.asarray(view.agent_pos)]
                frame = render_frame(
                    params,
                    view,
                    view_obs,
                    action,
                    visible_trail,
                    label=label,
                    map_id=map_id,
                    seed=seed,
                    outcome=status if at_tick else "Running",
                    episode_return=total if at_tick else previous_total,
                    control_hint=control_hint,
                    drift_times=drift_times if at_tick else previous_drift,
                    state_value=state_value if at_tick else previous_value,
                    show_body_angle=duration,
                )
                if screen is None:
                    screen = pygame.display.set_mode(frame.size)
                screen.blit(pygame.image.frombuffer(frame.tobytes(), frame.size, "RGB"), (0, 0))
                pygame.display.flip()
                clock.tick(display_fps)
                events = pygame.event.get()
                if any(
                    e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE)
                    for e in events
                ):
                    return
                if any(e.type == pygame.KEYDOWN and e.key == pygame.K_r for e in events):
                    seed += 1
                    map_index = 0
                    break
                if not at_tick:
                    frame_index += 1
                    continue
                if done:
                    if more_maps:
                        result_frames += 1
                        if result_frames >= round(display_fps * RESULT_HOLD_SECONDS):
                            map_index += 1
                            break
                    continue
                if policy is not None:
                    action = next_action
                else:
                    drive, steer, brake, handbrake = read_driving_keys(events, capture_taps=drift)
                    if drift:
                        command = controls.update(
                            params.step_size, float(state.speed), drive=drive, steer=steer,
                            brake=brake, handbrake=handbrake,
                        )
                    else:
                        command = (-np.sign(float(state.speed)) if brake else drive, steer)
                    action = jnp.asarray(command, dtype=jnp.float32)
                step_key = jax.random.fold_in(dynamics_key, state.time)
                previous_state, previous_obs, previous_total = state, obs, total
                obs, state, reward, done, info = RoboTaxiEnv.step(step_key, state, action, params)
                if policy is not None:
                    previous_value = state_value
                    if not done or (duration and info["truncated"]):
                        next_action, state_value = policy(state, obs, route)
                    elif duration:
                        state_value = 0.0
                if duration:
                    previous_drift = drift_times
                    counter = update_drift_clock(counter, state, route, params, info["collision"])
                    drift_times = counter.seconds()
                trail.append(np.asarray(state.agent_pos))
                total += float(reward)
                frame_index = 1
                if done:
                    if info["success"]:
                        status = "Goal reached"
                    elif info["collision"]:
                        status = "Collision"
                    else:
                        status = "Time limit"
    finally:
        pygame.display.quit()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotaxi", action="store_true", help="Drive the assignment vehicle")
    parser.add_argument("--drift", action="store_true", help="Drive with tire slip and rear handbrake")
    parser.add_argument("--ppo-drift", action="store_true", help="Watch the trained PPO drive the powered taxi")
    city_models = parser.add_mutually_exclusive_group()
    city_models.add_argument(
        "--ppo-model", choices=("duration", "duration-angle"),
        help="Watch the city PPO trained for drift duration or for duration and body angle",
    )
    city_models.add_argument(
        "--ppo-drift-time", action="store_true", help="Watch the PPO trained for drift duration, body angle and arrival"
    )
    parser.add_argument(
        "--duration-only", action="store_true", help="Use the duration-reward PPO with --ppo-drift-time"
    )
    maps = parser.add_mutually_exclusive_group()
    maps.add_argument("--map", type=int, choices=CITY_MAPS, dest="map_id", help="Stay on one city map")
    maps.add_argument(
        "--all-maps", action="store_true",
        help="Watch PPO drive maps 0, 1 and 2 with the same seed (default for the drift-duration models)",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    duration = args.ppo_drift_time or args.ppo_model is not None
    if args.duration_only and not args.ppo_drift_time:
        parser.error("--duration-only requires --ppo-drift-time")
    if args.all_maps and not (args.ppo_drift or duration):
        parser.error("--all-maps requires --ppo-model, --ppo-drift-time or --ppo-drift")
    if args.robotaxi or args.drift or args.ppo_drift or duration:
        drive_robotaxi(
            0 if args.map_id is None else args.map_id,
            args.seed,
            drift=args.drift,
            autonomous=args.ppo_drift,
            duration=duration,
            duration_only=args.duration_only or args.ppo_model == "duration",
            all_maps=args.all_maps or (duration and args.map_id is None),
        )
    else:
        run_course_example()


if __name__ == "__main__":
    main()
