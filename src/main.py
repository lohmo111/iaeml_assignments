"""Interactive entry points for the course sandbox and the bicycle environment."""

import argparse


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


def drive_robotaxi(map_id, seed, *, drift=False, autonomous=False, duration=False):
    import jax
    import jax.numpy as jnp
    import numpy as np
    import pygame

    from env.robotaxi import RoboTaxiEnv
    from keyboard_controls import DriftKeyboard
    from record import interpolate_motion, render_frame

    autonomous = autonomous or duration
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
    params, initial = RoboTaxiEnv.init_params(jax.random.PRNGKey(0), map_id=map_id, **options)
    policy = None
    label = "Keyboard / Tire dynamics" if drift else "Keyboard"
    control_hint = None
    if autonomous:
        checkpoint = CITY_CHECKPOINT
        if duration:
            from evaluate_drift_duration import DURATION_CHECKPOINT
            from watch_drift_duration import DriftClock

            checkpoint = DURATION_CHECKPOINT
        weights, _ = load_checkpoint(checkpoint)
        route = prepare_route(initial.path_array, initial.path_arclength)
        observation_width = weights["actor_0_weight"].shape[0]

        @jax.jit
        def policy(taxi, native_obs):
            features, _ = street_policy_observation(
                taxi, route, native_obs, width=observation_width
            )
            value = critic(weights, features) if duration else None
            return policy_action(weights, features), value

        label = "PPO / Sustained drift" if duration else "PPO / Tire dynamics"
        control_hint = "PPO controls the pedals, steering and rear handbrake.    R  next start    Esc  quit"
        if duration:

            @jax.jit
            def update_drift_clock(counter, taxi, collision):
                return counter.advance(taxi, route, params, collision)
    pygame.display.init()
    clock = pygame.time.Clock()
    screen = None
    frames_per_step = max(1, round(40 * params.step_size))
    display_fps = round(frames_per_step / params.step_size)
    caption = "Robo-taxi | W forward / S reverse | Space brake | A/D steer | R restart | Esc quit"
    if drift:
        caption = "Robo-taxi | Tire dynamics | Space brake | Shift rear handbrake"
    if autonomous:
        caption = "Robo-taxi | Trained PPO | R next start | Esc quit"
    pygame.display.set_caption(caption)
    try:
        while True:
            case_key = jax.random.fold_in(jax.random.PRNGKey(seed), map_id)
            reset_key, dynamics_key, _ = jax.random.split(case_key, 3)
            obs, state = RoboTaxiEnv.reset(reset_key, params, initial)
            previous_drift = drift_times = None
            previous_value = state_value = None
            if policy is not None:
                next_action, state_value = policy(state, obs)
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
                    break
                if not at_tick:
                    frame_index += 1
                    continue
                if done:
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
                        next_action, state_value = policy(state, obs)
                    elif duration:
                        state_value = 0.0
                if duration:
                    previous_drift = drift_times
                    counter = update_drift_clock(counter, state, info["collision"])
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotaxi", action="store_true", help="Drive the assignment vehicle")
    parser.add_argument("--drift", action="store_true", help="Drive with tire slip and rear handbrake")
    parser.add_argument("--ppo-drift", action="store_true", help="Watch the trained PPO drive the powered taxi")
    parser.add_argument(
        "--ppo-drift-time", action="store_true", help="Watch the PPO trained for sustained drift and arrival"
    )
    parser.add_argument("--map", type=int, choices=(0, 1, 2), default=0, dest="map_id")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.robotaxi or args.drift or args.ppo_drift or args.ppo_drift_time:
        drive_robotaxi(
            args.map_id, args.seed, drift=args.drift, autonomous=args.ppo_drift, duration=args.ppo_drift_time
        )
    else:
        run_course_example()
