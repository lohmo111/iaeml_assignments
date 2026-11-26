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


def drive_robotaxi(map_id, seed):
    import jax
    import jax.numpy as jnp
    import numpy as np
    import pygame

    from env.robotaxi import RoboTaxiEnv
    from record import render_frame

    params, initial = RoboTaxiEnv.init_params(jax.random.PRNGKey(0), map_id=map_id)
    pygame.display.init()
    clock = pygame.time.Clock()
    screen = None
    caption = "Robo-taxi | W/S accelerate/brake | A/D steer | R new episode | Esc quit"
    pygame.display.set_caption(caption)
    try:
        while True:
            case_key = jax.random.fold_in(jax.random.PRNGKey(seed), map_id)
            reset_key, dynamics_key, _ = jax.random.split(case_key, 3)
            obs, state = RoboTaxiEnv.reset(reset_key, params, initial)
            trail = [np.asarray(state.agent_pos)]
            action = jnp.zeros(2, dtype=jnp.float32)
            total = 0.0
            done = False
            status = "Running"
            while True:
                frame = render_frame(
                    params,
                    state,
                    obs,
                    action,
                    trail,
                    label="Keyboard",
                    map_id=map_id,
                    seed=seed,
                    outcome=status,
                    episode_return=total,
                )
                if screen is None:
                    screen = pygame.display.set_mode(frame.size)
                screen.blit(pygame.image.frombuffer(frame.tobytes(), frame.size, "RGB"), (0, 0))
                pygame.display.flip()
                clock.tick(round(1 / params.step_size))
                events = pygame.event.get()
                if any(
                    e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE)
                    for e in events
                ):
                    return
                if any(e.type == pygame.KEYDOWN and e.key == pygame.K_r for e in events):
                    seed += 1
                    break
                if done:
                    continue
                keys = pygame.key.get_pressed()
                acceleration = int(keys[pygame.K_w] or keys[pygame.K_UP]) - int(
                    keys[pygame.K_s] or keys[pygame.K_DOWN]
                )
                steering = int(keys[pygame.K_a] or keys[pygame.K_LEFT]) - int(
                    keys[pygame.K_d] or keys[pygame.K_RIGHT]
                )
                action = jnp.array([acceleration, steering], dtype=jnp.float32)
                step_key = jax.random.fold_in(dynamics_key, state.time)
                obs, state, reward, done, info = RoboTaxiEnv.step(step_key, state, action, params)
                trail.append(np.asarray(state.agent_pos))
                total += float(reward)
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
    parser.add_argument("--map", type=int, choices=(0, 1, 2), default=0, dest="map_id")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.robotaxi:
        drive_robotaxi(args.map_id, args.seed)
    else:
        run_course_example()
