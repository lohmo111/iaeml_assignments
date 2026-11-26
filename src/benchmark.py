"""Compare serial and vectorized dispatch for the same fixed-action JAX rollouts."""

import argparse
import json
import platform
from operator import itemgetter
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from env.robotaxi import RoboTaxiEnv


def elapsed(call):
    start = perf_counter()
    result = jax.block_until_ready(call())
    return perf_counter() - start, result


def benchmark(lanes, steps, repeats):
    template_key, reset_key, action_key, transition_key = jax.random.split(
        jax.random.PRNGKey(921), 4
    )
    params, template = RoboTaxiEnv.init_params(template_key, map_id=0)
    actions = jax.random.uniform(action_key, (lanes, steps, 2), minval=-1.0, maxval=1.0)
    step_keys = jax.random.split(transition_key, (lanes, steps))
    _, batch_states = jax.vmap(RoboTaxiEnv.reset, in_axes=(0, None, None))(
        jax.random.split(reset_key, lanes), params, template
    )

    def rollout(state, actions_i, keys_i):
        def transition(carry, inputs):
            state, alive, reward_sum = carry
            action, key = inputs
            _, new_state, reward, done, _ = RoboTaxiEnv.step(key, state, action, params)
            state = jax.tree.map(lambda new, old: jnp.where(alive, new, old), new_state, state)
            return (state, alive & ~done, reward_sum + jnp.where(alive, reward, 0.0)), None

        (last, _, total), _ = jax.lax.scan(
            transition, (state, jnp.bool_(True), jnp.float32(0)), (actions_i, keys_i)
        )
        return jnp.concatenate((RoboTaxiEnv.get_observation(last, params), total[None]))

    serial_rollout = jax.jit(rollout)
    batch_rollout = jax.jit(jax.vmap(rollout))
    inputs = [
        (jax.tree.map(itemgetter(i), batch_states), actions[i], step_keys[i]) for i in range(lanes)
    ]
    jax.block_until_ready((inputs, actions, step_keys, batch_states))

    def serial():
        return [serial_rollout(*lane) for lane in inputs]

    def vectorized():
        return batch_rollout(batch_states, actions, step_keys)

    first_serial, serial_result = elapsed(serial)
    first_batched, batched_result = elapsed(vectorized)
    sequential = np.stack(serial_result)
    parallel = np.asarray(batched_result)
    np.testing.assert_allclose(sequential, parallel, rtol=2e-5, atol=2e-5)
    serial_times, batch_times = [], []
    for i in range(repeats):
        order = [(serial, serial_times), (vectorized, batch_times)]
        if i % 2:
            order.reverse()
        for call, samples in order:
            samples.append(elapsed(call)[0])
    serial_median, batch_median = median(serial_times), median(batch_times)
    return {
        "jax": jax.__version__,
        "device": str(jax.devices()[0]),
        "platform": platform.platform(),
        "lanes": lanes,
        "steps": steps,
        "repeats": repeats,
        "map": 0,
        "seed": 921,
        "serial_first_s": first_serial,
        "batched_first_s": first_batched,
        "serial_times_s": serial_times,
        "batched_times_s": batch_times,
        "serial_median_s": serial_median,
        "batched_median_s": batch_median,
        "serial_over_batched": serial_median / batch_median,
        "max_abs_difference": float(np.max(np.abs(parallel - sequential))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lanes", type=int, default=48)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("artifacts/benchmark.json"))
    args = parser.parse_args()
    if min(args.lanes, args.steps, args.repeats) <= 0:
        parser.error("lanes, steps, and repeats must be positive")
    result = benchmark(args.lanes, args.steps, args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(
        f"serial {1000 * result['serial_median_s']:.2f} ms, "
        f"batched {1000 * result['batched_median_s']:.2f} ms, ratio {result['serial_over_batched']:.2f}"
    )


if __name__ == "__main__":
    main()
