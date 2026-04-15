from __future__ import annotations

import numpy as np
import numpyro
import numpyro.distributions as dist
import pennylane as qml
from gymnasium.utils.env_checker import check_env
import jax.numpy as jnp
from jax import random
from numpyro.infer import MCMC, NUTS

from noisy_qskit import RabiCalibrationEnv


# default.mixed is required for noise channels (density-matrix simulator)
dev = qml.device("default.mixed", wires=1)


@qml.qnode(dev, interface="jax")
def rx_circuit(theta):
    """
    Single-qubit Rx rotation on |0> with T1/T2 noise.
    Returns outcome probabilities [p(|0>), p(|1>)].

    Args:
        theta: rotation angle (rad)
    """
    qml.RX(theta, wires=0)
    return qml.probs(wires=0)


def model_rx(k, shots) -> None:
    """
    Bayesian model for inferring the Rx rotation angle from measurement outcomes.
    The forward model runs an actual quantum circuit (via PennyLane's JAX simulator),
    so this generalises to arbitrary circuits without changing the inference loop.

    Args:
        k:     number of |1> outcomes  (counts)
        shots: total number of measurements (counts)
    """
    theta = numpyro.sample("theta", dist.Normal(0.0, 1.0))  # rad

    probs = rx_circuit(theta)                    # shape (2,): [p(|0>), p(|1>)]
    p_one = jnp.clip(probs[1], 1e-6, 1 - 1e-6)  # keep strictly in (0, 1)

    numpyro.sample("obs", dist.Binomial(total_count=shots, probs=p_one), obs=k)


def main() -> None:
    omega_nominal = 2 * np.pi * 100e3  # Ca-40, 100 kHz
    n_grid = 41  # grid points across t in [0, t_max]
    shots = 1024
    seed = 0
    us = 1e6

    # 1. API conformance check. Use max_steps>1 so check_env's
    # determinism probe (which takes multiple steps) doesn't
    # immediately hit truncation.
    check_env(RabiCalibrationEnv(omega_nominal=omega_nominal, max_steps=16, seed=seed))

    # 2. Grid-search episode: one reset, N_grid steps sweeping t.
    env = RabiCalibrationEnv(
        omega_nominal=omega_nominal,
        omega_calibration_error=0.1,
        detuning_std=0.1 * omega_nominal,
        shots_per_action=shots,
        max_steps=n_grid,
        seed=seed,
    )
    _, info = env.reset(seed=seed)

    pulse_duration = 0.3 / us  # s (= 0.3 μs)
    obs, reward, _, _, info = env.step(np.array([pulse_duration], dtype=np.float32))

    rng_key = random.key(0)
    rng_key, rng_key_ = random.split(rng_key)

    # Run NUTS.
    kernel = NUTS(model_rx)
    num_samples = 2000
    mcmc = MCMC(kernel, num_warmup=1000, num_samples=num_samples)
    k = jnp.array(round(float(obs[0]) * shots))  # obs = [p1, stderr]; reconstruct integer count from p1
    mcmc.run(rng_key_, k=k, shots=shots)
    mcmc.print_summary()
    samples_1 = mcmc.get_samples()

    true_omega = info["true_omega"]
    print(f"Nominal Rabi frequency: {omega_nominal:.3e} rad/s")
    print(f"True Rabi frequency:    {true_omega:.3e} rad/s")
    print(f"Nominal theta:          {omega_nominal * pulse_duration:.4f} rad")
    print(f"True theta:             {true_omega * pulse_duration:.4f} rad")


if __name__ == "__main__":
    main()
