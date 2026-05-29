"""JAX-native DRAG envelope."""
from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from calibration_envs.core.pulses import EnvelopeFn, round_up_to_16


def make_drag_envelope(
    amp: float,
    sigma: float,         # s, Gaussian width
    beta: float,
    duration_seconds: float,
) -> EnvelopeFn:
    """Return a vectorised callable t -> complex DRAG envelope value.

    Envelope: ε(t) = Ω(t) + i·β·dΩ/dt, with Ω(t) the centred Gaussian.

    Captures ``amp``, ``sigma``, ``beta``, ``duration_seconds`` by closure;
    JAX traces through them. No qiskit.pulse involvement.
    """
    t_c = duration_seconds / 2.0  # centre, s

    def envelope(t: Array) -> Array:
        gauss = amp * jnp.exp(-((t - t_c) ** 2) / (2.0 * sigma**2))
        d_gauss = -((t - t_c) / sigma**2) * gauss  # analytic derivative
        return gauss + 1j * beta * d_gauss

    return envelope


def derive_duration_samples(sigma_samples: float) -> int:
    """duration_samples = round_up_16(4 * sigma_samples)."""
    return round_up_to_16(int(jnp.ceil(4.0 * sigma_samples)))
