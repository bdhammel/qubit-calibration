"""JAX-native Rabi envelope: boxcar with optional sin^2 rise/fall ramps.

The envelope is defined on ``[0, duration_seconds]`` (which is the solver's
integration interval). No explicit "0 outside" mask is applied: combining
``jnp.where`` ramps with an extra arithmetic mask was empirically observed
to silently zero out the dynamics in ``qiskit_dynamics.Solver`` (likely via
adjoint/JVP tracing through the discontinuous mask). The ramped form is
naturally zero at ``t = 0`` and ``t = duration_seconds``; the pure boxcar
is constant ``amp`` throughout the interval.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from calibration_envs.core.pulses import EnvelopeFn


def make_rabi_envelope(
    amp: float,
    duration_seconds: float,
    ramp_seconds: float = 0.0,
) -> EnvelopeFn:
    """Return a JAX-traceable t -> complex envelope value.

    Pure boxcar (``ramp_seconds == 0``): constant height ``amp``.

    With sin^2 ramps (``ramp_seconds > 0``): rise from 0 to ``amp`` over
    [0, ramp] as ``amp * sin^2(pi*t/(2*ramp))``, flat plateau over
    [ramp, duration-ramp], fall from ``amp`` back to 0 over
    [duration-ramp, duration] as ``amp * sin^2(pi*(duration-t)/(2*ramp))``.
    C^1 continuous and exactly zero at the integration endpoints.
    """
    pure_boxcar = ramp_seconds <= 0.0

    def envelope(t: Array) -> Array:
        if pure_boxcar:
            return jnp.full_like(t, amp, dtype=jnp.complex128)
        rise = jnp.sin(jnp.pi * t / (2.0 * ramp_seconds)) ** 2
        fall = jnp.sin(jnp.pi * (duration_seconds - t) / (2.0 * ramp_seconds)) ** 2
        plateau = jnp.ones_like(t)
        inner = jnp.where(
            t < ramp_seconds,
            rise,
            jnp.where(t > duration_seconds - ramp_seconds, fall, plateau),
        )
        return (amp * inner).astype(jnp.complex128)

    return envelope
