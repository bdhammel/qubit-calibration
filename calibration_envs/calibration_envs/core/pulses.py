"""Shared pulse-envelope types and helpers used by every env's pulses module."""

from __future__ import annotations

from typing import Callable

from jax import Array

# A pulse envelope is a JAX-traceable callable: t (s) -> complex amplitude.
# Used as the ``envelope=`` argument to ``qiskit_dynamics.Signal``.
EnvelopeFn = Callable[[Array], Array]


def round_up_to_16(n: int) -> int:
    """AWG granularity: pulse durations must be a multiple of 16 samples."""
    return int(((n + 15) // 16) * 16)
