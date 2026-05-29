"""Ornstein–Uhlenbeck drift on the true qubit frequency. See spec §6.

Pure numpy — no JAX. Stochastic measurement and drift live outside the JAX
trace so we don't have to plumb PRNG keys through ``step()``.
"""
from __future__ import annotations

import math

import numpy as np


def ou_step(
    nu_current: float,        # GHz
    nu_nominal: float,        # GHz
    drift_sigma: float,       # GHz / step
    drift_pullback: float,    # dimensionless
    rng: np.random.Generator,
) -> float:
    """Advance the true qubit frequency by one OU step.

        ν_{t+1} = ν_t + drift_sigma · randn() − drift_pullback · (ν_t − ν_nominal)

    Returns the new ν in GHz.
    """
    noise = drift_sigma * rng.standard_normal()
    pull = drift_pullback * (nu_current - nu_nominal)
    return float(nu_current + noise - pull)


def ou_stationary_std(drift_sigma: float, drift_pullback: float) -> float:
    """Stationary distribution standard deviation of the OU process.

    For ν_{t+1} = ν_t − k·(ν_t − μ) + σ·ξ, the stationary variance is
    σ² / (1 − (1 − k)²) = σ² / (2k − k²). For small k this is ≈ σ² / (2k).
    """
    k = drift_pullback
    return drift_sigma / math.sqrt(2.0 * k - k * k)


def sample_initial_nu(
    nu_nominal: float,
    drift_sigma: float,
    drift_pullback: float,
    rng: np.random.Generator,
) -> float:
    """Draw an initial ν from a uniform spanning ±5·σ_stationary around nominal.

    Spec §6: "re-initializes ν_0 ~ Uniform over the OU stationary distribution
    range ν_nominal ± 5 · drift_sigma · sqrt(1/(2·drift_pullback))".
    """
    half_range = 5.0 * drift_sigma * math.sqrt(1.0 / (2.0 * drift_pullback))
    return float(nu_nominal + rng.uniform(-half_range, half_range))
