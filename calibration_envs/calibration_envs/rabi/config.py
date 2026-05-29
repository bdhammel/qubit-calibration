"""Config dataclass for the Rabi calibration env."""

from __future__ import annotations

from dataclasses import dataclass

from calibration_envs.core.config import CoreConfig


@dataclass
class RabiEnvConfig(CoreConfig):
    # --- Action ranges (rescaled from [-1, 1]) ---
    # Physical "lab knobs" the agent dials in.
    amp_range: tuple[float, float] = (0.0, 0.4)  # dimensionless drive amp
    duration_range_ns: tuple[float, float] = (
        10.0,
        200.0,
    )  # ns; converted to s internally
    detuning_range_MHz: tuple[float, float] = (
        -5.0,
        5.0,
    )  # MHz; converted to GHz internally

    # --- Hidden per-episode noise sampled at reset() ---
    # T1 and T2 are resampled each reset to model day-to-day device variability.
    # Constraint enforced: T2 < 2*T1 (so T_phi > 0).
    T1_range_us: tuple[float, float] = (80.0, 120.0)  # us
    T2_range_us: tuple[float, float] = (50.0, 80.0)  # us

    # --- Pulse shape ---
    # Gaussian (sin^2) rise/fall on the boxcar to limit spectral leakage,
    # reflecting realistic AWG output filtering. Set to 0.0 for a pure boxcar.
    ramp_ns: float = 2.0

    # --- Measurement (shot-noised P(|1>) is always the reward) ---
    shot_count: int = 1024
    prep_state: int = 0  # measure populations after preparing |prep_state>

    # --- Drift (Ornstein-Uhlenbeck on true qubit frequency) ---
    enable_drift: bool = True
    drift_sigma: float = 1e-5  # GHz per step (~10 kHz)
    drift_pullback: float = 0.01  # dimensionless; tau ~ 100 steps

    # --- Episode ---
    max_steps: int = 200
