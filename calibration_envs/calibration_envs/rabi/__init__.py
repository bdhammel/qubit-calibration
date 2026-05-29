"""Rabi-oscillation pulse calibration environment.

Goal: find the drive amplitude / duration / detuning that implements an X-gate.
Lab-realistic action space (amp, duration_ns, detuning_MHz); reward is the
shot-noised P(|1>) measured after the pulse.
"""

from __future__ import annotations

from calibration_envs.rabi.config import RabiEnvConfig

__all__ = ["RabiEnvConfig"]

try:
    from calibration_envs.rabi.env import RabiCalibrationEnv  # noqa: F401

    __all__.append("RabiCalibrationEnv")
except ImportError:
    pass
