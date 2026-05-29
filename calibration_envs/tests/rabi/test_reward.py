"""Reward = shot-noised P(|1>): zero amp -> reward ~ 0; pi-pulse -> reward ~ 1."""

from __future__ import annotations

import math

import calibration_envs  # noqa: F401
import numpy as np
from calibration_envs.rabi import RabiCalibrationEnv, RabiEnvConfig


def _b(v: float, lo: float, hi: float) -> float:
    return 2.0 * (v - lo) / (hi - lo) - 1.0


def _action(
    cfg: RabiEnvConfig, amp: float, dur_ns: float, det_MHz: float
) -> np.ndarray:
    return np.array(
        [
            _b(amp, *cfg.amp_range),
            _b(dur_ns, *cfg.duration_range_ns),
            _b(det_MHz, *cfg.detuning_range_MHz),
        ],
        dtype=np.float32,
    )


def test_zero_amp_reward_is_near_zero() -> None:
    """amp=0 -> no rotation, P1 = 0 exactly; reward within shot-noise SE."""
    cfg = RabiEnvConfig(enable_drift=False, shot_count=1024)
    env = RabiCalibrationEnv(cfg)
    env.reset(seed=0)
    env._nu_true = cfg.nu_nominal  # nail it down so the pulse is on-resonance
    obs, reward, _, _, info = env.step(_action(cfg, amp=0.0, dur_ns=50.0, det_MHz=0.0))
    # SE for binomial proportion at p=0: sqrt(p(1-p)/N) = 0; allow 5/N margin
    assert reward <= 5.0 / cfg.shot_count
    assert info["p1_exact"] == 0.0


def test_pi_pulse_reward_near_thermal_ceiling() -> None:
    """At amp=0.10, dur=50ns the pulse is a near-perfect pi (theta=2pi*r*amp*dur).

    With T1=100us and ~50ns pulse, decay during the pulse is negligible. The
    *measurement-time* decay isn't modelled here (the env reports populations
    at the end of the pulse), so the expected P1 ceiling is ~ 1.
    """
    # Pin T1/T2 to fixed values via narrow ranges so the test is deterministic
    cfg = RabiEnvConfig(
        enable_drift=False,
        shot_count=8192,
        T1_range_us=(100.0, 100.0),
        T2_range_us=(80.0, 80.0),
    )
    env = RabiCalibrationEnv(cfg)
    env.reset(seed=0)
    env._nu_true = cfg.nu_nominal
    _, reward, _, _, info = env.step(_action(cfg, amp=0.1, dur_ns=50.0, det_MHz=0.0))
    # Hand-tuned pi-pulse: F > 0.99 (verified empirically) and reward close to 1.
    assert info["fidelity"] > 0.99
    se = math.sqrt(info["p1_exact"] * (1 - info["p1_exact"]) / cfg.shot_count)
    assert reward >= info["p1_exact"] - 5 * se - 1e-6
    assert reward > 0.95


def test_random_rollout_rewards_in_unit_interval() -> None:
    cfg = RabiEnvConfig(max_steps=50)
    env = RabiCalibrationEnv(cfg)
    env.reset(seed=1)
    for _ in range(50):
        _, reward, _, trunc, _ = env.step(env.action_space.sample())
        assert 0.0 <= reward <= 1.0
        if trunc:
            break
