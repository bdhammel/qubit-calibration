"""Per-episode T1/T2 randomization + T1 actually drives decay."""

from __future__ import annotations

import calibration_envs  # noqa: F401
import jax.numpy as jnp
import numpy as np
import pytest
from calibration_envs.core import fidelity, physics
from calibration_envs.rabi import RabiCalibrationEnv, RabiEnvConfig
from calibration_envs.rabi.pulses import make_rabi_envelope
from qiskit_dynamics import Signal


def test_T1_T2_resampled_each_reset_within_range() -> None:
    cfg = RabiEnvConfig()
    env = RabiCalibrationEnv(cfg)
    T1_lo_s, T1_hi_s = cfg.T1_range_us[0] * 1e-6, cfg.T1_range_us[1] * 1e-6
    T2_lo_s, T2_hi_s = cfg.T2_range_us[0] * 1e-6, cfg.T2_range_us[1] * 1e-6

    T1_samples, T2_samples = [], []
    for seed in range(100):
        _, info = env.reset(seed=seed)
        T1_samples.append(info["T1"])
        T2_samples.append(info["T2"])
        # always in range
        assert T1_lo_s <= info["T1"] <= T1_hi_s
        assert T2_lo_s <= info["T2"] <= T2_hi_s
        # invariant: T2 < 2*T1 (so T_phi > 0)
        assert info["T2"] < 2 * info["T1"]

    # span most of each range
    T1_arr = np.asarray(T1_samples)
    T2_arr = np.asarray(T2_samples)
    assert T1_arr.min() < T1_lo_s + 0.1 * (T1_hi_s - T1_lo_s)
    assert T1_arr.max() > T1_hi_s - 0.1 * (T1_hi_s - T1_lo_s)
    assert T2_arr.min() < T2_lo_s + 0.1 * (T2_hi_s - T2_lo_s)
    assert T2_arr.max() > T2_hi_s - 0.1 * (T2_hi_s - T2_lo_s)


def test_T1_pinned_drives_decay_to_inv_e_after_t1() -> None:
    """With T1 pinned and a zero-drive idle pulse from |1> for duration T1,
    P1 should decay to ~1/e."""
    cfg = RabiEnvConfig()
    T1_pinned = 80e-6
    T2_pinned = 60e-6
    solver = physics.build_solver(
        cfg, T1=T1_pinned, T2=T2_pinned, with_dissipators=True
    )

    rho1 = np.diag([0.0, 1.0, 0.0]).astype(np.complex128)
    # Idle: zero-amplitude pulse for duration T1
    env_fn = make_rabi_envelope(amp=0.0, duration_seconds=T1_pinned, ramp_seconds=0.0)
    sig = Signal(envelope=env_fn, carrier_freq=cfg.nu_nominal * 1e9, phase=0.0)
    rho_f = fidelity.solve_state(
        solver, sig, T1_pinned, rho1, cfg.solver_atol, cfg.solver_rtol
    )
    pops = np.diag(np.asarray(rho_f)).real
    assert pops[1] == pytest.approx(1.0 / np.e, rel=0.05)
    assert pops[0] == pytest.approx(1.0 - 1.0 / np.e, rel=0.05)
