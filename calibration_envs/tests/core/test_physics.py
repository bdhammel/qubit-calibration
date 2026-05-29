"""Physics correctness — eigenvalues, ladder ops, T1 decay."""

from __future__ import annotations

import calibration_envs  # noqa: F401  — must import first to configure JAX
import numpy as np
import pytest
from calibration_envs.core import physics
from calibration_envs.core.fidelity import solve_state
from calibration_envs.drag.config import DragEnvConfig
from calibration_envs.drag.pulses import make_drag_envelope
from qiskit_dynamics import Signal


def test_annihilation_operator() -> None:
    a = physics.annihilation(3)
    expected = np.array(
        [
            [0, 1, 0],
            [0, 0, np.sqrt(2)],
            [0, 0, 0],
        ],
        dtype=np.complex128,
    )
    np.testing.assert_allclose(a, expected)


def test_drift_hamiltonian_eigenvalues() -> None:
    """H_drift eigenvalues should be [0, 2π·ν, 2π·(2ν+α)] in rad/s."""
    cfg = DragEnvConfig()
    H = physics.build_static_hamiltonian(cfg)
    eigs = sorted(np.linalg.eigvalsh(H))
    expected = [
        0.0,
        2 * np.pi * cfg.nu_nominal * 1e9,
        2 * np.pi * (2 * cfg.nu_nominal + cfg.alpha) * 1e9,
    ]
    np.testing.assert_allclose(eigs, expected, rtol=1e-10)


def test_solver_builds() -> None:
    cfg = DragEnvConfig()
    solver_noisy = physics.build_solver(
        cfg, T1=cfg.T1, T2=cfg.T2, with_dissipators=True
    )
    solver_unit = physics.build_solver(cfg, with_dissipators=False)
    assert solver_noisy is not None
    assert solver_unit is not None


def test_T1_decay_from_excited_state() -> None:
    """Starting in |1⟩, with zero drive, after time T1 the population should be ≈ 1/e."""
    cfg = DragEnvConfig(shot_noise=None, max_steps=1)
    solver = physics.build_solver(cfg, T1=cfg.T1, T2=cfg.T2, with_dissipators=True)

    rho_initial = np.diag([0.0, 1.0, 0.0]).astype(np.complex128)
    # Long enough to actually see decay; one T1.
    t_evolve = cfg.T1  # seconds
    # Zero-amplitude envelope (just an idle wait)
    env = make_drag_envelope(amp=0.0, sigma=10e-9, beta=0.0, duration_seconds=t_evolve)
    sig = Signal(envelope=env, carrier_freq=cfg.nu_nominal * 1e9, phase=0.0)
    rho_final = solve_state(
        solver, sig, t_evolve, rho_initial, cfg.solver_atol, cfg.solver_rtol
    )
    pops = np.diag(np.asarray(rho_final)).real
    # P1 should be ≈ 1/e ≈ 0.368 within 5%
    assert pops[1] == pytest.approx(1.0 / np.e, rel=0.05), (
        f"Expected P1 ≈ 1/e ≈ 0.368, got {pops[1]:.4f}"
    )
    # P0 should have accumulated the decayed population
    assert pops[0] == pytest.approx(1.0 - 1.0 / np.e, rel=0.05)
