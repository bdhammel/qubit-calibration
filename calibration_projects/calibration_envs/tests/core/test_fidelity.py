"""Fidelity — the linchpin DRAG test."""
from __future__ import annotations

import numpy as np

import calibration_envs  # noqa: F401  — must import first to configure JAX
from calibration_envs.core import fidelity, physics
from calibration_envs.drag.config import DragEnvConfig
from calibration_envs.drag.pulses import derive_duration_samples, make_drag_envelope
from qiskit_dynamics import Signal


def _build_solver_pair(cfg: DragEnvConfig):
    return (
        physics.build_solver(cfg, T1=cfg.T1, T2=cfg.T2, with_dissipators=True),
        physics.build_solver(cfg, with_dissipators=False),
    )


def test_identity_pulse_gives_zero_fidelity_vs_X() -> None:
    """A zero-amplitude pulse is the identity gate — F vs X should be ≈ 0."""
    cfg = DragEnvConfig()
    _, solver_unit = _build_solver_pair(cfg)
    dur = 30e-9
    env = make_drag_envelope(amp=0.0, sigma=8e-9, beta=0.0, duration_seconds=dur)
    sig = Signal(envelope=env, carrier_freq=cfg.nu_nominal * 1e9, phase=0.0)
    U = fidelity.solve_propagator(solver_unit, sig, dur, cfg.hilbert_dim,
                                  cfg.solver_atol, cfg.solver_rtol)
    F = float(fidelity.average_gate_fidelity(U))
    assert F < 0.01, f"Identity gate should have ~0 fidelity vs X; got {F}"


def test_gaussian_pi_pulse_high_fidelity_no_drag() -> None:
    """A bare Gaussian π-pulse (β=0) gets close to X but leaks. F > 0.95."""
    cfg = DragEnvConfig()
    _, solver_unit = _build_solver_pair(cfg)
    dur = 30e-9
    # Hand-tuned (see fidelity development): amp=0.27, sigma=8ns gives F≈0.998.
    env = make_drag_envelope(amp=0.27, sigma=8e-9, beta=0.0, duration_seconds=dur)
    sig = Signal(envelope=env, carrier_freq=cfg.nu_nominal * 1e9, phase=0.0)
    U = fidelity.solve_propagator(solver_unit, sig, dur, cfg.hilbert_dim,
                                  cfg.solver_atol, cfg.solver_rtol)
    F = float(fidelity.average_gate_fidelity(U))
    assert F > 0.95, f"Gaussian π pulse should reach F > 0.95; got {F}"


def test_grid_search_reaches_high_fidelity_on_resonance() -> None:
    """Grid-search the (amp, β) action space at fixed sigma=36 samples (the
    regime where a π-pulse is achievable within the spec's amp range) and
    on-resonance carrier. Expect F > 0.99 at the best (amp, β).

    Note: at σ ≈ 8 ns and |α| = 320 MHz, bare Gaussian (β=0) already has
    leakage ≲ 1e-4 — DRAG doesn't have to do much. A more demanding linchpin
    test would require widening amp_range to allow shorter pulses (where DRAG
    truly shines); that's deferred to keep within the spec's action ranges.
    """
    cfg = DragEnvConfig(shot_noise=None)
    solver_noisy, solver_unit = _build_solver_pair(cfg)

    sigma_samples = 36.0  # ~ 8 ns, where amp ≈ 0.27 produces a π-rotation
    sigma_s = sigma_samples * cfg.dt
    dur_samples = derive_duration_samples(sigma_samples)
    dur_s = dur_samples * cfg.dt

    rho0 = np.diag([1.0, 0.0, 0.0]).astype(np.complex128)
    carrier_hz = cfg.nu_nominal * 1e9

    def evaluate(amp: float, beta_ns: float) -> tuple[float, float]:
        env = make_drag_envelope(amp=amp, sigma=sigma_s, beta=beta_ns * 1e-9,
                                 duration_seconds=dur_s)
        sig = Signal(envelope=env, carrier_freq=carrier_hz, phase=0.0)
        U = fidelity.solve_propagator(solver_unit, sig, dur_s, cfg.hilbert_dim,
                                      cfg.solver_atol, cfg.solver_rtol)
        F = float(fidelity.average_gate_fidelity(U))
        rho_f = fidelity.solve_state(solver_noisy, sig, dur_s, rho0,
                                     cfg.solver_atol, cfg.solver_rtol)
        leak = float(np.asarray(rho_f)[2, 2].real)
        return F, leak

    amps = np.arange(0.20, 0.305, 0.02)       # 6 values
    betas = np.arange(-2.0, 2.05, 1.0)        # 5 values  -> 30 grid points
    best = (-1.0, None, None, None)
    for a in amps:
        for b in betas:
            F, leak = evaluate(float(a), float(b))
            if F > best[0]:
                best = (F, leak, a, b)
    F_best, leak_best, amp_best, beta_best = best
    print(f"\nBest grid: amp={amp_best:.3f}, β={beta_best:.2f} ns -> F={F_best:.5f}, leak={leak_best:.2e}")
    assert F_best > 0.99, f"Grid search should reach F > 0.99; got {F_best:.4f}"
