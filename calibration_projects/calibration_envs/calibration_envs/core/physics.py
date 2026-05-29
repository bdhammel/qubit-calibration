"""Transmon Hamiltonian + qiskit_dynamics Solver factory.

Hamiltonian and operator definitions are shared by every env (drag, rabi, ...).
``build_solver`` and ``build_dissipators`` take T1/T2 as explicit kwargs rather
than reading them off the config, so envs that resample T1/T2 each episode
(e.g. rabi) can rebuild the solver with the freshly-sampled values.
"""
from __future__ import annotations

import numpy as np
from qiskit_dynamics import Solver

from calibration_envs.core.config import CoreConfig

GHz_to_Hz: float = 1.0e9  # multiplicative conversion factor


def annihilation(dim: int) -> np.ndarray:
    """Bosonic annihilation operator on a `dim`-dimensional Fock space.

    a|n> = sqrt(n)|n-1>. Returns a (dim, dim) complex matrix.
    """
    return np.diag(np.sqrt(np.arange(1, dim, dtype=np.float64)), k=1).astype(np.complex128)


def build_static_hamiltonian(cfg: CoreConfig) -> np.ndarray:
    """H_drift = 2π·ν·a†a + π·α·a†a·(a†a − 1), in rad/s.

    Eigenvalues for the qutrit: [0, 2π·ν, 2π·(2ν + α)] (in rad/s).
    """
    dim = cfg.hilbert_dim
    a = annihilation(dim)
    adag = a.conj().T
    N = adag @ a  # number operator
    I = np.eye(dim, dtype=np.complex128)
    nu_Hz = cfg.nu_nominal * GHz_to_Hz       # Hz
    alpha_Hz = cfg.alpha * GHz_to_Hz         # Hz
    H = 2.0 * np.pi * nu_Hz * N + np.pi * alpha_Hz * (N @ (N - I))
    return H


def build_drive_operator(cfg: CoreConfig) -> np.ndarray:
    """H_drive = 2π·r·(a + a†), in rad/s, at unit drive amplitude."""
    dim = cfg.hilbert_dim
    a = annihilation(dim)
    adag = a.conj().T
    r_Hz = cfg.r * GHz_to_Hz                 # Hz
    return 2.0 * np.pi * r_Hz * (a + adag)


def t_phi_from_t1_t2(T1: float, T2: float) -> float:
    """Pure dephasing time, s: 1/T_phi = 1/T2 - 1/(2*T1)."""
    return 1.0 / (1.0 / T2 - 1.0 / (2.0 * T1))


def build_dissipators(*, T1: float, T2: float, hilbert_dim: int) -> list[np.ndarray]:
    """Lindblad collapse operators: L_T1 = √(1/T1)·a, L_Tphi = √(2/T_phi)·a†a.

    Units: each L has dimensions of √(rate) = s^(−1/2). The Lindblad master
    equation has terms LρL† − ½{L†L, ρ} with units 1/s, matching dρ/dt.
    """
    a = annihilation(hilbert_dim)
    adag = a.conj().T
    N = adag @ a
    T_phi = t_phi_from_t1_t2(T1, T2)
    L_T1 = np.sqrt(1.0 / T1) * a
    L_Tphi = np.sqrt(2.0 / T_phi) * N
    return [L_T1, L_Tphi]


def build_solver(
    cfg: CoreConfig,
    *,
    T1: float | None = None,
    T2: float | None = None,
    with_dissipators: bool = True,
) -> Solver:
    """Construct a qiskit_dynamics Solver.

    Two solvers are typically needed per env: a noisy one (with_dissipators=True,
    T1/T2 required) for state evolution under the Lindblad equation, and a
    unitary one (with_dissipators=False) for computing the propagator used in
    gate-fidelity side-metrics. Passing ``y0=Operator(I)`` to a solver that
    has dissipators does NOT give the unitary propagator — it returns a
    near-identity matrix instead, because the dissipators leak into the
    operator equation.

    - Rotating frame at H_drift removes the fast carrier oscillation; ODE step
      sizes are set by the envelope, not the carrier.
    - RWA cutoff at 2·ν_nominal drops counter-rotating terms.
    - array_library="jax" makes the underlying solve JIT-compatible.
    """
    H_drift = build_static_hamiltonian(cfg)
    H_drive = build_drive_operator(cfg)

    kwargs = dict(
        static_hamiltonian=H_drift,
        hamiltonian_operators=[H_drive],
        rotating_frame=H_drift,
        rwa_cutoff_freq=2.0 * cfg.nu_nominal * GHz_to_Hz,   # Hz
        array_library="jax",
    )
    if with_dissipators:
        if T1 is None or T2 is None:
            raise ValueError("T1 and T2 are required when with_dissipators=True")
        kwargs["static_dissipators"] = build_dissipators(
            T1=T1, T2=T2, hilbert_dim=cfg.hilbert_dim
        )
    return Solver(**kwargs)
