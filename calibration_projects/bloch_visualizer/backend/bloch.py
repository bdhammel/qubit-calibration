"""Shared Bloch-sphere utilities: RK4 integrator + state → Bloch vector.

Units convention:
    - omega, delta  : rad/ns  (convert from MHz: multiply by 2π × 1e-3)
    - phi           : rad
    - t, dt         : ns

State representation:
    psi = [alpha_re, alpha_im, beta_re, beta_im]   (real 4-vector)

Hamiltonian (rotating frame, hbar=1):
    H = (delta/2) σ_z + (omega/2)(cos φ · σ_x + sin φ · σ_y)

Bloch vector from state:
    x = 2(α_re β_re + α_im β_im)
    y = 2(α_im β_re − α_re β_im)
    z = α_re² + α_im² − β_re² − β_im²
"""

from __future__ import annotations

import numpy as np

# ── unit helpers ──────────────────────────────────────────────────────────────


def mhz_to_rad_per_ns(freq_mhz: float) -> float:
    """Convert MHz to rad/ns (angular frequency). 1 MHz → 2π × 10⁻³ rad/ns."""
    return freq_mhz * 2.0 * np.pi * 1e-3


# ── core physics ──────────────────────────────────────────────────────────────


def _rhs(state: np.ndarray, omega: float, delta: float, phi: float) -> np.ndarray:
    """Time derivative dψ/dt = −i H ψ, expanded into real components.

    Args:
        state: [α_re, α_im, β_re, β_im]
        omega: Rabi frequency, rad/ns
        delta: detuning, rad/ns
        phi: drive phase, rad
    """
    ar, ai, br, bi = state
    cp, sp = np.cos(phi), np.sin(phi)
    h_om = omega / 2.0
    h_de = delta / 2.0

    dar = h_de * ai + h_om * (cp * bi + sp * br)
    dai = -h_de * ar - h_om * (cp * br - sp * bi)
    dbr = h_om * (cp * ai - sp * ar) - h_de * bi
    dbi = -h_om * (cp * ar + sp * ai) + h_de * br

    return np.array([dar, dai, dbr, dbi])


def rk4_step(
    state: np.ndarray,
    dt: float,  # ns
    omega: float,  # rad/ns
    delta: float,  # rad/ns
    phi: float,  # rad
) -> np.ndarray:
    k1 = _rhs(state, omega, delta, phi)
    k2 = _rhs(state + dt / 2 * k1, omega, delta, phi)
    k3 = _rhs(state + dt / 2 * k2, omega, delta, phi)
    k4 = _rhs(state + dt * k3, omega, delta, phi)
    return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def state_to_bloch(state: np.ndarray) -> list[float]:
    """Convert 4-component real state vector to Bloch vector [x, y, z]."""
    ar, ai, br, bi = state
    x = 2.0 * (ar * br + ai * bi)
    y = 2.0 * (ai * br - ar * bi)
    z = ar**2 + ai**2 - br**2 - bi**2
    return [float(x), float(y), float(z)]


# ── integrator ────────────────────────────────────────────────────────────────


def integrate_pulse(
    state0: np.ndarray,
    omega_mhz: float,  # MHz
    delta_mhz: float,  # MHz
    duration_ns: float,  # ns
    phase_rad: float,  # rad
    dt_ns: float = 0.1,  # ns
) -> tuple[np.ndarray, list[list[float]], list[float]]:
    """Integrate one piecewise-constant pulse segment.

    Returns:
        final_state: state at end of pulse (carry-forward to next pulse)
        bloch_vecs:  list of [x, y, z] at each timestep including t=0
        times_ns:    list of times in ns
    """
    omega = mhz_to_rad_per_ns(omega_mhz)
    delta = mhz_to_rad_per_ns(delta_mhz)

    n_steps = max(1, int(round(duration_ns / dt_ns)))
    dt_actual = duration_ns / n_steps  # ns

    state = state0.copy()
    bloch_vecs = [state_to_bloch(state)]
    times = [0.0]

    for i in range(n_steps):
        state = rk4_step(state, dt_actual, omega, delta, phase_rad)
        # renormalise to prevent float drift over long runs
        norm = np.sqrt(state[0] ** 2 + state[1] ** 2 + state[2] ** 2 + state[3] ** 2)
        state /= norm
        bloch_vecs.append(state_to_bloch(state))
        times.append(times[-1] + dt_actual)

    return state, bloch_vecs, times
