"""Propagator solve + average gate fidelity for a single-qubit X-gate. See spec §7."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array
from qiskit.quantum_info import DensityMatrix, Operator
from qiskit_dynamics import Signal, Solver

# Target qubit-subspace gate: Pauli-X.
X_2x2: Array = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.complex128)


def solve_propagator(
    unitary_solver: Solver,
    signal: Signal,
    duration_seconds: float,
    hilbert_dim: int,
    atol: float,
    rtol: float,
) -> Array:
    """Evolve the unitary propagator over the pulse.

    The supplied solver must have NO dissipators (see physics.build_solver).
    ``y0=Operator(I)`` tells qiskit_dynamics to integrate the Schrödinger
    operator equation. ``convert_results=False`` keeps the result as a raw
    JAX array.
    """
    res = unitary_solver.solve(
        t_span=[0.0, duration_seconds],
        y0=Operator(np.eye(hilbert_dim)),
        signals=[signal],
        method="jax_odeint",
        atol=atol,
        rtol=rtol,
        convert_results=False,
    )
    return res.y[-1]


def solve_state(
    solver: Solver,
    signal: Signal,
    duration_seconds: float,
    rho_initial: np.ndarray,
    atol: float,
    rtol: float,
) -> Array:
    """Evolve the density matrix under the full Lindblad equation (dissipators on).

    ``y0=DensityMatrix(rho)`` tells qiskit_dynamics to integrate the master eqn.
    """
    res = solver.solve(
        t_span=[0.0, duration_seconds],
        y0=DensityMatrix(rho_initial),
        signals=[signal],
        method="jax_odeint",
        atol=atol,
        rtol=rtol,
        convert_results=False,
    )
    return res.y[-1]


def average_gate_fidelity(U_actual: Array) -> Array:
    """Process fidelity of the qubit-subspace projection of ``U_actual`` vs X.

    ``F = |Tr(X† · U_qubit)|² / d²`` with d=2 is already global-phase-invariant
    (a phase e^{iφ} on U pulls out as |e^{iφ}|² = 1), so no explicit phase
    correction is needed. For a perfect X-gate (up to any global phase), F = 1.
    Note: this is *process* fidelity F_p, equal to F_avg only at F=1; for an RL
    reward signal the distinction doesn't matter — both monotone in error.
    """
    U_qubit = U_actual[:2, :2]
    overlap = jnp.trace(X_2x2.conj().T @ U_qubit)
    return (jnp.abs(overlap) ** 2) / 4.0


def leakage_from_rho(rho_final: Array) -> Array:
    """Population in |2⟩ after the pulse (starting in |0⟩). See spec §7."""
    return jnp.real(rho_final[2, 2])
