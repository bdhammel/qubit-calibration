"""Gymnasium env for DRAG pulse calibration. See spec §4, §5, §10."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import jax.numpy as jnp
import numpy as np
from gymnasium import spaces
from qiskit_dynamics import Signal

from calibration_envs.core import drift, fidelity, physics
from calibration_envs.drag.config import DragEnvConfig
from calibration_envs.drag.pulses import derive_duration_samples, make_drag_envelope

GHz_to_Hz: float = 1.0e9
NS_to_S: float = 1.0e-9


class DragCalibrationEnv(gym.Env):
    """Single-qubit DRAG pulse calibration env, with drifting qubit frequency.

    - **Action** (4,) in [-1,1]: amp, sigma_samples, beta_ns, detuning_GHz.
      Rescaled to physical ranges from DragEnvConfig.
    - **Observation** (3,) in [0,1]: measured populations [P0, P1, P2] after
      applying the agent's pulse to |0⟩. Optionally sampled with shot noise.
    - **Reward**: log-infidelity − leakage_weight·leakage − duration_weight·...
    """

    metadata = {"render_modes": []}

    def __init__(self, config: DragEnvConfig | None = None) -> None:
        super().__init__()
        self.config: DragEnvConfig = config or DragEnvConfig()

        # Build both solvers ONCE. See physics.build_solver docstring for why
        # we need two: with-dissipators for state evolution, without for the
        # unitary propagator used in the fidelity reward.
        self._solver_noisy = physics.build_solver(
            self.config, T1=self.config.T1, T2=self.config.T2, with_dissipators=True
        )
        self._solver_unitary = physics.build_solver(self.config, with_dissipators=False)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(3,), dtype=np.float32
        )

        # Initial-state density matrix |0⟩⟨0| in the qutrit space.
        self._rho_initial = np.zeros(
            (self.config.hilbert_dim, self.config.hilbert_dim), dtype=np.complex128
        )
        self._rho_initial[0, 0] = 1.0

        # Stochastic state — populated by reset().
        self._rng: np.random.Generator = np.random.default_rng()
        self._nu_true: float = self.config.nu_nominal
        self._step_count: int = 0

    # ------------------------------------------------------------------
    # Action rescaling
    # ------------------------------------------------------------------
    def _rescale_action(self, action: np.ndarray) -> dict[str, float]:
        """Map [-1, 1]^4 → physical action dict."""
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        action = np.clip(action, -1.0, 1.0)
        out = {}
        for i, (key, (lo, hi)) in enumerate(
            [
                ("amp", self.config.amp_range),
                ("sigma_samples", self.config.sigma_range),
                ("beta_ns", self.config.beta_range),
                ("detuning_GHz", self.config.detuning_range),
            ]
        ):
            out[key] = float(lo + (action[i] + 1.0) * 0.5 * (hi - lo))
        return out

    # ------------------------------------------------------------------
    # Shot noise
    # ------------------------------------------------------------------
    def _measure_populations(self, exact_pops: np.ndarray) -> np.ndarray:
        """Apply shot noise to the (P0, P1, P2) populations.

        ``shot_noise=None`` returns the analytic vector; otherwise samples
        from a categorical with the given number of shots. We use numpy's
        Generator (not JAX) to keep PRNG plumbing out of the JIT'd solve.
        """
        n_shots = self.config.shot_noise
        if n_shots is None:
            return exact_pops.astype(np.float32)
        # np.random.Generator.multinomial: counts over the categorical
        probs = np.clip(exact_pops, 0.0, None)
        probs = probs / probs.sum()  # renormalise against tiny negative numerics
        counts = self._rng.multinomial(n_shots, probs)
        return (counts.astype(np.float32) / n_shots).astype(np.float32)

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------
    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._nu_true = drift.sample_initial_nu(
            self.config.nu_nominal,
            self.config.drift_sigma,
            self.config.drift_pullback,
            self._rng,
        )
        self._step_count = 0
        # The "observation at reset" is the populations of |0⟩ with shot noise.
        # No pulse has been applied, so analytically P0=1, P1=P2=0.
        obs = self._measure_populations(np.array([1.0, 0.0, 0.0]))
        info = {"nu_true": self._nu_true}
        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        cfg = self.config
        params = self._rescale_action(action)

        # 1. Derive duration from sigma (4σ rule, rounded up to AWG granularity).
        duration_samples = derive_duration_samples(params["sigma_samples"])
        duration_seconds = duration_samples * cfg.dt
        sigma_seconds = params["sigma_samples"] * cfg.dt
        beta_seconds = params["beta_ns"] * NS_to_S

        # 2. Build the JAX-traceable DRAG envelope.
        envelope = make_drag_envelope(
            amp=params["amp"],
            sigma=sigma_seconds,
            beta=beta_seconds,
            duration_seconds=duration_seconds,
        )

        # 3. Drift-aware carrier frequency.
        #
        # See spec §6 for the motivation. The Solver is built with H_drift at
        # ν_nominal (and rotates in that frame). To simulate a qubit whose true
        # frequency is ν_true ≠ ν_nominal while keeping the Solver fixed, we
        # shift the lab-frame drive carrier so its detuning from ν_nominal in
        # the simulator matches its detuning from ν_true in reality:
        #
        #     ν_c_solver_lab - ν_nominal = ν_c_real_lab - ν_true
        #     ν_c_solver_lab = ν_nominal + (ν_nominal + agent_det − ν_true)
        #                    = 2·ν_nominal + agent_det − ν_true
        #
        # (The spec writes this as `(ν_nom + det) - ν_true`, which is the
        #  detuning offset, not the lab-frame carrier; in qiskit_dynamics
        #  Signal.carrier_freq is lab-frame, so we add ν_nominal.)
        carrier_GHz = 2.0 * cfg.nu_nominal + params["detuning_GHz"] - self._nu_true
        signal = Signal(
            envelope=envelope, carrier_freq=carrier_GHz * GHz_to_Hz, phase=0.0
        )

        # 4. Density matrix → populations (with dissipators).
        rho_final = fidelity.solve_state(
            self._solver_noisy,
            signal,
            duration_seconds,
            self._rho_initial,
            cfg.solver_atol,
            cfg.solver_rtol,
        )
        pops_exact = np.asarray(jnp.diag(rho_final).real)  # (3,) float64
        obs = self._measure_populations(pops_exact)
        leakage = float(pops_exact[2])

        # 5. Propagator → gate fidelity (unitary; dissipators ignored).
        U_actual = fidelity.solve_propagator(
            self._solver_unitary,
            signal,
            duration_seconds,
            cfg.hilbert_dim,
            cfg.solver_atol,
            cfg.solver_rtol,
        )
        F = float(fidelity.average_gate_fidelity(U_actual))

        # 6. Reward = log-infidelity − leakage − duration penalties.
        reward = (
            -float(jnp.log(1.0 - F + 1e-6))
            - cfg.leakage_weight * leakage
            - cfg.duration_weight * (duration_samples / 200.0)
        )

        # 7. Drift the true qubit frequency by one OU step (for *next* step).
        self._nu_true = drift.ou_step(
            self._nu_true,
            cfg.nu_nominal,
            cfg.drift_sigma,
            cfg.drift_pullback,
            self._rng,
        )

        # 8. Bookkeeping.
        self._step_count += 1
        truncated = self._step_count >= cfg.max_steps
        terminated = False
        info = {
            "fidelity": F,
            "leakage": leakage,
            "nu_true": self._nu_true,
            "amp": params["amp"],
            "sigma_samples": params["sigma_samples"],
            "beta_ns": params["beta_ns"],
            "detuning_GHz": params["detuning_GHz"],
            "duration_samples": duration_samples,
            "reward_logF": -float(jnp.log(1.0 - F + 1e-6)),
            "reward_leakage": -cfg.leakage_weight * leakage,
            "reward_duration": -cfg.duration_weight * (duration_samples / 200.0),
        }
        return obs, float(reward), terminated, truncated, info
