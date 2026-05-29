"""Gymnasium env for Rabi-oscillation pulse calibration.

Goal: find the drive amplitude / duration / detuning that implements an X-gate.
"Lab-realistic" interface: the agent dials in three physical knobs and gets
back shot-noised measurement counts (P(|1>) after the pulse) as the reward.
"""

from __future__ import annotations

import gymnasium as gym
import jax.numpy as jnp
import numpy as np
from gymnasium import spaces
from qiskit_dynamics import Signal

from calibration_envs.core import drift, fidelity, physics
from calibration_envs.rabi.config import RabiEnvConfig
from calibration_envs.rabi.pulses import make_rabi_envelope

GHz_to_Hz: float = 1.0e9
NS_to_S: float = 1.0e-9
US_to_S: float = 1.0e-6
MHz_to_GHz: float = 1.0e-3


class RabiCalibrationEnv(gym.Env):
    """Single-qubit Rabi-oscillation calibration env (X-gate target).

    - **Action** (3,) in [-1,1]: amp, duration_ns, detuning_MHz. Rescaled to
      physical ranges from RabiEnvConfig.
    - **Observation** (3,) in [0,1]: shot-noised measured populations
      [P0, P1, P2] after applying the pulse to |prep_state>.
    - **Reward**: shot-noised P(|1>) -- exactly what a lab readout reports.
    """

    metadata = {"render_modes": []}

    def __init__(self, config: RabiEnvConfig | None = None) -> None:
        super().__init__()
        self.config: RabiEnvConfig = config or RabiEnvConfig()

        # Unitary solver (no dissipators) is independent of T1/T2 so it's
        # built once and reused. The noisy solver is rebuilt in reset()
        # whenever T1/T2 get resampled.
        self._solver_unitary = physics.build_solver(self.config, with_dissipators=False)
        self._solver_noisy = None  # set in reset()

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(3,), dtype=np.float32
        )

        # |prep_state><prep_state| density matrix in the qutrit space.
        self._rho_prep = np.zeros(
            (self.config.hilbert_dim, self.config.hilbert_dim), dtype=np.complex128
        )
        self._rho_prep[self.config.prep_state, self.config.prep_state] = 1.0

        # Stochastic state (populated by reset()).
        self._rng: np.random.Generator = np.random.default_rng()
        self._nu_true: float = self.config.nu_nominal
        self._T1: float = float(np.mean(self.config.T1_range_us)) * US_to_S
        self._T2: float = float(np.mean(self.config.T2_range_us)) * US_to_S
        self._step_count: int = 0

    # ------------------------------------------------------------------
    # Action rescaling
    # ------------------------------------------------------------------
    def _rescale_action(self, action: np.ndarray) -> dict[str, float]:
        """Map [-1, 1]^3 -> physical action dict."""
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        action = np.clip(action, -1.0, 1.0)
        out: dict[str, float] = {}
        for i, (key, (lo, hi)) in enumerate(
            [
                ("amp", self.config.amp_range),
                ("duration_ns", self.config.duration_range_ns),
                ("detuning_MHz", self.config.detuning_range_MHz),
            ]
        ):
            out[key] = float(lo + (action[i] + 1.0) * 0.5 * (hi - lo))
        return out

    # ------------------------------------------------------------------
    # Shot-noise measurement
    # ------------------------------------------------------------------
    def _shot_noise_counts(self, exact_pops: np.ndarray) -> np.ndarray:
        """Sample a (hilbert_dim,) integer count vector from a categorical
        distribution with the given populations, using ``shot_count`` shots."""
        probs = np.clip(exact_pops, 0.0, None)
        probs = probs / probs.sum()  # renormalise against tiny negative numerics
        return self._rng.multinomial(self.config.shot_count, probs)

    # ------------------------------------------------------------------
    # T1/T2 sampling
    # ------------------------------------------------------------------
    def _resample_T1_T2(self) -> None:
        """Draw fresh T1, T2 for the new episode, enforcing T2 < 2*T1."""
        T1_us = self._rng.uniform(*self.config.T1_range_us)
        # T2 upper bound is min(range_hi, 2*T1 - epsilon) to keep T_phi > 0.
        T2_hi = min(self.config.T2_range_us[1], 2.0 * T1_us - 1e-6)
        T2_lo = min(self.config.T2_range_us[0], T2_hi)
        T2_us = self._rng.uniform(T2_lo, T2_hi)
        self._T1 = float(T1_us) * US_to_S
        self._T2 = float(T2_us) * US_to_S

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------
    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        # 1. Resample T1, T2 and rebuild the noisy solver with them.
        self._resample_T1_T2()
        self._solver_noisy = physics.build_solver(
            self.config, T1=self._T1, T2=self._T2, with_dissipators=True
        )

        # 2. Sample initial true qubit frequency from the OU stationary range.
        if self.config.enable_drift:
            self._nu_true = drift.sample_initial_nu(
                self.config.nu_nominal,
                self.config.drift_sigma,
                self.config.drift_pullback,
                self._rng,
            )
        else:
            self._nu_true = self.config.nu_nominal

        self._step_count = 0

        # 3. Pre-pulse measurement of |prep_state>: analytically the prep
        # state's diagonal, then shot-noised.
        exact_pops = np.zeros(self.config.hilbert_dim)
        exact_pops[self.config.prep_state] = 1.0
        counts = self._shot_noise_counts(exact_pops)
        obs = (counts.astype(np.float32) / self.config.shot_count).astype(np.float32)
        info = {
            "nu_true": self._nu_true,
            "T1": self._T1,
            "T2": self._T2,
        }
        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        cfg = self.config
        params = self._rescale_action(action)

        duration_s = params["duration_ns"] * NS_to_S
        detuning_GHz = params["detuning_MHz"] * MHz_to_GHz
        ramp_s = cfg.ramp_ns * NS_to_S

        # 1. Build the JAX-traceable Rabi envelope.
        envelope = make_rabi_envelope(
            amp=params["amp"],
            duration_seconds=duration_s,
            ramp_seconds=ramp_s,
        )

        # 2. Drift-aware lab-frame carrier (same correction trick as DRAG;
        # see drag/env.py for derivation).
        carrier_GHz = 2.0 * cfg.nu_nominal + detuning_GHz - self._nu_true
        signal = Signal(
            envelope=envelope, carrier_freq=carrier_GHz * GHz_to_Hz, phase=0.0
        )

        # 3. Evolve density matrix under the Lindblad equation.
        rho_final = fidelity.solve_state(
            self._solver_noisy,
            signal,
            duration_s,
            self._rho_prep,
            cfg.solver_atol,
            cfg.solver_rtol,
        )
        pops_exact = np.asarray(jnp.diag(rho_final).real)  # (3,) float64
        p1_exact = float(pops_exact[1])
        leakage = float(pops_exact[2])

        # 4. Shot-noise the readout. Reward = empirical P(|1>) -- the actual
        # number a lab instrument reports.
        counts = self._shot_noise_counts(pops_exact)
        reward = float(counts[1]) / cfg.shot_count
        obs = (counts.astype(np.float32) / cfg.shot_count).astype(np.float32)

        # 5. Side-metric: average gate fidelity vs X (NOT used as reward;
        # not lab-observable). Useful for diagnostics + benchmarking RL agents.
        U_actual = fidelity.solve_propagator(
            self._solver_unitary,
            signal,
            duration_s,
            cfg.hilbert_dim,
            cfg.solver_atol,
            cfg.solver_rtol,
        )
        F = float(fidelity.average_gate_fidelity(U_actual))

        # 6. Drift the true qubit frequency by one OU step (for *next* step).
        if cfg.enable_drift:
            self._nu_true = drift.ou_step(
                self._nu_true,
                cfg.nu_nominal,
                cfg.drift_sigma,
                cfg.drift_pullback,
                self._rng,
            )

        # 7. Bookkeeping.
        self._step_count += 1
        truncated = self._step_count >= cfg.max_steps
        terminated = False
        info = {
            "fidelity": F,
            "leakage": leakage,
            "nu_true": self._nu_true,
            "T1": self._T1,
            "T2": self._T2,
            "amp": params["amp"],
            "duration_ns": params["duration_ns"],
            "detuning_MHz": params["detuning_MHz"],
            "p1_exact": p1_exact,
            "shot_count": cfg.shot_count,
        }
        return obs, reward, terminated, truncated, info
