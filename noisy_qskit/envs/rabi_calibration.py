"""Gymnasium environment for X-gate calibration on a single noisy qubit.

Task: the agent picks a pulse duration `t`; the env drives the qubit
from |0> with `RabiQubit` and returns a shot-estimated P(|1>) plus a
reward equal to that probability. Maximising reward corresponds to
finding the true pi-pulse  t_pi = pi / sqrt(Omega^2 + delta^2).

All hidden physics — true Omega, detuning, noise realisations —
lives inside the env. The agent only observes measurement outcomes.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from qiskit import ClassicalRegister, QuantumCircuit, transpile
from qiskit_aer import AerSimulator

from noisy_qskit.rabi import RabiQubit


class RabiCalibrationEnv(gym.Env):
    """Single-qubit X-gate calibration.

    Action: pulse duration `t` in seconds, continuous.
    Observation: [P(|1>), stderr] from the last action.
      P(|1>) in [0, 1]; stderr = sqrt(P*(1-P)/shots) in [0, 0.5].
    Reward: P(|1>) — fidelity to the |1> target.

    Episode structure is parameterised by `max_steps` and
    `drift_per_step`:

      max_steps=1, drift_per_step=0  -> bandit (default)
      max_steps>1, drift_per_step=0  -> multi-probe, static qubit
      max_steps>1, drift_per_step>0  -> sequential with drift

    The true Rabi frequency and detuning are redrawn on every
    `reset()`; the hidden values are exposed through the `info` dict
    for debugging and analysis but never in the observation.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        omega_nominal: float,
        omega_calibration_error: float = 0.1,
        detuning_std: float = 0.0,
        omega_noise_std: float = 0.0,
        time_jitter_std: float = 0.0,
        t2: float | None = None,
        shots_per_action: int = 1024,
        max_steps: int = 1,
        drift_per_step: float = 0.0,
        seed: int | None = None,
    ) -> None:
        super().__init__()

        self.omega_nominal = float(omega_nominal)
        self.omega_calibration_error = float(omega_calibration_error)
        self.detuning_std = float(detuning_std)
        self.omega_noise_std = float(omega_noise_std)
        self.time_jitter_std = float(time_jitter_std)
        self.t2 = t2
        self.shots_per_action = int(shots_per_action)
        self.max_steps = int(max_steps)
        self.drift_per_step = float(drift_per_step)

        # Action range: 0 to 2x the nominal pi-pulse. Covers at least
        # one full pi rotation at the nominal Omega even if the true
        # Omega is a factor of 2 smaller.
        t_pi_nominal = np.pi / self.omega_nominal
        self.t_max = 2.0 * t_pi_nominal

        self.action_space = spaces.Box(
            low=0.0, high=self.t_max, shape=(1,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 0.5], dtype=np.float32),
            dtype=np.float32,
        )

        self._sim = AerSimulator()
        self._rng: np.random.Generator = np.random.default_rng(seed)
        self._qubit: RabiQubit | None = None
        self._step_count = 0
        self._last_t = 0.0
        self._last_p1 = 0.5
        self._last_stderr = 0.5

    def _new_qubit(self) -> RabiQubit:
        true_omega = self._rng.normal(
            self.omega_nominal,
            self.omega_calibration_error * self.omega_nominal,
        )
        true_detuning = self._rng.normal(0.0, self.detuning_std)
        return RabiQubit(
            omega=true_omega,
            omega_noise_std=self.omega_noise_std,
            time_jitter_std=self.time_jitter_std,
            detuning=true_detuning,
            t2=self.t2,
            rng=self._rng,
        )

    def _ideal_t_pi(self) -> float:
        assert self._qubit is not None
        omega_eff = float(np.sqrt(self._qubit.omega**2 + self._qubit.detuning**2))
        return float(np.pi / omega_eff)

    def _info(self) -> dict[str, Any]:
        assert self._qubit is not None
        return {
            "true_omega": float(self._qubit.omega),
            "true_detuning": float(self._qubit.detuning),
            "ideal_t_pi": self._ideal_t_pi(),
            "last_t": float(self._last_t),
            "last_p1": float(self._last_p1),
            "last_stderr": float(self._last_stderr),
            "step": int(self._step_count),
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._qubit = self._new_qubit()
        self._step_count = 0
        self._last_t = 0.0
        self._last_p1 = 0.5
        self._last_stderr = 0.5
        obs = np.array([0.5, 0.5], dtype=np.float32)
        return obs, self._info()

    def step(
        self, action: np.ndarray | float
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self._qubit is not None, "call reset() before step()"
        t = float(np.clip(np.asarray(action).ravel()[0], 0.0, self.t_max))

        qc = QuantumCircuit(1)
        self._qubit.drive(qc, qubit=0, t=t)
        qc.add_register(ClassicalRegister(1))
        qc.measure(0, 0)
        qc = transpile(qc, self._sim)

        sim_seed = int(self._rng.integers(0, 2**31 - 1))
        counts = (
            self._sim.run(qc, shots=self.shots_per_action, seed_simulator=sim_seed)
            .result()
            .get_counts()
        )
        p1 = counts.get("1", 0) / self.shots_per_action
        stderr = float(np.sqrt(p1 * (1.0 - p1) / self.shots_per_action))

        self._step_count += 1
        self._last_t = t
        self._last_p1 = p1
        self._last_stderr = stderr

        if self.drift_per_step > 0.0:
            self._qubit.omega += self._rng.normal(
                0.0, self.drift_per_step * self._qubit.omega
            )

        obs = np.array([p1, stderr], dtype=np.float32)
        reward = float(p1)
        terminated = False
        truncated = self._step_count >= self.max_steps
        return obs, reward, terminated, truncated, self._info()
