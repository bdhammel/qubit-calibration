"""Gymnasium environment for X-gate calibration via qiskit NoiseModel.

Parallel to `RabiCalibrationEnv`, but the noise is implemented with
`qiskit_aer.noise.NoiseModel` instead of a hand-written physics model.
Two error channels are attached to the single `rx` instruction on qubit 0:

  1. Coherent miscalibration — a hidden RX(epsilon) over-rotation drawn
     per `reset()`. This is the systematic the agent can correct; the
     optimal action is theta* = pi - epsilon.

  2. Thermal relaxation (T1, T2) — incoherent decoherence over the gate
     duration. Sets a fidelity ceiling the agent cannot beat.

Action, observation and reward mirror `RabiCalibrationEnv` so the
existing calibration baselines (grid search, Bayesian inference) are
drop-in compatible.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (
    NoiseModel,
    coherent_unitary_error,
    thermal_relaxation_error,
)


class XGateCalibrationEnv(gym.Env):
    """Single-qubit X-gate calibration with a qiskit NoiseModel.

    Action: RX rotation angle theta in [0, 2*pi], continuous.  # rad
    Observation: [P(|1>), stderr] from the last action.
      P(|1>) in [0, 1]; stderr = sqrt(P*(1-P)/shots) in [0, 0.5].
    Reward: P(|1>) — fidelity to the |1> target.

    Hidden parameters drawn per `reset()`:
      * epsilon ~ N(0, sigma_epsilon)                        # rad
      * T1      ~ Uniform(T1_min, T1_max)                    # us
      * T2      ~ Uniform(T2_min, min(T2_max, 2*T1))         # us

    Gate duration is fixed (`gate_time_ns`). All three times are
    converted to nanoseconds before being handed to qiskit.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        sigma_epsilon: float = 0.05,  # rad, coherent miscalibration std
        t1_range_us: tuple[float, float] = (80.0, 120.0),  # us
        t2_range_us: tuple[float, float] = (50.0, 100.0),  # us
        gate_time_ns: float = 50.0,  # ns, fixed rx duration
        shots_per_action: int = 1024,
        max_steps: int = 1,
        seed: int | None = None,
    ) -> None:
        super().__init__()

        self.sigma_epsilon = float(sigma_epsilon)
        self.t1_range_us = (float(t1_range_us[0]), float(t1_range_us[1]))
        self.t2_range_us = (float(t2_range_us[0]), float(t2_range_us[1]))
        self.gate_time_ns = float(gate_time_ns)
        self.shots_per_action = int(shots_per_action)
        self.max_steps = int(max_steps)

        # Action range: full Rabi period so the agent can find either a
        # pi or a 3pi/2 solution if it wishes.
        self.theta_max = 2.0 * np.pi

        self.action_space = spaces.Box(
            low=0.0, high=float(self.theta_max), shape=(1,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 0.5], dtype=np.float32),
            dtype=np.float32,
        )

        self._rng: np.random.Generator = np.random.default_rng(seed)

        # Hidden per-episode state.
        self._epsilon: float = 0.0  # rad
        self._t1_us: float = 0.0
        self._t2_us: float = 0.0
        self._noise_model: NoiseModel | None = None
        self._sim: AerSimulator | None = None

        self._step_count = 0
        self._last_theta = 0.0
        self._last_p1 = 0.5
        self._last_stderr = 0.5

    def _new_params(self) -> tuple[float, float, float]:
        epsilon = float(self._rng.normal(0.0, self.sigma_epsilon))  # rad
        t1 = float(self._rng.uniform(*self.t1_range_us))  # us
        t2_hi = min(self.t2_range_us[1], 2.0 * t1)
        t2_lo = min(self.t2_range_us[0], t2_hi)
        t2 = float(self._rng.uniform(t2_lo, t2_hi))  # us
        return epsilon, t1, t2

    def _build_noise_model(
        self, epsilon: float, t1_us: float, t2_us: float
    ) -> NoiseModel:
        # Coherent RX(epsilon) over-rotation as a 2x2 unitary.
        c, s = np.cos(epsilon / 2.0), np.sin(epsilon / 2.0)
        u = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
        coherent = coherent_unitary_error(u)

        # Thermal relaxation: all times in ns.
        t1_ns = t1_us * 1e3
        t2_ns = t2_us * 1e3
        thermal = thermal_relaxation_error(t1_ns, t2_ns, self.gate_time_ns)

        composed = coherent.compose(thermal)
        nm = NoiseModel()
        nm.add_quantum_error(composed, ["rx"], [0])
        return nm

    def _info(self) -> dict[str, Any]:
        return {
            "true_epsilon": float(self._epsilon),
            "true_theta_star": float(np.pi - self._epsilon),
            "true_t1_us": float(self._t1_us),
            "true_t2_us": float(self._t2_us),
            "gate_time_ns": float(self.gate_time_ns),
            "last_theta": float(self._last_theta),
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

        self._epsilon, self._t1_us, self._t2_us = self._new_params()
        self._noise_model = self._build_noise_model(
            self._epsilon, self._t1_us, self._t2_us
        )
        self._sim = AerSimulator(noise_model=self._noise_model)

        self._step_count = 0
        self._last_theta = 0.0
        self._last_p1 = 0.5
        self._last_stderr = 0.5
        obs = np.array([0.5, 0.5], dtype=np.float32)
        return obs, self._info()

    def step(
        self, action: np.ndarray | float
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self._sim is not None, "call reset() before step()"
        theta = float(np.clip(np.asarray(action).ravel()[0], 0.0, self.theta_max))

        qc = QuantumCircuit(1, 1)
        qc.rx(theta, 0)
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
        self._last_theta = theta
        self._last_p1 = p1
        self._last_stderr = stderr

        obs = np.array([p1, stderr], dtype=np.float32)
        reward = float(p1)
        terminated = False
        truncated = self._step_count >= self.max_steps
        return obs, reward, terminated, truncated, self._info()
