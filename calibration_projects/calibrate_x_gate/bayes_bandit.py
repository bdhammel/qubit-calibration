import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.utils.env_checker import check_env
from qiskit.circuit import QuantumCircuit
from qiskit.primitives import StatevectorSampler


class BayesBandit:
    def __init__(self, epsilon: float = 0.1) -> None:
        self.epsilon = epsilon
        self.priors = np.random.normal(loc=0.5, scale=0.1, size=2)
        self.mu = 0
        self.max_seen_reqard = 0

    def reset(self) -> None:
        self.priors = np.random.normal(loc=0.5, scale=0.1, size=2)
        self.mu = 0
        self.max_seen_reqard = 0

    def update(
        self, observation: float, action: float, reward: float
    ) -> None:
        pass


class XGateEnv(gym.Env):
    def __init__(
        self,
        shots_per_action: int = 1024,
        max_steps: int = 1,
        seed: int | None = None,
    ) -> None:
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

        self.reset(seed)

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict]:
        self._step_count = 0
        self._sim = StatevectorSampler()
        self._rng: np.random.Generator = np.random.default_rng(seed)
        return np.array([0.0, 0.0], dtype=np.float32), self._info()

    def _info(self) -> dict:
        return {
            "true_theta_star": float(self.theta_max / 2.0),
        }

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:

        self._step_count += 1

        theta = float(np.clip(np.asarray(action).ravel()[0], 0.0, self.theta_max))

        qc = QuantumCircuit(1, 1)
        qc.rx(theta, 0)
        qc.measure(0, 0)

        result = self._sim.run([qc], shots=self.shots_per_action).result()
        counts = result[0].data["c"].get_counts()
        reward = obs = counts.get("1", 0) / self.shots_per_action

        terminated = False
        truncated = self._step_count >= self.max_steps

        return obs, reward, terminated, truncated, self._info()


if __name__ == "__main__":
    env = XGateEnv(max_steps=200, seed=0)

    obs, info = env.reset(seed=0)
    check_env(env)

    obs, info = env.reset(seed=0)
    print(f"obs={obs}, info={info}")
    action = np.array([np.pi / 2], dtype=np.float32)
    obs, reward, terminated, truncated, info = env.step(action)
    print(
        f"obs={obs}, reward={reward}, terminated={terminated}, "
        f"truncated={truncated}, info={info}"
    )
