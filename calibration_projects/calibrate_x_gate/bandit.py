import gymnasium as gym
import numpy as np
from gymnasium import spaces
from qiskit.circuit import QuantumCircuit
from qiskit.primitives import StatevectorSampler


class XGateEnv(gym.Env):
    def __init__(
        self,
        shots_per_action: int = 1,
        max_steps: int = 1,
        seed: int | None = None,
    ) -> None:
        self.shots_per_action = int(shots_per_action)
        self.max_steps = int(max_steps)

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
        data = result[0].data['c']
        counts = data.get_counts()
        reward = counts.get("1", 0) / self.shots_per_action
        obs = data.array()[0]

        terminated = False
        truncated = self._step_count >= self.max_steps

        return obs, reward, terminated, truncated, self._info()


class Bandit:
    def __init__(self, theta: float) -> None:
        self.theta = theta

    def update(self, reward: bool) -> None:
        self.N += 1
        self.reward_sum += reward

    def sample(self) -> "Bandit":
        new_theta = np.random.rand() + self.theta
        return Bandit(theta=new_theta)


def run() -> None:
    initial_guess = 0
    bandit = Bandit(theta=initial_guess)
    eps = 0.1
    env = XGateEnv(max_steps=1000, seed=0)

    for i in range(1000):
        if np.random.rand() < eps:
            candidate_bandit = bandit.sample()
        else:
            candidate_bandit = bandit

        obs, reward, *_ = env.step(np.array([candidate_bandit.theta], dtype=np.float32))

        candidate_bandit.update(reward)




if __name__ == '__main__':
    run()
