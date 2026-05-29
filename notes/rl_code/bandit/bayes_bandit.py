import matplotlib.pyplot as plt
import numpy as np

NUM_TRIALS = 1000
EPS = 0.1
BANDIT_PROBABILITIES = [0.2, 0.5, 0.75]


class BernolliBayesBandit:
    def __init__(self, p: float) -> None:
        self.p = p  # optimal mean (unknown)
        self.p_estimate = 0.0
        self.N = 0
        self.a = 1
        self.b = 1

    def sample(self) -> float:
        # derive the postierior distribution here
        return np.random.beta(self.a, self.b)

    def pull(self) -> float:
        return np.random.random() < self.p

    def update(self, x: float) -> None:
        self.N += 1
        self.a += x
        self.b += 1 - x


class GaussianBayesBandit:
    def __init__(self, m: float) -> None:
        self.m = m  # optimal mean (unknown)
        self.N = 0
        self.lambda_ = 1
        self.m_estimate = 0
        self.sum_x = 0
        self.tau = 1

    def sample(self) -> float:
        # posterior distribution is normal with mean m_estimate and variance 1/lambda_
        return np.random.normal(self.m_estimate, 1 / np.sqrt(self.lambda_))

    def pull(self) -> float:
        return np.random.randn() / np.sqrt(self.tau) + self.m

    def update(self, x: float) -> None:
        self.lambda_ += self.tau
        self.sum_x += x
        self.N += 1
        self.m_estimate = (
            1
            / (self.tau * self.N + self.lambda_)
            * (self.tau * x + self.lambda_ * self.m_estimate)
        )


def experiment() -> None:
    """
    Goal:
        Find the optimal bandit while maximizing total reward.

    Note:
    """

    # instantiate a number of unknown bandits
    bandits = [GaussianBayesBandit(m) for m in BANDIT_PROBABILITIES]
    rewards = np.zeros(NUM_TRIALS)

    num_times_exploited = 0
    num_optimal = 0
    optimal_j = np.argmax([b.m for b in bandits])

    for i in range(NUM_TRIALS):
        num_times_exploited += 1
        j = np.argmax([b.sample() for b in bandits])

        if j == optimal_j:
            num_optimal += 1

        reward = bandits[j].pull()
        bandits[j].update(reward)
        rewards[i] = reward

    for b in bandits:
        print(f"Bandit with p: {b.m}, estimated p: {b.m_estimate}, N: {b.N}")

    cumulative_rewards = np.cumsum(rewards)
    plt.plot(cumulative_rewards)
    plt.xlabel("Trial")
    plt.ylabel("Cumulative Reward")
    plt.show()


if __name__ == "__main__":
    experiment()
