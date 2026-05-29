import matplotlib.pyplot as plt
import numpy as np

NUM_TRIALS = 1000
EPS = 0.1
BANDIT_PROBABILITIES = [0.2, 0.5, 0.75]


class Bandit:
    def __init__(self, p: float) -> None:
        self.p = p
        self.p_estimate = 0.0
        self.N = 0

    def pull(self) -> bool:
        # Generate reward: 1 with prob p, 0 otherwise. p_estimate is the empirical mean
        # of rewards for this arm (estimated expected reward). Since reward is Bernoulli
        # {0, 1}, p_estimate converges to self.p. It is NOT a belief that this arm is
        # the optimal arm.
        return np.random.random() < self.p

    def update(self, x: bool) -> None:
        # Track the running average of the reward.
        self.N += 1
        self.p_estimate = 1 / self.N * x + (self.N - 1) / self.N * self.p_estimate


class BanditArm:
    def __init__(self, m: float) -> None:
        self.m = m  # optimal mean (unknown)
        self.m_estimate = 0.0
        self.N = 0

    def pull(self) -> float:
        # Reward is Gaussian around m. m_estimate is the empirical mean of rewards for
        # this arm. Converges to self.m, NOT a belief that this arm is optimal.
        return np.random.randn() + self.m

    def update(self, x: bool) -> None:
        # Track the running average of the reward.
        self.N += 1
        self.m_estimate = 1 / self.N * x + (self.N - 1) / self.N * self.m_estimate


def experiment() -> None:
    """
    Goal:
        Find the optimal bandit while maximizing total reward.

    Note:
        Classical MAB works over discrete, finite arms defined a priori. Each arm owns
        its own independent estimate (no info sharing). For continuous parameters
        (e.g. rotation angle), discretize into a grid or use continuum-armed methods
        (e.g. BayesOpt with a GP).
    """

    # instantiate a number of unknown bandits
    # bandits = [Bandit(p) for p in BANDIT_PROBABILITIES]
    bandits = [BanditArm(m) for m in [1.5, 2.5, 3.5]]
    rewards = np.zeros(NUM_TRIALS)

    num_times_explored = 0
    num_times_exploited = 0
    num_optimal = 0
    # optimal_j = np.argmax([b.p for b in bandits])
    optimal_j = np.argmax([b.m for b in bandits])

    for i in range(NUM_TRIALS):
        if np.random.random() < EPS:
            num_times_explored += 1
            j = np.random.randint(len(bandits))
        else:
            num_times_exploited += 1
            # j = np.argmax([b.p_estimate for b in bandits])
            j = np.argmax([b.m_estimate for b in bandits])

        if j == optimal_j:
            num_optimal += 1

        reward = bandits[j].pull()
        bandits[j].update(reward)
        rewards[i] = reward

    for b in bandits:
        # print(f'Bandit with p: {b.p}, estimated p: {b.p_estimate}, N: {b.N}')
        print(f"Bandit with p: {b.m}, estimated p: {b.m_estimate}, N: {b.N}")

    cumulative_rewards = np.cumsum(rewards)
    plt.plot(cumulative_rewards)
    plt.xlabel("Trial")
    plt.ylabel("Cumulative Reward")
    plt.show()


if __name__ == "__main__":
    experiment()
