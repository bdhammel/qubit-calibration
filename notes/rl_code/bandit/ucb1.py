import matplotlib.pyplot as plt
import numpy as np

NUM_TRIALS = 1000
EPS = 0.1
BANDIT_PROBABILITIES = [0.2, 0.5, 0.75]


class UCB1Bandit:
    def __init__(self, m: float) -> None:
        self.m = m  # optimal mean (unknown)
        self.m_estimate = 0.0
        self.N = 0

    def pull(self) -> float:
        return np.random.randn() + self.m

    def update(self, x: float) -> None:
        self.N += 1
        self.m_estimate = 1 / self.N * x + (self.N - 1) / self.N * self._m_estimate

    def ucb(self, t: int) -> float:
        """
        Why this UCB bonus: sqrt(2 * log(t) / N_j)
        ==========================================

        Derived from Hoeffding's inequality:
            P(|mean_estimate - true_mean| >= eps) <= 2 * exp(-2 * N * eps^2)

        Solving for eps at failure probability p gives:
            eps = sqrt(-log(p) / (2N))

        UCB1 sets p to shrink over time as p = t^(-4), which collapses to:
            bonus = sqrt(2 * log(t) / N_j)

        Why not just standard error (sigma / sqrt(N))?
        -----------------------------------------------
        - Hoeffding is distribution-free: only requires bounded rewards, no variance
          assumption. Valid from sample 1. Standard error needs sigma (known or well
          estimated), which you don't have early in exploration.
        - Even if all arms shared a known sigma, sigma/sqrt(N) and Hoeffding's
          sqrt(1/(2N)) scale identically in N -- they would rank arms the same way
          at a single timestep t.
        - The crucial difference is the log(t) numerator. It comes from letting the
          failure probability shrink with total pulls t, not from the per-arm noise.
          Without it, the bonus decays too fast and under-sampled arms get starved
          once a different arm racks up pulls -- you lose the O(log t) regret bound.
        - So: same shape in N, different role over time. log(t) is what keeps
          exploration alive as t grows and delivers the regret guarantee.

        Alternatives worth knowing:
        - UCB-V: uses empirical variance, tighter when true variance is low
        - KL-UCB: KL-divergence based, asymptotically optimal for Bernoulli rewards
        - Thompson sampling: Bayesian posterior sampling, often better empirically
        """
        return self.m_estimate + np.sqrt(2 * np.log(t) / self.N)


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
    bandits = [UCB1Bandit(m) for m in [1.5, 2.5, 3.5]]
    rewards = np.zeros(NUM_TRIALS)

    num_times_exploited = 0
    num_optimal = 0
    optimal_j = np.argmax([b.m for b in bandits])

    for i in range(NUM_TRIALS):
        num_times_exploited += 1
        j = np.argmax([b.ucb(i) for b in bandits])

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
