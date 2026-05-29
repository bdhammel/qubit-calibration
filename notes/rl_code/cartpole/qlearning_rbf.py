"""Q-learning with linear function approximation over RBF features, on CartPole.

Why this exists
---------------
The tabular Q-learning in `notes/rl_code/gridworld/qlearning.py` only works when
the state space is finite and small enough to enumerate. CartPole's state is
continuous — a Box(4,):

    obs = [cart_pos  m,  cart_vel  m/s,  pole_angle  rad,  pole_ang_vel  rad/s]

so `Q[s, a]` as a NumPy array is no longer an option. The standard escape is
*function approximation*: pick a fixed feature map φ : ℝ⁴ → ℝᵏ, then represent

    Q(s, a) = W[a] · φ(s)              # one weight row per action

That's a linear model on top of a (nonlinear) feature encoder. The TD update
generalizes from "update one cell of Q" to "update one row of W":

    δ = r + γ · max_a' Q(s', a') − Q(s, a)       (target = r if done)
    W[a] ← W[a] + α · δ · φ(s)

This is called *semi-gradient* TD: the target r + γ·max_a' W[a']·φ(s') is
treated as a constant when we differentiate w.r.t. W, even though it actually
depends on W via the bootstrap. Honoring that dependency would give a different
algorithm (residual gradient) — semi-gradient is the standard choice in Sutton
& Barto and what "Q-learning with function approximation" usually means.

Feature map
-----------
We use a single `sklearn.kernel_approximation.RBFSampler`. RBFSampler is a
random-Fourier-features approximation to the Gaussian/RBF kernel — concretely,

    φ(s) ≈ √(2/k) · cos(W·s + b)        # W, b drawn at fit time

so each output dimension is a random projection through a cosine. It gives a
finite, fixed nonlinear basis that's smooth and covers the input space.

Pipeline: StandardScaler → RBFSampler. The scaler is critical — CartPole's
four state components have wildly different magnitudes, and the RBF kernel
bandwidth assumes unit-scale inputs.

We *cannot* fit the featurizer on `env.observation_space.sample()` because
CartPole's velocity bounds are ±∞ and the sampler returns useless huge values.
Instead we collect ~10k states by running a uniformly-random policy — those
states concentrate on the reachable manifold, which is what RBF centers should
cover.

Caveats
-------
Linear Q-learning with bootstrapping and off-policy targets can diverge (the
"deadly triad" — Baird's counterexample territory). If `W` blows up, lower α
or the RBF bandwidth.
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_approximation import RBFSampler
import plotext as plt


# ----------------------------------------------------------------------
# Feature map: StandardScaler -> RBFSampler
# ----------------------------------------------------------------------


class RBFFeaturizer:
    """Encode a CartPole observation as a fixed RBF feature vector.

    Parameters
    ----------
    gamma : float
        RBF bandwidth in sklearn's convention — the kernel is
        exp(-gamma · ||x - y||²). Larger gamma → narrower bumps, more
        localized features. Dimensionless (acts on scaled inputs).
    n_components : int
        Number of random Fourier features. Output dim of `transform`.
    random_state : int | None
        Seed for the RBFSampler's random projection.
    """

    def __init__(
        self,
        gamma: float = 0.5,
        n_components: int = 200,
        random_state: int | None = None,
    ) -> None:
        self.gamma = gamma
        self.n_components = n_components
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.sampler = RBFSampler(
            gamma=gamma,
            n_components=n_components,
            random_state=random_state,
        )
        self.n_features = n_components
        self._fitted = False

    def fit(self, samples: np.ndarray) -> "RBFFeaturizer":
        """Fit scaler + RBFSampler on `samples` of shape (N, 4)."""
        scaled = self.scaler.fit_transform(samples)
        self.sampler.fit(scaled)
        self._fitted = True
        return self

    def transform(self, obs: np.ndarray) -> np.ndarray:
        """Featurize a single observation. Returns shape (n_components,)."""
        if not self._fitted:
            raise RuntimeError("RBFFeaturizer.transform called before fit().")
        scaled = self.scaler.transform(obs.reshape(1, -1))
        return self.sampler.transform(scaled).ravel()

    @classmethod
    def from_random_rollouts(
        cls,
        env: gym.Env,
        n_samples: int = 10_000,
        gamma: float = 0.5,
        n_components: int = 200,
        seed: int | None = None,
    ) -> "RBFFeaturizer":
        """Collect ~n_samples states from a random policy, then fit.

        We do this instead of `env.observation_space.sample()` because
        CartPole's observation_space has ±inf bounds on the velocity
        components — gym's sampler is unusable there.
        """
        rng = np.random.default_rng(seed)
        samples: list[np.ndarray] = []
        obs, _ = env.reset(seed=seed)
        while len(samples) < n_samples:
            samples.append(np.asarray(obs, dtype=np.float64))
            a = int(rng.integers(0, env.action_space.n))
            obs, _, terminated, truncated, _ = env.step(a)
            if terminated or truncated:
                obs, _ = env.reset()
        arr = np.stack(samples[:n_samples], axis=0)
        return cls(
            gamma=gamma,
            n_components=n_components,
            random_state=seed,
        ).fit(arr)


# ----------------------------------------------------------------------
# Linear Q-learning agent
# ----------------------------------------------------------------------


class LinearQLearningAgent:
    """Q-learning with Q(s, a) = W[a] · φ(s).

    Same interface as `notes/rl_code/gridworld/qlearning.py`'s QLearningAgent —
    `solve`, `step`, `explore`, `act` — just with a continuous-state TD update.

    Parameters
    ----------
    env : gym.Env
        Gym environment with `Discrete` action space and `Box`-like obs.
    featurizer : RBFFeaturizer
        Must already be fit. Provides `transform(obs) -> (n_features,)`.
    gamma : float
        Discount factor in [0, 1). Dimensionless.
    alpha : float
        TD step size. Smaller than the tabular case (0.05 vs 0.1) because
        each update touches all `n_features` weights at once.
    tau : float
        Boltzmann temperature for behavior sampling. π(a|s) ∝ exp(Q(s,a)/τ).
        τ→0 is greedy, τ→∞ is uniform. With zero-init W and Q ≈ 0 everywhere
        at the start, behavior is naturally uniform; as Q grows, it sharpens
        on its own — a built-in anneal-by-learning. Off-policy Q-learning
        converges to Q* regardless of behavior, so the choice of τ only
        affects exploration efficiency, not the fixed point.
    """

    def __init__(
        self,
        env: gym.Env,
        featurizer: RBFFeaturizer,
        gamma: float = 0.99,
        alpha: float = 0.05,
        tau: float = 1.0,
    ) -> None:
        self.env = env
        self.featurizer = featurizer
        self.gamma = gamma
        self.alpha = alpha
        self.tau = tau

        assert isinstance(env.action_space, gym.spaces.Discrete)
        self.A = int(env.action_space.n)

        # W[a] holds the linear weights for action a. Zero-init is the
        # function-approx analog of `Q = np.zeros(...)` in the tabular case:
        # all actions start tied → Boltzmann sampling is uniform until the
        # first reward propagates back.
        self.W = np.zeros((self.A, featurizer.n_features), dtype=np.float64)

        self.rng = np.random.default_rng()

    # ------------------------------------------------------------------
    # Q lookup & action selection
    # ------------------------------------------------------------------

    def q_values(self, phi: np.ndarray) -> np.ndarray:
        """Q(s, ·) as a vector of length A, given a feature vector φ(s)."""
        return self.W @ phi

    def explore(self, obs: np.ndarray) -> int:
        """Boltzmann (softmax) *behavior* action — used during training.

            π(a|s) = exp(Q(s,a) / τ) / Σ_a' exp(Q(s,a') / τ)

        We subtract max(Q) before exp for numerical stability — this is the
        standard trick and leaves the distribution unchanged.

        Alternative: ε-greedy — with prob ε pick a uniformly-random action,
        otherwise greedy. Simpler (one knob, no Q-scale sensitivity) but
        wastes exploration on obviously-bad actions, since the explore
        branch is blind to Q. Boltzmann is "informed" exploration: it
        weights actions by how good they currently look. For 2-action
        CartPole the practical difference is small, but it scales better
        to larger action sets.
        """
        phi = self.featurizer.transform(obs)
        q = self.q_values(phi)
        logits = (q - np.max(q)) / self.tau
        probs = np.exp(logits)
        probs /= probs.sum()
        return int(self.rng.choice(self.A, p=probs))

    def act(self, obs: np.ndarray) -> int:
        """Greedy action — used at eval time."""
        phi = self.featurizer.transform(obs)
        return int(np.argmax(self.q_values(phi)))

    # ------------------------------------------------------------------
    # Core update
    # ------------------------------------------------------------------

    def step(
        self,
        s: np.ndarray,
        a: int,
        r: float,
        s_next: np.ndarray,
        done: bool,
    ) -> None:
        """One semi-gradient TD(0) Q-learning update.

            Q(s, a) = W[a] · φ(s)
            target  = r                                   if done
                    = r + γ · max_a' W[a'] · φ(s_next)    otherwise
            δ       = target − Q(s, a)
            W[a]   += α · δ · φ(s)

        "Semi-gradient" = we treat the target as constant w.r.t. W when
        taking the gradient, even though the bootstrap term W[a']·φ(s_next)
        clearly depends on W. This is the standard choice (Sutton & Barto
        §10–§11); it's what "Q-learning with function approximation" means.
        """
        phi_s = self.featurizer.transform(s)
        q_sa = self.W[a] @ phi_s

        if done:
            target = r
        else:
            phi_s_next = self.featurizer.transform(s_next)
            target = r + self.gamma * np.max(self.q_values(phi_s_next))

        td_error = target - q_sa
        self.W[a] += self.alpha * td_error * phi_s
        return float(td_error ** 2)

    # ------------------------------------------------------------------
    # Rollout loop
    # ------------------------------------------------------------------

    def solve(
        self,
        n_episodes: int = 400,
        max_steps: int = 500,
        seed: int | None = None,
    ) -> tuple[list[int], list[float]]:
        """Train for `n_episodes`.

        Returns
        -------
        lengths : list[int]
            Steps per episode.
        td_mse : list[float]
            Mean squared TD error (MSE) per episode.
        """
        self.rng = np.random.default_rng(seed)
        lengths: list[int] = []
        td_mse: list[float] = []

        for ep in range(n_episodes):
            ep_seed = int(self.rng.integers(0, 2**31 - 1))
            obs, _ = self.env.reset(seed=ep_seed)
            s = np.asarray(obs, dtype=np.float64)
            length = 0
            ep_sq_errors: list[float] = []

            for _ in range(max_steps):
                a = self.explore(s)
                obs_next, reward, terminated, truncated, _ = self.env.step(a)
                s_next = np.asarray(obs_next, dtype=np.float64)
                done = terminated or truncated

                ep_sq_errors.append(self.step(s, a, float(reward), s_next, done))

                length += 1
                if done:
                    break
                s = s_next

            lengths.append(length)
            td_mse.append(float(np.mean(ep_sq_errors)))
            if (ep + 1) % 20 == 0:
                mean20 = float(np.mean(lengths[-20:]))
                print(f"ep {ep + 1:3d}  len {length:3d}  mean20 {mean20:6.1f}")

        return lengths, td_mse


# ----------------------------------------------------------------------
# Smoke test
# ----------------------------------------------------------------------

if __name__ == "__main__":
    train_env = gym.make("CartPole-v1")

    print("Fitting RBF featurizer on random rollouts...")
    featurizer = RBFFeaturizer.from_random_rollouts(
        train_env,
        n_samples=10_000,
        gamma=0.5,
        n_components=200,
        seed=0,
    )

    agent = LinearQLearningAgent(
        train_env,
        featurizer,
        gamma=0.99,
        alpha=0.05,
        tau=1.0,
    )

    print("Training...")
    lengths, td_mse = agent.solve(n_episodes=2000, seed=0)
    print(f"\nTraining done. Last-20 mean episode length: {np.mean(lengths[-20:]):.1f}")
    train_env.close()

    episodes = list(range(1, len(lengths) + 1))
    plt.subplots(1, 2)

    plt.subplot(1, 1)
    plt.plot(episodes, lengths, color="cyan")
    plt.title("Episode length")
    plt.xlabel("Episode")
    plt.ylabel("Steps")

    plt.subplot(1, 2)
    plt.plot(episodes, td_mse, color="orange")
    plt.title("TD error MSE per episode")
    plt.xlabel("Episode")
    plt.ylabel("δ²")

    plt.show()

    # Greedy eval with rendering.
    eval_env = gym.make("CartPole-v1", render_mode="human")
    obs, _ = eval_env.reset(seed=0)
    total_reward = 0.0
    done = False
    while not done:
        a = agent.act(np.asarray(obs, dtype=np.float64))
        obs, reward, terminated, truncated, _ = eval_env.step(a)
        total_reward += float(reward)
        done = terminated or truncated
    print(f"Eval episode total reward: {total_reward:.1f}")
    eval_env.close()
