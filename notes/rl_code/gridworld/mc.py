"""Monte Carlo agent for Gridworld.

Model-free, episodic. Unlike VI/PI, this agent doesn't see (P, R) — it
only observes sampled trajectories and learns from returns G_t.

Core loop:

    for episode in 1..N:
        trajectory = rollout(env, π)               # sample one episode
        step(trajectory)                           # update Q / π from returns

The interesting choices (left to the implementer in step()):

  - **Prediction vs control.** Prediction: hold π fixed, estimate V_π or
    Q_π. Control: update π (e.g., ε-greedy w.r.t. Q) toward π*.
  - **First-visit vs every-visit.** First-visit: only update each (s, a)
    once per episode (at its first occurrence). Every-visit: update on
    every occurrence. Both converge; first-visit is the textbook default.
  - **On-policy vs off-policy.** On-policy: behavior == target policy.
    Off-policy: rollouts under a behavior policy μ, correct via importance
    sampling for a target π.
  - **ε-greedy exploration.** If doing control, override `act()` to take
    a random action with probability ε; otherwise you'll never visit
    states the greedy π doesn't lead to.

Contrast with DP (value/policy iteration):

  - No model needed (works from samples).
  - High variance (full-episode returns, no bootstrapping).
  - Per-update cost is tiny; convergence needs many episodes.
  - Only updates at episode end — needs episodic tasks (Gridworld qualifies
    since target/pits are absorbing).
"""

from __future__ import annotations

import numpy as np
from agents import BaseAgent
from env import Gridworld

# A trajectory is a list of (state_idx, action, reward) tuples, in order.
Transition = tuple[int, int, float]
Episode = list[Transition]


class MonteCarloAgent(BaseAgent):
    """Monte Carlo learner — fill in `step()` to choose the variant."""

    def __init__(
        self, env: Gridworld, gamma: float = 0.99, epsilon: float = 0.1
    ) -> None:
        super().__init__(env, gamma)

        # ε for ε-greedy exploration. Without this, MC control gets stuck:
        # Q starts at zero, argmax of zeros is action 0 everywhere, so the
        # agent walks the same dead trajectory forever and never sees a
        # non-trivial return.
        self.epsilon = epsilon

        # Q(s, a) — action-value table. Model-free control needs Q (not just
        # V) so we can pick argmax_a without a model. Pure prediction can
        # ignore this and write to self.V instead.
        self.Q = np.zeros((self.S, self.A), dtype=np.float64)

        # Visit counts — for incremental averaging:
        #   counts[s, a] += 1
        #   Q[s, a] += (G - Q[s, a]) / counts[s, a]
        # is equivalent to maintaining a running mean of returns.
        # (Named `counts` to avoid shadowing BaseAgent's `self.N` = grid side.)
        self.counts = np.zeros((self.S, self.A), dtype=np.int64)

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def solve(
        self, n_episodes: int = 1000, max_steps: int = 300, seed: int | None = None
    ) -> None:
        """Run `n_episodes` of MC: rollout, then update."""
        self.rng = np.random.default_rng(seed)
        for _ in range(n_episodes):
            episode = self._rollout(self.rng, max_steps=max_steps)
            self.step(episode)

    def step(self, episode: Episode) -> None:
        """Apply one MC update from a complete episode.

        Parameters
        ----------
        episode : list of (state_idx, action, reward)
            Full trajectory from the initial state through termination.
            `state_idx` is the flat index (row * N + col).

        Implementation sketch
        ---------------------
        1. Compute discounted returns G_t = Σ_{k=t}^{T} γ^{k-t} r_k.
           Easiest backwards: G = r_T; for t = T-1, ..., 0:  G = r_t + γ G.
        2. (Optional) For first-visit: track which (s, a) you've already
           updated in this episode and skip repeats.
        3. Incremental average:
               counts[s, a] += 1
               Q[s, a] += (G_t - Q[s, a]) / counts[s, a]
        4. If doing control, refresh π from Q (e.g., greedy or ε-greedy).
        """
        G = 0.0
        for s, a, r in reversed(episode):
            G = r + self.gamma * G
            self.counts[s, a] += 1
            self.Q[s, a] += (G - self.Q[s, a]) / self.counts[s, a]

        # ε-greedy policy from Q. Storing the soft distribution (not just
        # argmax) is what makes act() explore — see the override below.
        greedy = np.argmax(self.Q, axis=1)
        self.pi = np.full((self.S, self.A), self.epsilon / self.A, dtype=np.float64)
        self.pi[np.arange(self.S), greedy] += 1.0 - self.epsilon

    def explore(self, obs: dict) -> int:
        """Sample from π(·|s) — override of BaseAgent.act() which is argmax.

        Argmax would collapse our ε-greedy soft policy back to pure greedy,
        defeating exploration.
        """
        s = self._obs_to_state(obs)
        rng = getattr(self, "rng", np.random)
        return int(rng.choice(self.A, p=self.pi[s]))

    def act(self, obs: dict) -> int:
        """Greedy action w.r.t. the current π."""
        s = self._obs_to_state(obs)
        return int(self.pi[s].argmax())

    # ------------------------------------------------------------------
    # Rollout scaffolding — env-driver plumbing, not the MC algorithm
    # ------------------------------------------------------------------

    def _rollout(self, rng: np.random.Generator, max_steps: int = 300) -> Episode:
        """Run one episode under the current policy, return the trajectory.

        Uses `self.act(obs)` to pick actions, so override `act()` if you
        want ε-greedy or another behavior policy for control.

        `max_steps` truncates degenerate rollouts (e.g., a deterministic π
        that walls itself in). Needed because `self.env` is typically the
        unwrapped env without gym's TimeLimit wrapper.
        """
        # Layout stays put across episodes; only the agent's start moves.
        # Seed the env's drift via its np_random so the whole MC run is
        # reproducible from a single top-level seed.
        seed = int(rng.integers(0, 2**31 - 1))
        obs, _ = self.env.respawn_agent(seed=seed)

        episode: Episode = []
        for _ in range(max_steps):
            s = self._obs_to_state(obs)
            a = self.explore(obs)
            obs, reward, terminated, truncated, _ = self.env.step(a)
            episode.append((s, a, float(reward)))
            if terminated or truncated:
                break
        return episode


# ----------------------------------------------------------------------
# Quick smoke-test — will raise NotImplementedError until step() is filled in.
# ----------------------------------------------------------------------

if __name__ == "__main__":
    import gymnasium as gym

    gym.register(
        id="gymnasium_env/GridWorld-v0",
        entry_point=Gridworld,
        max_episode_steps=300,
    )

    env = gym.make(
        "gymnasium_env/GridWorld-v0",
        size=5,
        n_obstacles=1,
        n_pits=1,
        render_mode="human",
    )
    obs, info = env.reset(seed=41)

    agent = MonteCarloAgent(env.unwrapped, gamma=0.9)
    agent.solve(n_episodes=2000, seed=124)
    agent.render()
    env.render()

    env.unwrapped.respawn_agent()

    done = False
    total_reward = 0.0
    while not done:
        action = agent.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        env.render()
        done = terminated or truncated

    print(f"Episode finished — total reward: {total_reward:.3f}")
    env.close()
