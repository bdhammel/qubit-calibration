"""Dynamic-programming agent for Gridworld — value iteration variant.

Solves the MDP by value iteration on the Bellman optimality equation:

    V_{k+1}(s) = max_a [ R(s, a) + gamma * sum_{s'} P(s, a, s') V_k(s') ]

Iterate until V stops changing, then read off the greedy policy.

Contrast with the analytic agent (policy iteration + linear solve): here
there is no inner matrix solve and no explicit policy until the end —
evaluation and improvement collapse into a single fixed-point update.

See notes/quantum/rl/gridworld_analytic.md for the underlying MDP setup.
"""

from __future__ import annotations

import numpy as np

from agents import BaseAgent, build_tabular_mdp
from env import Gridworld


class ValueIterationAgent(BaseAgent):
    """Optimal policy agent computed by value iteration on the MDP model."""

    def __init__(self, env: Gridworld, gamma: float = 0.99) -> None:
        super().__init__(env, gamma)
        # Model-based: build (P, R) once at construction time.
        self.P, self.R = build_tabular_mdp(env)

    def solve(self, max_iters: int = 1000, tol: float = 1e-8) -> None:
        """Value iteration: fixed-point iteration on the Bellman optimality op.

        Repeatedly apply

            V_{k+1}(s) = max_a [ R(s, a) + gamma * sum_{s'} P(s, a, s') V_k(s') ]

        until ||V_{k+1} - V_k||_inf < tol. The Bellman optimality operator is
        a gamma-contraction in sup-norm, so convergence is geometric and the
        fixed point V* is unique.

        After V converges, recover the optimal policy as the greedy policy
        w.r.t. V*: π*(s) = argmax_a Q*(s, a).
        """
        V = self.V
        for _ in range(max_iters):
            V_new = self._bellman_optimality_update(V)
            if np.max(np.abs(V_new - V)) < tol:
                V = V_new
                break
            V = V_new
        self.V = V
        # Materialize the greedy policy once at the end. During iteration we
        # never needed π explicitly — the max in the Bellman update is the
        # implicit policy improvement step folded in.
        self.pi = self._policy_improvement(V)

    def _bellman_optimality_update(self, V: np.ndarray) -> np.ndarray:
        """One synchronous backup: V_{k+1}(s) = max_a Q_k(s, a)."""
        # Q(s, a) = R(s, a) + γ · Σ_{s'} P(s, a, s') · V(s')
        Q = self.R + self.gamma * (self.P @ V)   # (S, A)
        # Bellman optimality: V*(s) = max_a Q*(s, a). The max is what makes
        # this *optimality* iteration (vs. policy evaluation under fixed π).
        return Q.max(axis=1)                     # (S,)

    def _policy_improvement(self, V: np.ndarray) -> np.ndarray:
        """Greedy deterministic policy w.r.t. V: π(s) = argmax_a Q(s, a)."""
        Q = self.R + self.gamma * (self.P @ V)   # (S, A)
        best = Q.argmax(axis=1)                  # (S,)
        return np.eye(self.A)[best]              # (S, A) one-hot


# ----------------------------------------------------------------------
# Quick smoke-test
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
        n_obstacles=3,
        n_pits=2,
        render_mode="human",
    )
    obs, info = env.reset(seed=42)

    agent = ValueIterationAgent(env.unwrapped, gamma=0.9)
    agent.solve()
    agent.render()
    env.render()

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
