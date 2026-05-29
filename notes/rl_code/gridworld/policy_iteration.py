"""Dynamic-programming agent for Gridworld — policy iteration variant.

Solves the MDP by alternating two phases:

  1. Policy evaluation: for the current π, find V_π satisfying
        V_π(s) = r_π(s) + gamma * sum_{s'} P_π(s, s') V_π(s')
     Solved iteratively as a Bellman *expectation* fixed point — no max,
     the operator is linear in V.

  2. Policy improvement: π_new(s) = argmax_a [R(s, a) + gamma * sum P(s, a, s') V(s')]

Repeat until π_new == π_old. For finite MDPs this terminates in finitely
many outer iterations (each improvement is strict until optimality).

Contrast with value iteration (value_iteration.py): there a single Bellman
optimality update folds evaluation and improvement together with an implicit
max, and π is materialized only once at the end. Here π is carried
explicitly across outer iterations, and the inner evaluation loop is fully
linear.

See notes/quantum/rl/gridworld_analytic.md for the underlying MDP setup.
"""

from __future__ import annotations

import numpy as np

from agents import BaseAgent, build_tabular_mdp
from env import Gridworld


class PolicyIterationAgent(BaseAgent):
    """Optimal policy agent computed by policy iteration on the MDP model."""

    def __init__(self, env: Gridworld, gamma: float = 0.99) -> None:
        super().__init__(env, gamma)
        # Model-based: build (P, R) once at construction time.
        self.P, self.R = build_tabular_mdp(env)

    def solve(self, max_outer: int = 100, max_inner: int = 1000, tol: float = 1e-8) -> None:
        """Policy iteration: alternate policy evaluation and improvement.

        Outer loop:
          1. Compute V_π for the *current* π (inner Bellman-expectation loop).
          2. Greedy-improve: π_new(s) = argmax_a Q_π(s, a).
          3. Stop when π_new == π_old.

        For finite MDPs this terminates in finitely many outer iterations:
        each policy improvement is strictly better than the previous one
        (policy improvement theorem), so the algorithm cannot cycle.
        """
        for _ in range(max_outer):
            self.V = self._policy_evaluation(self.pi, max_inner, tol)
            pi_new = self._policy_improvement(self.V)
            if np.array_equal(pi_new, self.pi):
                self.pi = pi_new
                break
            self.pi = pi_new

    def _policy_evaluation(self, pi: np.ndarray, max_iters: int, tol: float) -> np.ndarray:
        """Iterative policy evaluation: Bellman *expectation* fixed point.

        For a fixed π, V_π is the unique solution to
            V_π = r_π + γ · P_π · V_π
        Iterate V_{k+1} = r_π + γ · P_π · V_k — a γ-contraction in sup-norm,
        so V_k -> V_π geometrically. No max anywhere; the operator is linear
        in V because π is fixed for the duration of this call.
        """
        # Collapse the (S, A, S) model to a (S, S) chain under π.
        P_pi = np.einsum("sa,sax->sx", pi, self.P)   # (S, S)
        r_pi = np.einsum("sa,sa->s",   pi, self.R)   # (S,)
        V = self.V
        for _ in range(max_iters):
            V_new = r_pi + self.gamma * (P_pi @ V)   # no max!
            if np.max(np.abs(V_new - V)) < tol:
                return V_new
            V = V_new
        return V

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

    agent = PolicyIterationAgent(env.unwrapped, gamma=0.9)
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
