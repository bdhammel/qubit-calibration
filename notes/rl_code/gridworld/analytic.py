"""Analytic agent for Gridworld.

Solves the MDP exactly via policy iteration:
  1. Build the MDP model (P, R) from the environment.
  2. Evaluate the current policy by solving V = (I - gamma P_pi)^-1 r_pi.
  3. Improve the policy greedily w.r.t. V.
  4. Repeat until the policy stops changing.

See notes/quantum/rl/gridworld_analytic.md for the derivation.
"""

from __future__ import annotations

import numpy as np

from env import Gridworld


class AnalyticAgent:
    """Optimal policy agent computed analytically from the environment model.

    Parameters
    ----------
    env : Gridworld
        The environment instance to solve. The target location is captured at
        construction time — re-instantiate (or re-`solve()`) if it changes.
    gamma : float
        Discount factor in [0, 1). Dimensionless.
    """

    def __init__(self, env: Gridworld, gamma: float = 0.99) -> None:
        self.env = env
        self.gamma = gamma  # discount factor, dimensionless

        N = env.size                  # grid side length
        S = N * N                     # number of states (agent positions)
        A = env.action_space.n        # number of actions

        self.N, self.S, self.A = N, S, A

        target = tuple(int(x) for x in env._target_location)
        self._target_idx = target[0] * N + target[1]

        # MDP model — policy-independent, derived from env dynamics only.
        #   P[s, a, s'] = P(s' | s, a)   transition probability
        #   R[s, a]     = E[r | s, a]    expected immediate reward
        #
        # We keep the action axis (the `A` dimension) as a primary axis rather
        # than collapsing into a policy-induced (S, S) transition matrix. The
        # collapse is one-way: once you marginalize actions out, you can't get
        # them back, and policy improvement (argmax_a Q(s, a)) needs them.
        self.P = np.zeros((S, A, S), dtype=np.float64)
        self.R = np.zeros((S, A),    dtype=np.float64)

        # Enumerate all (row, col) cells in row-major order. State index is
        # then `row * N + col`, which matches the layout used in the note.
        states = list(np.ndindex(N, N))
        state_to_idx = {s: i for i, s in enumerate(states)}

        for i, s in enumerate(states):
            if s == target:
                # Absorbing terminal: leave P[target, :, :] = 0 so no
                # probability flows out, and R[target, :] = 0 so no future
                # reward is collected. Together these enforce V(target) = 0
                # in the Bellman solve without a special-case branch later.
                continue
            for a in range(A):
                move = env._action_to_direction[a]
                # Boundary self-loop: clipping to grid edges means actions
                # into a wall leave the agent in place — still costs the
                # -0.01 step penalty, per the env spec.
                s_next = tuple(np.clip(np.array(s) + move, 0, N - 1))
                j = state_to_idx[s_next]
                # Deterministic env: P(s' | s, a) is 1 for the single
                # resulting s', 0 for all others. (For stochastic dynamics
                # like FrozenLake, this would spread probability across
                # multiple next states for the same action.)
                self.P[i, a, j] = 1.0
                # Reward is attached to the *transition* (s, a) -> s', not
                # to s' itself: +1 only when this action lands on the goal.
                self.R[i, a] = 1.0 if s_next == target else -0.01

        # Policy π(a|s) — initialized uniform random, refined by solve().
        self.pi = np.full((S, A), 1.0 / A, dtype=np.float64)
        # State-value V_π(s) — populated by solve().
        self.V = np.zeros(S, dtype=np.float64)

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def solve(self, max_iters: int = 100) -> None:
        """Policy iteration: alternate exact evaluation with greedy improvement.

        Converges in finite steps by the policy improvement theorem.

        TODO: replace policy iteration with **value iteration** via the
        Bellman optimality equation:

            V_{k+1}(s) = max_a [ R(s, a) + gamma * sum_{s'} P(s, a, s') V_k(s') ]

        which collapses evaluation + improvement into a single fixed-point
        update — no inner linear solve, no explicit π until the end. Same
        fixed point, usually more total backups but cheaper per backup.
        """
        for _ in range(max_iters):
            # 1. Policy evaluation: solve V_π for the current π exactly.
            V = self._policy_evaluation(self.pi)
            # 2. Policy improvement: greedy w.r.t. V_π gives a deterministic π'.
            pi_new = self._policy_improvement(V)
            # 3. Convergence test: π unchanged ⇒ we've hit π* (policy
            # improvement theorem — monotone improvement, finite state/action
            # space, no further gain possible).
            if np.array_equal(pi_new, self.pi):
                self.V = V
                self.pi = pi_new
                return
            self.pi = pi_new
        # Fell out of the loop without convergence — still cache V for the
        # last π so external callers see a consistent (V, π) pair.
        self.V = self._policy_evaluation(self.pi)

    def act(self, obs: dict) -> int:
        """Select the greedy action for the given observation."""
        s = self._obs_to_state(obs)
        return int(self.pi[s].argmax())

    # ------------------------------------------------------------------
    # Policy iteration steps
    # ------------------------------------------------------------------

    def _policy_evaluation(self, pi: np.ndarray) -> np.ndarray:
        """Exact V_π by solving the linear Bellman equation.

            V_π = r_π + gamma * P_π * V_π
            =>  V_π = (I - gamma * P_π)^-1 * r_π

        Collapses the per-action model (P, R) into the policy-induced
        transition matrix P_π and expected-reward vector r_π, then solves.

        TODO: replace the matrix solve with **iterative policy evaluation**:

            V_{k+1} = r_π + gamma * P_π * V_k

        This is the same equation as a fixed-point update (contraction with
        factor gamma). Preferable when S is large or P_π is sparse — the
        matrix solve is O(S^3), whereas one iteration is O(S^2) (or O(nnz)
        for sparse P_π) and convergence is geometric in gamma.
        """
        # P_π[s, s']: marginal probability of going s -> s' under π,
        # marginalizing the action axis out by the law of total probability:
        #     P_π[s, s'] = Σ_a π(a|s) · P(s' | s, a)
        # einsum string 'sa,sax->sx' reads: take pi[s,a] and P[s,a,x], multiply
        # them, sum over a (the index not in the output), keep s and x.
        # Equivalently: a batched dot product — for each (s, s') cell, the
        # inner product of pi[s, :] with P[s, :, s']. Absorbs both sources of
        # randomness (policy choice + env response) into one (S, S) matrix.
        P_pi = np.einsum('sa,sax->sx', pi, self.P)   # (S, S)

        # r_π[s]: expected immediate reward in state s under π.
        #     r_π[s] = Σ_a π(a|s) · R(s, a)
        # Same marginalization pattern, applied to the reward axis.
        r_pi = np.einsum('sa,sa->s',    pi, self.R)  # (S,)

        # Solve the linear Bellman equation:
        #     V_π = r_π + γ · P_π · V_π
        #     ⇒ (I − γ · P_π) V_π = r_π
        # np.linalg.solve uses an LU factorization — same answer as the
        # explicit inverse (I - γP_π)^-1 r_π but numerically better behaved
        # and roughly 3× faster (no need to materialize the inverse).
        I = np.eye(self.S)
        return np.linalg.solve(I - self.gamma * P_pi, r_pi)

    def _policy_improvement(self, V: np.ndarray) -> np.ndarray:
        """Greedy deterministic policy w.r.t. V: π'(s) = argmax_a Q(s, a)."""
        # Q(s, a): expected return from taking action a in s, then following
        # the current policy thereafter.
        #     Q(s, a) = R(s, a) + γ · Σ_{s'} P(s, a, s') · V(s')
        # `self.P @ V` does the Σ_{s'} contraction: (S, A, S) @ (S,) -> (S, A).
        # Each (s, a) cell is the expected V over the next-state distribution
        # produced by action a from s. Then discount and add the immediate
        # reward R(s, a) to get Q.
        Q = self.R + self.gamma * (self.P @ V)   # (S, A)

        # Greedy: at each state, pick the action with highest Q.
        best = Q.argmax(axis=1)                  # (S,)

        # Convert action indices to a one-hot stochastic policy. `np.eye(A)`
        # is the A×A identity; indexing rows by `best` picks the row that's
        # one-hot at `best[s]`. Result: π'[s, a] = 1 iff a == best[s], else 0.
        # This is the "deterministic policy expressed as a categorical
        # distribution" form expected by _policy_evaluation.
        return np.eye(self.A)[best]              # one-hot (S, A)

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def render(self) -> None:
        """Print V, π, P_π, and r_π for inspection.

        Spatial quantities (V on grid, π as arrows) use rich tables; the
        linear-algebra objects (P_π, r_π) use numpy's formatted print so
        they remain legible at any grid size.
        """
        import rich.box
        from rich.console import Console
        from rich.table import Table

        console = Console()
        target_row, target_col = divmod(self._target_idx, self.N)

        # V on the grid
        console.print("\n[bold]V(s)[/bold] — state-value function")
        v_table = Table(show_header=False, box=rich.box.SQUARE, padding=(0, 1))
        for _ in range(self.N):
            v_table.add_column(justify="center")
        V_grid = self.V.reshape(self.N, self.N)
        for r in range(self.N):
            cells = []
            for c in range(self.N):
                v = V_grid[r, c]
                if (r, c) == (target_row, target_col):
                    cells.append(f"[bold green]T {v:+.2f}[/bold green]")
                else:
                    cells.append(f"{v:+.3f}")
            v_table.add_row(*cells)
        console.print(v_table)

        # π as arrows on the grid (env action mapping: 0=right, 1=up, 2=left, 3=down)
        arrows = {0: "→", 1: "↑", 2: "←", 3: "↓"}
        console.print("\n[bold]π(s)[/bold] — greedy action")
        pi_table = Table(show_header=False, box=rich.box.SQUARE, padding=(0, 1))
        for _ in range(self.N):
            pi_table.add_column(justify="center")
        pi_grid = self.pi.argmax(axis=1).reshape(self.N, self.N)
        for r in range(self.N):
            cells = []
            for c in range(self.N):
                if (r, c) == (target_row, target_col):
                    cells.append("[bold green]T[/bold green]")
                else:
                    cells.append(arrows[int(pi_grid[r, c])])
            pi_table.add_row(*cells)
        console.print(pi_table)

        # P_π and r_π — the matrix-form inputs to the Bellman solve
        P_pi = np.einsum("sa,sax->sx", self.pi, self.P)
        r_pi = np.einsum("sa,sa->s",   self.pi, self.R)
        with np.printoptions(precision=3, suppress=True, linewidth=140):
            console.print("\n[bold]P_π[/bold] — transition matrix induced by π (rows = s, cols = s')")
            print(P_pi)
            console.print("\n[bold]r_π[/bold] — expected immediate reward under π (one entry per state)")
            print(r_pi)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _obs_to_state(self, obs: dict) -> int:
        """Convert a dict observation to a flat state index (row * N + col)."""
        row, col = obs["agent"]
        return int(row) * self.N + int(col)

    def _state_to_obs(self, state: int) -> dict:
        """Convert a flat state index back to a dict observation."""
        row, col = divmod(state, self.N)
        return {
            "agent": np.array([row, col], dtype=np.int32),
            "target": self.env._target_location.copy(),
        }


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

    env = gym.make("gymnasium_env/GridWorld-v0", size=5, render_mode="human")
    obs, info = env.reset(seed=0)

    agent = AnalyticAgent(env.unwrapped, gamma=0.9)
    breakpoint()
    agent.solve()
    agent.render()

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
