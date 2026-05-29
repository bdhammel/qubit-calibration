"""Shared scaffolding for Gridworld agents.

`BaseAgent` owns everything that's common across algorithms — env metadata,
the V/π tables, rendering, and obs<->state conversion. Subclasses implement
`solve()` (batch/planning methods) and/or `step()` (online learners).

`build_tabular_mdp()` constructs (P, R) from the env. It's a free helper
rather than a base-class method so model-free agents (MC, TD) don't carry
unused machinery.
"""

from __future__ import annotations

import numpy as np
from env import Gridworld

# ----------------------------------------------------------------------
# MDP model — used by model-based agents (VI, PI, analytic).
# ----------------------------------------------------------------------

# Must match env.step()'s stochasticity:
#   np.random.choice([a, DRIFT_ACTION], p=[1 - DRIFT_PROB, DRIFT_PROB])
DRIFT_ACTION = 0
DRIFT_PROB = 0.5

# Reward constants — also fixed by env.step().
R_TARGET = 1.0
R_PIT = -1.0
R_STEP = -0.01


def build_tabular_mdp(env: Gridworld) -> tuple[np.ndarray, np.ndarray]:
    """Build the explicit (P, R) tables for the Gridworld MDP.

    Parameters
    ----------
    env : Gridworld
        Reset env — target/pit/obstacle layout is read once from its state.

    Returns
    -------
    P : (S, A, S) ndarray — P[s, a, s'] = P(s' | s, a)
    R : (S, A)    ndarray — R[s, a]     = E[r | s, a]
    """
    N = env.size
    S = N * N
    A = env.action_space.n

    target = tuple(int(x) for x in env._target_location)
    pits = {tuple(int(x) for x in p) for p in env._pits}
    walls = {tuple(int(x) for x in w) for w in env._obstacles}
    terminal_state = {target, *pits}

    P = np.zeros((S, A, S), dtype=np.float64)
    R = np.zeros((S, A), dtype=np.float64)

    states = list(np.ndindex(N, N))
    state_to_idx = {s: i for i, s in enumerate(states)}

    def resolve(s: tuple[int, int], a: int) -> tuple[int, int]:
        """Boundary clip + obstacle block, both collapse to "stay put"."""
        move = env._action_to_direction[a]
        s_next = tuple(np.clip(np.array(s) + move, 0, N - 1))
        return s if s_next in walls else s_next

    def reward(s_next: tuple[int, int]) -> float:
        if s_next == target:
            return R_TARGET
        if s_next in pits:
            return R_PIT
        return R_STEP  # also paid on wall-bump self-loops

    for i, s in enumerate(states):
        if s in terminal_state or s in walls:
            continue
        for a in range(A):
            for a_eff, p in [(a, 1.0 - DRIFT_PROB), (DRIFT_ACTION, DRIFT_PROB)]:
                s_next = resolve(s, a_eff)
                j = state_to_idx[s_next]
                P[i, a, j] += p
                R[i, a] += p * reward(s_next)

    return P, R


# ----------------------------------------------------------------------
# Base agent
# ----------------------------------------------------------------------


class BaseAgent:
    """Common scaffolding for Gridworld agents.

    Holds the env reference, grid metadata, hazard sets (for render), and
    the standard V(s) and π(a|s) tables. Subclasses implement the learning
    protocol — at minimum `solve()` (planning) or `step()` (online).

    Parameters
    ----------
    env : Gridworld
        The environment instance. Layout (target/pits/obstacles) is captured
        at construction time — re-instantiate if the layout changes.
    gamma : float
        Discount factor in [0, 1). Dimensionless.
    """

    def __init__(self, env: Gridworld, gamma: float = 0.99) -> None:
        self.env = env
        self.gamma = gamma

        N = env.size
        S = N * N
        A = env.action_space.n
        self.N, self.S, self.A = N, S, A

        target = tuple(int(x) for x in env._target_location)
        self._target = target
        self._pits = {tuple(int(x) for x in p) for p in env._pits}
        self._walls = {tuple(int(x) for x in w) for w in env._obstacles}
        self._target_idx = target[0] * N + target[1]

        # Standard tabular shapes. Subclasses may overwrite or add Q.
        self.V = np.zeros(S, dtype=np.float64)
        self.pi = np.full((S, A), 1.0 / A, dtype=np.float64)

    # ------------------------------------------------------------------
    # Protocol — subclasses override the ones they need
    # ------------------------------------------------------------------

    def solve(self, *args, **kwargs) -> None:
        """Compute V and π from a planning procedure (VI, PI, ...).

        Override in batch / model-based agents.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement solve()")

    def step(self, *args, **kwargs) -> None:
        """Apply a single online update from one transition or episode.

        Override in online learners (MC, TD, Q-learning). Model-based
        planners (VI, PI) leave this unimplemented.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement step()")

    # ------------------------------------------------------------------
    # Shared behavior
    # ------------------------------------------------------------------

    def act(self, obs: dict) -> int:
        """Greedy action w.r.t. the current π."""
        s = self._obs_to_state(obs)
        return int(self.pi[s].argmax())

    def render(self) -> None:
        """Print V on the grid, π as arrows, and (if model-based) P_π and r_π."""
        import rich.box
        from rich.console import Console
        from rich.table import Table

        console = Console()

        # V on the grid
        console.print("\n[bold]V(s)[/bold] — state-value function")
        v_table = Table(show_header=False, box=rich.box.SQUARE, padding=(0, 1))
        for _ in range(self.N):
            v_table.add_column(justify="center")
        V_grid = self.V.reshape(self.N, self.N)
        for r in range(self.N):
            cells = []
            for c in range(self.N):
                pos = (r, c)
                v = V_grid[r, c]
                if pos == self._target:
                    cells.append(f"[bold green]T {v:+.2f}[/bold green]")
                elif pos in self._pits:
                    cells.append("[bold red]X[/bold red]")
                elif pos in self._walls:
                    cells.append("[bold white on grey50]#[/bold white on grey50]")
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
                pos = (r, c)
                if pos == self._target:
                    cells.append("[bold green]T[/bold green]")
                elif pos in self._pits:
                    cells.append("[bold red]X[/bold red]")
                elif pos in self._walls:
                    cells.append("[bold white on grey50]#[/bold white on grey50]")
                else:
                    cells.append(arrows[int(pi_grid[r, c])])
            pi_table.add_row(*cells)
        console.print(pi_table)

        # P_π and r_π — only meaningful for model-based agents.
        if hasattr(self, "P") and hasattr(self, "R"):
            P_pi = np.einsum("sa,sax->sx", self.pi, self.P)
            r_pi = np.einsum("sa,sa->s", self.pi, self.R)
            with np.printoptions(precision=3, suppress=True, linewidth=140):
                console.print(
                    "\n[bold]P_π[/bold] — transition matrix induced by π (rows = s, cols = s')"
                )
                print(P_pi)
                console.print(
                    "\n[bold]r_π[/bold] — expected immediate reward under π (one entry per state)"
                )
                print(r_pi)

    # ------------------------------------------------------------------
    # obs <-> state conversion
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
            "obstacles": self.env._obstacles.copy(),
            "pits": self.env._pits.copy(),
        }
