"""Gridworld: a classic finite MDP for RL.

Grid of shape (n_rows x n_cols). The agent starts at some cell and
navigates to a goal cell. Each step costs -1; reaching the goal gives
a terminal reward.

Observation: integer state index in [0, n_rows * n_cols)
  state = row * n_cols + col

Action (Discrete 4):
  0 = up     (-row)
  1 = down   (+row)
  2 = left   (-col)
  3 = right  (+col)

Episode ends (terminated=True) when the agent reaches the goal.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import rich.box
from gymnasium import spaces
from gymnasium.core import RenderFrame
from gymnasium.utils.env_checker import check_env
from rich.console import Console
from rich.table import Table


class Gridworld(gym.Env):
    """Finite, discrete gridworld MDP.

    Parameters
    ----------
    n_rows : int
        Number of rows in the grid.
    n_cols : int
        Number of columns in the grid.
    render_mode : str | None
        One of the supported render modes or None.
    """

    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(
        self,
        size: int = 4,
        n_obstacles: int = 0,
        n_pits: int = 0,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()

        if n_obstacles + n_pits + 2 > size * size:
            raise ValueError(
                f"Grid of size {size}x{size} cannot fit {n_obstacles} obstacles, "
                f"{n_pits} pits, plus the agent and target."
            )

        self.size = size
        self.n_obstacles = n_obstacles
        self.n_pits = n_pits
        self.render_mode = render_mode

        # 4 actions: up, down, left, right
        self.action_space = spaces.Discrete(4)

        # Agent sees its own position, the target, and the static hazard map.
        # Obstacles/pits are reported as fixed-length (x, y) arrays — the agent
        # has full observability of the environment layout.
        self.observation_space = gym.spaces.Dict(
            {
                "agent": gym.spaces.Box(0, size - 1, shape=(2,), dtype=int),
                "target": gym.spaces.Box(0, size - 1, shape=(2,), dtype=int),
                "obstacles": gym.spaces.Box(
                    0, size - 1, shape=(n_obstacles, 2), dtype=int
                ),
                "pits": gym.spaces.Box(0, size - 1, shape=(n_pits, 2), dtype=int),
            }
        )

        # Initialize positions - will be set randomly in reset()
        # Using -1,-1 as "uninitialized" state
        self._agent_location = np.array([-1, -1], dtype=np.int32)
        self._target_location = np.array([-1, -1], dtype=np.int32)
        self._obstacles = np.zeros((n_obstacles, 2), dtype=np.int32)
        self._pits = np.zeros((n_pits, 2), dtype=np.int32)

        # Map action numbers to actual movements on the grid
        # This makes the code more readable than using raw numbers
        self._action_to_direction = {
            0: np.array([0, 1]),  # Move right (column + 1)
            1: np.array([-1, 0]),  # Move up (row - 1)
            2: np.array([0, -1]),  # Move left (column - 1)
            3: np.array([1, 0]),  # Move down (row + 1)
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Start a new episode.

        Args:
            seed: Random seed for reproducible episodes
            options: Additional configuration (unused in this example)

        Returns:
            tuple: (observation, info) for the initial state
        """
        super().reset(seed=seed)  # seeds self.np_random

        # Sample distinct cells for agent, target, obstacles, and pits all at
        # once so we never have to retry overlaps.
        n_cells = self.size * self.size
        n_needed = 2 + self.n_obstacles + self.n_pits
        flat_idx = self.np_random.choice(n_cells, size=n_needed, replace=False)
        coords = np.stack([flat_idx // self.size, flat_idx % self.size], axis=1).astype(
            np.int32
        )

        self._agent_location = coords[0]
        self._target_location = coords[1]
        self._obstacles = coords[2 : 2 + self.n_obstacles]
        self._pits = coords[2 + self.n_obstacles :]

        return self._get_obs(), self._get_info()

    def respawn_agent(
        self,
        *,
        seed: int | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Move the agent to a random non-terminal cell, keeping the layout fixed.

        Unlike `reset()`, this preserves target / pits / obstacles — useful
        for model-free learners (MC, TD) that need many rollouts on the
        same MDP but want exploring starts across the state space.
        """
        if seed is not None:
            super().reset(seed=seed)

        forbidden = {tuple(self._target_location.tolist())}
        forbidden.update(tuple(p.tolist()) for p in self._pits)
        forbidden.update(tuple(o.tolist()) for o in self._obstacles)

        candidates = [
            (r, c)
            for r in range(self.size)
            for c in range(self.size)
            if (r, c) not in forbidden
        ]
        idx = self.np_random.integers(len(candidates))
        self._agent_location = np.array(candidates[idx], dtype=np.int32)
        return self._get_obs(), self._get_info()

    def _get_obs(self) -> dict[str, Any]:
        """Get the current observation as a dictionary."""
        return {
            "agent": self._agent_location.copy(),
            "target": self._target_location.copy(),
            "obstacles": self._obstacles.copy(),
            "pits": self._pits.copy(),
        }

    def _is_obstacle(self, pos: np.ndarray) -> bool:
        return self.n_obstacles > 0 and bool(
            np.any(np.all(self._obstacles == pos, axis=1))
        )

    def _is_pit(self, pos: np.ndarray) -> bool:
        return self.n_pits > 0 and bool(np.any(np.all(self._pits == pos, axis=1)))

    def _get_info(self) -> dict[str, Any]:
        """Get auxiliary information for the current state."""
        return {
            "distance": np.linalg.norm(
                self._agent_location - self._target_location, ord=1
            )  # Manhattan distance
        }

    def step(
        self,
        action: int,
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Apply action and advance the environment by one step.

        Parameters
        ----------
        action : int
            One of {0 (up), 1 (down), 2 (left), 3 (right)}.

        Returns
        -------
        obs : dict
            Next state index.
        reward : float
            Step reward.
        terminated : bool
            True if the agent reached the goal.
        truncated : bool
            True if the episode hit the step limit.
        info : dict
            Auxiliary information.
        """
        # 50% chance the move drifts to action 0 (right) instead of the intended action.
        action = np.random.choice([action, 0], p=[0.5, 0.5])
        move = self._action_to_direction.get(action, np.array([0, 0]))
        candidate = np.clip(
            self._agent_location + move, 0, [self.size - 1, self.size - 1]
        )

        # Obstacles block movement — agent stays put if it would step into one.
        if not self._is_obstacle(candidate):
            self._agent_location = candidate

        if self._is_pit(self._agent_location):
            reward = -1.0
            terminated = True
        elif np.array_equal(self._agent_location, self._target_location):
            reward = 1.0
            terminated = True
        else:
            reward = -0.01  # Step penalty
            terminated = False

        truncated = False  # No truncation in this simple environment
        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def render(self) -> RenderFrame | list[RenderFrame] | None:
        """Render the environment for human viewing."""
        if self.render_mode != "human":
            return None

        console = Console()
        table = Table(
            show_header=False,
            show_edge=True,
            padding=(0, 1),
            box=rich.box.SQUARE,
        )

        for _ in range(self.size):
            table.add_column(justify="center")

        for row in range(self.size):
            cells = []
            for col in range(self.size):
                pos = np.array([row, col])
                if np.array_equal(pos, self._agent_location):
                    cells.append("[bold blue]A[/bold blue]")
                elif np.array_equal(pos, self._target_location):
                    cells.append("[bold green]T[/bold green]")
                elif self._is_obstacle(pos):
                    cells.append("[bold white on grey50]#[/bold white on grey50]")
                elif self._is_pit(pos):
                    cells.append("[bold red]X[/bold red]")
                else:
                    cells.append("[dim]·[/dim]")
            table.add_row(*cells)

        console.print(table)

    def close(self) -> None:
        """Clean up resources."""
        ...


if __name__ == "__main__":
    gym.register(
        id="gymnasium_env/GridWorld-v0",
        entry_point=Gridworld,
        max_episode_steps=300,  # Prevent infinite episodes
    )

    env = gym.make(
        "gymnasium_env/GridWorld-v0",
        size=5,
        n_obstacles=3,
        n_pits=2,
        render_mode="human",
    )

    # This will catch many common issues
    try:
        check_env(env.unwrapped)
        print("Environment passes all checks!")
    except Exception as e:
        print(f"Environment has issues: {e}")

    obs, info = env.reset(seed=42)  # Use seed for reproducible testing

    print(f"Starting position - Agent: {obs['agent']}, Target: {obs['target']}")

    # Test each action type
    actions = [0, 1, 2, 3]  # right, up, left, down
    for action in actions:
        old_pos = obs["agent"].copy()
        obs, reward, terminated, truncated, info = env.step(action)
        new_pos = obs["agent"]
        print(f"Action {action}: {old_pos} -> {new_pos}, reward={reward}")

    env.render()
