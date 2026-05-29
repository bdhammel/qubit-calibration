"""Q-learning agent for Gridworld.

Model-free, online, temporal-difference — like SARSA, but **off-policy**.
The behavior policy (what we sample actions from) is ε-greedy, but the
target policy (what Q is converging toward) is the *greedy* policy. The
two differ, and Q-learning compensates by bootstrapping off max_a' Q(s', a')
instead of Q(s', a').

Core loop:

    for episode in 1..N:
        s = reset()
        while not done:
            a = explore(s)                          # ε-greedy behavior
            s', r, done = env.step(a)
            step(s, a, r, s', done)                 # one TD update
            s = s'

The TD(0) Q-learning update (left to the implementer in `step()`):

    Q(s, a) ← Q(s, a) + α [ r + γ max_a' Q(s', a') − Q(s, a) ]

On a terminal transition, the bootstrap term drops out (target = r).

Knobs:

  - **Learning rate α.** Same role as in SARSA — constant α lets Q track
    the moving target as the greedy policy improves.
  - **ε-greedy exploration.** Behavior only. Unlike SARSA, the target is
    greedy regardless of ε, so Q converges to Q* even with persistent
    exploration. This is the canonical advantage over SARSA.
  - **Bootstrap target.** `max_a' Q(s', a')` — independent of which a' the
    behavior policy would have sampled. This is what makes it off-policy.

Contrast with SARSA:

  - SARSA learns Q_π for the ε-greedy π actually being followed; near
    cliffs/pits it picks "safer" routes that account for occasional random
    actions.
  - Q-learning learns Q* directly; the greedy policy it derives can be
    optimal-but-risky (e.g. walks right next to a pit, because *under the
    greedy π* there's no random step into the pit).
  - Sutton & Barto's "cliff walking" example is the classic illustration.
"""

from __future__ import annotations

import numpy as np
from agents import BaseAgent
from env import Gridworld


class QLearningAgent(BaseAgent):
    """Q-learning learner — fill in `step()` for the TD(0) update."""

    def __init__(
        self,
        env: Gridworld,
        gamma: float = 0.99,
        alpha: float = 0.1,
        epsilon: float = 0.1,
    ) -> None:
        super().__init__(env, gamma)

        # Learning rate for the TD update.
        self.alpha = alpha

        # ε for ε-greedy *behavior*. The target is always greedy, so ε
        # doesn't bias the limit of Q — only how fast/where we explore.
        self.epsilon = epsilon

        # Q(s, a) — action-value table. Off-policy TD control needs Q so
        # we can both (a) max over a' for the bootstrap and (b) act greedy
        # at eval time without a model.
        self.Q = np.zeros((self.S, self.A), dtype=np.float64)

        # ε-greedy behavior policy table, refreshed from Q after each update.
        self.pi = np.full((self.S, self.A), 1.0 / self.A, dtype=np.float64)

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def solve(
        self, n_episodes: int = 1000, max_steps: int = 300, seed: int | None = None
    ) -> None:
        """Run `n_episodes` of Q-learning: step-by-step TD updates."""
        self.rng = np.random.default_rng(seed)
        for _ in range(n_episodes):
            self._run_episode(self.rng, max_steps=max_steps)

    def step(
        self,
        s: int,
        a: int,
        r: float,
        s_next: int,
        done: bool,
    ) -> None:
        """Apply one Q-learning TD(0) update.

        Parameters
        ----------
        s, a : int, int
            Current (state_idx, action).
        r : float
            Reward received for taking `a` in `s`.
        s_next : int
            Next state_idx. Note: unlike SARSA, no `a_next` — the target
            uses max_a' Q(s_next, a'), independent of behavior.
        done : bool
            True if `s_next` is terminal. If so, target = r (no bootstrap).

        Implementation sketch
        ---------------------
        1. Compute the TD target:
               target = r                              if done
                      = r + γ * max_a' Q[s_next, a']   otherwise
        2. TD error:
               δ = target − Q[s, a]
        3. Update:
               Q[s, a] += α * δ
        4. Refresh self.pi[s] (or all rows) to ε-greedy w.r.t. updated Q.
           Behavior is ε-greedy even though the target is greedy.
        """
        target = r if done else r + self.gamma * np.max(self.Q[s_next])
        td_error = target - self.Q[s, a]
        self.Q[s, a] += self.alpha * td_error

        # Refresh just the row we touched — ε-greedy w.r.t. updated Q[s].
        greedy = int(np.argmax(self.Q[s]))
        self.pi[s] = self.epsilon / self.A
        self.pi[s, greedy] += 1.0 - self.epsilon

    def explore(self, obs: dict) -> int:
        """Sample from π(·|s) — ε-greedy *behavior* policy.

        For Q-learning this is the behavior only; the target is the greedy
        policy implicit in `argmax Q`, regardless of ε.
        """
        s = self._obs_to_state(obs)
        rng = getattr(self, "rng", np.random)
        return int(rng.choice(self.A, p=self.pi[s]))

    def act(self, obs: dict) -> int:
        """Greedy action w.r.t. the current π — used at eval time."""
        s = self._obs_to_state(obs)
        return int(self.pi[s].argmax())

    # ------------------------------------------------------------------
    # Rollout scaffolding — env-driver plumbing, not the Q-learning algorithm
    # ------------------------------------------------------------------

    def _run_episode(self, rng: np.random.Generator, max_steps: int = 300) -> None:
        """Run one episode, calling `step()` on each transition.

        Simpler than SARSA's loop: no need to pre-sample a_next, since
        the target uses max_a' Q(s', a') instead.
        """
        seed = int(rng.integers(0, 2**31 - 1))
        obs, _ = self.env.respawn_agent(seed=seed)
        s = self._obs_to_state(obs)

        for _ in range(max_steps):
            a = self.explore(obs)
            obs_next, reward, terminated, truncated, _ = self.env.step(a)
            s_next = self._obs_to_state(obs_next)
            done = terminated or truncated

            self.step(s, a, float(reward), s_next, done)

            if done:
                break
            obs, s = obs_next, s_next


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

    agent = QLearningAgent(env.unwrapped, gamma=0.9, alpha=0.1)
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
