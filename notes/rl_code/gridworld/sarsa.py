"""SARSA agent for Gridworld.

Model-free, online, temporal-difference. Like MC, this agent doesn't see
(P, R) — it only sees transitions (s, a, r, s', a'). Unlike MC, it updates
Q *every step* using bootstrapping, instead of waiting for the episode to
finish and using the full return G_t.

Core loop:

    for episode in 1..N:
        s = reset()
        a = explore(s)
        while not done:
            s', r, done = env.step(a)
            a' = explore(s')
            step(s, a, r, s', a', done)        # one TD update
            s, a = s', a'

The TD(0) SARSA update (left to the implementer in `step()`):

    Q(s, a) ← Q(s, a) + α [ r + γ Q(s', a') − Q(s, a) ]

where the bracketed quantity is the TD error δ. On a terminal transition,
the bootstrap Q(s', a') term drops out (there's no next action).

Knobs:

  - **Learning rate α.** MC used 1/N(s,a) for a true running mean; TD uses
    a constant α (or a decaying schedule) so old estimates can be forgotten
    as the policy improves. Too high → unstable; too low → slow.
  - **ε-greedy exploration.** Same reason as MC: pure-greedy on a zero-init
    Q never explores. SARSA is on-policy, so the ε in the behavior policy
    *is* the ε in the target — Q converges to Q_π for the ε-greedy π, not
    Q*.
  - **Bootstrap target.** SARSA uses Q(s', a') where a' is the *actually
    sampled* next action (on-policy). Q-learning would use max_a' Q(s', a')
    instead (off-policy). Expected SARSA uses E_π[Q(s', a')].

Contrast with MC:

  - Updates every step, not every episode → works on non-episodic tasks.
  - Lower variance (bootstraps off current Q), but biased while Q is wrong.
  - Per-update cost is O(1); convergence still needs many episodes but
    credit propagates one step per update (slow without eligibility traces).
"""

from __future__ import annotations

import numpy as np
from agents import BaseAgent
from env import Gridworld


class SarsaAgent(BaseAgent):
    """SARSA learner — fill in `step()` for the TD(0) update."""

    def __init__(
        self,
        env: Gridworld,
        gamma: float = 0.99,
        alpha: float = 0.1,
        epsilon: float = 0.1,
    ) -> None:
        super().__init__(env, gamma)

        # Learning rate for the TD update. Constant α (vs MC's 1/N) lets the
        # estimate track a moving target as π improves.
        self.alpha = alpha

        # ε for ε-greedy exploration. SARSA is on-policy, so this same ε
        # shapes both the behavior and the target — Q converges to Q_π for
        # the ε-greedy π, not Q*.
        self.epsilon = epsilon

        # Q(s, a) — action-value table. TD control needs Q (not V) so we
        # can pick argmax_a without a model.
        self.Q = np.zeros((self.S, self.A), dtype=np.float64)

        # ε-greedy policy table, refreshed from Q after each update.
        self.pi = np.full((self.S, self.A), 1.0 / self.A, dtype=np.float64)

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def solve(
        self, n_episodes: int = 1000, max_steps: int = 300, seed: int | None = None
    ) -> None:
        """Run `n_episodes` of SARSA: step-by-step TD updates."""
        self.rng = np.random.default_rng(seed)
        for _ in range(n_episodes):
            self._run_episode(self.rng, max_steps=max_steps)

    def step(
        self,
        s: int,
        a: int,
        r: float,
        s_next: int,
        a_next: int,
        done: bool,
    ) -> None:
        """Apply one SARSA TD(0) update.

        Parameters
        ----------
        s, a : int, int
            Current (state_idx, action).
        r : float
            Reward received for taking `a` in `s`.
        s_next, a_next : int, int
            Next (state_idx, action) sampled from the ε-greedy policy.
            `a_next` is unused on terminal transitions.
        done : bool
            True if `s_next` is terminal. If so, the bootstrap term drops:
            target = r (no Q(s', a') tail).

        Implementation sketch
        ---------------------
        1. Compute the TD target:
               target = r                         if done
                      = r + γ * Q[s_next, a_next] otherwise
        2. TD error:
               δ = target − Q[s, a]
        3. Update:
               Q[s, a] += α * δ
        4. Refresh self.pi[s] (or all rows) to ε-greedy w.r.t. updated Q.
        """
        target = r if done else r + self.gamma * self.Q[s_next, a_next]
        td_error = target - self.Q[s, a]
        self.Q[s, a] += self.alpha * td_error

        # Refresh just the row we touched — ε-greedy w.r.t. updated Q[s].
        # Cheaper than rebuilding the full table every step.
        greedy = int(np.argmax(self.Q[s]))
        self.pi[s] = self.epsilon / self.A
        self.pi[s, greedy] += 1.0 - self.epsilon

    def explore(self, obs: dict) -> int:
        """Sample from π(·|s) — ε-greedy behavior policy.

        Override of BaseAgent.act() (which is argmax) so rollouts actually
        explore. SARSA being on-policy means this is *also* the target.
        """
        s = self._obs_to_state(obs)
        rng = getattr(self, "rng", np.random)
        return int(rng.choice(self.A, p=self.pi[s]))

    def act(self, obs: dict) -> int:
        """Greedy action w.r.t. the current π — used at eval time."""
        s = self._obs_to_state(obs)
        return int(self.pi[s].argmax())

    # ------------------------------------------------------------------
    # Rollout scaffolding — env-driver plumbing, not the SARSA algorithm
    # ------------------------------------------------------------------

    def _run_episode(self, rng: np.random.Generator, max_steps: int = 300) -> None:
        """Run one episode, calling `step()` on each transition.

        Unlike MC's `_rollout`, this doesn't return a trajectory — the
        update happens inline, transition by transition.
        """
        seed = int(rng.integers(0, 2**31 - 1))
        obs, _ = self.env.respawn_agent(seed=seed)

        s = self._obs_to_state(obs)
        a = self.explore(obs)

        for _ in range(max_steps):
            obs_next, reward, terminated, truncated, _ = self.env.step(a)
            s_next = self._obs_to_state(obs_next)
            done = terminated or truncated

            # Sample a' from the *current* policy before updating — SARSA
            # uses the on-policy next action as its bootstrap target.
            a_next = self.explore(obs_next) if not done else 0

            self.step(s, a, float(reward), s_next, a_next, done)

            if done:
                break
            s, a = s_next, a_next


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

    agent = SarsaAgent(env.unwrapped, gamma=0.9, alpha=0.1)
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
