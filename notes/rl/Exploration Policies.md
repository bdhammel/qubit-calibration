---
tags: [reinforcement-learning, exploration, q-learning]
created: 2026-05-21
---

# Exploration Policies

How the agent picks actions during training (`explore`) and at eval time (`act`). For off-policy methods like [[Q-learning|Q-learning]] the behavior policy can differ from the target policy — the Bellman target uses `max_a' Q(s', a')` regardless of what the agent actually sampled. That freedom is what makes the choice of exploration policy a knob rather than a constraint.

---

## ε-greedy

$$\pi(a \mid s) = \begin{cases} 1 - \epsilon + \epsilon/|A| & a = \arg\max_a Q(s,a) \\ \epsilon/|A| & \text{otherwise} \end{cases}$$

With prob $1-\epsilon$, take the greedy action. With prob $\epsilon$, pick a uniformly-random action.

- **One knob** ($\epsilon$), trivial to reason about.
- **Blind exploration** — the random branch picks clearly-bad actions just as often as near-tied ones. Wasted samples.
- **Scale-invariant** — doesn't care about the magnitude of Q.

---

## Boltzmann (softmax) sampling

$$\pi(a \mid s) = \frac{\exp(Q(s,a) / \tau)}{\sum_{a'} \exp(Q(s,a') / \tau)}$$

Sample actions proportional to their exponentiated Q. Temperature $\tau$ controls sharpness:
- $\tau \to 0$ → greedy (argmax)
- $\tau \to \infty$ → uniform

- **Informed exploration** — actions with higher Q are sampled more. Near-ties get explored; obvious losers don't.
- **Scale-sensitive** — exp blows up if Q is large. Numerical-stability trick: subtract `max(Q)` before exponentiating (leaves the distribution unchanged).
- **Anneal-by-learning** — with zero-init Q, behavior is uniform early; as Q grows, sharpens automatically. No τ schedule needed in simple settings.
- **Failure mode** — early in training Q is noisy; softmax can amplify whichever action lucked into a high estimate and lock in bad rankings.

```python
phi = featurizer.transform(obs)
q = W @ phi
logits = (q - np.max(q)) / tau   # subtract max for numerical stability
probs = np.exp(logits)
probs /= probs.sum()
a = rng.choice(n_actions, p=probs)
```

---

## Hybrid: ε-greedy with informed explore branch

```python
if random() < epsilon:
    # mask out greedy action, softmax over the rest
else:
    # greedy
```

Idea: don't waste exploration on the action you'd have taken anyway, and within the explore mass, bias toward promising actions. Sometimes called *ε-soft with informed exploration*.

- Useful when there are **many actions** with a quality gradient (some clearly bad, some near-tied).
- **Degenerates with 2 actions** — masking the greedy leaves a single action; softmax over 1 thing is deterministic. Collapses to "always pick the non-greedy action when exploring."

---

## `explore()` vs `act()` — different questions

| Method | Question it answers | Typical choice |
|---|---|---|
| `explore()` | "How do I learn fastest?" | ε-greedy or Boltzmann |
| `act()` | "What's my best guess at the optimal action?" | Greedy |

For a **fully-observable MDP**, Bellman optimality guarantees a *deterministic* optimal policy exists. If Q ≈ Q*, then greedy on Q is optimal at eval. CartPole, gridworld, X-gate calibration ([[X_Gate]]) all fit here.

### When stochastic `act()` is actually better

1. **Adversarial / multi-agent (game-theoretic)** — poker, RPS. Optimal Nash policies are often *mixed*; deterministic play is exploitable.
2. **Partial observability (POMDPs)** — the same observation can correspond to different hidden states with different best actions. Stochastic policy hedges; deterministic one gets stuck looping (classic Sutton & Barto aliased-gridworld example).
3. **Approximate Q with miscalibration** — your Q is *not* Q*. Greedy on a biased estimate can be systematically wrong. Softmax smooths but doesn't *fix* this. Real fix: uncertainty-aware methods ([[Bayesian_Bandit|Thompson sampling]], bootstrapped DQN, ensembles).
4. **Online deployment** — if the agent keeps learning after deploy, you still want exploration in `act()`. The freeze-and-serve distinction isn't always real.
5. **Ranking very close actions** — `argmax` returns the lower index on ties, which is arbitrary. Low-τ softmax smooths the tiebreak.

For the CartPole exercise: stick with greedy in `act()`. Fully observable, deterministic optimal exists, no adversary.

---

## Theory note: convergence

[[Q-learning]] convergence guarantees require all $(s, a)$ to be visited infinitely often. Both ε-greedy (with $\epsilon > 0$) and Boltzmann (with $\tau > 0$) satisfy this. The choice of behavior policy affects *how fast* you converge, not *whether* you converge to Q*.

This is unique to **off-policy** methods. For [[MDP_terminology|SARSA]] (on-policy), the behavior policy *is* the target — changing it changes what Q you converge to.

---

## Where this shows up in the project

- `notes/rl_code/cartpole/qlearning_rbf.py` — `LinearQLearningAgent.explore` uses Boltzmann sampling; `act` is greedy.
- `notes/rl_code/gridworld/qlearning.py` — uses ε-greedy throughout (the canonical textbook version).

---

## Open Questions

- For [[RL_Calibration_Strategies|X-gate calibration]], is the action space (pulse amplitude bins) better served by Boltzmann or Thompson sampling? The latent noise structure ([[X_Gate|coherent ε, T₁, T₂]]) creates Q uncertainty that uncertainty-aware methods could exploit directly.
- Does the anneal-by-learning property of Boltzmann hold up when Q is initialized from a warm start (e.g., supervised pretraining)? Initial non-zero Q would mean non-uniform initial behavior — possibly a feature, possibly premature commitment.

---

## See also

- [[MDP_terminology]] — on-policy vs off-policy, Q-learning's place in the algorithm taxonomy
- [[TD_Learning]] — the underlying update rule that exploration policies feed transitions to
- [[Bayesian_Bandit]] — Thompson sampling as an uncertainty-aware alternative
