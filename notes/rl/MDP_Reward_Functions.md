# MDP Reward Functions: r(s,a,s'), r(s,a), and the Distinction from Q(s,a)

The MDP reward primitives are easy to confuse with each other and with the value function. The key is keeping straight **what gets averaged out** at each level, and recognizing that none of the `r(...)` forms look ahead — that's `Q(s,a)`'s job.

---

## The Three r-Forms, Ordered by Specificity

Each form averages over more sources of randomness than the last:

| Form          | Averages over                                     | What it answers                                                     |
| ------------- | ------------------------------------------------- | ------------------------------------------------------------------- |
| `r(s, a, s')` | Reward noise only (given the transition is fixed) | "I just made this exact transition. What did I get?"                |
| `r(s, a)`     | Reward noise + which `s'` we land in              | "I'm in `s` and took `a`. What's the expected immediate reward?"    |
| `r(s)`        | Reward noise + `s'` + which action `a` we picked  | "I'm in `s`. What's the expected immediate reward under my policy?" |

All three are *one-step* quantities. They do **not** include downstream rewards.

### Formal relationships

$$r(s, a) = \sum_{s'} p(s' \mid s, a) \cdot r(s, a, s')$$

$$r(s) = \sum_{a} \pi(a \mid s) \cdot r(s, a)$$

`r(s)` requires a policy `π`; the other two don't.

---

## What `r(s, a, s')` Captures — Stochastic Transitions, Not Multiple Actions

The three-argument form earns its keep when the **same `(s, a)` can land in different `s'`** with different rewards. It does *not* exist to handle "multiple actions can lead to the same `s'`" — that case is fine with just `r(s, a)`.

**Example where you need it (noisy waiter):**

- `s = hungry`, `a = order_steak`
- 0.9 probability → `s' = steak_arrives`, reward = 0
- 0.1 probability → `s' = burger_arrives`, reward = -2 (annoyance at wrong order)

Same `(s, a)`, different `s'`, different reward. Now:

$$r(s, a) = 0.9 \cdot 0 + 0.1 \cdot (-2) = -0.2$$

**Example where you don't:** Multiple actions (walk vs. backflip) both leading deterministically to the goal. Different rewards, but they live cleanly in `r(s, a)` — no `s'` averaging needed.

---

## Action Costs Live in r — No New Mechanism Needed

Reward can encode anything: state-arrival bonuses, action costs, transition penalties, or any combination. The MDP doesn't care *why* the reward is what it is.

- Pure state reward: `r(s, a, s') = f(s')`
- Pure action cost: `r(s, a, s') = g(a)` (e.g., -3 for backflipping)
- Mixed: `r(s, a, s') = f(s') + g(a)`

Practical RL almost always uses action costs (energy, smoothness, safety, resource use).

---

## The Critical Distinction: r(s, a) vs Q(s, a)

This is the trap. Both quantities take `(s, a)` as input and return an expected reward. They are **not the same**.

| | `r(s, a)` | `Q(s, a)` |
|---|---|---|
| Looks ahead? | No | Yes — to end of episode |
| Includes future rewards? | No | Yes |
| Defined by | The environment alone | Environment + policy |
| Used for | Building block | Decision-making |

### The Bellman link

`Q(s, a)` is built from `r(s, a)` recursively:

$$Q(s, a) = r(s, a) + \gamma \sum_{s'} p(s' \mid s, a) \cdot V(s')$$

- `r(s, a)`: immediate one-step reward
- `V(s')`: long-run value from where we land
- `γ`: discount factor

If terminal states have hardcoded values and `s'` is terminal, then `V(s') = r_terminal` and `Q(s, a) = r(s, a)`. The recursion only kicks in when `s'` is non-terminal.

### Worked example showing they diverge

Setup: rewards only on terminal *eating* states. Ordering and dish-arrival states pay 0.

`r(s = hungry, a = order_steak) = 0.9 · 0 + 0.1 · 0 = 0`

That looks wrong if you're thinking "but I'm going to get +10 eventually for eating!" — but `r(s, a)` doesn't see the future. It only counts reward emitted *on this single transition*.

`Q(s = hungry, a = order_steak)`, by contrast, reaches forward through the whole tree and captures the eventual eating reward.

---

## G, V, and Q — Sample vs. Expectations

Three quantities that all involve "summing up rewards," but at different levels of averaging.

- **G (return)** — the actual discounted sum of rewards observed on *one specific rollout*. A random sample, not an average.

$$G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \cdots = \sum_{k=0}^{\infty} \gamma^k r_{t+k+1}$$

- **V(s)** — the *expected* return starting from state `s`, following policy `π`. Averages over action choices, transitions, and reward noise from `s` onward.

$$V(s) = \mathbb{E}_\pi[G_t \mid S_t = s]$$

- **Q(s, a)** — the *expected* return starting from `s`, taking action `a` first, *then* following `π`. Same as `V` but with the first action pinned.

$$Q(s, a) = \mathbb{E}_\pi[G_t \mid S_t = s, A_t = a]$$

### The compact mental model

| Quantity | What it is | Averages over |
|----------|-----------|---------------|
| `G_t` | A sample | Nothing — it's the realized trajectory |
| `V(s)` | An expectation of `G` | Policy's action at `s` + all downstream randomness |
| `Q(s, a)` | An expectation of `G` | All downstream randomness (action at `s` is fixed) |

### Relationships

$$V(s) = \sum_a \pi(a \mid s) \, Q(s, a)$$

`V` is just `Q` averaged over the policy's action choice. The Bellman recursion for `V`:

$$V(s) = \sum_a \pi(a \mid s) \left[ r(s, a) + \gamma \sum_{s'} p(s' \mid s, a) \, V(s') \right]$$

Monte Carlo intuition: run many episodes from `s`, collect the `G_t` from each, average them — you converge to `V(s)`. That's literally what MC value estimation does.

---

## MDP Diagram Convention

When drawing backup diagrams: state nodes (squares) and action nodes (ovals) **always alternate**. Two consecutive actions without a state between them isn't a thing in standard MDPs — it would break the Markov property. If you want to model "decide, then sub-decide," either:

1. Insert a (possibly trivial) intermediate state, or
2. Compound the decisions into a single action `a = (a_1, a_2)`.

Probabilities live on edges leaving **action ovals** (the world's dice). Policy choices live on edges leaving **state squares** (the agent's choice).

---

## Connection to Calibration

Maps cleanly onto the calibration setting once we move beyond bandits ([[Bayesian_Bandit]]) into true sequential decision-making:

- `s` = current belief / posterior over qubit parameters
- `a` = next pulse parameter to try (or measurement to perform)
- `s'` = updated belief after observing the shot outcome
- `r(s, a, s')` = information gain or fidelity improvement from the shot
- `Q(s, a)` = expected total information gain over the remaining shot budget

The action-cost framing also matters: shots are expensive, so per-action costs (`g(a) = -shot_cost`) shape the policy toward shot efficiency.

See [[RL_Calibration_Strategies]] for where this fits in the broader strategy ladder.

See [[MDP_terminology]] for a condensed cheat sheet covering all of the above plus where MC, SARSA, and Q-learning branch off.
