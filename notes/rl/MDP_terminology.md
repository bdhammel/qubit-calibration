# MDP Terminology — Quick Reference

Cheat sheet for the reward, value, and return primitives, plus how MC / SARSA / Q-learning branch off the same starting point.

For derivations and worked examples see [[MDP_Reward_Functions]].

---

## The Three r-Forms

One-step rewards. None look ahead.

| Form          | Averages over                       | What it answers                              |
| ------------- | ----------------------------------- | -------------------------------------------- |
| `r(s, a, s')` | Reward noise only                   | "Just made this transition. What did I get?" |
| `r(s, a)`     | Reward noise + `s'`                 | "Took `a` from `s`. Expected reward?"        |
| `r(s)`        | Reward noise + `s'` + action choice | "In `s`. Expected reward under `π`?"         |

### Formal relationships

$$r(s, a) = \sum_{s'} p(s' \mid s, a) \cdot r(s, a, s')$$

$$r(s) = \sum_{a} \pi(a \mid s) \cdot r(s, a)$$

`r(s)` requires `π`. The other two don't.

---

## r(s, a) vs Q(s, a) — The Trap

Same signature, completely different objects.

| | `r(s, a)` | `Q(s, a)` |
|---|---|---|
| Looks ahead? | No | Yes — to end of episode |
| Includes future rewards? | No | Yes |
| Defined by | Environment alone | Environment + policy |
| Role | Building block | Decision-making |

### The Bellman link

$$Q(s, a) = r(s, a) + \gamma \sum_{s'} p(s' \mid s, a) \cdot V(s')$$

`Q` = immediate reward + discounted value of where we land. `r(s,a)` is the local piece; `V(s')` carries the rest.

---

## G, V, Q — Sample vs. Expectations

| Quantity | What it is        | Averages over                          |
| -------- | ----------------- | -------------------------------------- |
| `G_t`    | A sample          | Nothing — realized trajectory          |
| `V(s)`   | Expectation of G  | Policy action at `s` + all downstream  |
| `Q(s,a)` | Expectation of G  | All downstream (action at `s` fixed)   |

---

## How the Relationships Build

Each line is implied by the one above it. The chain is what to memorize.

$$Q(s, a) = \mathbb{E}_\pi[G \mid s, a]$$

$$V(s) = \mathbb{E}_\pi[G \mid s]$$

$$V(s) = \sum_a \pi(a \mid s) \, \mathbb{E}_\pi[G \mid s, a]$$

$$V(s) = \sum_a \pi(a \mid s) \, Q(s, a)$$

The last line is `V` marginalized over actions. Reading the chain top-to-bottom: start from the two definitions, condition `V` on the first action via the law of total expectation, then recognize the inner expectation as `Q`.

---

## Where the Algorithms Branch

All three algorithms estimate the same `V(s) = E[G | s]` (or `Q(s,a) = E[G | s,a]`). They differ in *how* they take the expectation.

```mermaid
flowchart TD
    A["V(s) = E_π[G | s]<br/>Q(s,a) = E_π[G | s,a]"]

    A --> B["Path 1: Sample G directly<br/>(no model needed)"]
    A --> C["Path 2: Expand via Bellman<br/>(bootstrap from V/Q estimates)"]

    B --> MC["<b>Monte Carlo</b><br/>V(s) ≈ (1/N) Σ G_i<br/>Wait until episode ends.<br/>No bootstrapping."]

    C --> TD["TD methods<br/>Use 1-step Bellman.<br/>Bootstrap from current estimate."]

    TD --> SARSA["<b>SARSA</b> (on-policy)<br/>Target: r + γ Q(s', a')<br/>a' ~ π (the policy we're following)"]
    TD --> QL["<b>Q-learning</b> (off-policy)<br/>Target: r + γ max_a' Q(s', a')<br/>a' = greedy (not what we did)"]

    style A fill:#1e3a5f,color:#fff
    style MC fill:#2d5a3d,color:#fff
    style SARSA fill:#5a3d2d,color:#fff
    style QL fill:#5a2d5a,color:#fff
```

### The split in one table

| Method     | How it estimates E[G]               | Needs model? | Policy used in target          |
| ---------- | ----------------------------------- | ------------ | ------------------------------ |
| Monte Carlo | Average sampled returns `G_i`      | No           | Same as behavior (on-policy)   |
| SARSA      | Bootstrap: `r + γ Q(s', a')`        | No           | Behavior policy `π` chose `a'` |
| Q-learning | Bootstrap: `r + γ max_a' Q(s', a')` | No           | Greedy (≠ behavior in general) |

### Quick mental hooks

- **MC** — patient, unbiased, high variance. Wait for the truth (`G`), then average.
- **SARSA** — learns the value of *what you actually do*. Conservative; respects exploration.
- **Q-learning** — learns the value of the *greedy* policy regardless of behavior. Off-policy; can be more aggressive.

The on-policy / off-policy distinction is purely about *which `a'` shows up in the Bellman target*. Everything else is mechanics.

---

## See also

- [[MDP_Reward_Functions]] — derivations, worked examples, calibration mapping
- [[RL_Calibration_Strategies]] — where these fit in the strategy ladder
- [[Bayesian_Bandit]] — bandit precursor (no state transitions)
- [[Exploration Policies]] — ε-greedy vs Boltzmann; behavior policy choice for off-policy methods
