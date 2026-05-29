# Gridworld — Analytic Solution of the Bellman Equation

## Problem Setup

3x3 gridworld with states indexed `S_ij` where `i` is row, `j` is column.

```
        col 0    col 1    col 2
row 0 [ S_00  ][ S_01  ][ S_02 = T ]   r = +1 (terminal)
row 1 [ S_10  ][ S_11  ][ S_12     ]
row 2 [ S_20=A][ S_21  ][ S_22     ]
```

- **Agent start:** `S_20`
- **Target (terminal):** `S_02`, reward `+1` on entry
- **Step penalty:** `r = -0.01` for every non-goal transition
- **Dynamics:** deterministic — action moves agent in intended direction with probability 1
- **Boundary convention:** self-loop (action into a wall keeps agent in place, still incurs `-0.01`)
- **Actions:** {up, down, left, right}

---

## Bellman Equation (state-value form)

General form:

$$
V_\pi(s) = \sum_a \pi(a \mid s) \sum_{s', r} p(s', r \mid s, a) \big[ r + \gamma V_\pi(s') \big]
$$

Two distinct sources of randomness:

- **`π(a|s)`** — policy: probability the agent picks action `a` in state `s`
  - Stochastic: `π(a|s) ∈ [0, 1]`, `Σ_a π(a|s) = 1`
  - Deterministic: `π(a|s) ∈ {0, 1}`
- **`p(s', r | s, a)`** — environment dynamics: probability of landing in `s'` with reward `r` after taking `a` in `s`

Under deterministic dynamics, `p(s', r | s, a) = 1` for the single resulting `(s', r)` pair, so the inner sum collapses.

---

## Terminal State

$$
V_\pi(S_{02}) = 0
$$

By convention. No future rewards to collect from a terminal state.

---

## Worked Example: V(S_01)

From `S_01` with self-loop boundary, the four (action, next-state, reward) tuples are:

| action | s'    | r      |
|--------|-------|--------|
| up     | S_01  | -0.01  |  (self-loop, top boundary)
| down   | S_11  | -0.01  |
| left   | S_00  | -0.01  |
| right  | S_02  | +1     |  (goal transition)

Substituting into Bellman:

$$
V_\pi(S_{01}) = \pi(\text{up} \mid S_{01})\big[-0.01 + \gamma V_\pi(S_{01})\big]
             + \pi(\text{left} \mid S_{01})\big[-0.01 + \gamma V_\pi(S_{00})\big]
             + \pi(\text{down} \mid S_{01})\big[-0.01 + \gamma V_\pi(S_{11})\big]
             + \pi(\text{right} \mid S_{01})\big[+1 + \gamma \cdot 0\big]
$$

Note: the `+1` reward is collected on the *transition into* `S_02`, not as a property of `S_02` itself. `V(S_02) = 0` because it's terminal.

---

## Matrix Form of the Bellman Equation

For a fixed policy π, the Bellman equation is a linear system over all states.

### Vector / Matrix form

$$
V = r_\pi + \gamma P_\pi V \quad\Longrightarrow\quad V = (I - \gamma P_\pi)^{-1} r_\pi
$$

Where:

- **V** ∈ ℝ^N — column vector of state values, one entry per state
- **P_π** ∈ ℝ^(N×N) — state-to-state transition matrix induced by policy π
  - `P_π[i, j] = Σ_a π(a | s_i) · p(s_j | s_i, a)` = probability of going `s_i → s_j` under π
  - Each row sums to 1
- **r_π** ∈ ℝ^N — expected immediate reward vector
  - `r_π[i] = Σ_a π(a | s_i) Σ_{s', r} p(s', r | s_i, a) · r`
- **I** — N×N identity
- **γ** — discount factor

### Why the s' is gone — it's hidden in the matrix product

Scalar form has an explicit `Σ_{s'}` (expected next-state value):

$$V(s) = r(s) + \gamma \sum_{s'} p(s' \mid s, \pi) V(s')$$

In matrix form, that sum becomes the matrix–vector product `P_π V`:

$$(P_\pi V)[i] = \sum_j P_\pi[i, j] \cdot V[j] = \sum_{s'} p(s' \mid s_i, \pi) \cdot V(s')$$

Row `i` of `V = r_π + γ P_π V` is exactly the scalar Bellman equation for state `s_i`.

---

## Two Views of the Model — Why the Action Axis Matters

The matrix form above writes everything in terms of `P_π` and `r_π`. But those are **derived** objects — they depend on the policy π. The underlying MDP itself is policy-free:

- **`P[s, a, s']`** — `p(s' | s, a)`, transition probability. Shape `(S, A, S)`.
- **`R[s, a]`** — expected immediate reward when taking action `a` from state `s`. Shape `(S, A)`.

Once a policy π is fixed, the policy-collapsed views fall out:

$$P_\pi[s, s'] = \sum_a \pi(a \mid s) \cdot P[s, a, s']$$

$$r_\pi[s] = \sum_a \pi(a \mid s) \cdot R[s, a]$$

This collapse is **one-way and lossy** — given only `P_π`, you cannot recover what each individual action does. The per-action representation is the primary one; `P_π` and `r_π` are conveniences for the evaluation step.

### Marginalizing the action out

The `Σ_a π(a|s) · P(s'|s, a)` sum *is* the **law of total probability** — marginalizing the action axis out of the joint `(a, s')` distribution given `s`:

$$P(s' \mid s, \pi) = \sum_a P(s', a \mid s, \pi) = \sum_a \underbrace{\pi(a \mid s)}_{\text{policy}} \cdot \underbrace{P(s' \mid s, a)}_{\text{env dynamics}}$$

Read it out loud: *"to land in `s'` starting from `s`, you have to (a) pick some action AND (b) have that action carry you to `s'`. Sum over all the ways this can happen."*

Equivalently, the expectation view:

$$P_\pi[s, s'] = \mathbb{E}_{a \sim \pi(\cdot \mid s)}\big[P(s' \mid s, a)\big]$$

(The expectation *of* a probability *is* a probability — law of total probability again. "Expected probability" is colloquially fine but technically redundant.)

In numpy this is a batched inner product:

```python
P_pi = np.einsum('sa,sax->sx', pi, P)
```

For each `(s, s')` cell, you take the dot product of `pi[s, :]` (length-A policy vector) with `P[s, :, s']` (length-A vector of "how likely is action `a` to land me in `s'`"). `S²` dot products total, each of dimension `A`.

#### Two layers of randomness

The collapse absorbs **two separate sources of stochasticity** into a single `(s, s')` distribution:

| Source        | Lives in          | Gridworld (this note)         | FrozenLake / slippery        |
|---------------|-------------------|-------------------------------|------------------------------|
| Policy choice | `π(a \| s)`        | uniform → one-hot at π\*       | typically deterministic at π\* |
| Env dynamics  | `P(s' \| s, a)`    | deterministic (0/1)           | stochastic (e.g. 0.7/0.15/0.15) |

The same einsum works in all four combinations. In our gridworld under uniform π, the 0.25 entries in `P_π` come **entirely from the policy** — the environment is fully deterministic, so any spread in `P_π` is the agent rolling a die over actions. Once π converges to one-hot, `P_π` collapses to a permutation-like matrix (one 1.0 per non-terminal row, tracing the optimal path).

#### The same pattern everywhere

Action-marginalization `Σ_a π(a|s) · X(s, a)` is the workhorse of every policy-induced quantity:

| Quantity            | Formula                                       | Einsum             |
|---------------------|-----------------------------------------------|--------------------|
| Transition matrix   | `P_π[s, s'] = Σ_a π(a\|s) · P(s'\|s, a)`        | `'sa,sax->sx'`     |
| Reward vector       | `r_π[s] = Σ_a π(a\|s) · R(s, a)`                | `'sa,sa->s'`       |
| State value from Q  | `V_π[s] = Σ_a π(a\|s) · Q(s, a)`                | `'sa,sa->s'`       |

In each case, you take an expectation over the policy's action distribution to collapse the action axis. The operation is identical — only the operand changes.

### Why keep the action axis around

Evaluation (computing `V_π` for a fixed π) only needs `P_π` and `r_π`. But two operations require the per-action view:

1. **Policy improvement** — `π'(s) = argmax_a Q(s, a)`
2. **Value iteration** (Bellman optimality) — `V_{k+1}(s) = max_a [...]`

Both rely on a `max_a`. Once the action axis has been averaged out into `P_π`, that max is no longer expressible.

### The Q-function — per-action analog of V

`V(s)` tells you *"how good is this state under π."* `Q(s, a)` tells you *"how good is taking action `a` here, then following π"*:

$$Q_\pi(s, a) = R(s, a) + \gamma \sum_{s'} P(s, a, s') \, V_\pi(s')$$

The two are linked by the policy:

$$V_\pi(s) = \sum_a \pi(a \mid s) \, Q_\pi(s, a)$$

i.e. **V is Q averaged over the policy**. In matrix form, vectorized over all states and actions at once:

```python
Q = R + gamma * (P @ V)     # shape (S, A)
```

This single expression is the workhorse for both policy improvement (`argmax` over the action axis) and value iteration (`max` over the action axis).

### Reward conventions: `r(s, s')` vs `R(s, a)`

This note has been phrasing rewards as `r(s, s')` — the reward attached to a transition. That's a shortcut that works here only because dynamics are **deterministic**: once `(s, a)` is fixed, `s'` is determined, so `r` is a function of either.

In general:

$$R(s, a) = \sum_{s'} P(s, a, s') \cdot r(s, a, s')$$

For deterministic dynamics this collapses to `R(s, a) = r(s, s'(s, a))` and the two forms are interchangeable. For stochastic dynamics they diverge: `R(s, a)` is an expectation over next states, while `r(s, a, s')` is the per-realization reward.

Code typically stores `R(s, a)` because that's what feeds directly into the Q update.

---

## Concrete Example: 3x3 Gridworld, Uniform Random Policy

State ordering (column vector index 0–8):

```
index:  0      1      2      3      4      5      6      7      8
state:  S_00   S_01   S_02   S_10   S_11   S_12   S_20   S_21   S_22
```

So:

$$
V = \begin{bmatrix} V(S_{00}) \\ V(S_{01}) \\ V(S_{02}) \\ V(S_{10}) \\ V(S_{11}) \\ V(S_{12}) \\ V(S_{20}) \\ V(S_{21}) \\ V(S_{22}) \end{bmatrix}
$$

### Policy

Uniform random: `π(a | s) = 0.25` for each of {up, down, left, right} in every state.

### Building P_π row by row

For each state, list the 4 (action, next-state) pairs (with self-loop on boundary), then assign 0.25 mass to each next-state.

**S_00 (corner, top-left)** — up→S_00, left→S_00, down→S_10, right→S_01
- Self-loops twice → P[0, 0] = 0.5, P[0, 1] = 0.25 (S_01), P[0, 3] = 0.25 (S_10)

**S_01 (top edge)** — up→S_01, left→S_00, down→S_11, right→S_02
- P[1, 0] = 0.25, P[1, 1] = 0.25, P[1, 2] = 0.25, P[1, 4] = 0.25

**S_02 (terminal)** — absorbing; row is all zeros (no outgoing transitions counted; V(S_02) = 0 enforced separately)
- P[2, :] = 0

**S_10 (left edge)** — up→S_00, left→S_10, down→S_20, right→S_11
- P[3, 0] = 0.25, P[3, 3] = 0.25, P[3, 6] = 0.25, P[3, 4] = 0.25

**S_11 (center)** — up→S_01, left→S_10, down→S_21, right→S_12
- P[4, 1] = 0.25, P[4, 3] = 0.25, P[4, 7] = 0.25, P[4, 5] = 0.25

**S_12 (right edge)** — up→S_02, left→S_11, down→S_22, right→S_12
- P[5, 2] = 0.25, P[5, 4] = 0.25, P[5, 8] = 0.25, P[5, 5] = 0.25

**S_20 (corner, bottom-left)** — up→S_10, left→S_20, down→S_20, right→S_21
- Self-loops twice → P[6, 6] = 0.5, P[6, 3] = 0.25, P[6, 7] = 0.25

**S_21 (bottom edge)** — up→S_11, left→S_20, down→S_21, right→S_22
- P[7, 4] = 0.25, P[7, 6] = 0.25, P[7, 7] = 0.25, P[7, 8] = 0.25

**S_22 (corner, bottom-right)** — up→S_12, left→S_21, down→S_22, right→S_22
- Self-loops twice → P[8, 8] = 0.5, P[8, 5] = 0.25, P[8, 7] = 0.25

### P_π (9×9)

Columns indexed S_00, S_01, S_02, S_10, S_11, S_12, S_20, S_21, S_22:

```
              00    01    02    10    11    12    20    21    22
       S_00 [ .50   .25    0    .25    0     0     0     0     0  ]
       S_01 [ .25   .25   .25    0    .25    0     0     0     0  ]
       S_02 [  0     0     0     0     0     0     0     0     0  ]   ← terminal
       S_10 [ .25    0     0    .25   .25    0    .25    0     0  ]
P_π =  S_11 [  0    .25    0    .25    0    .25    0    .25    0  ]
       S_12 [  0     0    .25    0    .25   .25    0     0    .25 ]
       S_20 [  0     0     0    .25    0     0    .50   .25    0  ]
       S_21 [  0     0     0     0    .25    0    .25   .25   .25 ]
       S_22 [  0     0     0     0     0    .25    0    .25   .50 ]
```

(Each non-terminal row sums to 1.)

### r_π

Expected immediate reward from each state under π. Every transition gives `-0.01` except the right-action from `S_01` (and up-action from `S_12`), which lands in `S_02` with reward `+1`.

For state `s`, let `k(s)` = number of actions that transition into the goal `S_02`.

$$r_\pi[i] = 0.25 \cdot k(s_i) \cdot (1) + 0.25 \cdot (4 - k(s_i)) \cdot (-0.01)$$

- **S_01:** right→S_02, so k=1 → `r_π = 0.25(1) + 0.75(-0.01) = 0.2425`
- **S_12:** up→S_02, so k=1 → `r_π = 0.25(1) + 0.75(-0.01) = 0.2425`
- All other non-terminal states: k=0 → `r_π = -0.01`
- **S_02:** terminal → `r_π = 0`

```
        [ -0.01  ]   S_00
        [  0.2425]   S_01
        [  0     ]   S_02   ← terminal
        [ -0.01  ]   S_10
r_π =   [ -0.01  ]   S_11
        [  0.2425]   S_12
        [ -0.01  ]   S_20
        [ -0.01  ]   S_21
        [ -0.01  ]   S_22
```

### Solving

With γ = 0.9:

$$V = (I - 0.9 \cdot P_\pi)^{-1} r_\pi$$

In numpy:

```python
import numpy as np
I = np.eye(9)
V = np.linalg.solve(I - 0.9 * P, r)   # preferred over explicit inverse
```

Force `V[2] = 0` (terminal) — already enforced by the zero row in P_π and zero entry in r_π.

---

## From Uniform Random to Optimal: Policy Iteration

The uniform random policy is just a starting point. We can iteratively improve it.

### The arc

**Iteration 0:** `π_0` = uniform random, `π_0(a | s) = 0.25` for all (s, a)
- No knowledge baked in
- Compute `V_{π_0}` via the matrix solve → values smeared but show a gradient toward goal

**Policy improvement step:** at each state, pick the action that maximizes expected return:

$$
\pi'(s) = \arg\max_a \sum_{s', r} p(s', r \mid s, a) \big[ r + \gamma V_\pi(s') \big]
$$

Equivalently in terms of the Q-function (see [Two Views of the Model](#two-views-of-the-model--why-the-action-axis-matters)):

$$\pi'(s) = \arg\max_a Q_\pi(s, a) \quad\text{where}\quad Q_\pi(s, a) = R(s, a) + \gamma \sum_{s'} P(s, a, s') V_\pi(s')$$

This is the step that requires the per-action model `(P, R)` — `P_π` and `r_π` alone are insufficient because the action axis has been averaged out.

This produces a **deterministic** policy: `π_1(a* | s) = 1` for the best action, 0 for the rest.

Example: at `S_01`, comparing the four actions using `V_{π_0}`:
- right → S_02 (terminal): `+1 + γ·0 = 1`
- left, down, up → all give `-0.01 + γ·V_{π_0}(s')`, all < 1

So `π_1(right | S_01) = 1`. The other three actions get probability 0 — *because why would you*.

**Iteration 1+:** alternate
1. **Policy evaluation** — compute `V_{π_k}` (matrix solve, or iterative)
2. **Policy improvement** — greedify w.r.t. `V_{π_k}` to get `π_{k+1}`

Stop when `π_{k+1} = π_k`. That's `π*`.

### Why it converges

**Policy improvement theorem:** the greedified policy `π'` is at least as good as `π` at every state — strictly better somewhere unless already optimal. Each iteration is monotone improvement, so with finite states/actions it converges in finite steps.

### Important distinction

Uniform random is **not a Bayesian prior on V**. The values `V_{π_0}` aren't beliefs about `V*` — they're the *exact* values under the *bad* uniform-random policy. We're not refining a belief; we're computing exact values for a sequence of progressively better policies.

(In model-free RL, where you don't know `P_π`, the picture changes: there you're estimating from samples, and uniform random is more naturally framed as an exploration strategy.)

### Expected π* for this gridworld

Once converged, `π*(s)` points along the shortest path to `S_02`:

```
S_00: →    S_01: →    S_02: terminal
S_10: ↑    S_11: ↑    S_12: ↑
S_20: ↑    S_21: ↑    S_22: ↑
```

Multiple optimal policies can exist when paths tie (e.g., from `S_11` either ↑ or → leads to a 2-step path).

### Bellman Optimality Equation

Combine evaluation + improvement into a single equation:

$$
V_*(s) = \max_a \sum_{s', r} p(s', r \mid s, a) \big[ r + \gamma V_*(s') \big]
$$

Note: `max_a` replaces `Σ_a π(a|s)`. This is **nonlinear** (the max breaks linearity), so the matrix-inverse trick `V = (I - γP)^(-1) r` no longer applies. Solved by **value iteration** instead — same equation as a fixed-point update:

$$V_{k+1}(s) = \max_a \sum_{s', r} p(s', r \mid s, a) \big[ r + \gamma V_k(s') \big]$$

---

## Open Questions / Next Steps

- [x] Write Bellman equations for all 9 states (encoded in P_π, r_π)
- [x] Sketch policy iteration arc from uniform random → π*
- [ ] Pick discount factor γ and actually compute V numerically
- [ ] Cross-check with iterative policy evaluation
- [ ] Run policy iteration end-to-end (matrix solve + greedify, repeat)
- [ ] Run value iteration and compare
- [ ] Compare V_π (uniform random) vs V_* (optimal)

---

## Notation Reference

- `V_π(s)` — state-value function under policy π
- `V_*(s)` — optimal state-value function
- `Q_π(s, a)` — action-value function under π; `V_π(s) = Σ_a π(a|s) Q_π(s, a)`
- `π(a|s)` — policy (action distribution given state)
- `π*` — optimal policy
- `p(s', r | s, a)` — environment dynamics
- `P[s, a, s']` — transition probability `p(s' | s, a)`; policy-free model, shape `(S, A, S)`
- `R[s, a]` — expected immediate reward `E[r | s, a]`; policy-free model, shape `(S, A)`
- `P_π` — state-to-state transition matrix induced by π; `P_π = Σ_a π(a|s) P[s, a, s']`
- `r_π` — expected immediate reward vector under π; `r_π = Σ_a π(a|s) R[s, a]`
- `γ` — discount factor, `γ ∈ [0, 1]`
- `r` — reward on transition
