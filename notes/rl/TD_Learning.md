# TD Learning — V(s) Updates and Where They Show Up

TD(0) on `V(s)` is the bootstrapped, model-free way to do **policy evaluation**. Distinct from SARSA / Q-learning, which are bootstrapped *control* methods on `Q(s,a)`. See [[MDP_terminology]] for the broader algorithm map.

---

## The Update Rule

$$V(s) \leftarrow V(s) + \alpha \left[ r + \gamma V(s') - V(s) \right]$$

- `r + γV(s')` — the **TD target** (a one-step bootstrapped estimate of `G`)
- `r + γV(s') - V(s)` — the **TD error** `δ`
- `α` — step size

Sample `(s, a, r, s')` by following π. No model needed. The action `a` doesn't appear in the update because we're estimating `V^π`, not choosing actions.

### Why this is model-free

The MC approach to `V(s)` would sample full returns `G` and average. TD replaces the tail `γG_{t+1}` with `γV(s')` — the **current estimate** of the value at the next state. That's "bootstrapping": learn a guess from a guess. The randomness of `s'` is absorbed by sampling, same way it is for Q-learning.

---

## Two Equivalent Intuitions for the Update

Same equation, two costumes. Both worth keeping.

### 1. Error correction (prediction error)

- `V(s)` = old prediction of the return
- `r + γV(s')` = slightly better prediction (one real reward + bootstrapped guess for the rest)
- `δ = r + γV(s') - V(s)` = how wrong the old prediction was, judged by the new one

Nudge `V(s)` toward the new prediction by an `α` fraction of the error. This is literally SGD on `½δ²` — gradient w.r.t. `V(s)` is `-δ`.

**Why "slightly better"?** `r` is real; only the tail `γV(s')` is guessed. Replacing one layer of guess with one layer of reality is progress, even though `V(s')` is still wrong early on.

**Neuro connection:** `δ` is the **dopamine signal**. Schultz / Dayan / Montague (1997) showed midbrain dopamine neurons fire proportional to TD error — the reward prediction error hypothesis.

### 2. Alpha blending / EMA

$$V(s) \leftarrow (1-\alpha) V(s) + \alpha [r + \gamma V(s')]$$

Exponential moving average of TD targets at state `s`. Each visit, mix in the new target with weight `α`, keep `(1-α)` of the old estimate.

- `α = 1` → full overwrite, no memory
- `α = 0` → frozen
- small `α` → smooth, low variance, slow to track changes
- large `α` → reactive, noisier, tracks non-stationarity better

Makes the **bias-variance trade-off** obvious when tuning `α`.

### Which to use when

- **Error-correction view** → learning dynamics, gradient-descent derivations, neuroscience
- **EMA view** → statistical estimation, tuning `α`, reasoning about noise
- **Third frame:** TD is stochastic fixed-point iteration on the Bellman equation. `V^π` satisfies `V(s) = E[r + γV(s')]`; TD samples that expectation and damps toward the fixed point. EMA is *how* damping works; error-correction is *what* each sample contributes.

### Bias-variance flavor

The TD target `r + γV(s')` is:
- **Biased** — `V(s')` is wrong, especially early
- **Low variance** — one step of reality

The MC alternative (full return `G`) is **unbiased but high variance**. TD(λ) interpolates between the two.

---

## Step Size Scheduling

### Robbins-Monro conditions

For tabular convergence to the true `V^π`:

$$\sum_t \alpha_t = \infty \quad \text{and} \quad \sum_t \alpha_t^2 < \infty$$

- `Σα = ∞` → keep moving enough to *reach* the true value
- `Σα² < ∞` → step sizes shrink fast enough that noise variance sums to finite (don't jitter forever)

`α_t = 1/t` satisfies both. Constant α violates the second (perpetual jitter). `α_t = 1/t²` violates the first (stops moving too soon).

### Why decay → convergence

As `α → 0`:

$$V(s) \leftarrow (1-\alpha)V(s) + \alpha[\text{target}] \;\;\longrightarrow\;\; V(s) \leftarrow V(s)$$

Updates shrink → `V(s)` stops moving. The deeper mechanism is **variance averaging**: with constant α the effective window is ~`1/α` recent samples (perpetual jitter); with decaying α the window grows, averaging more samples, variance → 0.

### Standard tabular schedules

- `α_t = 1/t` — provably convergent, often too aggressive
- `α_t = 1/t^p`, `p ∈ (0.5, 1]` — more practical
- **Per-(s,a) counts:** `α(s,a) = 1/N(s,a)` — each pair decays on its own visit schedule. This is what Watkins & Dayan's 1992 Q-learning convergence proof requires (plus every `(s,a)` visited infinitely often).

### Deep RL — usually constant

In DQN / PPO / SAC, `α` is the optimizer lr on neural net params, and practice diverges from tabular theory:

- **Constant lr** is the default (DQN `2.5e-4` for Atari, SAC `3e-4`)
- **Linear decay to zero** common in PPO (original paper)
- **Cosine schedules** borrowed from supervised, increasingly common
- **Adam/RMSprop** do per-parameter adaptive scaling on top, partially obviating manual decay

Constant lr works because deep RL is **non-stationary**: policy changes → data distribution changes → target distribution changes. Decaying to zero assumes convergence to a fixed target, which isn't really true.

### The non-stationarity tension

Robbins-Monro assumes a stationary target. RL violates that:

- On-policy → policy changes, value function changes
- Bootstrapping → target `r + γV(s')` shifts as `V` updates
- Function approximation → every gradient step changes `V` everywhere

Strict α decay can hurt: lose the ability to track a moving target. Deep RL keeps α constant and uses **target networks**, trust regions, and replay buffers to stabilize instead.

### Practical heuristics

| Setting | Schedule |
|---|---|
| Tabular, stationary env | Decay α (Robbins-Monro) |
| Tabular, non-stationary env | Small constant α (~0.1), accept asymptotic noise |
| Deep RL | Constant lr + Adam, optionally linear decay |
| **Drifting environment (e.g. qubit drift)** | **Constant α — you want a tracker, not an estimator** |

The right question isn't "should α decay?" — it's "is my target stationary?" Stationary → decay for precision. Non-stationary → constant for tracking.

---

## Common Misconception — TD Does NOT Need the Model

TD(0) on `V(s)` is **model-free**. The reason to switch to `Q(s,a)` is not "we lost the model" — it's that **acting greedily from V requires the model**:

$$a^* = \arg\max_a \mathbb{E}[r + \gamma V(s') \mid s, a] = \arg\max_a \sum_{s', r} p(s', r \mid s, a) \, [r + \gamma V(s')]$$

That sum is the model. With `Q`, greedy action selection is just `argmax_a Q(s, a)` — no model, because `Q` has the one-step expectation baked in. See the `r(s,a)` vs `Q(s,a)` split in [[MDP_Reward_Functions]].

**Summary:**

| Task | V(s) + TD works? | Why |
|---|---|---|
| Policy evaluation (fixed π) | ✅ | No action selection needed |
| Control (find good π) | ❌ without model | Greedy from V needs `p(s',r\|s,a)` |
| Control, model-free | Use Q | `argmax_a Q(s,a)` model-free |

---

## Where V-based TD Actually Shows Up

Pure value-based control uses Q (DQN, etc.) and skips V. But V-TD is everywhere as a **component** of larger algorithms:

- **Policy evaluation** — textbook use; estimate `V^π` for a fixed π.
- **Actor-critic** — the critic learns `V(s)` via TD; the actor uses TD error `δ` as the policy-gradient signal. A2C, A3C, PPO, SAC all do this.
- **Advantage estimation (GAE)** — `A(s,a) ≈ Σ (γλ)^k δ_{t+k}`. The whole construction is built from TD errors.
- **TD(λ)** — eligibility traces blending TD and MC.
- **Distributional RL** — C51, QR-DQN: TD updates on return *distributions* rather than expectations.

**Pattern:** when you need a value estimate *as input to something else*, use V-TD. When the value estimate *is* the decision rule, use Q.

---

## Terminology Caveat

"TD learning" is used two ways:

- **Narrow:** `V(s)` bootstrap update only.
- **Broad:** the whole family of bootstrapped value updates, including SARSA and Q-learning.

When someone says "TD methods" without qualification, context decides. Sutton & Barto Ch. 6 uses the broad sense.

---

## See also

- [[MDP_terminology]] — algorithm branching diagram (MC vs TD, on-policy vs off-policy)
- [[MDP_Reward_Functions]] — why `r(s,a)` ≠ `Q(s,a)`, the Bellman link, V/Q/G distinctions
- [[RL_Calibration_Strategies]] — where these algorithms sit in the calibration strategy ladder
