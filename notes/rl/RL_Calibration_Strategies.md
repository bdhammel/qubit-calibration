# RL Calibration Strategies

Parent: [[Gates]] | [[X_Gate]]

Framing X-gate calibration as a reinforcement learning problem, and the strategies available ordered by complexity.

---

## Problem Framing

| RL Component | X-Gate Calibration Equivalent |
|---|---|
| State | Current estimate of (Ω, ω_qubit) + recent measurement history |
| Action | Next pulse parameters (A, t) to probe |
| Reward | Gate accuracy — how close P(|1⟩) is to 1.0 after applying pulse |
| Challenge | Stochastic reward (shot noise) + non-stationary environment (drift) |

---

## Strategy 1 — Bayesian Bandit

The simplest framing. No state transitions — each step is treated as independent.

- Maintain a posterior over Ω
- Choose (A, t) that maximizes information gain (expected improvement)
- Update posterior from binary outcomes via Bayes rule

**Fits RabiCalibrationEnv:** ✅ Already close to this  
**Handles drift:** ❌ Posterior goes stale as ω_qubit drifts  
**Note:** Not true RL — no sequential state, no temporal credit assignment  
**Deep dive:** [[Bayesian_Bandit]]

---

## Strategy 2 — Model-Based RL with Explicit State Tracking

Treat latents (Ω, ω_qubit) as a hidden state that evolves over time.

- **State:** posterior distribution over (Ω, ω_qubit) — Gaussian or particle filter
- **Action:** next pulse parameters (A, t)
- **Transition model:** Ω and ω_qubit drift according to known noise model
- **Policy:** choose actions that keep posterior uncertainty low

Closely related to active learning and Kalman filter approaches. LLNL MCMC background maps directly here.

**Fits RabiCalibrationEnv:** ✅ Natural extension  
**Handles drift:** ✅ Explicitly models it  
**Suggested starting point** given Bayesian background.

---

## Strategy 3 — Policy Gradient (Model-Free)

Learn a policy π(A, t | history) directly without an explicit device model.

- Feed measurement history as input to a neural network policy
- Reward = gate fidelity after N shots
- Train with PPO or REINFORCE

**Fits RabiCalibrationEnv:** ✅ With simulator  
**Handles drift:** ⚠️ Only if trained on drifting environments  
**Cons:** Sample-inefficient; expensive on real hardware; needs simulator for training  
**Note:** Active research area — Google and IBM have published on this.

---

## Strategy 4 — Recurrent Policy (LSTM/RNN)

Extension of Strategy 3. Use an RNN/LSTM as the policy network.

- Hidden state of RNN tracks drift implicitly — no explicit Bayesian model needed
- Policy learns to recalibrate on the fly as ω_qubit drifts
- Natural fit for non-stationary environments (drift(τ))

**Fits RabiCalibrationEnv:** ✅ With simulator  
**Handles drift:** ✅ Implicitly via recurrent state  
**Most relevant to production calibration** — continuous drift handling without explicit model.

---

## Strategy 5 — Meta-RL

Train across many qubit instances with different (Ω, ω_qubit) values.

- Policy learns a general calibration strategy, not parameters of a specific qubit
- At deployment: fast adaptation to new qubit via few-shot fine-tuning
- Relevant for multi-qubit chips where each qubit has slightly different parameters
- Standard algorithms: MAML, RL²

**Fits RabiCalibrationEnv:** ⚠️ Needs multi-qubit data  
**Handles drift:** ✅ Via fast adaptation  

---

## Comparison

| Strategy                   | Complexity | Fits RabiCalibrationEnv | Handles drift |
| -------------------------- | ---------- | ----------------------- | ------------- |
| Bayesian bandit            | Low        | ✅ Already close         | ❌             |
| Model-based state tracking | Medium     | ✅ Natural extension     | ✅             |
| Policy gradient            | High       | ✅ With simulator        | ⚠️            |
| Recurrent policy           | High       | ✅ With simulator        | ✅             |
| Meta-RL                    | Very high  | ⚠️ Needs multi-qubit    | ✅             |

**Suggested path:** Start with Bayesian Bandit ([[Bayesian_Bandit]]), then extend to Strategy 2 (model-based posterior over Ω) once the bandit is running.

---

## Noise Considerations per Strategy

- **Shot noise** → stochastic reward signal — all strategies must handle this
- **Parameter drift** → non-stationary environment — only Strategies 2, 4, 5 handle this natively
- See [[Shot Noise vs Systematic Noise]] for noise model details

---

## Related Notes
- [[Bayesian_Bandit]]
- [[X_Gate]]
- [[Gates]]
- [[RabiCalibrationEnv]]
- [[Shot Noise vs Systematic Noise]]
