# Bayesian Multi-Armed Bandit for X-Gate Calibration

Parent: [[RL_Calibration_Strategies]]

---

## How a Bayesian Bandit Works

A multi-armed bandit is the simplest RL framing: you have a set of actions ("arms") to choose from, each with an unknown reward distribution. Your goal is to find the best arm as efficiently as possible — balancing **exploration** (trying uncertain arms to learn) against **exploitation** (pulling the arm you think is best).

The **Bayesian** version maintains a **posterior distribution** over each arm's reward rather than just a point estimate. After each observation you update the posterior via Bayes rule. This gives you a principled measure of uncertainty — not just "arm 3 has the highest mean" but "arm 3 has the highest mean *and* I'm confident enough to act on it."

The core loop:
```
1. Prior:    p(Ω)              — your initial belief about the Rabi frequency
2. Act:      choose pulse (A, t) — pick the arm (pulse params) to probe
3. Observe:  outcome ~ Bernoulli(P(|1⟩))  — measure the qubit
4. Update:   p(Ω | outcome) ∝ p(outcome | Ω) · p(Ω)  — Bayes rule
5. Repeat
```

---

## Mapping to X-Gate Calibration

The "arms" are discrete pulse parameter settings (A, t). The hidden reward distribution is determined by the latent Ω.

| Bandit concept      | X-gate calibration equivalent                          |
| ------------------- | ------------------------------------------------------ |
| Arm                 | Pulse parameter setting (A, t)                         |
| Reward              | P(1⟩) — qubit response to that pulse                   |
| Hidden reward param | Ω — the latent Rabi frequency                          |
| Prior               | p(Ω) — initial belief, e.g. Gaussian around expected Ω |
| Posterior           | p(Ω \| outcomes) — updated belief after measurements   |
| Goal                | Find t_π = π/Ω accurately with minimum shots           |

---

## Why Bayesian Over Simple Averaging

A naive approach sweeps pulse durations uniformly and fits a sinusoid. This wastes shots on uninformative regions. The Bayesian bandit:

- Focuses shots where uncertainty about Ω is highest
- Stops early once posterior is tight enough
- Naturally handles shot noise — binary outcomes are just Bernoulli likelihoods
- Gives you a calibrated uncertainty estimate, not just a point estimate of t_π

---

## The Likelihood Function

For a pulse with parameters (A, t) on resonance (Δ=0), the expected measurement probability is:

```python
P(|1⟩ | Ω, t) = sin²(Ω · t / 2)
```

Each shot is a Bernoulli draw from this probability. The likelihood of observing `k` ones from `n` shots is:

```python
L(Ω | k, n, t) = Binomial(k | n, sin²(Ω · t / 2))
```

This is what you use to update your posterior over Ω after each experiment.

---

## Acquisition Strategies (How to Pick the Next Arm)

| Strategy                         | How it works                                                          | Tradeoff                               |
| -------------------------------- | --------------------------------------------------------------------- | -------------------------------------- |
| **Thompson Sampling**            | Sample Ω from posterior, pick t that would be t_π for that sample     | Simple, works well in practice         |
| **Expected Improvement**         | Pick t that maximizes expected reduction in posterior variance over Ω | More principled, slightly more complex |
| **Maximum Entropy**              | Pick t where posterior predictive P(1⟩) is closest to 0.5             | Maximizes information per shot         |
| **UCB (Upper Confidence Bound)** | Pick arm with highest upper credible bound on reward                  | Conservative, good for noisy envs      |

**Maximum entropy / uncertainty sampling is the natural fit here** — a pulse at t where P(|1⟩) ≈ 0.5 gives you maximum information about Ω per shot (steepest gradient of the sin² curve).

---

## Limitations

- **No state transitions** — each step is treated as independent. The posterior doesn't model *drift* in Ω over time. As ω_qubit or Ω drift, the posterior goes stale.
- **Not true RL** — no temporal credit assignment, no Markov decision process
- **Single parameter** — standard bandit assumes stationary reward. Extending to track drift requires adding a forgetting factor or sliding window (moves toward Strategy 2 in [[RL_Calibration_Strategies]])

---

## Implementation Sketch

```python
import numpy as np
from scipy.stats import norm

# Prior over Omega (rad/s)
mu_Omega = 2 * np.pi * 100e3      # prior mean — e.g. 100 kHz for trapped ion
sigma_Omega = 2 * np.pi * 10e3    # prior std

# Acquisition: find t that puts P(|1>) near 0.5 given current posterior mean
# P(|1>) = sin^2(Omega * t / 2) = 0.5  =>  Omega * t = pi/2
t_probe = (np.pi / 2) / mu_Omega

# After observing k ones from n shots at t_probe:
# Update posterior over Omega via grid approximation or MCMC
```

For a clean implementation: use a **grid over Ω** with normalized likelihoods, or a **Gaussian approximation** updated analytically.

---

## Related Notes
- [[RL_Calibration_Strategies]]
- [[X_Gate]]
- [[RabiCalibrationEnv]]
- [[Shot Noise vs Systematic Noise]]
