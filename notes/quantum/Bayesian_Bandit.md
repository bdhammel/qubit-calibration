# Bayesian Multi-Armed Bandit for X-Gate Calibration

Parent: [[RL_Calibration_Strategies]]

The simplest RL-adjacent framing for calibration: treat each "shot" of measurements as a pull of an arm, and use Bayesian updates to narrow in on the control parameter that drives the qubit to |1⟩. Not true RL — no state transitions — but a useful starting point because the machinery (posterior updates, acquisition, shot-noise handling) carries directly to the richer formulations.

---

## Quick Intuition

A multi-armed bandit gives you a set of actions with unknown rewards. You want to find the best one with minimum pulls, trading **exploration** (probe uncertain arms) against **exploitation** (pull the current best).

The **Bayesian** version replaces point estimates with a **posterior distribution** over the unknown. Each observation updates the posterior via Bayes' rule:

$$P(\theta \mid \text{data}) \propto P(\text{data} \mid \theta) \cdot P(\theta)$$

The posterior gives you calibrated uncertainty — not just "θ=π looks good" but "θ=π, and I'm confident enough to stop probing."

---

## Warmup: 1D Bandit Over θ (Fixed-Duration Pulse)

**Setup:** Apply `rx(θ)` to |0⟩, measure in the computational basis. θ is the only free parameter. Goal: find θ that maximizes P(|1⟩).

```python
qc = QuantumCircuit(1, 1)
qc.rx(theta, 0)
qc.measure(0, 0)
```

### The forward model

Define the forward model as a black-box function:

```python
def f(theta: float) -> float:
    """Forward model: rotation angle -> P(|1>).

    Can be realized as an analytic expression, a simulator run,
    or a learned surrogate. The Bayesian machinery doesn't care which.
    """
    ...
```

`f(θ)` takes a control parameter and returns the expected measurement probability P(|1⟩). The Bayesian update below works regardless of what's inside. In practice `f` is one of:

- **Analytic expression** — when you've done the Hamiltonian algebra (rare; today's case)
- **Simulator** — Aer (with or without a noise model) run at each θ you want to evaluate
- **Learned surrogate** — NN or GP trained on hardware data, called as a pure function

For this toy problem we happen to have the analytic form:

$$f(\theta) = \sin^2(\theta/2)$$

This is a lucky case. For any realistic calibration problem (detuning, noise, crosstalk, leakage) you *don't* have a closed form and must use a simulator or surrogate as `f`. Keep this abstraction in mind when reading the code — anywhere you see a specific formula for `f`, mentally replace it with "whatever `f` happens to be."

### The update

With `k` ones out of `N` shots at some θ:

$$P(k \mid N, \theta) = \binom{N}{k} f(\theta)^k \left(1 - f(\theta)\right)^{N-k}$$

Posterior update on a grid of candidate θs:

```python
from scipy.stats import binom

thetas = np.linspace(0, 2*np.pi, 1000)       # grid of candidate thetas
prior = np.ones_like(thetas) / len(thetas)   # uniform on [0, 2π]

# Run shots at the θ chosen by the acquisition rule
k = counts.get("1", 0)                        # raw count — keep this
N = shots_per_action

p_grid = np.array([f(t) for t in thetas])    # forward model on grid (black box)
likelihood = binom.pmf(k, N, p_grid)

posterior = likelihood * prior
posterior /= posterior.sum()
```

Note that `f` is called once per grid point. When `f` is analytic this is free; when `f` is a simulator call, this is the expensive loop and you may want to vectorize, cache, or reduce the grid resolution once the posterior localizes.

### Prior choice

- **Uniform on [0, 2π]** — genuinely uninformative, what you want when you truly don't know
- **Normal(π, π/2)** — if you have weak prior belief it's near π
- **`Normal(0, 100)` is wrong** — σ=100 radians is nonsense on a bounded interval. A Gaussian's "infinite-variance = uninformative" intuition breaks for periodic/bounded parameters

### Why the posterior is multimodal

Even in this trivial case, the likelihood `sin²(θ/2)` is symmetric around π on [0, 2π]. After partial data, the posterior has two peaks until enough shots break the symmetry. A Gaussian posterior over θ cannot represent this — use a grid.

---

## The Real Problem: Joint Bandit Over (Ω, t)

In real calibration you don't control θ directly — you control **pulse amplitude A (which sets Rabi frequency Ω)** and **pulse duration t**. The qubit's rotation angle is:

$$\theta = \Omega \cdot t$$

where Ω is a **latent** parameter — set by the drive amplitude A and the qubit-drive coupling, but its precise value depends on hardware details and drifts with temperature, flux noise, and charge noise. You must *infer* Ω, not specify it. The forward model is now a 2-argument black box:

```python
def f(Omega: float, t: float) -> float:
    """Forward model: Rabi frequency and pulse duration -> P(|1>)."""
    ...
```

Again, the analytic form happens to be:

$$f(\Omega, t) = \sin^2(\Omega t / 2)$$

but in practice `f` will be a simulator or surrogate. The structure of the inference problem — in particular the Ω·t covariance below — is a property of the physical system, not of the analytic form.

**Arms are now 2D:** each action is a pair (A, t) — with A mapping to Ω through the drive line. Strictly speaking this is no longer a "bandit" in the classical sense (discrete finite arms) — it's Bayesian optimization over a 2D continuous action space. The `bandit` label survives by analogy: same explore/exploit logic, same Bayesian machinery, just a continuous action space. The goal shifts: instead of finding the right θ, you infer the latent Ω, then compute $t_\pi = \pi/\Omega$ yourself.

### The covariance problem

Here's the subtlety that makes this a real problem: **Ω and t enter the likelihood only through their product.** For the sin² case this is visible in the closed form:

$$f(\Omega, t) = \sin^2(\Omega t / 2) = \sin^2(\theta/2) \quad \text{with} \quad \theta = \Omega t$$

Even when you don't have the closed form, this structural property — that `f(Ω, t)` depends only on Ω·t on resonance — follows from the physics of a driven two-level system. A simulator-based `f` will exhibit the same degeneracy.

If you only ever measure at one value of t, then for any observed outcome there's a whole **ridge of (Ω, t) pairs** that would explain it equally well — the level set of `f(Ω, t)` in (Ω, t) space is a **hyperbola** $\Omega \cdot t = \text{const}$. In `log` space the ridge is linear with slope −1 (perfect anti-correlation between log Ω and log t). Your posterior becomes a narrow banana along that ridge, not a point.

This is a real degeneracy, not a numerical artifact. You cannot break it with more shots at the same t. You must vary t.

### Breaking the degeneracy

- **Measure at multiple t values.** Two different durations give you two ridges in (Ω, t) space; they intersect at the true Ω. This is why Rabi calibration in practice sweeps t — not to "see the oscillation," but to break the Ω/t covariance.
- **Informative prior on Ω.** If you know Ω ≈ 100 kHz ± 10% from hardware specs, the prior kills most of the ridge immediately. You only have ambiguity in a narrow Ω window.
- **Aliasing warning.** Because sin² is periodic, the ridge repeats: $\Omega t = \pi, 3\pi, 5\pi, \ldots$ all give the same outcome. You need either a tight prior or a well-chosen set of t values to disambiguate.

### Representing the joint posterior

Options, ordered by sophistication:

- **2D grid over (Ω, t_probe)** — for learning, trivially handles the banana. Exact.
- **Particle filter / SMC** — scales to more parameters, naturally handles multimodality and curved ridges
- **Gaussian on (log Ω, log t)** — the ridge is linear in log-space; a correlated Gaussian can approximate it locally. Useful once you've localized
- **MCMC** — for richer models with more latents (T₁, T₂, miscalibration offsets)

### What you actually want from the joint posterior

You don't care about Ω or t individually — you want $t_\pi$. That's a **derived quantity**. Formally:

$$
P(t_\pi \mid \text{data}) = \int P(\Omega \mid \text{data}) \cdot \delta(t_\pi - \pi/\Omega) \, d\Omega
$$

In practice: marginalize the posterior down to Ω (integrate out the t you chose to probe at), then push through the transform $t_\pi = \pi/\Omega$. The banana in (Ω, t_probe) space collapses to a tight distribution on $t_\pi$ once you have data at two or more t values.

---

## Acquisition: How to Pick the Next (A, t)

Given a current posterior, what action probes it most informatively?

| Strategy                         | How it works                                                          | Tradeoff                               |
| -------------------------------- | --------------------------------------------------------------------- | -------------------------------------- |
| **Thompson Sampling**            | Sample Ω from posterior, pick t that would be t_π for that sample     | Simple, works well in practice         |
| **Expected Improvement**         | Pick (A, t) that maximizes expected posterior-variance reduction      | More principled, more compute per step |
| **Maximum Entropy**              | Pick (A, t) where posterior predictive P(\|1⟩) is closest to 0.5      | Maximizes information per shot         |
| **UCB (Upper Confidence Bound)** | Pick arm with highest upper credible bound on reward                  | Conservative, robust to outliers       |

**Max-entropy is the natural fit for Rabi calibration.** At P(|1⟩) ≈ 0.5 you're on the steepest part of the sin² curve — each shot gives maximum information about Ω. At P ≈ 0 or 1 you're on a plateau and learn almost nothing.

### Caveat: Thompson Sampling Inherits the Prior's Shape

TS is only as expressive as its posterior representation. If the true landscape is multimodal but your posterior family is unimodal, TS commits to one mode and never explores the other — confidently wrong.

**Where this bites in calibration:**
- The `sin²(Ωt/2)` likelihood is genuinely multimodal (periodic aliasing). A Gaussian posterior over Ω misses the aliased modes.
- Bayesian NN posteriors (variational Gaussian, MC dropout) collapse multimodal weight distributions by construction.

**Fixes, ordered by complexity:**
- **Grid posterior** — exact, fine in 1D/2D
- **Particle filter / SMC** — weighted samples, naturally multimodal
- **Gaussian mixture posterior** — each component tracks a mode
- **MCMC** — full posterior, no shape assumption
- **Ensemble TS** — multiple independent models, sample one per step; ensemble disagreement proxies multimodality

**The deeper point:** no Bayesian method escapes its prior. TS, BayesOpt with GPs, Bayesian NNs — all can only represent what their posterior family allows. GPs with RBF kernels handle multimodal reward *functions* fine (the function can have multiple peaks), but the marginal posterior over function values at a single point is still Gaussian. Multimodality lives in function space, not in the pointwise marginal.

---

## Shot Noise Is in the Likelihood, Not the Observation

When you run `shots=N` and get `k` ones back, feed **both `k` and `N`** into the update — not the ratio `obs = k/N`. The ratio is a lossy summary.

**The estimator `p̂ = k/N` has variance `p(1−p)/N`** — this is shot noise. At N=100, true p=0.5, σ ≈ 0.05. This variance must enter the posterior *somehow*.

### ✅ Right: Binomial likelihood on raw counts

```python
from scipy.stats import binom

k = counts.get("1", 0)
N = shots_per_action

p_grid = np.array([f(t) for t in thetas])   # forward model on grid (black box)
likelihood = binom.pmf(k, N, p_grid)         # shot noise is baked in

posterior = likelihood * prior
posterior /= posterior.sum()
```

The Binomial pmf encodes shot-noise uncertainty automatically. Small N → broad likelihood → loose update. Large N → sharp likelihood → tight update.

### ❌ Wrong: Gaussian approximation with hand-computed σ

```python
obs = k / N
sigma = np.sqrt(obs * (1 - obs) / N)
likelihood = norm.pdf(obs, loc=np.array([f(t) for t in thetas]), scale=sigma)
```

Throws away information (collapses N Bernoulli trials into one scalar + error bar) and approximates a Binomial with a Gaussian unnecessarily.

### When Gaussian is appropriate

- **N is large** (>1000) and you want analytical tractability — Binomial → Normal by CLT
- **Forward model is itself stochastic** (simulator with randomness on top of shot noise) — propagate both variance sources
- **Reporting error bars on `p̂`** — σ matters for display, not for the update

### Practical: keep k and N separately

Your env probably emits `reward = k/N` for RL logging. That's fine for display, but store `k` and `N` too — the Bayesian update needs them both:

```python
counts = result[0].data["c"].get_counts()
k = counts.get("1", 0)
N = shots_per_action
reward = k / N                             # for the RL loop
# k, N used for posterior update
```

---

## Pitfalls

A dump of mistakes that come up when coding this from scratch.

### Arm-selection pitfalls

- **Weighted-mean-of-arms** (`Σ θ·reward / Σ reward`) is only valid when the reward landscape is unimodal, symmetric, non-negative, and uniformly sampled. It's a method-of-moments estimator for a symmetric peak — not a general bandit rule. Works by luck on the noise-free X-gate (sin²(θ/2) is symmetric around π). Breaks on any realistic landscape with side lobes, asymmetries, or aliasing. Use only as a local refinement step after a global method has localized to a single basin.
- **Sampling exploration in reward space instead of arm space** — `np.random.normal(mean(rewards), std(rewards))` proposes a reward value, not an arm. Exploration must propose a new θ.
- **Exploit returning mean reward instead of argmax arm** — exploit should return `argmax_θ E[reward(θ)]`, not the scalar mean of rewards.
- **Dict-keyed-on-float** for continuous θ — fragile and meaningless if θ is truly continuous. Discretize to a grid or move to a GP.

### Framing pitfalls

- **Epsilon-greedy over continuous θ is really BayesOpt in disguise.** True MAB is finite discrete arms. For continuous θ, use GP + acquisition function, or a continuum-armed bandit formulation.
- **Optimizing θ when you should be inferring Ω.** If you treat each (A, t) pair as an independent arm, you lose the structure `θ = Ω·t`. The parametric model is worth a lot.

### Prior pitfalls

- **Wide Gaussian prior on a bounded parameter** (e.g. `Normal(0, 100)` on θ ∈ [0, 2π]) is not uninformative — it's absurd. Use Uniform on the bounded interval.
- **Tight Gaussian prior around the wrong mode.** If your prior mean is far from the truth and σ is tight, the posterior concentrates on the wrong ridge and never explores.

---

## Limitations of the Bandit Framing

- **No state transitions.** Each step is independent. The posterior doesn't model drift in Ω over time. As ω_qubit or Ω drift, the posterior goes stale. Handle by adding a forgetting factor, sliding window, or Kalman-style dynamics — at which point you've moved to Strategy 2 in [[RL_Calibration_Strategies]].
- **Not true RL.** No temporal credit assignment, no MDP. If your actions have delayed consequences (e.g. a pulse now affects the next pulse's environment), bandit assumptions break.
- **Stationary reward assumption.** Standard bandits assume the reward distribution for each arm is fixed. Real qubits drift on minute-to-hour timescales.

---

## Related Notes
- [[RL_Calibration_Strategies]]
- [[X_Gate]]
- [[Gates]]
- [[RabiCalibrationEnv]]
- [[Shot Noise vs Systematic Noise]]
