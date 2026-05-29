# Bayesian Bandit — Beta-Bernoulli Posterior Derivation

## Setup

For a single arm of a multi-armed bandit with binary reward:

- **Parameter** θ = p = true success probability of the arm (unknown)
- **Observation** x ∈ {0, 1} — the binary reward from pulling the arm
- **Likelihood** P(x | p) = Bernoulli → `p^x (1-p)^(1-x)`
- **Prior** P(p) = Beta(α, β) → `(1 / B(α,β)) · p^(α-1) (1-p)^(β-1)`

Note: likelihood ≠ reward. The reward is the observation x. The likelihood is the probability of that observation given the parameter.

## Bayes' rule

$$P(\theta | x) = \frac{P(x | \theta) P(\theta)}{P(x)}$$

The denominator P(x) is constant in θ, so:

$$P(\theta | x) \propto P(x | \theta) P(\theta)$$

## Derivation (single sample)

Multiply likelihood × prior (dropping constants in p):

```
P(p | x) ∝ p^(α-1) (1-p)^(β-1)  ·  p^x (1-p)^(1-x)
        = p^((α + x) - 1)  ·  (1-p)^((β + 1 - x) - 1)
```

This is the kernel of a Beta distribution with:

- **α' = α + x**
- **β' = β + (1 - x)**

The normalizing constant must be `1 / B(α', β')` because the posterior integrates to 1 — no need to compute P(x) explicitly. That's conjugacy: the functional form survives, only the exponents change.

## Extension to multiple samples

For N independent pulls with observations x₁, ..., x_N, the likelihood is a product (i.i.d. assumption):

$$P(x_1, ..., x_N \mid p) = \prod_{i=1}^{N} p^{x_i}(1-p)^{1-x_i}$$

Collect exponents. Let S = Σxᵢ (total successes) and F = N − S (total failures):

$$= p^S (1-p)^F$$

This is the **Binomial likelihood kernel** (the combinatorial coefficient is constant in p and drops out).

Posterior:

```
P(p | data) ∝ p^(α-1) (1-p)^(β-1)  ·  p^S (1-p)^F
           = p^((α + S) - 1) (1-p)^((β + F) - 1)
```

So:
- **α' = α + S**
- **β' = β + F**

The single-sample update is just the N=1 case.

### Sequential = batch updating

Because the posterior after observation x₁ becomes the prior for x₂, updating one-at-a-time gives the same result as a single batch update:

```
Beta(α, β) --x₁--> Beta(α+x₁, β+1-x₁) --x₂--> Beta(α+x₁+x₂, β+2-x₁-x₂) ...
```

Practical consequence: a bandit only needs to keep two running counters per arm (successes, failures). No history storage required.

## α and β — pseudo-counts

- α − 1 = imagined prior "successes"
- β − 1 = imagined prior "failures"
- Mean of Beta(α, β) = α / (α + β)
- Larger α + β → more confident (tighter) prior

Common choices:
- Beta(1, 1) = uniform on [0, 1] — "I know nothing"
- Beta(2, 2) = weak prior centered at 0.5
- Beta(10, 10) = stronger prior, still centered at 0.5 but narrower

## Update rule

Per observation x ∈ {0, 1}:

- α' = α + x (increment on success)
- β' = β + (1 − x) (increment on failure)

After N pulls with S successes and F failures:

- Posterior = Beta(α + S, β + F)
- Posterior mean = (α + S) / (α + β + N)

α literally counts successes, β literally counts failures — just tallying on top of prior pseudo-counts. This is why Thompson sampling is computationally cheap.

## Open threads

- Why Beta is *the* conjugate prior for Bernoulli (mechanics of conjugacy)
- Thompson sampling: sample p̂ ~ Beta(α, β) per arm, pull argmax
- Gaussian conjugate prior for continuous rewards → relevant to Bayesian optimization for qubit tuning
