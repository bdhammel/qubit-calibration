# Gates

General concepts that apply to all single-qubit gates.

## Related Notes
- [[X_Gate]]

---

## Parameter Taxonomy

Three categories — critical to keep distinct across all gate calibration work:

| Category | Definition | Examples |
|---|---|---|
| **Controls** | What you directly set on the instrument | ω_drive, amplitude A, pulse duration t |
| **Latents** | Hidden device properties — inferred from observables | Ω, ω_qubit, detuning Δ |
| **Observables** | What you can directly read out | Measurement outcome (0 or 1), P(|1⟩) |

You **set** controls → **run** the experiment → **measure** observables → **infer** latents.

The full set of latent parameters describing a qubit is called the **device model** or **Hamiltonian model**. Calibration = keeping your inferred device model accurate as it drifts over time.

---

## Functional Relationships (with noise)

These relationships hold for any single-qubit gate driven by a pulse:

### Clean model:
```python
# Latents — inferred from experiment
Ω = μ · A / ℏ                    # Rabi freq: qubit dipole moment × drive amplitude
ω_qubit = ω_qubit_0 + δ(env)    # Transition freq: fixed by qubit, drifts with environment
Δ = ω_drive - ω_qubit            # Detuning: how far off-resonance you are

# Derived target
t_π = π / Ω                      # Correct pulse duration for a π rotation (X-gate)

# Observable
P(|1⟩) = h(Ω, t, Δ)             # Probability of measuring |1⟩
```

### Realistic noisy model:
```python
Ω_est         = Ω_true(qubit, A) + ε_shot        # noisy estimate of Rabi freq
ω_qubit(τ)    = ω_qubit_0 + drift(τ)             # slow drift over elapsed time τ
P_measured    = P_true(Ω, t, Δ) + ε_readout      # readout noise per shot
outcome       ~ Bernoulli(P_measured)             # single binary draw per measurement
```

Note: `τ` = elapsed time (minutes/hours); `t` = pulse duration (ns/µs) — distinct variables.

### Two noise regimes:

| Type | Character | Source | Averages away? |
|---|---|---|---|
| **Shot noise** | Stochastic, per-measurement | Quantum measurement is probabilistic | ✅ Yes — more shots |
| **Parameter drift** | Slow, systematic | Flux noise, temperature, TLS defects | ❌ No — must recalibrate |

---

## Gate Hierarchy — Decomposition into Physical Pulses

The physical primitives are **Rx(θ)** and **Rz(θ)**. All standard single-qubit gates decompose into these.

On superconducting hardware, **Rz is free** — implemented as a software phase update in the control electronics (virtual Z gate). Only Rx requires a real pulse.

| Gate | Decomposition | Physical pulses |
|---|---|---|
| X | Rx(π) | 1 |
| Y | Rz(π) · Rx(π) | 1 |
| Z | Rz(π) | 0 |
| H | Rz(π/2) · Rx(π/2) · Rz(π/2) | 1 |
| S | Rz(π/2) | 0 |
| T | Rz(π/4) | 0 |

**Calibrating Rx(π) — the X-gate — is the foundation of all single-qubit gate calibration.** Every gate that requires a physical pulse ultimately depends on it.
