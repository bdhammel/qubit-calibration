# DRAG Calibration

**DRAG = Derivative Removal by Adiabatic Gate.** Pulse-shaping technique to suppress leakage to $|2\rangle$ during fast single-qubit gates on transmons (and other weakly anharmonic qubits).

---

## The problem DRAG solves

Transmons are **not** true two-level systems — they're weakly anharmonic oscillators. The $|1\rangle \leftrightarrow |2\rangle$ transition sits at $\omega_{01} - \alpha$, where $\alpha$ is the anharmonicity:

- Typical transmon: $\alpha/2\pi \approx 200\text{–}300$ MHz (negative anharmonicity)
- $|2\rangle$ is only ~one anharmonicity below $|1\rangle$ in frequency space

A finite-duration pulse has finite bandwidth (time-energy uncertainty, $\Delta\omega \sim 1/\Delta t$). When pulse bandwidth approaches $\alpha$, the drive spectrum overlaps the $|1\rangle \leftrightarrow |2\rangle$ transition → **leakage**.

### Bandwidth vs anharmonicity (rough numbers)

| Pulse duration | Bandwidth | Fraction of α ≈ 200 MHz |
|---|---|---|
| 20 ns Gaussian | ~50 MHz | 25% — non-trivial leakage |
| 10 ns | ~100 MHz | 50% — significant |
| 5 ns | ~200 MHz | ~100% — sitting on the leakage transition |

Faster gate = wider spectrum = more leakage. DRAG buys back gate speed.

---

## The DRAG trick

Drive with two quadratures (see [[IQ_Pulses_and_Rotating_Frame]] for what I/Q are):

$$I(t) = \Omega(t), \quad Q(t) = \beta \cdot \frac{\dot{\Omega}(t)}{\alpha}$$

- I channel: normal pulse envelope (e.g. Gaussian)
- Q channel: scaled **time derivative** of the I envelope
- $\beta$ = the DRAG coefficient (the thing you calibrate)

**Why the derivative on Q:**
- An I-only pulse leaks to $|2\rangle$; the leakage error rotates the Bloch vector along **Y** (the off-resonant coupling picks up a 90° phase from detuning by $\alpha$)
- Q channel → Y-axis rotation in rotating frame
- Derivative shape provides exactly the right time-dependence to destructively interfere with the leakage transition at every instant
- Also corrects an AC Stark phase shift caused by the off-resonant $|2\rangle$ level

The $|0\rangle \leftrightarrow |1\rangle$ rotation is unaffected because the derivative integrates to zero over the pulse.

---

## What you actually calibrate

**β** — the ratio of Q amplitude to I amplitude (single scalar per qubit, sometimes per gate).

Classic experiment: **alternating gate sequences** that are sensitive to phase errors which depend on $\beta$:

$$S_1: (X_\pi, Y_{\pi/2}), \quad S_2: (Y_\pi, X_{\pi/2})$$

- For correct $\beta$: both sequences give the same final population
- Wrong $\beta$: phase errors accumulate differently → populations diverge
- Sweep $\beta$, find the value where $P_{S_1}(|1\rangle) = P_{S_2}(|1\rangle)$
- Equivalent variants exist (repeated $X_\pi X_\pi \ldots$ sequences, etc.)

---

## Position in the single-qubit calibration stack

1. **Spectroscopy** → $\omega_{01}$ ([[X_Gate]])
2. **Rabi** → $\Omega$, $t_\pi$ ([[X_Gate]])
3. **DRAG** → $\beta$ (this note)
4. **Randomized benchmarking** → gate fidelity

DRAG comes after amplitude calibration (you need a working $\pi$-pulse first) and before fidelity benchmarking.

---

## Calibration as an engineering problem

- $\beta$ drifts with temperature, flux noise, neighbor qubit state
- Re-calibration cadence matters at scale ($N$ qubits × $\beta$ each)
- Closed-loop Bayesian optimization of $\beta$ across a chip is an active area
- Maps cleanly to a [[rl/Bayesian_Bandit]] style problem: action = $\beta$, observation = $P(|1\rangle)$ difference between $S_1$ and $S_2$, drift = non-stationary environment

---

## Key references / search terms

- Motzoi et al., "Simple Pulses for Elimination of Leakage in Weakly Nonlinear Qubits" (PRL 2009) — original DRAG paper
- Chen et al., "Measuring and Suppressing Quantum State Leakage" (PRL 2016) — calibration sequences
- Qiskit Experiments `DragCal` — reference implementation

---

## See also
- [[IQ_Pulses_and_Rotating_Frame]] — why Q channel = Y-axis rotation
- [[X_Gate]] — Rabi calibration prerequisite
- [[Gates]] — parameter taxonomy
- [[rl/Bayesian_Bandit]] — closed-loop calibration formulation
