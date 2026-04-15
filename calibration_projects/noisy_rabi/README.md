# Noisy Rabi oscillator

The simplest calibration playground: a single driven two-level system.
A laser (or microwave) tuned on resonance with the qubit transition
rotates the state around the x-axis of the Bloch sphere. The
calibration problem is "given an unknown true Rabi frequency Ω, find
the pulse duration t such that Ω·t = π" — i.e. calibrate the X gate.

## Physical picture

Reference platform: **⁴⁰Ca⁺ trapped-ion optical qubit**.

- `|0⟩` = `S₁ⱼ₂` ground state (dark on the readout camera)
- `|1⟩` = `D₅ⱼ₂` metastable state (fluoresces on readout)
- Drive: 729 nm laser tuned on resonance

In the rotating frame the Hamiltonian is `H = (Ω/2) σ_x`, so the time
evolution is `U(t) = RX(Ω · t)` and starting from `|0⟩`:

```
P(|1⟩) = sin²(Ω t / 2)
```

## Numbers used

| Quantity                 | Value             |
|--------------------------|-------------------|
| Rabi freq. `Ω / 2π`      | 100 kHz           |
| Rabi period              | 10 μs             |
| π/2-pulse                | 2.5 μs            |
| π-pulse (X gate)         | 5 μs              |

T₁ and T₂ are not yet modelled.

## Run the demo

From the repo root:

```
PYTHONPATH=. python calibration_projects/noisy_rabi/demo.py
```

Writes `rabi_demo.png` with two panels:

1. Exact state-vector probabilities `P(|0⟩)`, `P(|1⟩)` swept over two
   Rabi periods, with the π/2-pulse point marked.
2. Shot histogram at `T_i = 2.5 μs` (the π/2-pulse), showing the ~50/50
   computational-basis samples an experimenter would actually record.

## Reference — qubit platforms and timescales

Ballpark numbers. Exact values vary by device, material, and
generation of hardware; these are representative of published work.

### Superconducting transmon (IBM, Google, Rigetti)

The qubit is the lowest two levels of an anharmonic LC oscillator
whose nonlinearity comes from a Josephson junction. Driven with
microwaves on a chip at millikelvin temperatures. Fast gates, short
coherence — the dominant platform in commercial cloud services.

| Quantity           | Typical            |
|--------------------|--------------------|
| `ω_q / 2π`         | 4–6 GHz            |
| `Ω / 2π`           | 10–100 MHz         |
| π-pulse (1q gate)  | ~20–50 ns          |
| 2q gate (CX / CZ)  | ~100–500 ns        |
| T₁                 | ~100 μs            |
| T₂                 | ~50–200 μs         |

### Trapped ion, optical qubit (⁴⁰Ca⁺, ⁸⁸Sr⁺)

A single ion held in an RF Paul trap, qubit encoded in a ground and a
long-lived metastable electronic level. Driven by a narrow-linewidth
laser. Used by IonQ (hyperfine variant) and many academic groups.

| Quantity           | Typical                       |
|--------------------|-------------------------------|
| Transition         | 729 nm for Ca⁺ (optical)      |
| `Ω / 2π`           | ~100 kHz                      |
| π-pulse            | ~5 μs                         |
| T₁                 | ~1 s (metastable lifetime)    |
| T₂                 | ~100 ms (field-stability limited) |

### Trapped ion, hyperfine qubit (¹⁷¹Yb⁺, ⁹Be⁺)

Same hardware idea but the qubit lives in two hyperfine ground-state
sublevels, split by a GHz-scale microwave transition. Driven either
directly by microwaves or via stimulated-Raman two-photon transitions
using lasers. Longer T₂ than the optical qubit because the levels are
not connected by spontaneous emission.

| Quantity           | Typical                |
|--------------------|------------------------|
| Qubit splitting    | ~10 GHz (microwave)    |
| π-pulse            | ~1–10 μs               |
| T₁                 | effectively infinite   |
| T₂                 | seconds (with dynamical decoupling, minutes) |

### Neutral atoms in optical tweezers (QuEra, Atom Computing)

Single neutral atoms (e.g. ⁸⁷Rb, ¹⁷¹Yb) trapped in arrays of focused
laser spots. Qubits encoded in hyperfine ground levels; two-qubit
gates use transient excitation to a Rydberg state. Fast-growing
platform for large-array, re-configurable devices.

| Quantity           | Typical                |
|--------------------|------------------------|
| π-pulse (1q)       | ~100 ns – 1 μs         |
| Rydberg 2q gate    | ~100–500 ns            |
| T₂                 | ~1–10 s (hyperfine)    |

### Nitrogen-vacancy centers in diamond

A point defect in diamond whose electronic spin is addressable
optically at room temperature. Common in quantum sensing; less common
in scalable computing.

| Quantity           | Typical                |
|--------------------|------------------------|
| π-pulse (electron) | ~10–100 ns             |
| T₁ (electron)      | ~ms (room temp)        |
| T₂ (electron)      | ~1 ms with isotopically pure diamond |

### Semiconductor spin qubits (Intel, Diraq, QuTech)

A single electron (or hole) spin confined in a quantum dot in Si or
Si/SiGe, manipulated with microwave or ESR drives. Attractive for
compatibility with CMOS fabrication; harder to make uniform across a
chip.

| Quantity           | Typical                |
|--------------------|------------------------|
| π-pulse            | ~10–100 ns             |
| T₂*                | ~1–100 μs              |
| T₂ (echo)          | ~ms                    |

### Why this matters for calibration

The useful figure of merit is `T_coherence / T_gate` — how many
operations fit before the state is garbage.

| Platform          | `T₂ / T_π` (approx)       |
|-------------------|---------------------------|
| Transmon          | ~10³ – 10⁴                |
| Optical ion       | ~10⁴ – 10⁵                |
| Hyperfine ion     | ~10⁶ or more              |
| Rydberg neutral   | ~10⁶ – 10⁷                |

Faster gates (transmon) buy less coherence headroom but more
throughput. Slower gates (ion hyperfine) buy more headroom but need
the calibration to drift-track over longer wall-clock times. Both
regimes motivate calibration-as-RL, for different reasons.
