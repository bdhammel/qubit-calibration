# noisy-qskit

A `qiskit`-based library for exploring calibration strategies for noisy quantum
circuits. Operators are defined from the perspective of the physical system they
model — e.g. a Rabi qubit is parameterised by a true Rabi frequency Ω and the
control parameters are physically meaningful (amplitude, duration, detuning),
not abstract rotation angles.

The end goal is a library that exposes a quantum circuit as a Gymnasium-style
environment so reinforcement-learning agents can learn to calibrate it.

This is a learning project, not production software.

## Layout

```
quantum_calibration/
  calibration_envs/         # Gymnasium environments wrapping physical qubit models
    calibration_envs/
      core/                 # shared physics: Hamiltonian solver, drift, fidelity
      rabi/                 # driven two-level system — X-gate calibration
      drag/                 # DRAG pulse env — leakage-suppressed X-gate calibration
    tests/
  bloch_visualizer/         # FastAPI + frontend for Bloch sphere visualisation
    backend/
    frontend/
  experiments/              # Example scripts and RL training runs
    calibration/            # Runnable examples for each environment
      rabi/                 # 01_smoke_test.py, 02_grid_search_baseline.py
      drag/                 # 01_smoke_test.py, 02_grid_search_baseline.py, ...
    rabi_agent.py           # Agent implementation stub
```

## Gymnasium environments

### `RabiCalibrationEnv`

Single-qubit Rabi-oscillation calibration. The agent tunes three physical knobs
and gets back shot-noised measurement counts as the reward.

| | |
|---|---|
| **Action** (3,) in [-1, 1] | amp, duration_ns, detuning_MHz |
| **Observation** (3,) in [0, 1] | shot-noised populations [P₀, P₁, P₂] |
| **Reward** | shot-noised P(\|1⟩) |

### `DragCalibrationEnv`

Single-qubit DRAG pulse calibration. Adds leakage suppression for a qutrit
(two qubit levels + one leakage level). Qubit frequency drifts between episodes.

| | |
|---|---|
| **Action** (4,) in [-1, 1] | amp, sigma_samples, beta_ns, detuning_GHz |
| **Observation** (3,) in [0, 1] | measured populations [P₀, P₁, P₂] |
| **Reward** | log-infidelity − leakage_penalty − duration_penalty |

## Running an experiment

Install the `calibration_envs` package:

```bash
make pip-install
```

Run an example (from the repo root):

```bash
python experiments/calibration/rabi/01_smoke_test.py
python experiments/calibration/drag/01_smoke_test.py
python experiments/calibration/drag/04_ppo_training.py
```

Run tests:

```bash
pytest calibration_envs/tests/
```

## Bloch sphere visualizer

A FastAPI backend + frontend for visualising qubit state trajectories on the
Bloch sphere. Start with:

```bash
cd bloch_visualizer/backend
uvicorn main:app --reload --port 8000
```

## Planned experiments

- [x] Noisy Rabi oscillator
- [x] Calibrate Rabi oscillator (grid search baseline)
- [x] DRAG pulse calibration (RL with PPO)
- [ ] Bell state creation + state-fidelity measurement
- [ ] Deutsch — Elitzur-Vaidman bomb
- [ ] Deutsch as circuit calibration

## Reference — qubit platforms and timescales

Ballpark numbers. Exact values vary by device, material, and generation of
hardware; these are representative of published work. Used across experiments
to keep the units physically meaningful.

### Superconducting transmon (IBM, Google, Rigetti)

The qubit is the lowest two levels of an anharmonic LC oscillator whose
nonlinearity comes from a Josephson junction. Driven with microwaves on a chip
at millikelvin temperatures. Fast gates, short coherence — the dominant
platform in commercial cloud services.

| Quantity          | Typical        |
|-------------------|----------------|
| `ω_q / 2π`        | 4–6 GHz        |
| `Ω / 2π`          | 10–100 MHz     |
| π-pulse (1q gate) | ~20–50 ns      |
| 2q gate (CX / CZ) | ~100–500 ns    |
| T₁                | ~100 μs        |
| T₂                | ~50–200 μs     |

### Trapped ion, optical qubit (⁴⁰Ca⁺, ⁸⁸Sr⁺)

A single ion held in an RF Paul trap, qubit encoded in a ground and a long-lived
metastable electronic level. Driven by a narrow-linewidth laser.

| Quantity          | Typical                           |
|-------------------|-----------------------------------|
| Transition        | 729 nm for Ca⁺ (optical)          |
| `Ω / 2π`          | ~100 kHz                          |
| π-pulse           | ~5 μs                             |
| T₁                | ~1 s (metastable lifetime)        |
| T₂                | ~100 ms (field-stability limited) |

### Trapped ion, hyperfine qubit (¹⁷¹Yb⁺, ⁹Be⁺)

Qubit lives in two hyperfine ground-state sublevels, split by a GHz-scale
microwave transition. Longer T₂ than the optical qubit because the levels are
not connected by spontaneous emission.

| Quantity       | Typical                                      |
|----------------|----------------------------------------------|
| Qubit splitting | ~10 GHz (microwave)                         |
| π-pulse        | ~1–10 μs                                     |
| T₁             | effectively infinite                         |
| T₂             | seconds (with dynamical decoupling, minutes) |

### Neutral atoms in optical tweezers (QuEra, Atom Computing)

Single neutral atoms (e.g. ⁸⁷Rb, ¹⁷¹Yb) trapped in arrays of focused laser
spots. Two-qubit gates use transient excitation to a Rydberg state.

| Quantity        | Typical        |
|-----------------|----------------|
| π-pulse (1q)    | ~100 ns – 1 μs |
| Rydberg 2q gate | ~100–500 ns    |
| T₂              | ~1–10 s (hyperfine) |

### Why this matters for calibration

The useful figure of merit is `T_coherence / T_gate` — how many operations fit
before the state is garbage.

| Platform        | `T₂ / T_π` (approx) |
|-----------------|----------------------|
| Transmon        | ~10³ – 10⁴           |
| Optical ion     | ~10⁴ – 10⁵           |
| Hyperfine ion   | ~10⁶ or more         |
| Rydberg neutral | ~10⁶ – 10⁷           |

Faster gates (transmon) buy less coherence headroom but more throughput. Slower
gates (ion hyperfine) buy more headroom but need calibration to drift-track over
longer wall-clock times. Both regimes motivate calibration-as-RL, for different
reasons.
