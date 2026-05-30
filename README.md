# noisy-qskit

A `qiskit-dynamics`-based library for exploring RL-based pulse calibration of
noisy qubits. Physics is modelled at the pulse level — a transmon qutrit driven
by a shaped microwave envelope, evolved under the Lindblad master equation.

This is a learning project, not production software.

## What it does

The `calibration_envs` package exposes physically-grounded Gymnasium environments
where an RL agent tunes pulse parameters (amplitude, duration, detuning, …) and
receives shot-noised measurement outcomes as feedback — the same interface a
real lab instrument would give.

The qubit model underneath:
- **Hamiltonian**: anharmonic transmon, `H = 2π·ν·a†a + π·α·a†a·(a†a − 1)`
- **Drive**: `H_drive = 2π·r·(a + a†)` at unit amplitude, shaped by the
  envelope the agent chooses
- **Dissipation**: Lindblad collapse operators for T₁ (energy relaxation) and
  T_φ (pure dephasing), derived from the T₁/T₂ sampled each episode
- **Drift**: Ornstein–Uhlenbeck process on the qubit frequency between steps

Solvers run via JAX through `qiskit_dynamics`, in the rotating frame with an
RWA cutoff at `2·ν_nominal`.

## Layout

```
quantum_calibration/
  calibration_envs/           # installable package
    calibration_envs/
      core/                   # shared physics: Hamiltonian, solver, drift, fidelity
      rabi/                   # Rabi env (X-gate calibration)
      drag/                   # DRAG env (leakage-suppressed X-gate calibration)
    tests/
  bloch_visualizer/           # FastAPI backend + frontend for Bloch sphere visualisation
  experiments/
    calibration/
      rabi/                   # 01_smoke_test.py, 02_grid_search_baseline.py
      drag/                   # 01_smoke_test.py, 02_grid_search_baseline.py,
                              # 03_drift_visualization.py, 04_ppo_training.py
  notes/                      # Obsidian vault — physics and RL notes
```

## Gymnasium environments

### `RabiCalibrationEnv`

Driven two-level system. The agent picks three physical knobs and gets back
shot-noised measurement counts. T₁ and T₂ are resampled each episode from
configurable ranges, forcing the agent to work robustly across noise levels.

| | |
|---|---|
| **Action** (3,) in [-1, 1] | amp, duration_ns, detuning_MHz |
| **Observation** (3,) in [0, 1] | shot-noised populations [P₀, P₁, P₂] |
| **Reward** | shot-noised P(\|1⟩) |

`info` keys: `fidelity`, `leakage`, `nu_true`, `T1`, `T2`, `p1_exact`, `amp`,
`duration_ns`, `detuning_MHz`, `shot_count`

### `DragCalibrationEnv`

Gaussian DRAG pulse (four-parameter). Adds leakage suppression for the third
transmon level. The qubit frequency drifts between steps via an OU process —
the agent must track the drift through its detuning parameter.

| | |
|---|---|
| **Action** (4,) in [-1, 1] | amp, sigma_samples, beta_ns, detuning_GHz |
| **Observation** (3,) in [0, 1] | shot-noised populations [P₀, P₁, P₂] |
| **Reward** | log-infidelity − leakage_penalty − duration_penalty |

`info` keys: `fidelity`, `leakage`, `nu_true`, `amp`, `sigma_samples`,
`beta_ns`, `detuning_GHz`, `duration_samples`, plus the three reward components

## Setup

```bash
make pip-install
```

Installs dependencies via `uv` and editable-installs `calibration_envs`.

## Running experiments

```bash
# Rabi
python experiments/calibration/rabi/01_smoke_test.py
python experiments/calibration/rabi/02_grid_search_baseline.py

# DRAG
python experiments/calibration/drag/01_smoke_test.py
python experiments/calibration/drag/02_grid_search_baseline.py
python experiments/calibration/drag/03_drift_visualization.py
python experiments/calibration/drag/04_ppo_training.py  # PPO via stable-baselines3
```

## Tests

```bash
pytest calibration_envs/tests/
```

## Bloch sphere visualizer

FastAPI backend + frontend for visualising qubit-state trajectories.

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

Ballpark numbers from published work, used to keep units physically meaningful.

### Superconducting transmon (IBM, Google, Rigetti)

| Quantity          | Typical     |
|-------------------|-------------|
| `ω_q / 2π`        | 4–6 GHz     |
| `Ω / 2π`          | 10–100 MHz  |
| π-pulse (1q)      | ~20–50 ns   |
| 2q gate (CX / CZ) | ~100–500 ns |
| T₁                | ~100 μs     |
| T₂                | ~50–200 μs  |

### Trapped ion, optical qubit (⁴⁰Ca⁺, ⁸⁸Sr⁺)

| Quantity  | Typical                           |
|-----------|-----------------------------------|
| Transition | 729 nm for Ca⁺ (optical)         |
| `Ω / 2π`  | ~100 kHz                          |
| π-pulse   | ~5 μs                             |
| T₁        | ~1 s (metastable lifetime)        |
| T₂        | ~100 ms (field-stability limited) |

### Trapped ion, hyperfine qubit (¹⁷¹Yb⁺, ⁹Be⁺)

| Quantity        | Typical                                      |
|-----------------|----------------------------------------------|
| Qubit splitting | ~10 GHz (microwave)                          |
| π-pulse         | ~1–10 μs                                     |
| T₁              | effectively infinite                         |
| T₂              | seconds (dynamical decoupling → minutes)     |

### Neutral atoms in optical tweezers (QuEra, Atom Computing)

| Quantity        | Typical             |
|-----------------|---------------------|
| π-pulse (1q)    | ~100 ns – 1 μs      |
| Rydberg 2q gate | ~100–500 ns         |
| T₂              | ~1–10 s (hyperfine) |

### Why this matters for calibration

The figure of merit is `T_coherence / T_gate` — how many operations fit before
decoherence wins.

| Platform        | `T₂ / T_π` (approx) |
|-----------------|----------------------|
| Transmon        | ~10³ – 10⁴           |
| Optical ion     | ~10⁴ – 10⁵           |
| Hyperfine ion   | ~10⁶ or more         |
| Rydberg neutral | ~10⁶ – 10⁷           |

Faster gates (transmon) buy throughput at the cost of coherence headroom.
Slower gates (ion hyperfine) buy headroom but require drift tracking over longer
wall-clock times. Both motivate calibration-as-RL.
