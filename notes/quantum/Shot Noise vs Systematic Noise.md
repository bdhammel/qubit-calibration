---
tags: [noise-models, quantum-simulation, calibration, qiskit]
created: 2026-04-14
---

# Shot Noise vs Systematic Noise

## Intuition

When you run a quantum circuit 1024 times ("shots"), there are two fundamentally different reasons the results vary:

1. **Quantum projection noise (shot noise)** — even a perfect qubit in a superposition state gives random 0/1 outcomes on each measurement. This is not an error; it is a fundamental feature of quantum mechanics. If $P(|1\rangle) = 0.7$, each shot is an independent Bernoulli trial.

2. **Physical noise** — imperfections in the hardware (laser power drift, timing errors, decoherence) that corrupt the ideal rotation. The key question is: does this noise vary *between* shots, or is it frozen for the entire run?

---

## Two Noise Regimes

### Slow / Systematic Noise
Noise that changes on timescales much longer than the total shot sequence. If 1024 shots take ~5 ms total, and a noise source drifts on a seconds timescale, then **all shots see the same noise realisation**.

Examples:
- Laser frequency offset (detuning)
- Drive amplitude miscalibration ($\Omega$ error)
- Static magnetic field offset

This is what the current `RabiQubit.drive()` implementation models — noise is sampled once per `drive()` call and baked into the circuit as fixed gate angles. All shots share that realisation.

### Fast / Stochastic Noise
Noise that fluctuates faster than the shot repetition rate, so **each shot sees an independent realisation**.

Examples:
- T2 dephasing from a fluctuating bath (magnetic field noise, charge noise)
- Shot-to-shot laser amplitude fluctuations
- Flux noise in superconducting qubits

For this type, you need either:
- Rebuild the circuit per shot (explicit), or
- Use Aer's `NoiseModel` (Kraus channels applied independently per shot)

---

## How the Current Code Models This

`RabiQubit.drive()` samples noise **once** per call:

```python
omega_real = self.rng.normal(self.omega, self.omega_noise_std)  # rad/s
t_real     = self.rng.normal(t, self.time_jitter_std)           # s
delta_real = self.rng.normal(self.detuning, self.detuning_noise_std)  # rad/s
```

These values are baked into the circuit gate angles. The simulator then runs all `shots_per_action` shots through that **same** circuit — so shots only differ due to quantum projection noise.

The variance you observe across shots is captured as:

$$\text{stderr} = \sqrt{\frac{P(|1\rangle)(1 - P(|1\rangle))}{N_\text{shots}}}$$

This is **only** shot noise. The systematic noise realisation is hidden inside $P(|1\rangle)$ itself.

---

## Qiskit Aer NoiseModel: Per-Shot Noise

Aer supports per-shot noise via `NoiseModel`, which applies [[Kraus Channels]] stochastically on each shot without rebuilding the circuit:

```python
from qiskit_aer.noise import NoiseModel, thermal_relaxation_error

noise_model = NoiseModel()

# T1/T2 error applied independently per shot
error = thermal_relaxation_error(t1=1e-3, t2=500e-6, time=t)  # t in s
noise_model.add_all_qubit_quantum_error(error, ['rv'])

sim = AerSimulator(noise_model=noise_model)
sim.run(qc, shots=1024)  # each shot gets independent noise
```

| Approach | Noise sampled | T2 model | Shot independence |
|---|---|---|---|
| Current (`drive()` gate angles) | Once per circuit | One random Z-kick | No |
| Aer `NoiseModel` | Per shot (inside Aer) | Proper amplitude + phase damping | Yes |

The tradeoff: `NoiseModel` is more physically realistic for fast noise, but less transparent — you specify phenomenological $T_1$/$T_2$ times rather than building from the Hamiltonian.

---

## Physical Realism: Ca-40 Trapped Ion

For the platform this project targets (Ca-40, $\Omega/2\pi \approx 100\,\text{kHz}$, $\pi$-pulse $\approx 5\,\mu\text{s}$):

- 1024 shots × 5 µs ≈ **5 ms** total
- Trapped-ion $T_2 \sim$ seconds — much longer than the shot sequence
- Laser/frequency drift on seconds timescale

So the "same noise realisation" assumption is **physically reasonable** for most noise sources on this platform. It breaks down more for superconducting qubits where $T_2 \sim 100\,\mu\text{s}$ and gate times are ~10–100 ns.

---

## Connections

- [[Rabi Oscillations]] — the underlying physics being calibrated
- [[RabiCalibrationEnv]] — the Gym environment that calls `drive()` once per step
- [[XGateCalibrationEnv Noise Sources]] — the NoiseModel-backed counterpart; physical origins and units for ε, T₁, T₂, gate duration
- [[T2 Dephasing]] — the noise source most affected by this distinction
- [[Qiskit vs PennyLane]] — how Aer's `NoiseModel` compares to PennyLane's noise channels

---

## Open Questions

- Would adding `NoiseModel`-based T2 (per-shot) change the calibration difficulty significantly compared to the current one-kick-per-circuit approximation?
- For a RL agent, does systematic vs stochastic noise change the optimal policy? (Systematic noise means a single well-placed probe is enough; stochastic noise might require averaging over multiple shots at the same pulse duration.)
