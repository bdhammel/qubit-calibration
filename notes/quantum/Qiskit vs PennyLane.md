---
tags: [qiskit, pennylane, jax, bayesian-inference, noise-models, frameworks]
created: 2026-04-15
---

# Qiskit vs PennyLane

## Intuition

Both Qiskit and PennyLane let you define quantum circuits and simulate them, but they come from different design philosophies:

- **Qiskit** is built around the *circuit-as-object* model — you assemble gate sequences, compile them for a backend, and run shots. It was designed first for IBM hardware and is the dominant framework in industry.
- **PennyLane** is built around *differentiable quantum computing* — circuits are functions, and you can take gradients through them. It was designed with machine learning in mind, and JAX is a first-class backend.

For this project, both are in use at the same time: **Qiskit + Aer** runs the physical simulation inside `RabiCalibrationEnv`, while **PennyLane + JAX** provides a differentiable forward model for Bayesian inference via `numpyro`.

---

## Why Qiskit for the Simulator?

- Mature noise modelling via `AerSimulator` and `NoiseModel` (T1/T2, depolarising, readout error)
- Realistic compilation and transpilation pipeline — gates get decomposed for a target basis just like real hardware
- `qiskit-aer` supports [[Shot Noise vs Systematic Noise|per-shot stochastic noise]] via Kraus channels natively
- Large ecosystem: real IBM devices, Qiskit Experiments, Pulse-level control

```python
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

qc = QuantumCircuit(1, 1)
qc.rx(theta, 0)   # theta  # rad
qc.measure(0, 0)

sim = AerSimulator()
counts = sim.run(transpile(qc, sim), shots=1024).result().get_counts()
```

---

## Why PennyLane for Inference?

The key advantage is **JAX compatibility**. PennyLane circuits with `interface="jax"` return JAX arrays, so you can:

- Differentiate through a circuit (for gradient-based optimisation)
- Use circuits directly as the forward model inside `numpyro` — NUTS needs to evaluate and differentiate the log-probability, which requires JAX autodiff end-to-end

```python
import pennylane as qml
import jax.numpy as jnp

dev = qml.device("default.mixed", wires=1)

@qml.qnode(dev, interface="jax")
def rx_circuit(theta):
    qml.RX(theta, wires=0)   # theta  # rad
    return qml.probs(wires=0)

# This is differentiable: jax.grad(lambda t: rx_circuit(t)[1])(theta)
```

Without JAX compatibility, you cannot use NUTS — it needs to differentiate through your likelihood to propose steps efficiently.

---

## Noise Model Differences

| Feature | Qiskit / Aer | PennyLane (`default.mixed`) |
|---|---|---|
| T1 / T2 relaxation | `thermal_relaxation_error` (Kraus) | `qml.ThermalRelaxationError` channel |
| Per-shot noise | Yes, native in `AerSimulator` | Requires rebuilding circuit per sample |
| Depolarising noise | `depolarizing_error` | `qml.DepolarizingChannel` |
| Custom Hamiltonians | Pulse-level via Qiskit Pulse | `qml.evolve` (parametric Hamiltonians) |
| Gradient through noise | No | Yes — noise channels are differentiable |
| Hardware backends | IBM devices, IonQ (via provider) | 20+ backends (Rigetti, IonQ, Xanadu, IBM) |

The practical difference for this project: Qiskit models noise as a **post-compilation Kraus channel** applied inside the simulator. PennyLane models noise as **explicit quantum channels inserted into the circuit**, which are then differentiated through during inference.

For the Bayesian inference use case, the noise in the PennyLane forward model (`rx_circuit`) is currently **absent** — it is a noiseless Rx rotation. This is an approximation: you are inferring the rotation angle as if the circuit were ideal. Adding T1/T2 channels to `rx_circuit` would make the forward model more faithful to the actual physics.

---

## Beginner Friendliness

**Qiskit is more beginner friendly** for learning quantum computing concepts:

- The `QuantumCircuit` API maps directly onto circuit diagrams you see in textbooks
- Extensive documentation, tutorials, and Qiskit Textbook (free, online)
- Error messages and tooling are mature
- Visualisation: `qc.draw()` renders readable circuit diagrams

**PennyLane has a steeper entry curve** if you are unfamiliar with JAX:

- JAX's functional/immutable paradigm is unfamiliar coming from NumPy
- `jit`, `grad`, `vmap` add conceptual overhead before you write any quantum code
- The differentiable programming model is powerful but abstract

**Recommended progression for this project:**

1. Learn circuit concepts in Qiskit (gates, measurement, noise)
2. Understand what a forward model is in Bayesian inference
3. Introduce PennyLane as the "JAX-compatible version" of the forward circuit for inference

---

## How They Interact in This Project

```
RabiCalibrationEnv (Qiskit + Aer)
  └─ drive() builds QuantumCircuit with noise baked in
  └─ AerSimulator runs shots → returns counts → p1

baysean_infer.py (PennyLane + JAX + numpyro)
  └─ rx_circuit(theta) — noiseless forward model
  └─ Binomial(k | shots, p_one) — likelihood
  └─ NUTS infers posterior p(theta | k, shots)
```

The environment and the inference model are **intentionally separate**: the env represents unknown physics, the PennyLane circuit represents your *belief* about what the circuit does. The gap between them is what calibration is trying to close.

---

## Connections

- [[Shot Noise vs Systematic Noise]] — how Aer models per-shot noise
- [[Rabi Oscillations]] — the physics both frameworks are simulating
- [[RabiCalibrationEnv]] — the Gym environment using Qiskit
- [[Bayesian Inference]] — why JAX differentiability matters

---

## Open Questions

- Should the PennyLane forward model include T1/T2 noise to better match the Aer simulation? Would this improve the posterior estimate of theta?
- PennyLane supports hardware backends too — could the same inference loop run against a real trapped-ion device with no code changes?
- For RL (future work), PennyLane's differentiability could enable policy gradient through the quantum circuit itself — is that useful here?
