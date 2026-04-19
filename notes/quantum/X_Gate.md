# X-Gate

Parent: [[Gates]]

The X-gate is the quantum analog of a classical NOT gate — it flips |0⟩ → |1⟩ and |1⟩ → |0⟩. Physically, it is a **π rotation around the X-axis of the Bloch sphere**.

It is not a primitive — it is the special case Rx(π). See [[Gates]] for decomposition and parameter taxonomy.

---

## Physical Implementation

The qubit rotates on the Bloch sphere when driven on resonance. Rotation angle is:

```
θ = Ω · t
```

For an X-gate (θ = π), the required pulse duration is:

```
t_π = π / Ω
```

### The two frequencies — easy to conflate:

| Symbol | Name | Category | What it is |
|---|---|---|---|
| ω_qubit | Transition frequency | Latent | The qubit's natural energy gap. Fixed by qubit physics, drifts with environment. Drive must *match* this. GHz range. |
| Ω | Rabi frequency | Latent | How fast the qubit rotates once driven on resonance. Set by drive amplitude. MHz range (~1000x smaller than ω_qubit). |

### Resonance condition:
- **On resonance (Δ=0):** full Rabi oscillations at rate Ω — π-pulse lands at |1⟩
- **Off resonance (Δ≠0):** rotation axis tilts, effective Ω reduced — π-pulse misses |1⟩

### Pulse angle → qubit state:

| θ | t | Result |
|---|---|---|
| π | t_π = π/Ω | X-gate: \|0⟩ → \|1⟩ |
| π/2 | t_π/2 | Equal superposition (|0⟩ + |1⟩)/√2 |
| Arbitrary θ | θ/Ω | Arbitrary point on Bloch sphere |

### Platform notes:
- Trapped ions: drive can be microwave (hyperfine) OR laser (optical transitions)
- Superconducting: always microwave (~5 GHz carrier)

---

## Typical Values by Platform

| Platform | ω_qubit | Drive type | Ω/2π | t_π |
|---|---|---|---|---|
| Superconducting (transmon) | ~5 GHz | Microwave | 10–100 MHz | 10–50 ns |
| Trapped ion (hyperfine) | ~1–12 GHz | Microwave or Raman laser | 10–100 kHz | 1–100 µs |
| Trapped ion (optical) | ~400 THz | Laser | ~100 kHz–1 MHz | 1–10 µs |
| Spin qubit (electron) | ~10–40 GHz | Microwave | 1–10 MHz | 50–500 ns |
| NV center | ~2.87 GHz | Microwave | ~1–10 MHz | 50–500 ns |

Superconducting qubits are ~1000x faster than trapped ions for single-qubit gates.

---

## Calibration

Two steps, in order:

1. **Spectroscopy** — sweep ω_drive, find ω_qubit (where P(|1⟩) peaks)
2. **Rabi experiment** — fix ω_drive = ω_qubit, sweep A or t, fit sinusoid → infer Ω → compute t_π

Both latents drift independently. Miscalibrated X-gate = over/under-rotation = coherent error.

---

## Connections to RL

- Rabi calibration = sequential decision problem: set (A, t) → observe binary outcome → update posterior over (Ω, ω_qubit)
- Shot noise → stochastic reward; drift → non-stationary environment
- RL for quantum control is active research (policy gradient for optimal pulse shapes)

---

## Related Notes
- [[Gates]]
- [[RabiCalibrationEnv]]
- [[Shot Noise vs Systematic Noise]]
- [[XGateCalibrationEnv Noise Sources]]
