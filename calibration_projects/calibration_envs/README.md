# Calibration Envs

Gymnasium environments that simulate noisy qubits and expose pulse-level "lab
knobs" so an RL agent can learn calibration. One package, one install, one
shared simulator core; multiple envs (`drag`, `rabi`, ...) live as sibling
subpackages.

Built on `qiskit-dynamics` (0.6.0) with JAX-native pulse envelopes — no
`qiskit.pulse` dependency.

## Quickstart

```bash
# from the repo root (uses the shared .venv)
pip install -e calibration_projects/calibration_envs/

# DRAG smoke test
python calibration_projects/calibration_envs/examples/drag/01_smoke_test.py

# Rabi smoke test
python calibration_projects/calibration_envs/examples/rabi/01_smoke_test.py
```

## Tests

```bash
pytest calibration_projects/calibration_envs/tests/
```

## Layout

```
calibration_envs/
  core/        # shared simulator (Hamiltonian, Lindblad, fidelity, OU drift, pulse types)
    config.py     CoreConfig dataclass with shared physics fields
    physics.py    Duffing H + Lindblad collapse ops + Solver factory
    fidelity.py   Propagator / state solves + average gate fidelity + leakage
    drift.py      Ornstein–Uhlenbeck process on qubit frequency
    pulses.py     EnvelopeFn type alias + AWG-granularity helper
  drag/        # DRAG pulse calibration env
    config.py     DragEnvConfig (inherits CoreConfig)
    pulses.py     make_drag_envelope (Gaussian + iβ·dΩ/dt)
    env.py        DragCalibrationEnv (Gymnasium)
  rabi/        # Rabi-oscillation calibration env (finds X-gate drive)
    config.py     RabiEnvConfig (inherits CoreConfig)
    pulses.py     make_rabi_envelope (boxcar w/ optional Gaussian ramps)
    env.py        RabiCalibrationEnv (Gymnasium)
```

## Units

GHz for frequencies (Hamiltonian and `Signal.carrier_freq`), seconds for time.
Sample width `dt = 1 / 4.5 GHz`. Per-env action ranges document their own units
(e.g. DRAG `β` action is in nanoseconds; Rabi `detuning` action is in MHz).

## Shared design choices

- **Two solvers per env**, not one. `physics.build_solver` is called twice — with
  and without dissipators. Passing `y0=Operator(I)` to a solver that has
  dissipators does NOT give the unitary propagator (the result is ≈ identity),
  so any unitary side-metric (e.g. gate fidelity) needs its own
  dissipator-free solver.
- **Drift-aware carrier formula.** The Solver is built with `H_drift` at
  `ν_nominal`. To simulate a qubit whose true frequency is `ν_true ≠ ν_nominal`
  while keeping the Solver fixed, the env shifts the lab-frame drive carrier
  to `2·ν_nominal + agent_det − ν_true`. (`qiskit_dynamics.Signal.carrier_freq`
  is lab-frame, not detuning offset.)
- **Phase correction not needed in `fidelity.average_gate_fidelity`.**
  `|Tr(X† U)|²/d²` is already global-phase-invariant.

## Performance gotcha

Each `step()` constructs a fresh envelope closure with new parameters.
`qiskit_dynamics.Solver.solve` JIT-compiles internally, but its trace cache
keys on the envelope closure identity — so every new action triggers a
recompile (~1–8 s/step) for the first uncached value. Fixing this cleanly
requires wrapping the inner solve in a single `jax.jit`'d function with a
parametric envelope. Deferred — the envs are functionally correct.
