# Notes Index

## Quantum Physics
- [[quantum/Shot Noise vs Systematic Noise]] — shot noise vs slow/fast physical noise; how `RabiQubit` models noise; Aer `NoiseModel` for per-shot noise
- [[quantum/XGateCalibrationEnv Noise Sources]] — physical origins and units for coherent ε, T₁, T₂, and gate duration in the Aer NoiseModel-backed env
- [[quantum/Qiskit vs PennyLane]] — framework comparison; why Qiskit for simulation, PennyLane+JAX for Bayesian inference; noise model differences; beginner friendliness

## Gates
- [[quantum/Gates]] — parameter taxonomy (controls/latents/observables), gate decomposition table, virtual Z gate, noise model
- [[quantum/X_Gate]] — X-gate physics, Rabi freq vs transition freq, platform values, calibration steps

## Reinforcement Learning
- [[quantum/RL_Calibration_Strategies]] — 5 RL strategies for X-gate calibration ordered by complexity; comparison table; noise considerations
- [[quantum/Bayesian_Bandit]] — how a Bayesian bandit works; mapping to X-gate calibration; likelihood function; acquisition strategies; implementation sketch
