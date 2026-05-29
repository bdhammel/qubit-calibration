# Notes Index

## Quantum Physics
- [[quantum/Shot Noise vs Systematic Noise]] — shot noise vs slow/fast physical noise; how `RabiQubit` models noise; Aer `NoiseModel` for per-shot noise
- [[quantum/XGateCalibrationEnv Noise Sources]] — physical origins and units for coherent ε, T₁, T₂, and gate duration in the Aer NoiseModel-backed env
- [[quantum/Qiskit vs PennyLane]] — framework comparison; why Qiskit for simulation, PennyLane+JAX for Bayesian inference; noise model differences; beginner friendliness
- [[quantum/IQ_Pulses_and_Rotating_Frame]] — I/Q components of microwave drives; phase = temporal offset = rotation axis in rotating frame; why DRAG correction sits on Q

## Gates
- [[quantum/Gates]] — parameter taxonomy (controls/latents/observables), gate decomposition table, virtual Z gate, noise model
- [[quantum/X_Gate]] — X-gate physics, Rabi freq vs transition freq, platform values, calibration steps
- [[quantum/DRAG_Calibration]] — leakage to |2⟩ from finite pulse bandwidth; derivative on Q channel cancels Y-axis error; calibrating β with alternating gate sequences

## Reinforcement Learning
- [[rl/RL_Calibration_Strategies]] — 5 RL strategies for X-gate calibration ordered by complexity; comparison table; noise considerations
- [[rl/Bayesian_Bandit]] — how a Bayesian bandit works; mapping to X-gate calibration; likelihood function; acquisition strategies; implementation sketch
- [[rl/bayesian_bandit_posterior]] — bayesian bandit posterior
- [[rl/MDP_Reward_Functions]] — `r(s,a,s')` vs `r(s,a)` vs `Q(s,a)`; what each averages over; why `r(s,a)` doesn't look ahead; action costs; diagram conventions
- [[rl/MDP_terminology]] — cheat sheet: r-forms, G/V/Q, MC vs SARSA vs Q-learning branching diagram
- [[rl/TD_Learning]] — V(s) TD update rule; why TD is model-free; why control needs Q (not lack of model); where V-TD shows up (actor-critic, GAE, TD(λ))
- [[rl/Exploration Policies]] — ε-greedy vs Boltzmann sampling; when stochastic vs greedy in `act()`; convergence under off-policy methods

## Code Examples
- [[rl/code_examples/gridworld_analytic]] — gridworld analytic solution

## Infrastructure / Tooling
- [[quantum/Tool_Quirks]] — MCP filesystem tool quirks; `edit_file` dollar-sign stripping workaround
