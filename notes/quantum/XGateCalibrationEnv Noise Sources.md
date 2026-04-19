---
tags: [noise-models, quantum-simulation, calibration, qiskit, decoherence]
created: 2026-04-17
---

# XGateCalibrationEnv Noise Sources

The env `XGateCalibrationEnv` (see `noisy_qskit/envs/x_gate_calibration.py`) models a noisy X gate using qiskit's `qiskit_aer.noise.NoiseModel` — in contrast to [[RabiCalibrationEnv]], whose noise is hand-written into the physics model.

Two error channels are attached to every `rx` instruction on qubit 0:

1. a **coherent** unitary over-rotation, $\mathrm{RX}(\varepsilon)$, drawn once per `reset()`
2. an **incoherent** `thermal_relaxation_error(T_1, T_2, t_\text{gate})` channel applied on top

This note catalogues the physical origins of each parameter and the units used in the env. See [[Shot Noise vs Systematic Noise]] for the broader question of when noise averages vs. persists across shots.

---

## 1. Coherent miscalibration — $\varepsilon$

**Symbol:** $\varepsilon$
**Units:** radians (rad)
**Env parameter:** `sigma_epsilon` (default 0.05 rad)
**Drawn:** $\varepsilon \sim \mathcal{N}(0, \sigma_\varepsilon)$ per `reset()`

A small systematic over/under-rotation of the RX gate. In the circuit, $\mathrm{RX}(\theta)$ actually implements $\mathrm{RX}(\theta + \varepsilon)$, so the agent's optimum is $\theta^* = \pi - \varepsilon$.

### Physical origins
- **Pulse amplitude miscalibration.** The rotation angle is $\theta = \Omega \cdot t$ where $\Omega \propto A$ (drive amplitude). Any error in $A$ — AWG voltage offset, mixer imbalance, room-temperature amplifier drift — rescales $\Omega$ and so $\theta$.
- **Drive-line attenuation drift.** Attenuators and cables in the fridge change their loss with temperature. A $0.1\,\text{dB}$ shift $\approx 1\%$ amplitude $\approx 0.03\,\text{rad}$ at a $\pi$ pulse.
- **DAC quantisation.** Finite-resolution control electronics (e.g. 14-bit DAC) cannot reproduce an arbitrary analog waveform exactly.
- **Pulse-shape mismatch / DRAG miscalibration.** For shaped pulses, the integrated pulse area is what sets the rotation angle; deviations from the intended envelope change $\int \Omega(t)\,dt$.

### Why the agent *can* correct this
It is purely **coherent** — a unitary error composes with the nominal gate into a single rotation. Applying $\mathrm{RX}(\pi - \varepsilon)$ instead of $\mathrm{RX}(\pi)$ cancels it. This is the whole calibration target.

---

## 2. Energy relaxation — $T_1$

**Symbol:** $T_1$
**Units:** microseconds (µs) in the env's API; converted to ns internally before being handed to qiskit.
**Env parameter:** `t1_range_us` (default $(80, 120)\,\mu s$)
**Drawn:** $T_1 \sim \mathcal{U}(T_{1,\min}, T_{1,\max})$ per `reset()`

Characteristic decay time for $|1\rangle \to |0\rangle$ — the qubit loses energy to its environment.

### Physical origins
- **Two-level-system (TLS) defects** in amorphous oxide layers (superconducting qubits). Spurious quantum systems at random frequencies absorb energy when the qubit is near-resonant with them.
- **Dielectric loss** in the substrate and capacitor materials — the imaginary part of $\epsilon(\omega)$ converts coherent excitation into heat.
- **Purcell decay into the readout resonator.** If the readout cavity has finite linewidth, the qubit can spontaneously emit into it. Mitigated with Purcell filters.
- **Phonon coupling** (trapped ions, spin qubits). Motional modes carry energy away.
- **Spontaneous emission** (optical qubits). Fundamental limit set by atomic physics.

Note that $T_1$ bounds the population lifetime — nothing the agent does can recover a photon that has escaped to the environment.

---

## 3. Dephasing — $T_2$

**Symbol:** $T_2$
**Units:** microseconds (µs) in the env's API; converted to ns internally.
**Env parameter:** `t2_range_us` (default $(50, 100)\,\mu s$)
**Drawn:** $T_2 \sim \mathcal{U}(T_{2,\min}, \min(T_{2,\max}, 2 T_1))$ per `reset()`

Characteristic decay time for the off-diagonal coherences of the density matrix — the qubit loses **phase information** without necessarily losing energy.

### Physical origins
Low-frequency noise on whatever parameter sets the qubit frequency $\omega_q$:

- **1/f flux noise** (superconducting flux-tunable qubits). Magnetic flux through the SQUID loop fluctuates; $\omega_q$ wobbles.
- **Charge noise** (charge-sensitive qubits, quantum dots). Stray charges on traps and interfaces shift the qubit's electrostatic environment.
- **Magnetic-field fluctuations** (trapped ions on Zeeman transitions, NV centers, spin qubits). Any uncompensated $\delta B$ Zeeman-shifts the qubit.
- **Laser phase/frequency noise** (optical qubits). The drive's phase is the reference frame for the qubit; laser linewidth $\to$ dephasing.
- **Critical-current noise** in Josephson junctions.
- **Temperature fluctuations** of the device.

### The bound $T_2 \le 2 T_1$

Any energy-relaxation event also destroys coherence, so pure dephasing $T_\phi$ satisfies

$$
\frac{1}{T_2} = \frac{1}{2 T_1} + \frac{1}{T_\phi}.
$$

With no dephasing noise ($T_\phi \to \infty$), $T_2 = 2 T_1$ — the "$T_1$-limited" regime. In practice $T_2 < 2 T_1$ always; how much smaller tells you how much pure-dephasing noise is present.

The env enforces this: the upper bound on $T_2$ is clipped to $2 T_1$ per draw.

---

## 4. Gate duration — $t_\text{gate}$

**Symbol:** $t_\text{gate}$
**Units:** nanoseconds (ns)
**Env parameter:** `gate_time_ns` (default 50 ns, superconducting-scale)

The wall-clock duration of the RX pulse. This is *not* a noise parameter in itself — it is the **integration window** over which $T_1$ and $T_2$ act. The channel `thermal_relaxation_error(T_1, T_2, t_\text{gate})` returns the Kraus operators for $t_\text{gate}$ seconds of decoherence.

What matters is the ratios:

$$
\frac{t_\text{gate}}{T_1}, \qquad \frac{t_\text{gate}}{T_2}.
$$

- Fast superconducting gate ($50\,\text{ns}$) against $T_1 = 100\,\mu\text{s}$ → ratio $5\times 10^{-4}$, thermal infidelity well below the shot-noise floor at $N \sim 10^3$ shots.
- Slow trapped-ion gate ($5\,\mu\text{s}$) against $T_2 = 1\,\text{s}$ → ratio $5\times 10^{-6}$, essentially lossless.
- Noisy "bad qubit" demo in `calibration_projects/calibrate_x_gate/grid_search.py` uses $t_\text{gate}=500\,\text{ns}$, $T_1\sim 30\,\mu\text{s}$ — ratio $\sim 0.02$, thermal ceiling visibly $\sim 2\%$ below $1$.

---

## Noise scaling: $t_\text{gate}$ vs amplitude

The env's action is the rotation angle $\theta$, which hides the physical decomposition

$$
\theta = \Omega \cdot t, \qquad \Omega \propto A \text{ (drive amplitude)}.
$$

So a real control system has **two** independent knobs ($A$ and $t$), but the gate-level qiskit abstraction collapses them: `rx(θ)` takes only $\theta$, while `thermal_relaxation_error(T_1, T_2, t_\text{gate})` takes `t_gate` as a fixed config. Organising the noise catalogue by which knob a given source scales with makes the env's limitations explicit.

### Noises that scale with $t_\text{gate}$ (integration window)

All decoherence-flavoured — longer pulse = more time for the environment to corrupt the state.

- **$T_1$ energy relaxation** — infidelity $\propto t_\text{gate} / T_1$.
- **$T_2$ dephasing** — infidelity $\propto t_\text{gate} / T_2$.
- **Quasistatic detuning drift $\Delta$** — a static frequency offset accumulates coherent phase error $\Delta \cdot t_\text{gate}$ over the pulse. Longer pulse → more sensitive to miscalibration of $\omega_\text{drive}$.
- **$1/f$ low-frequency noise on any qubit parameter** — the integral of a slowly drifting parameter against the pulse envelope grows with $t_\text{gate}$.

### Noises that scale with drive amplitude $A$ (or $\Omega$)

A mix of coherent, nonlinear, and thermal-feedback effects.

- **Coherent miscalibration $\varepsilon$** — amplitude errors are *multiplicative*: $\delta \Omega / \Omega = \delta A / A$, so $\delta \theta = (\delta A / A) \cdot \theta$. This is what `sigma_epsilon` parametrises in the env, but expressed in rad instead of in $A$ directly.
- **AC Stark shift** — the drive itself perturbs $\omega_q$ via coupling to non-computational levels; shift grows as $\Omega^2 / \Delta_\text{aux}$.
- **Leakage to $|2\rangle$** (transmons, other anharmonic systems) — faster/stronger pulses have wider spectral content and drive the $|1\rangle \to |2\rangle$ transition; leakage $\sim (\Omega / \Delta_\text{anharm})^2$. DRAG pulse shaping exists specifically to suppress this.
- **Drive-line heating** — ohmic / dielectric power dissipation $\sim A^2$ raises the fridge temperature, which *feeds back into* $T_1$.
- **Amplifier nonlinearity** — saturation / compression at large $A$ distorts the pulse envelope away from the intended shape.

### The tradeoff — why real experiments can't pick one extreme

Total gate infidelity is approximately

$$
\mathcal{E}(\Omega, t_\text{gate}) \approx c_1 \frac{t_\text{gate}}{T_1} + c_2 \frac{t_\text{gate}}{T_2} + c_3 \left( \frac{\Omega}{\Delta_\text{anharm}} \right)^2.
$$

Decoherence pushes toward **short / strong** pulses (reduce $t_\text{gate}$); leakage and Stark effects push toward **long / weak** (reduce $\Omega$). Real hardware operates at the minimum of this sum — and the optimum depends on $T_1$, $T_2$, $\Delta_\text{anharm}$, which all drift. This is why calibration is an ongoing process rather than a one-shot factory setting.

### What `XGateCalibrationEnv` captures vs. misses

| Noise              | Physical scaling             | In current env? |
|--------------------|------------------------------|-----------------|
| Coherent $\varepsilon$   | $\sim A$                | Yes — as a rad offset on $\theta$ (amplitude-like) |
| $T_1$ thermal      | $\sim t_\text{gate} / T_1$   | Yes — `thermal_relaxation_error(..., t_gate)` |
| $T_2$ thermal      | $\sim t_\text{gate} / T_2$   | Yes — same channel |
| Detuning drift     | $\sim \Delta \cdot t_\text{gate}$ | No |
| AC Stark           | $\sim \Omega^2$              | No |
| Leakage to $\lvert 2 \rangle$ | $\sim (\Omega / \Delta_\text{anharm})^2$ | No — 2-level qubit only |
| Drive heating      | $\sim A^2$                   | No |

### Consequence for the action space

Fixing $t_\text{gate}$ as an env config and hiding $A$ inside $\theta$ means the agent **cannot** trade decoherence against coherent error — the two captured noises are simply additive on top of one another, with no knob to shift their relative weight.

- Exposing $(\theta, t_\text{gate})$ as a 2-d action would unlock the decoherence-vs.-coherent tradeoff (rebuild the NoiseModel per step so the thermal channel reflects the current pulse duration).
- Modelling leakage would require a 3-level system (transmon-style Duffing oscillator) — much larger scope; would break the `rx`-on-a-qubit abstraction.

The present env's pedagogical payoff is that the two effects it does include — coherent $\varepsilon$ (correctable) and thermal $T_1$/$T_2$ (uncorrectable) — separate cleanly in a single $P(|1\rangle)$ vs. $\theta$ sweep.

---

## Summary table

| Parameter      | Env arg            | Units | Role                  | Agent can correct? |
|----------------|--------------------|-------|-----------------------|--------------------|
| $\varepsilon$  | `sigma_epsilon`    | rad   | Coherent over-rotation | Yes — calibration  |
| $T_1$          | `t1_range_us`      | µs    | Energy relaxation      | No — noise floor   |
| $T_2$          | `t2_range_us`      | µs    | Dephasing              | No — noise floor   |
| $t_\text{gate}$| `gate_time_ns`     | ns    | Decoherence window     | Not in this env    |

Coherent errors are **correctable in principle**; incoherent $T_1/T_2$ errors set a hard fidelity ceiling that only hardware improvements can raise. This is the core learning payoff of the env.

---

## Related Notes
- [[RabiCalibrationEnv]] — the physics-model counterpart
- [[Shot Noise vs Systematic Noise]] — when per-shot vs per-reset noise matters
- [[X_Gate]] — calibrated target
- [[Gates]] — controls/latents/observables taxonomy
- [[Qiskit vs PennyLane]] — how Aer's `NoiseModel` fits into the framework landscape

---

## Open Questions
- How much does the `thermal_relaxation_error` Kraus approximation differ from a full Lindblad simulation at realistic $t_\text{gate}/T_2$ ratios?
- Should the env also model **readout error** (asymmetric bit-flips on measurement)? Real hardware has $p_{01}, p_{10} \sim 10^{-2}$; it would distort the observed $P(|1\rangle)$ even at the ideal $\theta^*$.
- For RL: does the agent learn a **different** policy when the ceiling is set by $T_1$ vs $T_2$? The symptoms differ — $T_1$ pulls $P(|1\rangle)$ toward $0$ (ground state), pure dephasing pulls it toward $0.5$.
- Could the env expose a **drifting** $\varepsilon$ across steps (instead of frozen per episode) to simulate slow calibration decay — bridging the gap to the non-stationary calibration problem [[Gates]] describes?
