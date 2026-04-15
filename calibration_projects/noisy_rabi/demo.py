"""Rabi oscillation demo — trapped-ion optical qubit (Ca-40, 729 nm).

Physical picture: a single Ca-40 ion held in an RF trap. The qubit is
encoded in two electronic levels, |g> = S_{1/2} and |e> = D_{5/2}.
A 729 nm laser tuned on resonance drives Rabi oscillations between them.
  |g> == |0>  (ground, dark on the readout camera)
  |e> == |1>  (metastable, fluoresces on readout)

Typical numbers used here:
  Omega / 2*pi ~ 100 kHz  ->  pi-pulse  ~ 5 us

Three noise regimes are compared side-by-side, each against the
noise-free theory curve  P(|1>) = sin^2(Omega t / 2):

  (a) amplitude + timing noise        -> scatter on the ideal curve
  (b) static detuning  delta = Omega  -> contrast capped, faster osc.
  (c) T2 dephasing, T2 = 5 us        -> decaying envelope
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, transpile
from qiskit_aer import AerSimulator

from noisy_qskit import RabiQubit


def rabi_circuit(qubit_model: RabiQubit, t: float, measure: bool) -> QuantumCircuit:
    qc = QuantumCircuit(1)
    qubit_model.drive(qc, qubit=0, t=t)
    if measure:
        qc.add_register(ClassicalRegister(1))
        qc.measure(0, 0)
    return qc


def p1_theory(omega: float, ts: np.ndarray) -> np.ndarray:
    return np.sin(omega * ts / 2.0) ** 2


def sweep_p1_shots(qubit_model: RabiQubit, ts: np.ndarray, shots: int) -> np.ndarray:
    """One noise realisation per t-point; `shots` samples share it.
    Fine for amplitude/timing/detuning which affect the pure state."""
    sim = AerSimulator()
    out = np.empty(len(ts))
    for i, t in enumerate(ts):
        qc = transpile(rabi_circuit(qubit_model, t, measure=True), sim)
        counts = sim.run(qc, shots=shots).result().get_counts()
        out[i] = counts.get("1", 0) / shots
    return out


def sweep_p1_ensemble(
    qubit_model: RabiQubit, ts: np.ndarray, n_realizations: int
) -> np.ndarray:
    """Independent circuit build per shot (one shot each), batched.
    Required for T2 dephasing, which only shows up as an envelope
    once the random phase kicks are averaged across independent
    realisations."""
    sim = AerSimulator()
    out = np.empty(len(ts))
    for i, t in enumerate(ts):
        raw = [
            rabi_circuit(qubit_model, t, measure=True) for _ in range(n_realizations)
        ]
        transpiled = transpile(raw, sim)  # batched compile
        result = sim.run(transpiled, shots=1).result()
        ones = sum(
            int(next(iter(result.get_counts(k).keys()))) for k in range(n_realizations)
        )
        out[i] = ones / n_realizations
    return out


def main() -> None:
    omega = 2 * np.pi * 100e3  # Ca-40, Omega/2pi = 100 kHz
    rabi_period = 2 * np.pi / omega  # 10 us
    shots = 1024
    us = 1e6

    ts_short = np.linspace(0, 2 * rabi_period, 121)  # 2 periods
    ts_long = np.linspace(0, 5 * rabi_period, 40)  # 5 periods, for T2

    rng = np.random.default_rng(42)

    # (a) amplitude + timing noise
    q_amp = RabiQubit(
        omega=omega,
        omega_noise_std=0.05 * omega,
        time_jitter_std=0.05 * rabi_period,
        rng=rng,
    )
    p1_amp = sweep_p1_shots(q_amp, ts_short, shots)

    # (b) detuning delta = Omega
    delta = omega
    q_det = RabiQubit(omega=omega, detuning=delta, rng=rng)
    p1_det = sweep_p1_shots(q_det, ts_short, shots)
    # theory for detuned case: P(|1>) = (Omega^2 / Omega_eff^2) sin^2(Omega_eff t / 2)
    omega_eff = np.sqrt(omega**2 + delta**2)
    p1_det_theory = (omega / omega_eff) ** 2 * np.sin(omega_eff * ts_short / 2) ** 2

    # (c) T2 dephasing. Real Ca-40 T2 is ~100 ms (far longer than shown
    # window); use a deliberately short T2 = 5 us so the envelope decay
    # is visible over a few periods.
    t2_demo = 5e-6
    q_t2 = RabiQubit(omega=omega, t2=t2_demo, rng=rng)
    # T2 requires independent realisations per sample to show the envelope
    p1_t2 = sweep_p1_ensemble(q_t2, ts_long, n_realizations=200)
    # Theory for the one-kick approximation (split drive with one random
    # RZ of variance t/T2 in the middle):
    #   E[P(|1>)](t) = sin^2(Omega t / 2) * (1 + exp(-t/(2 T2))) / 2
    # Qualitatively it's the right dephasing behaviour — contrast
    # collapses to 1/2 at long t — though the exponent differs from
    # the pure-Markovian  exp(-t/T2)  factor by 2x.
    p1_t2_theory = (
        np.sin(omega * ts_long / 2) ** 2 * (1 + np.exp(-ts_long / (2 * t2_demo))) / 2
    )

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharey=True)
    fig.suptitle(
        r"Rabi oscillation — Ca-40, $\Omega/2\pi = 100$ kHz",
        fontsize=13,
        fontweight="bold",
    )

    # (a)
    ax = axes[0]
    ax.plot(
        ts_short * us,
        p1_theory(omega, ts_short),
        "k-",
        lw=2,
        label=r"Theory: $\sin^2(\Omega t/2)$",
    )
    ax.scatter(
        ts_short * us,
        p1_amp,
        s=16,
        color="tomato",
        alpha=0.65,
        label="5% amp + 5% timing noise",
    )
    ax.set_title("(a) amplitude + timing noise")
    ax.set_ylabel(r"$P(|1\rangle)$")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)

    # (b)
    ax = axes[1]
    ax.plot(
        ts_short * us,
        p1_theory(omega, ts_short),
        "k-",
        lw=2,
        alpha=0.5,
        label=r"Ideal ($\delta=0$)",
    )
    ax.plot(
        ts_short * us,
        p1_det_theory,
        "b-",
        lw=2,
        label=rf"Theory, $\delta=\Omega$: max P = {(omega / omega_eff) ** 2:.2f}",
    )
    ax.scatter(ts_short * us, p1_det, s=16, color="tomato", alpha=0.65, label="Shots")
    ax.set_title(r"(b) detuning $\delta = \Omega$  (axis tilts off x)")
    ax.set_ylabel(r"$P(|1\rangle)$")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)

    # (c)
    ax = axes[2]
    ax.plot(
        ts_long * us,
        p1_theory(omega, ts_long),
        "k-",
        lw=2,
        alpha=0.5,
        label=r"Ideal (no $T_2$)",
    )
    ax.plot(
        ts_long * us,
        p1_t2_theory,
        "g-",
        lw=2,
        label=r"Single-kick: $\sin^2\!(\Omega t/2)\cdot(1+e^{-t/2T_2})/2$",
    )
    ax.scatter(
        ts_long * us,
        p1_t2,
        s=16,
        color="tomato",
        alpha=0.65,
        label=f"Shots, $T_2 = {t2_demo * us:.0f}\\,\\mu s$",
    )
    ax.set_title(r"(c) $T_2$ dephasing  (contrast decays with $t$)")
    ax.set_xlabel(r"drive duration  $t$  [$\mu s$]")
    ax.set_ylabel(r"$P(|1\rangle)$")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out = Path(__file__).parent / "rabi_demo.png"
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
