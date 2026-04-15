"""Rabi-oscillator physical model.

Reference platform: Ca-40 trapped-ion optical qubit (S_{1/2} <-> D_{5/2},
729 nm), with Omega/(2*pi) ~ 100 kHz giving pi-pulses around 5 us. The
model is platform-agnostic — any two-level system driven on resonance
has the same form — but the intended units are SI (seconds, rad/s).
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit


class RabiQubit:
    """A single qubit driven by a microwave/laser pulse, with optional noise.

    On-resonance, an ideal drive has Hamiltonian  H = (Omega / 2) * sigma_x
    and evolves |0> -> RX(Omega * t). Off-resonance (detuned by delta), the
    rotating-frame Hamiltonian picks up a z-component,

        H = (Omega / 2) sigma_x  +  (delta / 2) sigma_z,

    giving a rotation of angle sqrt(Omega^2 + delta^2) * t about the tilted
    axis (Omega, 0, delta). Qiskit's RVGate(vx, vy, vz) rotates by |v|
    about v/|v|, so applying  qc.rv(Omega*t, 0, delta*t, q)  implements
    this evolution directly — with delta = 0 it reduces to RX(Omega*t).

    Units: Omega, delta in rad/s; t, T2 in seconds.

    The "true" parameters live on the instance and are meant to be hidden
    from any calibration agent — the agent only chooses the pulse duration.

    Noise sources (all default to zero / off, i.e. ideal qubit):

    - `omega_noise_std` [rad/s]: Gaussian noise on the realised Rabi
      frequency. Models drive-amplitude drift — microwave DAC noise,
      laser-intensity drift, thermal power fluctuations.
    - `time_jitter_std` [s]: Gaussian noise on the realised pulse
      duration. Models pulse-timing errors — DAC clock jitter, trigger
      skew, analogue pulse-shaper distortion.
    - `detuning` [rad/s]: static drive-frequency offset from resonance.
      Tilts the rotation axis; caps max P(|1>) below 1 and increases
      the oscillation frequency to sqrt(Omega^2 + delta^2).
    - `detuning_noise_std` [rad/s]: Gaussian noise added to detuning
      per call. Models slow frequency drift of the drive or qubit.
    - `t2` [s]: T2 dephasing time. When set, the drive is split into
      two halves with a random Z rotation (angle phi ~ N(0, sqrt(t/T2)))
      inserted in the middle. This is a one-kick stochastic-trajectory
      approximation — not a true Kraus channel — that qualitatively
      reproduces Rabi-contrast decay when the circuit is rebuilt
      independently per shot so the kick is sampled fresh each time.
      Note: the kick must sit *between* rotations to affect Z-basis
      probabilities; a kick after the drive is a global phase on
      |0>/|1> and would be invisible to measurement.

    Noise is sampled fresh on every call to `drive()`. If one built
    circuit is executed for N shots, those shots all see the SAME
    noise realisation — matching how a slow drift feels to the
    experimenter. For shot-independent noise, rebuild the circuit per
    shot.
    """

    def __init__(
        self,
        omega: float,
        omega_noise_std: float = 0.0,
        time_jitter_std: float = 0.0,
        detuning: float = 0.0,
        detuning_noise_std: float = 0.0,
        t2: float | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.omega = omega
        self.omega_noise_std = omega_noise_std
        self.time_jitter_std = time_jitter_std
        self.detuning = detuning
        self.detuning_noise_std = detuning_noise_std
        self.t2 = t2
        self.rng = rng if rng is not None else np.random.default_rng()

    def drive(self, qc: QuantumCircuit, qubit: int, t: float) -> None:
        """Apply a drive pulse of requested duration t [s] on `qubit`.

        Samples fresh (Omega_real, t_real, delta_real) values. When
        `t2` is set, splits the drive into two halves with one random
        Z-kick in the middle (the stochastic-trajectory approximation
        to dephasing during the pulse).
        """
        omega_real = self.rng.normal(self.omega, self.omega_noise_std)
        t_real = self.rng.normal(t, self.time_jitter_std)
        delta_real = self.rng.normal(self.detuning, self.detuning_noise_std)

        vx = omega_real * t_real
        vz = delta_real * t_real

        if self.t2 is not None and self.t2 > 0 and t_real > 0:
            phi = self.rng.normal(0.0, float(np.sqrt(t_real / self.t2)))
            qc.rv(vx / 2, 0.0, vz / 2, qubit)
            qc.rz(phi, qubit)
            qc.rv(vx / 2, 0.0, vz / 2, qubit)
        else:
            qc.rv(vx, 0.0, vz, qubit)
