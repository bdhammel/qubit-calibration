# IQ Pulses and the Rotating Frame

How I/Q drive components map to Bloch sphere rotation axes, and why phase = axis.

Context: came up while learning [[DRAG_Calibration]] — the derivative correction sits on the Q channel because that's where the leakage error lives.

---

## I and Q — what they are

A microwave drive pulse is one scalar voltage on a coax, written as:

$$V(t) = I(t)\cos(\omega t) + Q(t)\sin(\omega t)$$

- **I (in-phase)** = envelope on the cosine carrier
- **Q (quadrature)** = envelope on the sine carrier (90° phase-shifted)
- $\omega$ is the carrier frequency (~5 GHz for transmons), fixed by hardware
- $I(t), Q(t)$ are the slow envelopes (~MHz), what you actually shape via DACs
- IQ mixer combines them with the carrier to produce the final pulse

Single voltage waveform — **not** two physical signals. The "orthogonality" is in signal phase, not real space. Not the same as optical polarization, even though the math (two orthogonal basis components + relative phase) looks identical.

---

## Phase = temporal offset, expressed as an angle

$$\cos(\omega(t - \Delta t)) = \cos(\omega t - \omega \Delta t) = \cos(\omega t - \varphi)$$

So $\varphi = \omega \Delta t$. A 90° phase shift at 5 GHz = 50 ps delay.

- Phase is dimensionless, frequency-independent → preferred in hardware
- For monochromatic signals, phase shift ≡ time delay
- For broadband signals they diverge — different frequencies pick up different phase from the same delay (dispersion)

---

## Why phase becomes the rotation axis (rotating frame)

**Lab frame:** qubit precesses around Z at $\omega_{01}$. Drive oscillates at $\omega \approx \omega_{01}$. Both spin fast — useless picture.

**Rotating frame** (rotate at $\omega_{01}$ via $U = e^{i\omega_{01}t \sigma_z/2}$):
- Qubit's natural precession freezes — Bloch vector sits still
- Drive becomes a **static vector** in the XY plane
- Its direction = the phase $\varphi$ of the lab-frame pulse

After RWA, dropping fast-rotating terms:

$$H_{\text{rot}} = \frac{\Omega}{2}\left[\cos(\varphi)\,\sigma_x + \sin(\varphi)\,\sigma_y\right]$$

- $\varphi = 0$ (pure I, cosine) → $H \propto \sigma_x$ → rotation around **X**
- $\varphi = 90°$ (pure Q, sine) → $H \propto \sigma_y$ → rotation around **Y**
- Arbitrary $\varphi$ → axis in XY plane at angle $\varphi$

**Chain:** lab-frame time offset → lab-frame phase → static vector angle in rotating frame → Hamiltonian direction → Bloch sphere rotation axis.

A static field along an axis in the rotating frame = Hamiltonian along that axis = rotation around it. Standard QM, just need the rotating frame to see the field as static.

---

## Strobe-light intuition

You're on a carousel spinning at $\omega_{01}$. Someone flashes a strobe at the same rate.
- Flash when you face north → light always appears from north
- Flash a quarter-period later → light always appears from east

Timing delay in the lab → fixed direction in the rotating frame. That's what phase does to the drive vector.

---

## Why DRAG puts the derivative on Q

- The $|1\rangle \leftrightarrow |2\rangle$ leakage from a pure-X (I-only) pulse picks up a 90° phase from being off-resonant by the anharmonicity $\alpha$
- The resulting error on the Bloch sphere points along **Y**
- Cancel a Y-like error with a Y-direction correction → put it on the **Q channel**
- That's the entire reason for the I/Q split in DRAG — it's not arbitrary

See [[DRAG_Calibration]] for the leakage mechanism.

---

## See also
- [[DRAG_Calibration]] — uses the I/Q decomposition to cancel leakage
- [[X_Gate]] — single-qubit rotation; Rabi frequency $\Omega$
- [[Gates]] — parameter taxonomy (controls/latents/observables)
