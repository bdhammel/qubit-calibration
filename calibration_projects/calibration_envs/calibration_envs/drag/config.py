"""Config dataclass for the DRAG calibration env."""
from __future__ import annotations

from dataclasses import dataclass

from calibration_envs.core.config import CoreConfig
from calibration_envs.core.physics import t_phi_from_t1_t2


@dataclass
class DragEnvConfig(CoreConfig):
    # --- Noise (fixed for the lifetime of the env) ---
    T1: float = 100e-6                # s, amplitude damping time
    T2: float = 80e-6                 # s, Ramsey dephasing time

    # --- Action ranges (rescaled from [-1, 1]) ---
    # NOTE: beta has units of TIME (seconds) so β·dΩ/dt is dimensionless like Ω.
    # The action range [-5, 5] is interpreted in NANOSECONDS; the env converts
    # to seconds before passing to make_drag_envelope. Typical optimal value for
    # a transmon is β ~ 1/(2π·α) ≈ 0.5 ns, comfortably inside [-5, 5] ns.
    amp_range: tuple[float, float] = (0.05, 0.3)     # dimensionless drive amplitude
    sigma_range: tuple[float, float] = (4.0, 40.0)   # samples
    beta_range: tuple[float, float] = (-5.0, 5.0)    # ns (converted to s internally)
    detuning_range: tuple[float, float] = (-5e-3, 5e-3)  # GHz

    # --- Observation ---
    # None -> exact populations; int -> sample categorical with that many shots.
    shot_noise: int | None = 1024

    # --- Drift (OU on true qubit frequency) ---
    drift_sigma: float = 1e-5         # GHz per step (~10 kHz)
    drift_pullback: float = 0.01      # dimensionless; tau ~ 100 steps

    # --- Episode ---
    max_steps: int = 200

    # --- Reward weights ---
    leakage_weight: float = 10.0
    duration_weight: float = 0.01

    @property
    def T_phi(self) -> float:
        """Pure dephasing time, s: 1/T_phi = 1/T2 - 1/(2*T1). Derived."""
        return t_phi_from_t1_t2(self.T1, self.T2)
