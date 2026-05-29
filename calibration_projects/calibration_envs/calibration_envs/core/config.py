"""Base config shared by every calibration env's physics."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CoreConfig:
    nu_nominal: float = 4.86            # GHz, |0>->|1> transition frequency
    alpha: float = -0.32                # GHz, anharmonicity (negative for transmon)
    r: float = 0.1                      # GHz, Rabi rate at unit drive amplitude
    dt: float = 1.0 / 4.5e9             # s, AWG sample width
    hilbert_dim: int = 3                # qutrit (|0>, |1>, |2>)
    solver_atol: float = 1e-8
    solver_rtol: float = 1e-6
