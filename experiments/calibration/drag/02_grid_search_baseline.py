"""Grid-search baseline: find (amp, σ, β, det) that gives F > 0.99 in the
no-drift case. Provides a target the RL agent should beat (or match).
"""

from __future__ import annotations

import sys
import time
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import calibration_envs  # noqa: F401
from calibration_envs.drag import DragCalibrationEnv, DragEnvConfig


def main() -> None:
    # Disable drift for the grid search by setting drift_sigma/pullback near zero.
    cfg = DragEnvConfig(shot_noise=None, drift_sigma=0.0, drift_pullback=1.0)
    env = DragCalibrationEnv(cfg)
    env.reset(seed=0)
    # Force ν_true exactly to ν_nominal for a clean baseline.
    env._nu_true = cfg.nu_nominal

    amps = np.linspace(0.20, 0.30, 6)
    sigmas = np.array([28.0, 32.0, 36.0, 40.0])
    betas = np.linspace(-2.0, 2.0, 5)
    det_GHz = 0.0  # on-resonance

    def to_action(amp: float, sig_s: float, beta: float, det: float) -> np.ndarray:
        def b(v, r):
            return 2 * (v - r[0]) / (r[1] - r[0]) - 1

        return np.array(
            [
                b(amp, cfg.amp_range),
                b(sig_s, cfg.sigma_range),
                b(beta, cfg.beta_range),
                b(det, cfg.detuning_range),
            ],
            dtype=np.float32,
        )

    best_F = -1.0
    best_params = None
    t0 = time.time()
    n_evals = 0
    for amp, sig_s, beta in product(amps, sigmas, betas):
        # Re-pin nu_true each step so drift doesn't mess with the grid search.
        env._nu_true = cfg.nu_nominal
        a = to_action(float(amp), float(sig_s), float(beta), det_GHz)
        _, _, _, _, info = env.step(a)
        n_evals += 1
        if info["fidelity"] > best_F:
            best_F = info["fidelity"]
            best_params = (amp, sig_s, beta, info["leakage"], info["duration_samples"])
    dt = time.time() - t0

    amp, sig_s, beta, leak, dur = best_params
    print(f"Evaluated {n_evals} configurations in {dt:.1f} s.")
    print(
        f"Best: amp={amp:.3f}, σ={sig_s:.1f} samples ({sig_s * cfg.dt * 1e9:.2f} ns), "
        f"β={beta:.2f} ns"
    )
    print(f"      duration={dur} samples ({dur * cfg.dt * 1e9:.1f} ns)")
    print(f"      F = {best_F:.5f}, leakage = {leak:.2e}")
    assert best_F > 0.99, f"Grid search failed to beat F=0.99 (got {best_F:.4f})"
    print("\nBaseline F > 0.99 achieved.")


if __name__ == "__main__":
    main()
