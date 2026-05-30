"""Grid-search baseline: find (amp, duration) that maximises shot-noised
P(|1>) at zero detuning, no drift, pinned T1/T2.

Provides the target an RL agent needs to match. Expect best reward > 0.95
under low shot noise (shot_count=8192). Useful for understanding the Rabi
fringe structure (theta = 2*pi*r*amp*dur, repeating every 2*pi).
"""

from __future__ import annotations

import sys
import time
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import calibration_envs  # noqa: F401, E402
from calibration_envs.rabi import RabiCalibrationEnv, RabiEnvConfig  # noqa: E402


def main() -> None:
    # No drift, low shot noise, T1/T2 pinned to midpoints.
    T1_mid = float(np.mean(RabiEnvConfig.T1_range_us))
    T2_mid = float(np.mean(RabiEnvConfig.T2_range_us))
    cfg = RabiEnvConfig(
        enable_drift=False,
        shot_count=8192,
        T1_range_us=(T1_mid, T1_mid),
        T2_range_us=(T2_mid, T2_mid),
    )
    env = RabiCalibrationEnv(cfg)
    env.reset(seed=0)

    amps = np.linspace(0.02, 0.30, 15)
    durs_ns = np.linspace(15.0, 80.0, 14)
    det_MHz = 0.0

    def to_action(amp: float, dur_ns: float, det: float) -> np.ndarray:
        def b(v, rng):
            return 2 * (v - rng[0]) / (rng[1] - rng[0]) - 1

        return np.array(
            [
                b(amp, cfg.amp_range),
                b(dur_ns, cfg.duration_range_ns),
                b(det, cfg.detuning_range_MHz),
            ],
            dtype=np.float32,
        )

    best = (-1.0, None)
    t0 = time.time()
    n_evals = 0
    for amp, dur_ns in product(amps, durs_ns):
        # Re-pin nu_true each step (drift disabled, but reset only sets it once).
        env._nu_true = cfg.nu_nominal
        a = to_action(float(amp), float(dur_ns), det_MHz)
        _, r, _, _, info = env.step(a)
        n_evals += 1
        if r > best[0]:
            best = (r, (float(amp), float(dur_ns), info["fidelity"], info["p1_exact"]))

    dt = time.time() - t0
    best_r, (amp, dur_ns, F, p1_exact) = best
    print(f"Evaluated {n_evals} configurations in {dt:.1f} s.")
    print(f"Best: amp={amp:.3f}, duration={dur_ns:.1f} ns")
    print(f"      reward = {best_r:.4f}   p1_exact = {p1_exact:.4f}   F = {F:.4f}")
    print(
        f"      amp*duration = {amp * dur_ns:.2f} ns  "
        f"(theory pi-pulse: {1.0 / (2.0 * cfg.r):.2f} ns)"
    )

    assert best_r > 0.95, f"Grid search failed to beat reward=0.95 (got {best_r:.4f})"
    print("\nBaseline reward > 0.95 achieved.")


if __name__ == "__main__":
    main()
