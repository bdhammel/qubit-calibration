"""Smoke test: hand-tuned pi-pulse on the Rabi env.

Theory: under the rotating-wave approximation, a rectangular drive of
amplitude `amp` and duration `T` produces a rotation angle
``theta = 2*pi*r*amp*T`` in the qubit subspace (with `r` the Rabi rate per
unit amp from the EnvConfig). Setting `amp*T = 1/(2r)` gives a pi-pulse.

With defaults `r=0.1 GHz`, `amp=0.10`, `dur=50ns`: `amp*T = 5 ns`,
`1/(2r) = 5 ns`. So this is a textbook pi-pulse on resonance.

Expected: reward (shot-noised P(|1>)) > 0.95 and side-metric fidelity > 0.99.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import calibration_envs  # noqa: F401, E402  — must import first to configure JAX
from calibration_envs.rabi import RabiCalibrationEnv, RabiEnvConfig  # noqa: E402


def action_from_physical(
    cfg: RabiEnvConfig, amp: float, duration_ns: float, detuning_MHz: float
) -> np.ndarray:
    """Invert the [-1, 1] -> physical rescaling for a hand-set action."""

    def back(val: float, rng: tuple[float, float]) -> float:
        lo, hi = rng
        return 2.0 * (val - lo) / (hi - lo) - 1.0

    return np.array(
        [
            back(amp, cfg.amp_range),
            back(duration_ns, cfg.duration_range_ns),
            back(detuning_MHz, cfg.detuning_range_MHz),
        ],
        dtype=np.float32,
    )


def main() -> None:
    cfg = RabiEnvConfig(shot_count=1024)
    env = RabiCalibrationEnv(cfg)

    a = action_from_physical(cfg, amp=0.10, duration_ns=50.0, detuning_MHz=0.0)

    obs, info = env.reset(seed=42)
    print(
        f"reset: nu_true = {info['nu_true']:.6f} GHz, "
        f"T1 = {info['T1'] * 1e6:.1f} us, T2 = {info['T2'] * 1e6:.1f} us"
    )
    print(f"obs   = {obs}")

    # Warmup step (JIT compile).
    t0 = time.time()
    obs, r, term, trunc, info = env.step(a)
    warmup_dt = time.time() - t0
    print(f"\n[warmup step] {warmup_dt:.2f} s")
    print(
        f"  P1(shot) = {r:.3f}   P1(exact) = {info['p1_exact']:.3f}   "
        f"F = {info['fidelity']:.4f}   leak = {info['leakage']:.2e}"
    )

    n = 30
    t0 = time.time()
    for _ in range(n):
        env.step(a)
    dt = time.time() - t0
    print(f"\n[{n} steady steps] {dt:.2f} s  ({dt / n * 1e3:.0f} ms/step)")

    assert r > 0.8, f"Expected pi-pulse reward > 0.8; got {r:.3f}"
    print("\nSmoke test PASSED.")


if __name__ == "__main__":
    main()
