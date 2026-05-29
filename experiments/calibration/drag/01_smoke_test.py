"""Smoke test: build env, take a hand-tuned action, verify the reward shape.

Expected runtime: < 30 s on a laptop CPU after the first JIT warmup.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import calibration_envs  # noqa: F401  — must import first to configure JAX
from calibration_envs.drag import DragCalibrationEnv, DragEnvConfig


def action_from_physical(
    cfg: DragEnvConfig,
    amp: float,
    sigma_samples: float,
    beta_ns: float,
    detuning_GHz: float,
) -> np.ndarray:
    """Invert the [-1, 1] -> physical rescaling for a hand-set action."""

    def back(val: float, rng: tuple[float, float]) -> float:
        lo, hi = rng
        return 2.0 * (val - lo) / (hi - lo) - 1.0

    return np.array(
        [
            back(amp, cfg.amp_range),
            back(sigma_samples, cfg.sigma_range),
            back(beta_ns, cfg.beta_range),
            back(detuning_GHz, cfg.detuning_range),
        ],
        dtype=np.float32,
    )


def main() -> None:
    cfg = DragEnvConfig(shot_noise=1024)
    env = DragCalibrationEnv(cfg)

    # A hand-tuned roughly-optimal X-gate (no drift).
    a = action_from_physical(
        cfg, amp=0.27, sigma_samples=36.0, beta_ns=0.0, detuning_GHz=0.0
    )

    obs, info = env.reset(seed=42)
    print(f"reset: nu_true = {info['nu_true']:.6f} GHz")
    print(f"obs   = {obs}")

    # First step warms up JIT.
    t0 = time.time()
    obs, r, term, trunc, info = env.step(a)
    warmup_dt = time.time() - t0
    print(f"\n[warmup step] {warmup_dt:.2f} s")
    print(
        f"  F={info['fidelity']:.5f}, leak={info['leakage']:.2e}, "
        f"dur={info['duration_samples']} samples, ν_true={info['nu_true']:.6f}"
    )
    print(
        f"  reward = {r:.3f}  (logF={info['reward_logF']:.3f}, "
        f"leak_pen={info['reward_leakage']:.3f}, dur_pen={info['reward_duration']:.3f})"
    )

    n = 30
    t0 = time.time()
    for _ in range(n):
        env.step(a)
    dt = time.time() - t0
    print(f"\n[{n} steady steps] {dt:.2f} s  ({dt / n * 1e3:.0f} ms/step)")

    print("\nSmoke test PASSED.")


if __name__ == "__main__":
    main()
