"""Visualize the drift process and the effect of an un-corrected pulse.

Runs the env with a fixed (good for nominal qubit) action for many steps and
plots:
  - ν_true(t)
  - fidelity(t)        (degrades as drift accumulates)
  - leakage(t)

Requires matplotlib. If headless, saves PNGs to the same directory.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import calibration_envs  # noqa: F401
from calibration_envs.drag import DragCalibrationEnv, DragEnvConfig


def main() -> None:
    cfg = DragEnvConfig(shot_noise=None, max_steps=500)
    env = DragCalibrationEnv(cfg)
    env.reset(seed=7)

    # Fixed "best for nominal qubit" action — does NOT chase drift.
    def to_action(amp, sig, beta, det):
        def b(v, r):
            return 2 * (v - r[0]) / (r[1] - r[0]) - 1

        return np.array(
            [
                b(amp, cfg.amp_range),
                b(sig, cfg.sigma_range),
                b(beta, cfg.beta_range),
                b(det, cfg.detuning_range),
            ],
            dtype=np.float32,
        )

    a_fixed = to_action(0.27, 36.0, 0.0, 0.0)

    nu_hist, F_hist, leak_hist = [], [], []
    for _ in range(cfg.max_steps):
        _, _, _, trunc, info = env.step(a_fixed)
        nu_hist.append(info["nu_true"])
        F_hist.append(info["fidelity"])
        leak_hist.append(info["leakage"])
        if trunc:
            break

    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    axes[0].plot(nu_hist)
    axes[0].axhline(
        cfg.nu_nominal, color="k", linestyle="--", alpha=0.4, label="ν_nominal"
    )
    axes[0].set_ylabel("ν_true (GHz)")
    axes[0].legend()
    axes[1].plot(F_hist, color="tab:orange")
    axes[1].set_ylabel("Fidelity")
    axes[2].plot(leak_hist, color="tab:red")
    axes[2].set_ylabel("Leakage  P(|2⟩)")
    axes[2].set_xlabel("step")
    fig.suptitle(
        "Fixed pulse, drifting qubit — fidelity should degrade without compensation"
    )
    fig.tight_layout()

    out = Path(__file__).resolve().parent / "03_drift_visualization.png"
    fig.savefig(out, dpi=120)
    print(f"Saved figure to {out}")
    try:
        plt.show()
    except Exception:  # headless
        pass


if __name__ == "__main__":
    main()
