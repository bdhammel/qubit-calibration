"""Classical grid-search baseline for X-gate calibration.

Sweep the pulse duration across the env's action space, query
`P(|1>)` at each point, and pick `argmax`. This is the gold-standard
technique an experimentalist uses with no RL at all; any RL agent
should match or beat it.

Also runs `gymnasium.utils.env_checker.check_env` as a smoke test
for API conformance.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from gymnasium.utils.env_checker import check_env

from noisy_qskit import RabiCalibrationEnv


def main() -> None:
    omega_nominal = 2 * np.pi * 100e3  # Ca-40, 100 kHz
    n_grid = 41  # grid points across t in [0, t_max]
    shots = 1024
    seed = 0
    us = 1e6

    # 1. API conformance check. Use max_steps>1 so check_env's
    # determinism probe (which takes multiple steps) doesn't
    # immediately hit truncation.
    check_env(RabiCalibrationEnv(omega_nominal=omega_nominal, max_steps=16, seed=seed))

    # 2. Grid-search episode: one reset, N_grid steps sweeping t.
    env = RabiCalibrationEnv(
        omega_nominal=omega_nominal,
        omega_calibration_error=0.1,
        detuning_std=0.1 * omega_nominal,
        shots_per_action=shots,
        max_steps=n_grid,
        seed=seed,
    )
    _, info = env.reset(seed=seed)
    t_grid = np.linspace(0.0, env.t_max, n_grid)  # s
    p1_grid = np.empty(n_grid)
    stderr_grid = np.empty(n_grid)
    for i, t in enumerate(t_grid):
        obs, reward, _, _, info = env.step(np.array([t], dtype=np.float32))
        p1_grid[i] = reward
        stderr_grid[i] = float(obs[1])

    # 3. argmax + error vs hidden truth.
    i_best = int(np.argmax(p1_grid))
    t_best = float(t_grid[i_best])
    t_true = float(info["ideal_t_pi"])
    err = t_best - t_true

    print(f"true_omega    = {info['true_omega']:.3e} rad/s")
    print(f"true_detuning = {info['true_detuning']:.3e} rad/s")
    print(f"ideal_t_pi    = {t_true * us:.3f} us")
    print(f"t_best (grid) = {t_best * us:.3f} us")
    print(f"error         = {err * us:+.3f} us ({100 * err / t_true:+.2f}%)")
    print(f"P(|1>) @ best = {p1_grid[i_best]:.3f}")

    # 4. Plot.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(t_grid * us, p1_grid, "o-", color="tomato", label="shots")
    ax.fill_between(
        t_grid * us,
        p1_grid - stderr_grid,
        p1_grid + stderr_grid,
        color="tomato",
        alpha=0.2,
        label=r"$\pm1\sigma$",
    )
    ax.axvline(
        t_best * us,
        color="tomato",
        ls="--",
        label=f"$t_{{best}} = {t_best * us:.3f}\\,\\mu s$",
    )
    ax.axvline(
        t_true * us,
        color="k",
        ls=":",
        label=f"$t_\\pi^{{true}} = {t_true * us:.3f}\\,\\mu s$",
    )
    ax.set_xlabel(r"pulse duration $t$ [$\mu s$]")
    ax.set_ylabel(r"$P(|1\rangle)$")
    ax.set_title(
        f"Grid-search calibration  ($N_{{grid}} = {n_grid}$, shots $= {shots}$)"
    )
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    out = Path(__file__).parent / "rabi_grid_search.png"
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
