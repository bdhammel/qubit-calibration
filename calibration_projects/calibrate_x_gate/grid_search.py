"""Classical grid-search baseline for the NoiseModel-backed X-gate env.

Same spirit as `calibration_projects/calibrate_rabi/grid_search.py`, but
this one drives `XGateCalibrationEnv`, whose noise is implemented with
`qiskit_aer.noise.NoiseModel` rather than a hand-written physics model.

The sweep shows two separate effects:

  * the peak of P(|1>) sits at theta* = pi - epsilon (coherent
    miscalibration — the agent's calibration target),
  * the peak height is strictly less than 1 (thermal T1/T2 ceiling —
    the noise floor the agent cannot beat).

We deliberately use a slow gate (gate_time_ns=500) against shorter
T1/T2 (20-40 us) so the thermal floor is visible in the plot. With
realistic superconducting values (50 ns gate, 100 us T1) the thermal
infidelity is <<1% and gets buried under shot noise.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from gymnasium.utils.env_checker import check_env

from noisy_qskit import XGateCalibrationEnv


def main() -> None:
    n_grid = 41  # grid points across theta in [0, 2*pi]
    shots = 2048
    seed = 0

    # 1. API conformance check.
    check_env(XGateCalibrationEnv(max_steps=16, seed=seed))

    # 2. Grid-search episode: one reset, n_grid steps sweeping theta.
    env = XGateCalibrationEnv(
        sigma_epsilon=0.15,  # rad, visible coherent miscalibration
        t1_range_us=(20.0, 40.0),  # us
        t2_range_us=(10.0, 30.0),  # us
        gate_time_ns=500.0,  # ns, slow gate so thermal floor is visible
        shots_per_action=shots,
        max_steps=n_grid,
        seed=seed,
    )
    _, info = env.reset(seed=seed)
    theta_grid = np.linspace(0.0, env.theta_max, n_grid)  # rad
    p1_grid = np.empty(n_grid)
    stderr_grid = np.empty(n_grid)
    for i, theta in enumerate(theta_grid):
        obs, reward, _, _, info = env.step(np.array([theta], dtype=np.float32))
        p1_grid[i] = reward
        stderr_grid[i] = float(obs[1])

    # 3. argmax + error vs hidden truth.
    i_best = int(np.argmax(p1_grid))
    theta_best = float(theta_grid[i_best])
    theta_true = float(info["true_theta_star"])
    err = theta_best - theta_true

    print(f"true_epsilon    = {info['true_epsilon']:+.4f} rad")
    print(f"true_theta_star = {theta_true:.4f} rad  (= pi - epsilon)")
    print(
        f"theta_best      = {theta_best:.4f} rad  (grid resolution "
        f"{env.theta_max / (n_grid - 1):.4f})"
    )
    print(f"error           = {err:+.4f} rad ({100 * err / theta_true:+.2f}%)")
    print(f"P(|1>) @ best   = {p1_grid[i_best]:.3f}")
    print(f"true_T1         = {info['true_t1_us']:.2f} us")
    print(f"true_T2         = {info['true_t2_us']:.2f} us")
    print(f"gate_time       = {info['gate_time_ns']:.1f} ns")

    # Thermal ceiling estimate: ideal (coherent-only) peak height,
    # obtained analytically from thermal_relaxation_error applied at
    # theta = theta_star on state |0>. For T2 <= T1 the probability
    # of ending in |1> after a perfect pi rotation is
    #     P_max = 0.5 * (1 + exp(-t/T2) - (1 - exp(-t/T1)))  (approx)
    # but we just report the observed peak; the point is it's < 1.

    # 4. Plot.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(theta_grid, p1_grid, "o-", color="steelblue", label="shots")
    ax.fill_between(
        theta_grid,
        p1_grid - stderr_grid,
        p1_grid + stderr_grid,
        color="steelblue",
        alpha=0.2,
        label=r"$\pm1\sigma$",
    )
    ax.axvline(
        theta_best,
        color="steelblue",
        ls="--",
        label=rf"$\theta_{{best}} = {theta_best:.3f}$",
    )
    ax.axvline(
        theta_true,
        color="k",
        ls=":",
        label=rf"$\theta^* = \pi - \epsilon = {theta_true:.3f}$",
    )
    ax.axhline(1.0, color="grey", lw=0.5)
    ax.set_xlabel(r"RX rotation angle $\theta$ [rad]")
    ax.set_ylabel(r"$P(|1\rangle)$")
    ax.set_title(
        f"X-gate NoiseModel grid search "
        f"($N_{{grid}}={n_grid}$, shots$={shots}$, "
        f"$T_1={info['true_t1_us']:.0f}\\,\\mu s$, "
        f"$T_2={info['true_t2_us']:.0f}\\,\\mu s$)"
    )
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower center", fontsize=9)
    fig.tight_layout()
    out = Path(__file__).parent / "x_gate_grid_search.png"
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
