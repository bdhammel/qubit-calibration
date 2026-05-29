"""OU drift — stationary distribution properties."""

from __future__ import annotations

import calibration_envs  # noqa: F401
import numpy as np
from calibration_envs.core import drift
from calibration_envs.drag.config import DragEnvConfig


def test_ou_stationary_statistics() -> None:
    """After many steps, the OU process should hover near ν_nominal with the
    predicted stationary standard deviation."""
    cfg = DragEnvConfig()
    rng = np.random.default_rng(0)
    nu = cfg.nu_nominal
    history = []
    burn_in = 1000
    n_samples = 10_000
    for _ in range(burn_in):
        nu = drift.ou_step(nu, cfg.nu_nominal, cfg.drift_sigma, cfg.drift_pullback, rng)
    for _ in range(n_samples):
        nu = drift.ou_step(nu, cfg.nu_nominal, cfg.drift_sigma, cfg.drift_pullback, rng)
        history.append(nu)
    history = np.asarray(history)
    mean = history.mean()
    std = history.std()
    expected_std = drift.ou_stationary_std(cfg.drift_sigma, cfg.drift_pullback)
    # OU samples are highly correlated (corr time ~ 1/pullback = 100 steps), so
    # the naive standard error σ/√N underestimates. Use σ_stationary as the
    # threshold instead — the mean should sit well within one stationary σ.
    assert abs(mean - cfg.nu_nominal) < expected_std, (
        f"OU mean drifted from ν_nominal by > 1σ; got mean={mean}, σ={expected_std}"
    )
    np.testing.assert_allclose(std, expected_std, rtol=0.05)


def test_sample_initial_nu_is_in_range() -> None:
    cfg = DragEnvConfig()
    rng = np.random.default_rng(42)
    half_range = 5.0 * cfg.drift_sigma * np.sqrt(1.0 / (2.0 * cfg.drift_pullback))
    for _ in range(1000):
        nu0 = drift.sample_initial_nu(
            cfg.nu_nominal, cfg.drift_sigma, cfg.drift_pullback, rng
        )
        assert cfg.nu_nominal - half_range <= nu0 <= cfg.nu_nominal + half_range
