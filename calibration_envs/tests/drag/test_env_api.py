"""Gymnasium environment compliance + reproducibility."""

from __future__ import annotations

import calibration_envs  # noqa: F401
import numpy as np
from calibration_envs.drag import DragCalibrationEnv, DragEnvConfig
from stable_baselines3.common.env_checker import check_env


def test_gymnasium_env_checker() -> None:
    env = DragCalibrationEnv()
    check_env(env, warn=True, skip_render_check=True)


def test_reset_is_seeded() -> None:
    """Two resets with the same seed give the same nu_true and obs."""
    env = DragCalibrationEnv()
    obs_a, info_a = env.reset(seed=12345)
    obs_b, info_b = env.reset(seed=12345)
    assert info_a["nu_true"] == info_b["nu_true"]
    np.testing.assert_array_equal(obs_a, obs_b)


def test_action_rescaling_endpoints() -> None:
    cfg = DragEnvConfig()
    env = DragCalibrationEnv(cfg)
    # action = -1 should hit the low end of every range
    low = env._rescale_action(np.array([-1.0, -1.0, -1.0, -1.0]))
    assert low["amp"] == cfg.amp_range[0]
    assert low["sigma_samples"] == cfg.sigma_range[0]
    assert low["beta_ns"] == cfg.beta_range[0]
    assert low["detuning_GHz"] == cfg.detuning_range[0]
    # action = +1 should hit the high end
    high = env._rescale_action(np.array([1.0, 1.0, 1.0, 1.0]))
    assert high["amp"] == cfg.amp_range[1]
    assert high["sigma_samples"] == cfg.sigma_range[1]
    assert high["beta_ns"] == cfg.beta_range[1]
    assert high["detuning_GHz"] == cfg.detuning_range[1]


def test_step_returns_well_formed_obs_and_info() -> None:
    env = DragCalibrationEnv()
    env.reset(seed=0)
    obs, reward, term, trunc, info = env.step(
        np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    )
    assert obs.shape == (3,)
    assert obs.dtype == np.float32
    # populations should sum to 1 (within shot-noise tolerance)
    assert 0.95 < obs.sum() <= 1.0 + 1e-6
    assert isinstance(reward, float)
    assert isinstance(term, bool)
    assert isinstance(trunc, bool)
    for key in (
        "fidelity",
        "leakage",
        "nu_true",
        "amp",
        "sigma_samples",
        "beta_ns",
        "detuning_GHz",
        "duration_samples",
    ):
        assert key in info, f"Missing info key: {key}"


def test_episode_truncates_at_max_steps() -> None:
    cfg = DragEnvConfig(max_steps=5)
    env = DragCalibrationEnv(cfg)
    env.reset(seed=0)
    truncated = False
    for i in range(10):
        _, _, term, trunc, _ = env.step(env.action_space.sample())
        if trunc:
            truncated = True
            assert i == 4, f"Truncation should happen on step index 4; got {i}"
            break
    assert truncated, "Env never truncated within max_steps"
