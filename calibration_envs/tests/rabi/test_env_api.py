"""Gymnasium compliance + action/observation contract."""

from __future__ import annotations

import calibration_envs  # noqa: F401
import numpy as np
from calibration_envs.rabi import RabiCalibrationEnv, RabiEnvConfig
from stable_baselines3.common.env_checker import check_env


def test_gymnasium_env_checker() -> None:
    env = RabiCalibrationEnv()
    check_env(env, warn=True, skip_render_check=True)


def test_reset_is_seeded() -> None:
    env = RabiCalibrationEnv()
    obs_a, info_a = env.reset(seed=12345)
    obs_b, info_b = env.reset(seed=12345)
    assert info_a["nu_true"] == info_b["nu_true"]
    assert info_a["T1"] == info_b["T1"]
    assert info_a["T2"] == info_b["T2"]
    np.testing.assert_array_equal(obs_a, obs_b)


def test_action_rescaling_endpoints() -> None:
    cfg = RabiEnvConfig()
    env = RabiCalibrationEnv(cfg)
    low = env._rescale_action(np.array([-1.0, -1.0, -1.0]))
    assert low["amp"] == cfg.amp_range[0]
    assert low["duration_ns"] == cfg.duration_range_ns[0]
    assert low["detuning_MHz"] == cfg.detuning_range_MHz[0]
    high = env._rescale_action(np.array([1.0, 1.0, 1.0]))
    assert high["amp"] == cfg.amp_range[1]
    assert high["duration_ns"] == cfg.duration_range_ns[1]
    assert high["detuning_MHz"] == cfg.detuning_range_MHz[1]


def test_step_returns_well_formed_obs_and_info() -> None:
    env = RabiCalibrationEnv()
    env.reset(seed=0)
    obs, reward, term, trunc, info = env.step(
        np.array([0.0, 0.0, 0.0], dtype=np.float32)
    )
    assert obs.shape == (3,)
    assert obs.dtype == np.float32
    # populations should sum to 1 exactly (multinomial counts / total)
    assert obs.sum() == 1.0
    assert isinstance(reward, float)
    assert 0.0 <= reward <= 1.0
    assert isinstance(term, bool)
    assert isinstance(trunc, bool)
    for key in (
        "fidelity",
        "leakage",
        "nu_true",
        "T1",
        "T2",
        "amp",
        "duration_ns",
        "detuning_MHz",
        "p1_exact",
        "shot_count",
    ):
        assert key in info, f"Missing info key: {key}"


def test_episode_truncates_at_max_steps() -> None:
    cfg = RabiEnvConfig(max_steps=5)
    env = RabiCalibrationEnv(cfg)
    env.reset(seed=0)
    truncated = False
    for i in range(10):
        _, _, _, trunc, _ = env.step(env.action_space.sample())
        if trunc:
            truncated = True
            assert i == 4
            break
    assert truncated
