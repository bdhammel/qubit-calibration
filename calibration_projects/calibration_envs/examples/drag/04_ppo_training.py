"""Sanity-check PPO training on the env.

This is intentionally small — 50k steps, a single env. The point isn't to
prove RL solves the task, just that mean episode return improves over
training. For real training, scale up n_envs, use SubprocVecEnv, and tune.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import EvalCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402

import calibration_envs  # noqa: F401, E402
from calibration_envs.drag import DragCalibrationEnv, DragEnvConfig  # noqa: E402


def main() -> None:
    cfg = DragEnvConfig(shot_noise=1024, max_steps=50)
    env = Monitor(DragCalibrationEnv(cfg))
    eval_env = Monitor(DragCalibrationEnv(cfg))

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        n_steps=128,            # small rollout — each env step costs ~300 ms
        batch_size=64,
        learning_rate=3e-4,
        gamma=0.99,
        seed=0,
    )

    callback = EvalCallback(
        eval_env,
        best_model_save_path=None,
        log_path=None,
        eval_freq=512,
        n_eval_episodes=3,
        deterministic=True,
        verbose=0,
    )

    print("Starting PPO training (50k steps; expect ~hours on CPU due to solver cost)…")
    model.learn(total_timesteps=50_000, callback=callback)
    print("Training complete.")

    # Roll out the trained policy for a quick sanity check
    obs, _ = eval_env.reset(seed=123)
    Fs = []
    for _ in range(cfg.max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, term, trunc, info = eval_env.step(action)
        Fs.append(info["fidelity"])
        if term or trunc:
            break
    print(f"Trained policy mean F over rollout: {np.mean(Fs):.4f}")


if __name__ == "__main__":
    main()
