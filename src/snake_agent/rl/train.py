"""Trains the network with MaskablePPO (started from training/colab_train.ipynb).

Saves the checkpoints, the TensorBoard logs, the best model (best_model.zip)
and its ONNX export (policy.onnx) into the --out folder.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from .env import SnakeEnv
from .export import export_onnx
from .network import SnakeCNN

EVAL_EVERY = 500_000  # environment steps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=30_000_000)
    parser.add_argument("--out", default="runs/ppo")
    parser.add_argument("--resume", help="continue from a saved checkpoint (.zip)")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n_envs = os.cpu_count() or 4
    env = make_vec_env(SnakeEnv, n_envs=n_envs, seed=0, vec_env_cls=SubprocVecEnv)
    eval_env = make_vec_env(SnakeEnv, n_envs=4, seed=10_000, vec_env_cls=DummyVecEnv)

    if args.resume:
        model = MaskablePPO.load(args.resume, env=env, tensorboard_log=str(out / "tb"))
    else:
        model = MaskablePPO(
            "MlpPolicy",
            env,
            learning_rate=lambda progress_remaining: progress_remaining * 3e-4,
            n_steps=512,
            batch_size=2048,
            n_epochs=4,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=dict(
                features_extractor_class=SnakeCNN,
                features_extractor_kwargs=dict(features_dim=256),
                net_arch=dict(pi=[128], vf=[128]),
                normalize_images=False,
            ),
            tensorboard_log=str(out / "tb"),
            seed=0,
            verbose=1,
        )

    per_env = EVAL_EVERY // n_envs
    callbacks = [
        CheckpointCallback(save_freq=per_env * 4, save_path=str(out / "checkpoints"), name_prefix="ppo"),
        # test games every 500k steps, the best model is saved as best_model.zip
        MaskableEvalCallback(
            eval_env,
            eval_freq=per_env,
            n_eval_episodes=20,
            best_model_save_path=str(out),
            log_path=str(out / "eval"),
            deterministic=True,
        ),
    ]
    try:
        model.learn(total_timesteps=args.steps, callback=callbacks, reset_num_timesteps=not args.resume)
    finally:
        model.save(out / "final_model")
        best = out / "best_model.zip"
        export_onnx(best if best.exists() else out / "final_model.zip", out / "policy.onnx")
        env.close()


if __name__ == "__main__":
    main()
