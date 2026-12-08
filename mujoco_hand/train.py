"""Train a fresh PPO controller for the RUKA-v2 OPEN/CLOSE/HOLD task."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
import torch

from .env import RukaPoseEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-xml", default="third_party/ruka_v2/scene.xml")
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verbose", type=int, choices=(0, 1, 2), default=1)
    parser.add_argument("--output", type=Path, default=Path("outputs/ruka_v2/train"))
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    env = RukaPoseEnv(args.model_xml)
    try:
        torch.set_num_threads(1)
        check_env(env, warn=True)
        model = PPO("MlpPolicy", env, seed=args.seed, n_steps=256, batch_size=64,
                    learning_rate=3e-4, gamma=.98, verbose=args.verbose, device="cpu")
        model.learn(total_timesteps=args.steps)
        model.save(args.output / "policy.zip")
        manifest = {"seed": args.seed, "requested_steps": args.steps, "actual_steps": model.num_timesteps,
                    "model_xml": str(Path(args.model_xml).resolve()), "task": "command-conditioned pose tracking",
                    "action_joint_count": len(env.finger_controls), "episode_seconds": env.horizon * env.control_seconds}
        manifest["model_sha256"] = hashlib.sha256(Path(args.model_xml).read_bytes()).hexdigest()
        manifest["versions"] = {name: version(name) for name in ("mujoco", "gymnasium", "stable-baselines3", "torch", "numpy")}
        manifest["environment_sha256"] = hashlib.sha256(Path(__file__).with_name("env.py").read_bytes()).hexdigest()
        manifest["asset_manifest"] = json.loads((Path(args.model_xml).parent / "manifest.json").read_text(encoding="utf-8"))
        (args.output / "training.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
        print(f"Saved {model.num_timesteps} training steps to {args.output}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
