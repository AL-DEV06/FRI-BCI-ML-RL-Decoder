"""Measure command-conditioned hand pose control with oracle or decoder outputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .commands import Command, DecoderTrial, load_decoder_trials
from .env import RukaPoseEnv


def measure(env, trials, model=None, oracle=False, always_hold=False, seed_start=10000):
    rows = []
    for index, trial in enumerate(trials):
        command = Command.HOLD if always_hold else trial.truth if oracle else trial.command
        observation, _ = env.reset(seed=seed_start + index, options={"command": command})
        initial = env.data.qpos[env.qpos_ids].copy()
        expected = env.open_pose if trial.truth == Command.OPEN else env.closed_pose if trial.truth == Command.CLOSE else initial
        dwell = 0
        while True:
            action = env.scripted_action() if model is None else model.predict(observation, deterministic=True)[0]
            observation, _, terminated, truncated, _ = env.step(action)
            error = env.pose_error(expected)
            dwell = dwell + 1 if error <= .06 else 0
            if terminated or truncated:
                break
        rows.append({"trial_id": trial.trial_id, "truth": trial.truth.name, "command": command.name,
                     "success": bool(dwell >= env.required_dwell), "final_expected_pose_error": error})
    by_class = {c.name: [r for r in rows if r["truth"] == c.name] for c in Command}
    rates = {c: sum(r["success"] for r in group)/len(group) if group else None for c, group in by_class.items()}
    return {"per_class_success": rates,
            "balanced_success": float(np.mean(list(rates.values()))) if all(v is not None for v in rates.values()) else None,
            "per_trial": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-xml", default="third_party/ruka_v2/scene.xml")
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--episodes-per-command", type=int, default=5)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh evaluation output path.")
    if args.episodes_per_command < 1:
        parser.error("--episodes-per-command must be positive")
    if args.predictions:
        trials = load_decoder_trials(args.predictions)
    else:
        trials = [DecoderTrial(f"clean-{i}-{c.name}", c, c, float(c != Command.HOLD))
                  for i in range(args.episodes_per_command) for c in Command]
    model = None
    if args.policy:
        from stable_baselines3 import PPO
        import torch
        torch.set_num_threads(1)
        model = PPO.load(args.policy, device="cpu")
    env = RukaPoseEnv(args.model_xml)
    try:
        results = {"controller": "PPO" if model is not None else "scripted position target",
                   "seed_start": args.seed,
                   "decoded": measure(env, trials, model, seed_start=args.seed),
                   "oracle": measure(env, trials, model, oracle=True, seed_start=args.seed),
                   "always_hold": measure(env, trials, model, always_hold=True, seed_start=args.seed)}
    finally:
        env.close()
    if args.predictions:
        results["decoder_source"] = {"path": str(args.predictions),
                                     "sha256": hashlib.sha256(args.predictions.read_bytes()).hexdigest()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({key: results[key]["per_class_success"] for key in ("decoded", "oracle", "always_hold")}))


if __name__ == "__main__":
    main()
