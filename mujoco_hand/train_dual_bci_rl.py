"""CPU-only dual-decoder PPO experiments; run from the project root."""

import os
for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import argparse
import copy
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback, CallbackList
from stable_baselines3.common.logger import configure

from .dual_bci_env import load_config
from .dual_eeg_sampler import ROOT, DualEEGTrialSampler
from .rl_common import episode_suite, make_vector


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def code_hashes():
    paths = list((ROOT/"mujoco_hand").glob("*.py")) + list((ROOT/"configs").glob("mujoco_dual*.json"))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


class SaveBestNormalization(BaseCallback):
    def __init__(self, directory):
        super().__init__()
        self.directory = Path(directory)

    def _on_step(self):
        self.model.get_vec_normalize_env().save(str(self.directory/"best_vec_normalize.pkl"))
        save_json(self.directory/"best_checkpoint.json", {"timesteps": self.num_timesteps,
                  "validation_return": self.parent.best_mean_reward,
                  "normalization": "best_vec_normalize.pkl"})
        return True


class FixedSuiteEvalCallback(EvalCallback):
    def _on_step(self):
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            self.eval_env.env_method("restart_suite")
        return super()._on_step()


class ProgressCallback(BaseCallback):
    def _on_step(self):
        if self.num_timesteps % 10000 == 0:
            print(f"TRAINING {self.num_timesteps} environment steps", flush=True)
        return True


def train_variant(name, seed, env_config, settings, output, recurrent=False):
    directory = output/f"{name}_seed{seed}"
    directory.mkdir()
    (directory/"monitor").mkdir()
    synergy = name == "synergy3"
    train = make_vector(env_config, settings, synergy=synergy, log_dir=directory/"monitor", stacked=not recurrent)
    validation_suite = episode_suite(settings["validation_seed_base"], settings["validation_episodes_per_profile"])
    validation = make_vector(env_config, settings, synergy=synergy, training=False,
                             suite=validation_suite, stacked=not recurrent)
    train.seed(seed)
    options = copy.deepcopy(settings["ppo"])
    architecture = options.pop("net_arch")
    algorithm = PPO
    if recurrent:
        from sb3_contrib import RecurrentPPO
        algorithm = RecurrentPPO
    model = algorithm("MlpLstmPolicy" if recurrent else "MlpPolicy", train, seed=seed, device="cpu",
                      policy_kwargs={"net_arch": architecture}, verbose=0, **options)
    model.set_logger(configure(str(directory), ["csv", "json"]))
    callback = FixedSuiteEvalCallback(validation, callback_on_new_best=SaveBestNormalization(directory),
                  best_model_save_path=str(directory), log_path=str(directory/"validation"),
                  eval_freq=max(1, settings["validation_interval_steps"]//settings["n_envs"]),
                  n_eval_episodes=len(validation_suite), deterministic=True, verbose=1)
    print(f"START {name} seed={seed} budget={settings['total_timesteps']}", flush=True)
    started = time.perf_counter()
    try:
        model.learn(total_timesteps=settings["total_timesteps"], callback=CallbackList([callback, ProgressCallback()]))
        elapsed = time.perf_counter()-started
        model.save(str(directory/"final_model.zip"))
        train.save(str(directory/"vec_normalize.pkl"))
        result = {"variant": name, "seed": seed, "actual_timesteps": model.num_timesteps,
                  "wall_seconds": elapsed, "environment_steps_per_second": model.num_timesteps/elapsed,
                  "best_validation_return": callback.best_mean_reward,
                  "final_validation_return": callback.last_mean_reward, "synergy": synergy,
                  "recurrent": recurrent, "directory": str(directory.relative_to(ROOT)),
                  "best": {"model": "best_model.zip", "normalization": "best_vec_normalize.pkl"},
                  "final": {"model": "final_model.zip", "normalization": "vec_normalize.pkl"}}
        save_json(directory/"training_summary.json", result)
        print(f"FINISHED {name}: {model.num_timesteps} steps in {elapsed:.1f}s", flush=True)
        return result
    finally:
        model.logger.close()
        train.close()
        validation.close()


def benchmark(env_config, settings):
    results = []
    for count, backend in [(1, "dummy"), (4, "subproc")]:
        cfg = dict(settings, n_envs=count, vec_backend=backend)
        vec = make_vector(env_config, cfg)
        vec.seed(999)
        vec.reset()
        started = time.perf_counter()
        for _ in range(128):
            vec.step(np.zeros((count, 20), dtype=np.float32))
        seconds = time.perf_counter()-started
        vec.close()
        results.append({"n_envs": count, "backend": backend, "steps": 128*count,
                        "seconds": seconds, "fps": 128*count/seconds})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/mujoco_dual_bci_rl.json")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    settings = json.loads((ROOT/args.config).read_text())
    if args.steps is not None:
        settings["total_timesteps"] = args.steps
    output = ROOT/settings["output_dir"]
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing nonempty experiment directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(settings["torch_threads"])
    env_config = load_config(ROOT/settings["environment_config"])
    env_config.update(sampling_mode=settings["sampling_mode"], concurrent_policy=settings["concurrent_policy"],
                      full_rl_training_authorized=True)
    # Read-only loader authenticates all frozen inputs before and after the run.
    DualEEGTrialSampler(env_config)
    save_json(output/"environment_snapshot.json", env_config)
    hashes=code_hashes()
    save_json(output/"code_hashes_at_start.json", hashes)
    for relative,expected in hashes.items():
        data=(ROOT/relative).read_bytes()
        if hashlib.sha256(data).hexdigest()!=expected:
            raise RuntimeError("Source changed while snapshotting")
        destination=output/"source_at_start"/relative
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_bytes(data)
    from .verify_dual_bci_rl import frozen_hashes
    save_json(output/"frozen_input_hashes_before.json", frozen_hashes())
    versions = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}
    save_json(output/"environment_versions.json", {"python": platform.python_version(), "packages": versions,
              "logical_cores": os.cpu_count(), "torch_threads": torch.get_num_threads()})
    results = benchmark(env_config, settings)
    save_json(output/"vector_benchmark.json", results)
    fastest = max(results, key=lambda x:x["fps"])
    settings.update(n_envs=fastest["n_envs"], vec_backend=fastest["backend"])
    # Preserve identical rollout size and minibatches if a single worker is faster.
    settings["ppo"]["n_steps"] = 1000//settings["n_envs"]
    save_json(output/"config_snapshot.json", settings)
    print(f"VECTOR BENCHMARK {results}; selected {fastest['backend']} x{fastest['n_envs']}", flush=True)
    training = []
    variants = [("native20", False), ("synergy3", False)]
    recurrent_available = importlib.util.find_spec("sb3_contrib") is not None
    if recurrent_available:
        variants.append(("recurrent20", True))
    save_json(output/"recurrent_status.json", {"available": recurrent_available,
              "status": "enabled" if recurrent_available else "skipped: sb3-contrib absent; packages preserved"})
    for name, recurrent in variants:
        for seed in settings["training_seeds"]:
            training.append(train_variant(name, seed, env_config, settings, output, recurrent))
            save_json(output/"training_summary.json", training)
    DualEEGTrialSampler(env_config)
    if not args.train_only:
        from .eval_dual_bci import run_evaluation
        run_evaluation(output)


if __name__ == "__main__":
    main()
