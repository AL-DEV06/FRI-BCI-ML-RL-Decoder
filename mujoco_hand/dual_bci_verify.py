"""Audit empirical sampling, RUKA observation contracts and two PPO rollouts."""

import argparse
from collections import Counter
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np

from .dual_bci_env import DualBCIEnv, load_config
from .dual_eeg_sampler import HAND, WRIST, INTENTS, LABELS, ROOT, DualEEGTrialSampler, digest


def empirical_fidelity(config, n=25000, seed=20261202, tolerance=.015):
    if n < 20000:
        raise ValueError("Empirical verification requires at least 20,000 samples per intent.")
    cfg = copy.deepcopy(config)
    cfg["sampling_mode"] = "pooled_empirical"
    sampler = DualEEGTrialSampler(cfg, np.random.default_rng(seed))
    report = {}
    for task in [HAND, WRIST]:
        table = {}
        for intent in INTENTS[task]:
            source = sampler.pooled[task][intent]
            reference = Counter((r.emitted_command, r.child_command) for r in source)
            sampled = Counter((row.emitted_command, row.child_command) for row in
                              (sampler.sample(task, intent) for _ in range(n)))
            pairs = [(emitted, child) for emitted in LABELS[task] for child in LABELS[task][1:]]
            error = max(abs(sampled[pair]/n-reference[pair]/len(source)) for pair in pairs)
            assert error <= tolerance, (task, intent, error)
            expected_emission = [sum(count for (emitted, _), count in reference.items() if emitted == label)/len(source) for label in LABELS[task]]
            observed_emission = [sum(count for (emitted, _), count in sampled.items() if emitted == label)/n for label in LABELS[task]]
            assert np.max(np.abs(np.array(expected_emission)-observed_emission)) <= tolerance
            expected_forwarded = sum(count for (emitted, _), count in reference.items() if emitted != "HOLD")
            observed_forwarded = sum(count for (emitted, _), count in sampled.items() if emitted != "HOLD")
            true_command = intent if intent != "REST" else "HOLD"
            expected_correct = sum(count for (emitted, _), count in reference.items() if emitted == true_command)
            observed_correct = sum(count for (emitted, _), count in sampled.items() if emitted == true_command)
            expected_accuracy = expected_correct/expected_forwarded if intent != "REST" and expected_forwarded else None
            observed_accuracy = observed_correct/observed_forwarded if intent != "REST" and observed_forwarded else None
            if expected_accuracy is not None:
                assert abs(expected_accuracy-observed_accuracy) <= tolerance
            table[intent] = {"source_records": len(source), "sampled_ticks": n,
                "emission_order": list(LABELS[task]), "expected_emission": expected_emission, "sampled_emission": observed_emission,
                "expected_forwarded_accuracy": expected_accuracy, "sampled_forwarded_accuracy": observed_accuracy,
                "joint_emitted_child": [{"emitted": pair[0], "child": pair[1], "expected": reference[pair]/len(source),
                                          "sampled": sampled[pair]/n} for pair in pairs], "maximum_joint_error": error}
        report[task] = table
    return {"passed": True, "n_per_intent": n, "total_ticks": n*8, "tolerance": tolerance,
            "seed": seed, "tables": report, "provenance": sampler.provenance}


def verify_environment(config):
    from gymnasium.utils.env_checker import check_env
    env = DualBCIEnv(config)
    try:
        check_env(env, skip_render_check=True)
        mapping = env.mapping()
        action_rng = np.random.default_rng(314)
        episodes, ticks, clipped = 5, 0, 0
        for episode in range(episodes):
            obs, _ = env.reset(seed=400+episode)
            done = False
            while not done:
                action = action_rng.uniform(-1, 1, env.action_space.shape).astype(np.float32)
                obs, reward, terminated, truncated, info = env.step(action)
                assert env.observation_space.contains(obs) and np.isfinite(reward)
                assert not terminated
                clipped += int(info["observation_clipped"])
                ticks += 1
                done = terminated or truncated
        # Counterfactual oracle check: mutate hidden goals/intents while keeping
        # exactly the same physical state, previous action and EEG packet.
        env.reset(seed=8)
        before = env._observation().copy()
        env.schedule[0]["hand_intent"] = "CLOSE"
        env.schedule[0]["wrist_intent"] = "WRIST_ULNAR"
        env._set_phase(0)
        env.hand_goal[:] = env.base.low
        env.wrist_goal[:] = .123
        np.testing.assert_array_equal(before, env._observation())
        return {"gym_check_env": "passed", "random_episodes": episodes, "random_ticks": ticks,
                "finite_observations_and_rewards": True, "counterfactual_oracle_check": "passed",
                "clipped_observation_ticks": clipped, "mapping": mapping}
    finally:
        env.close()


def ppo_smoke(config):
    if importlib.util.find_spec("stable_baselines3") is None:
        return {"status": "skipped", "reason": "stable-baselines3 unavailable"}
    from stable_baselines3 import PPO
    cfg = copy.deepcopy(config)
    cfg["episode_ticks"] = 16
    env = DualBCIEnv(cfg)
    try:
        model = PPO("MlpPolicy", env, n_steps=16, batch_size=16, n_epochs=1, seed=17,
                    policy_kwargs={"net_arch": [16, 16]}, device="cpu", verbose=0)
        model.learn(total_timesteps=32)
        assert model.num_timesteps == 32
        return {"status": "passed", "rollouts": 2, "steps_per_rollout": 16, "total_steps": 32,
                "checkpoint_saved": False, "full_policy_training": False}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/mujoco_dual_bci.json"))
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/mujoco_dual_bci_20261202")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = load_config(args.config)
    snapshot = {str(ROOT / entry["path"]): entry["sha256"] for entry in
                [config["inputs"]["hand_registry"], *config["inputs"]["wrist_lock"], *config["inputs"]["wrist_predictions"]]}
    sampled = empirical_fidelity(config)
    (args.output / "empirical_fidelity.json").write_text(json.dumps(sampled, indent=2)+"\n")
    print("Joint empirical fidelity passed: 25,000 samples per intent, 200,000 total.", flush=True)
    environment = verify_environment(config)
    smoke = ppo_smoke(config)
    for path, expected in snapshot.items():
        assert digest(path) == expected
    # Reload verifies every frozen hand manifest entry as well as wrist locks.
    DualEEGTrialSampler(config)
    source_files = [ROOT / "mujoco_hand" / name for name in ["dual_eeg_sampler.py", "dual_bci_env.py", "dual_bci_verify.py"]]
    result = {"config": config, "config_sha256": digest(args.config), "source_sha256": {str(p): digest(p) for p in source_files},
              "empirical_fidelity": {key: sampled[key] for key in ["passed", "n_per_intent", "total_ticks", "tolerance"]},
              "environment": environment, "ppo_smoke": smoke, "frozen_inputs_unchanged": True}
    (args.output / "verification.json").write_text(json.dumps(result, indent=2)+"\n")
    lines = ["# Dual EEG / RUKA wrapper verification", "",
             "Hybrid offline empirical emulator: Ofner motor imagery hand + PerezBlanco motor execution wrist. "
             "Different people/datasets, not simultaneous dual EEG. IID draws preserve each module's within-trial "
             "gate/score/child-probability dependence, not measured temporal autocorrelation.", "",
             f"Observation dimension **{environment['mapping']['observation_dim']}**; action dimension **{environment['mapping']['action_dim']}**. "
             f"Physics interval {config['bci_tick_sec']} s = {environment['mapping']['physics_substeps']} substeps. "
             "No targets, latent labels, camera or scene/object poses in observation.", "",
             "## True-intent to emitted-command joint outcome tables", ""]
    for task, table in sampled["tables"].items():
        lines.extend(["### " + task, "", "Each cell is source probability / sampled probability; strings are task-specific.", "",
                      "| True intent | " + " | ".join(LABELS[task]) + " |", "|---|" + "---:|"*len(LABELS[task])])
        for intent, values in table.items():
            cells = [f"{a:.3f} / {b:.3f}" for a,b in zip(values["expected_emission"], values["sampled_emission"])]
            lines.append("| " + intent + " | " + " | ".join(cells) + " |")
        lines.append("")
    lines.extend(["## Checks", "", "Gymnasium checker passed; five finite random-rollout episodes; counterfactual oracle check passed. "
                  f"PPO smoke: {smoke}. No model checkpoint was saved. No full RL run.", "",
                  "The existing model has 21 joint servos, 18 finger controls and zero MuJoCo tendons. "
                  "Wrist actions use base_pitch and wrist_yaw; base_yaw stays neutral. Existing equality constraints "
                  "and disabled self-collision remain intact. This does not validate real tendon/parallel-wrist dynamics.", "",
                  "Full column layout, joint/control mapping, loaded artifact paths and SHA-256 values are in verification.json "
                  "and empirical_fidelity.json. All frozen input hashes were rechecked after testing."])
    (args.output / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps({"observation_dim": environment["mapping"]["observation_dim"], "action_dim": environment["mapping"]["action_dim"],
                      "ppo_smoke": smoke, "frozen_inputs_unchanged": True}), flush=True)


if __name__ == "__main__":
    main()
