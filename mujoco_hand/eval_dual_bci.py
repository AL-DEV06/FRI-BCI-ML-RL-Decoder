"""Paired, deterministic evaluation. Privileged labels are used for scoring only."""

import argparse
import copy
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from .classical_bci_controller import ClassicalBCIController, NeutralHoldController
from .dual_eeg_sampler import ROOT, DualEEGTrialSampler
from .rl_common import episode_suite, make_environment, make_vector
from .synergy_wrapper import ControlCalibration


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def update_error(bucket, mae, mse):
    bucket["ticks"] += 1
    bucket["mae_sum"] += mae
    bucket["mse_sum"] += mse


def blank_error():
    return {"ticks": 0, "mae_sum": 0., "mse_sum": 0.}


def finish_error(bucket):
    n = bucket["ticks"]
    return {"ticks": n, "mae_rad": bucket["mae_sum"]/n if n else None,
            "rmse_rad": float(np.sqrt(bucket["mse_sum"]/n)) if n else None}


def score_episode(case, rows, trace_hash):
    rewards = {key: 0. for key in ["hand", "wrist_pitch", "wrist_yaw", "smoothness"]}
    errors = {span: {} for span in ["full", "steady"]}
    total_errors = {key: blank_error() for key in ["hand", "wrist", "pitch", "yaw"]}
    for row in rows:
        tracking, terms, intent = row["tracking"], row["reward_terms"], row["intent"]
        rewards["hand"] += terms["hand_reward"]
        rewards["wrist_pitch"] += tracking["pitch_reward"]
        rewards["wrist_yaw"] += tracking["yaw_reward"]
        rewards["smoothness"] += terms["smoothness_reward"]
        values = {"hand": (tracking["hand_mae"], tracking["hand_mse"]),
                  "wrist": ((tracking["pitch_abs"]+tracking["yaw_abs"])/2,
                            (tracking["pitch_sq"]+tracking["yaw_sq"])/2),
                  "pitch": (tracking["pitch_abs"], tracking["pitch_sq"]),
                  "yaw": (tracking["yaw_abs"], tracking["yaw_sq"])}
        for key, pair in values.items():
            update_error(total_errors[key], *pair)
        for span in ["full"]+(["steady"] if tracking["steady"] else []):
            for label, pair in [("hand/"+intent["hand_intent"], values["hand"]),
                                ("wrist/"+intent["wrist_intent"], values["wrist"])]:
                update_error(errors[span].setdefault(label, blank_error()), *pair)
    episode_return = sum(row["reward"] for row in rows)
    if not np.isclose(sum(rewards.values()), episode_return, atol=2e-5):
        raise AssertionError("Reward component sum disagrees with raw episode return")
    return {**case, "return": episode_return, "reward_components": rewards, "intent_sums": errors,
            "tracking_sums": total_errors, "ticks": len(rows),
            "action_delta_l2_sum": sum(row["tracking"]["action_delta_l2"] for row in rows),
            "reversals": sum(row["tracking"]["reversals"] for row in rows),
            "eligible_reversals": sum(row["tracking"]["eligible_reversals"] for row in rows),
            "observation_clipped_ticks": sum(row["observation_clipped"] for row in rows),
            "raw_trace_sha256": trace_hash}


def summarize(episodes):
    returns = np.array([ep["return"] for ep in episodes])
    intent = {span: {} for span in ["full", "steady"]}
    tracking = {key: blank_error() for key in ["hand", "wrist", "pitch", "yaw"]}
    for ep in episodes:
        for span, labels in ep["intent_sums"].items():
            for label, sums in labels.items():
                target = intent[span].setdefault(label, blank_error())
                for key in target:
                    target[key] += sums[key]
        for label, sums in ep["tracking_sums"].items():
            for key in sums:
                tracking[label][key] += sums[key]
    eligible = sum(ep["eligible_reversals"] for ep in episodes)
    return {"episodes": len(episodes), "return_mean": float(returns.mean()), "return_std": float(returns.std()),
            "reward_components_mean": {key: float(np.mean([ep["reward_components"][key] for ep in episodes]))
                     for key in episodes[0]["reward_components"]},
            "tracking": {key: finish_error(value) for key,value in tracking.items()},
            "per_intent": {span: {label: finish_error(value) for label,value in labels.items()} for span,labels in intent.items()},
            "mean_native_action_delta_l2": sum(ep["action_delta_l2_sum"] for ep in episodes)/sum(ep["ticks"] for ep in episodes),
            "reversal_rate": sum(ep["reversals"] for ep in episodes)/eligible if eligible else 0.,
            "eligible_reversals": eligible,
            "observation_clipped_ticks": sum(ep["observation_clipped_ticks"] for ep in episodes)}


def evaluate_controller(env_config, settings, suite, kind, *, model_path=None, stats_path=None,
                        synergy=False, recurrent=False, log_directory=None, name="controller"):
    """Policies receive observations only. This function owns all scoring metadata."""
    vector = model_path is not None
    if vector:
        env = make_vector(env_config, settings, synergy=synergy, training=False, suite=suite,
                          stats_path=stats_path, stacked=not recurrent)
        algorithm = PPO
        if recurrent:
            from sb3_contrib import RecurrentPPO
            algorithm = RecurrentPPO
        controller = algorithm.load(str(model_path), env=env, device="cpu")
        obs = env.reset()
    else:
        env = make_environment(env_config, suite=suite, telemetry=True)
        calibration = ControlCalibration.from_environment(env)
        controller = (NeutralHoldController(calibration) if kind == "neutral" else
                      ClassicalBCIController(calibration, **settings["classical"]))
        obs, _ = env.reset()
        controller.reset()
    episodes, rows = [], []
    trace = hashlib.sha256()
    state, starts = None, np.ones(1, dtype=bool)
    log = None
    if log_directory:
        log_directory = Path(log_directory)
        log_directory.mkdir(exist_ok=True, parents=True)
        log = gzip.open(log_directory/f"{name}_ticks.jsonl.gz", "wt", encoding="utf-8")
    try:
        while len(episodes) < len(suite):
            if vector:
                action, state = controller.predict(obs, state=state, episode_start=starts, deterministic=True)
                obs, rewards, dones, infos = env.step(action)
                reward, done, info = float(rewards[0]), bool(dones[0]), infos[0]
                starts = dones
            else:
                action = controller.predict(obs)
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            row = {"episode": len(episodes), "tick": len(rows), "reward": float(reward),
                   "intent": info["action_interval_intent"], "tracking": info["tracking"],
                   "reward_terms": info["reward_terms"], "observation_clipped": info["observation_clipped"],
                   "next_observation_raw_packets": info["raw_eeg_outcomes"],
                   "next_observation_arbitration_suppressed": info["arbitration_suppressed"]}
            # Packet trace is independent of policy actions, including at phase boundaries.
            trace.update(json.dumps({"intent": row["intent"], "packet": info["raw_eeg_outcomes"]}, sort_keys=True).encode())
            rows.append(row)
            if log:
                log.write(json.dumps(row, allow_nan=False)+"\n")
            if done:
                case = suite[len(episodes)]
                if any(value != case["profile"] for value in info["episode_subjects"].values()):
                    raise AssertionError("Participant profile schedule mismatch")
                episodes.append(score_episode(case, rows, trace.hexdigest()))
                rows, trace = [], hashlib.sha256()
                if len(episodes) % 20 == 0:
                    print(f"EVAL {name}: {len(episodes)}/{len(suite)} episodes", flush=True)
                if not vector and len(episodes) < len(suite):
                    controller.reset()
                    obs, _ = env.reset()
        result = summarize(episodes)
        result["per_profile"] = {f"S{subject:02d}": summarize([ep for ep in episodes if ep["profile"] == subject])
                                 for subject in sorted({ep["profile"] for ep in episodes})}
        if log_directory:
            write_json(log_directory/f"{name}_episodes.json", episodes)
        return result, episodes
    finally:
        env.close()
        if log:
            log.close()


def paired_difference(a, b):
    delta = np.array([x["return"]-y["return"] for x,y in zip(a,b)])
    return {"mean_return_difference": float(delta.mean()),
            "paired_standard_error": float(delta.std(ddof=1)/np.sqrt(len(delta))) if len(delta)>1 else None,
            "episodes": len(delta)}


def export_training_curves(output, training):
    import csv
    os.environ.setdefault("MPLCONFIGDIR",str(output/"matplotlib_cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    curves={}
    for row in training:
        directory=ROOT/row["directory"]
        name=f"{row['variant']}_seed{row['seed']}"
        with np.load(directory/"validation/evaluations.npz") as values:
            steps=values["timesteps"]
            rewards=values["results"]
        curve=[{"timesteps":int(t),"return_mean":float(r.mean()),"return_std":float(r.std())}
               for t,r in zip(steps,rewards)]
        curves[name]=curve
        with (directory/"validation_curve.csv").open("w",newline="",encoding="utf-8") as handle:
            writer=csv.DictWriter(handle,fieldnames=["timesteps","return_mean","return_std"])
            writer.writeheader()
            writer.writerows(curve)
        axes[0].plot(steps,[r["return_mean"] for r in curve],marker=".",label=name)
        records=[json.loads(line) for line in (directory/"progress.json").read_text().splitlines()]
        records=[r for r in records if "rollout/ep_rew_mean" in r]
        axes[1].plot([r["time/total_timesteps"] for r in records],
                     [r["rollout/ep_rew_mean"] for r in records],label=name)
    write_json(output/"validation_curves.json",curves)
    for ax,title in zip(axes,["Fixed-suite deterministic validation","Stochastic training (100-episode mean)"]):
        ax.set(title=title,xlabel="Aggregate environment steps",ylabel="Raw episode return")
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
        ax.ticklabel_format(axis="x",style="sci",scilimits=(0,0))
    fig.savefig(output/"training_curves.png",dpi=180)
    plt.close(fig)


def format_report(metrics, training):
    lines = ["# Dual EEG CPU control benchmark", "",
        "## Scope and selection", "",
        "All controllers use the same 100 simulation episode seeds: 20 per numeric S01–S05 profile. "
        "Profiles balance both modules; matching numeric IDs across datasets represent different people. "
        "Training samples the two profiles independently. Simulation test seeds are disjoint from training initialization and validation seeds; "
        "the underlying empirical decoder records and people are shared across simulator training/evaluation. "
        "This tests control of a fixed empirical emulator, not unseen-participant decoder generalization.", "",
        "One training seed per RL variant is a pilot, not a multi-seed estimate of algorithm superiority. "
        "The checkpoint and top RL variant were selected exclusively by raw fixed-suite validation return. "
        "No settings were tuned on the held-out simulation suite. Higher return (less negative) is better. "
        "Standard deviations below use ddof=0 across episodes. Joint errors are in radians, tick-weighted; "
        "RMSE is the square root of the mean squared error over ticks and relevant joints.", "",
        "## Overall results", "",
        "| Controller | Return mean ± SD | Hand MAE | Wrist MAE | Δaction L2/tick | Reversal rate |",
        "|---|---:|---:|---:|---:|---:|"]
    for name, result in metrics["controllers"].items():
        lines.append(f"| {name} | {result['return_mean']:.3f} ± {result['return_std']:.3f} | "
                     f"{result['tracking']['hand']['mae_rad']:.4f} | {result['tracking']['wrist']['mae_rad']:.4f} | "
                     f"{result['mean_native_action_delta_l2']:.4f} | {100*result['reversal_rate']:.2f}% |")
    lines += ["", "Native normalized 20-control differences are used for both action spaces. "
              "A reversal is a sign change between consecutive per-control deltas, conditional on both magnitudes exceeding 1e-4. "
              "It is not the fraction of all ticks. Neutral hold is a reference floor, not a guaranteed mathematical lower bound. "
              "Synergy targets also restrict the wrist to ±0.3 rad and fingers to the OPEN–CLOSE segment; native PPO "
              "can explore full servo ranges. This compares action parameterizations, not dimensionality in isolation. "
              "Action changes include the first tick against the environment's reset previous action (zero), so "
              "a constant neutral controller can have a small nonzero mean action change and penalty.", "",
              "## Training budget and validation", "",
              "| Variant | Steps | Wall seconds | Steps/s (including validation) | Best / final validation return |",
              "|---|---:|---:|---:|---:|"]
    for row in training:
        lines.append(f"| {row['variant']} seed {row['seed']} | {row['actual_timesteps']} | {row['wall_seconds']:.1f} | "
                     f"{row['environment_steps_per_second']:.1f} | {row['best_validation_return']:.3f} / {row['final_validation_return']:.3f} |")
    lines += ["", "![Training and validation curves](training_curves.png)", "",
              "Validation: 10 episodes (two per numeric profile), every 25,000 environment steps. "
              "Best checkpoints have their own best_vec_normalize.pkl; final checkpoints use vec_normalize.pkl. "
              "Validation/evaluation freeze observation statistics and disable reward normalization. "
              "Training rewards are normalized. The exact matched paths and hashes are in metrics.json. "
              "RecurrentPPO: "+metrics["recurrent_status"]["status"]+".", "",
              "## Mean episode reward components", "",
              "| Controller | Hand | Wrist pitch | Wrist yaw | Action-rate penalty |",
              "|---|---:|---:|---:|---:|"]
    for name,r in metrics["controllers"].items():
        v=r["reward_components_mean"]
        lines.append(f"| {name} | {v['hand']:.4f} | {v['wrist_pitch']:.4f} | {v['wrist_yaw']:.4f} | {v['smoothness']:.4f} |")
    lines += ["", "Component sums were independently checked against the raw total return for every episode.", "",
              "## Per-intent errors", "",
              "The last half of each scheduled intent phase is the steady-state proxy. Full-phase error includes transitions; "
              "it is shown alongside steady-state error rather than inferring latency from IID resamples. "
              "Hand REST and wrist REST are separate because the two true intents can differ concurrently.", "",
              "| Controller | Intent / joint group | Full MAE / RMSE | Last-half MAE / RMSE | Full / last-half ticks |",
              "|---|---|---:|---:|---:|"]
    for name,r in metrics["controllers"].items():
        for label,full in sorted(r["per_intent"]["full"].items()):
            steady=r["per_intent"]["steady"][label]
            lines.append(f"| {name} | {label} | {full['mae_rad']:.4f} / {full['rmse_rad']:.4f} | "
                         f"{steady['mae_rad']:.4f} / {steady['rmse_rad']:.4f} | {full['ticks']} / {steady['ticks']} |")
    lines += ["", "## Numeric profile breakdown", "",
              "| Controller | Profile | Mean return ± SD | Hand MAE / RMSE | Wrist MAE / RMSE |",
              "|---|---|---:|---:|---:|"]
    for name,r in metrics["controllers"].items():
        for profile,p in r["per_profile"].items():
            h,w=p["tracking"]["hand"],p["tracking"]["wrist"]
            lines.append(f"| {name} | {profile} | {p['return_mean']:.3f} ± {p['return_std']:.3f} | "
                         f"{h['mae_rad']:.4f} / {h['rmse_rad']:.4f} | {w['mae_rad']:.4f} / {w['rmse_rad']:.4f} |")
    lines += ["", "## Concurrency ablation", "",
              "Top RL selected on validation: **"+metrics["selected_rl"]+"**. "
              "This changes EEG command arbitration at evaluation only; it does not retrain the policy. "
              "Both modes have identical raw EEG draws/latent schedules; effective one-hot commands may differ. "
              "Arbitration suppresses an emitted command, not the policy's physical actions or original probability blocks. "
              "Paired standard errors describe simulation-repeat variability within these fixed empirical profiles, not population uncertainty across people.", "",
              "| Controller | Independent return | Max-margin return | Paired difference (max − independent) ± SE |",
              "|---|---:|---:|---:|"]
    for name, v in metrics["concurrency_comparison"].items():
        delta=v["paired_difference"]
        lines.append(f"| {name} | {v['independent_return']:.3f} | {v['max_margin_return']:.3f} | "
                     f"{delta['mean_return_difference']:.3f} ± {delta['paired_standard_error']:.3f} |")
    selected=metrics["controllers"][metrics["selected_rl"]]
    classical=metrics["controllers"]["classical"]
    neutral=metrics["controllers"]["neutral"]
    independent={name:value for name,value in metrics["controllers"].items() if not name.endswith("_max_margin")}
    return_winner=max(independent,key=lambda name:independent[name]["return_mean"])
    hand_winner=min(independent,key=lambda name:independent[name]["tracking"]["hand"]["mae_rad"])
    wrist_winner=min(independent,key=lambda name:independent[name]["tracking"]["wrist"]["mae_rad"])
    lines += ["", "## Findings and limits", "",
              f"Among independent-mode controllers, **{return_winner}** has the highest mean return; "
              f"**{hand_winner}** has the lowest hand MAE and **{wrist_winner}** the lowest wrist MAE. "
              "Reward uses squared errors normalized by each joint's range plus an action-change penalty. "
              "The reported joint-space MAE uses raw radians, so these rankings can differ.", "",
              f"Validation-selected RL return: {selected['return_mean']:.3f}; classical: {classical['return_mean']:.3f}; "
              f"neutral: {neutral['return_mean']:.3f}. " +
              ("The selected RL pilot improves mean return over both baselines in this emulator." if selected['return_mean']>max(classical['return_mean'],neutral['return_mean'])
               else "The selected RL pilot does not outperform both baselines; training completion does not establish useful learned control."), "",
              "Controllers receive only observations: static control ranges and canonical pose calibration define the action interface, "
              "but the active goal/intent is never passed to a policy. A separate telemetry wrapper accesses targets and physical state "
              "solely to score errors after each step, attributing the result to the action interval that just ended.", "",
              "1. This is a hybrid offline emulator combining Ofner2017 motor imagery and PerezBlanco2026 overt motor execution "
              "from separate cohorts. It is not concurrent dual-decoder evidence from one brain.",
              "2. IID trial draws preserve within-trial gate/score/child dependence but omit continuous EEG temporal autocorrelation. "
              "Real streaming convergence and latency may differ; simulated history can be more informative than correlated real windows.",
              "3. The MuJoCo model uses joint-position servos, with existing equality constraints and disabled self-collision. "
              "It does not model tendon routing or parallel-wrist transmission dynamics. Pose tracking does not demonstrate physical grasp success.", "",
              "## Reproducibility artifacts", "",
              "See config_snapshot.json, environment_snapshot.json, environment_versions.json, vector_benchmark.json, "
              "code_hashes_at_start.json, training_summary.json, training_summary_with_final_validation.json, checkpoint_manifest.json, evaluation_suite.json, "
              "metrics.json, per-controller episode JSON and compressed tick logs in evaluation/. "
              "Verification and frozen-input before/after checks are recorded separately in verification.json. "
              "Simulator episode seeds, not additional people or EEG trials, are held out.", ""]
    return "\n".join(lines)


def run_evaluation(output):
    output=Path(output)
    if (output/"metrics.json").exists() or (output/"evaluation").exists():
        raise FileExistsError("Refusing to overwrite evaluation outputs")
    settings=json.loads((output/"config_snapshot.json").read_text())
    env_config=json.loads((output/"environment_snapshot.json").read_text())
    training=json.loads((output/"training_summary.json").read_text())
    torch.set_num_threads(settings["torch_threads"])
    suite=episode_suite(settings["evaluation_seed_base"], settings["evaluation_episodes_per_profile"])
    validation=episode_suite(settings["validation_seed_base"], settings["validation_episodes_per_profile"])
    assert not {x["seed"] for x in suite}&{x["seed"] for x in validation}
    write_json(output/"evaluation_suite.json", suite)
    DualEEGTrialSampler(env_config)
    metrics={"controllers": {}, "selected_rl": None, "concurrency_comparison": {},
             "recurrent_status": json.loads((output/"recurrent_status.json").read_text())}
    records, checkpoints={},{}
    definitions=[("neutral", "neutral", {}), ("classical", "classical", {})]
    for row in training:
        directory=ROOT/row["directory"]
        for checkpoint in ["best", "final"]:
            name=f"{row['variant']}_seed{row['seed']}_{checkpoint}"
            kwargs={"model_path": directory/row[checkpoint]["model"], "stats_path": directory/row[checkpoint]["normalization"],
                    "synergy": row["synergy"], "recurrent": row["recurrent"]}
            checkpoints[name]={key: {"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                               for key,path in kwargs.items() if key in ("model_path", "stats_path")}
            definitions.append((name, "rl", kwargs))
    write_json(output/"checkpoint_manifest.json", checkpoints)
    # Reproduce each saved best score with its own normalization. The last
    # callback precedes the final PPO update, so score the saved final too.
    for row in training:
        for checkpoint in ["best","final"]:
            name=f"{row['variant']}_seed{row['seed']}_{checkpoint}"
            _,kind,kwargs=next(d for d in definitions if d[0] == name)
            loaded_validation,_=evaluate_controller(env_config,settings,validation,kind,**kwargs,
                      log_directory=output/"checkpoint_validation",name=name)
            if checkpoint=="best":
                np.testing.assert_allclose(loaded_validation["return_mean"],row["best_validation_return"],atol=2e-5,rtol=0)
                row["best_reload_validation_return"]=loaded_validation["return_mean"]
                row["best_reload_validation_check"]="passed"
            else:
                row["last_callback_validation_return"]=row["final_validation_return"]
                row["final_validation_return"]=loaded_validation["return_mean"]
    write_json(output/"training_summary_with_final_validation.json",training)
    selected=max(training, key=lambda row:row["best_validation_return"])
    selected_name=f"{selected['variant']}_seed{selected['seed']}_best"
    metrics["selected_rl"]=selected_name
    for name,kind,kwargs in definitions:
        print(f"EVALUATING {name}", flush=True)
        metrics["controllers"][name], records[name]=evaluate_controller(env_config, settings, suite, kind,
                      **kwargs, log_directory=output/"evaluation", name=name)
        write_json(output/"evaluation_progress.json", metrics)
    reference=[ep["raw_trace_sha256"] for ep in records["neutral"]]
    for name, episodes in records.items():
        if [ep["raw_trace_sha256"] for ep in episodes] != reference:
            raise AssertionError(f"Unpaired raw EEG / intent trace: {name}")
    alternate=copy.deepcopy(env_config)
    alternate["concurrent_policy"]="max_margin_single_dof"
    for base_name in ["classical", selected_name]:
        _,kind,kwargs=next(d for d in definitions if d[0] == base_name)
        name=base_name+"_max_margin"
        result,episodes=evaluate_controller(alternate, settings, suite, kind, **kwargs,
                          log_directory=output/"evaluation", name=name)
        if [ep["raw_trace_sha256"] for ep in episodes] != reference:
            raise AssertionError("Concurrency ablation changed raw empirical draws")
        metrics["controllers"][name]=result
        metrics["concurrency_comparison"][base_name]={"independent_return": metrics["controllers"][base_name]["return_mean"],
                 "max_margin_return": result["return_mean"], "paired_difference": paired_difference(episodes,records[base_name])}
    metrics["paired_return_comparisons"]={name: paired_difference(records[name], records["classical"])
                                          for name in records if name != "classical"}
    metrics["paired_raw_trace_check"]="passed: all controllers and both modes use identical latent-intent / raw EEG traces"
    write_json(output/"metrics.json", metrics)
    export_training_curves(output,training)
    (output/"report.md").write_text(format_report(metrics,training),encoding="utf-8")
    DualEEGTrialSampler(env_config)
    return metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/mujoco_dual_bci_rl_20261202")
    args=parser.parse_args()
    run_evaluation(ROOT/args.output)


if __name__ == "__main__":
    main()
