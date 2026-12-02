"""Read-only input audits and independent recomputation from saved tick logs."""

import argparse
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re

import numpy as np

from .dual_eeg_sampler import ROOT, DualEEGTrialSampler


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_hashes():
    paths=[ROOT/"configs/hand_grasp_reference9_car_v1.json"]
    for directory in ["outputs/hand_grasp_reference9_car_v1", "outputs/perezblanco2026_wrist_20261201"]:
        paths.extend(p for p in (ROOT/directory).rglob("*") if p.is_file())
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(paths)}


def close(actual, expected):
    np.testing.assert_allclose(actual,expected,rtol=2e-6,atol=2e-6)


def independently_check_metrics(output):
    """No import/use of the evaluator's aggregation or scoring functions."""
    metrics=json.loads((output/"metrics.json").read_text())
    count=0
    for name,result in metrics["controllers"].items():
        with gzip.open(output/"evaluation"/f"{name}_ticks.jsonl.gz","rt",encoding="utf-8") as handle:
            ticks=[json.loads(line) for line in handle]
        episodes=json.loads((output/"evaluation"/f"{name}_episodes.json").read_text())
        count+=len(episodes)
        by_episode=[[t for t in ticks if t["episode"]==i] for i in range(len(episodes))]
        returns=[sum(t["reward"] for t in group) for group in by_episode]
        close(result["return_mean"],np.mean(returns))
        close(result["return_std"],np.std(returns))
        for episode,group in zip(episodes,by_episode):
            close(episode["return"],sum(t["reward"] for t in group))
            for t in group:
                close(t["tracking"]["pitch_reward"]+t["tracking"]["yaw_reward"],t["reward_terms"]["wrist_reward"])
                close(t["reward"],sum(t["reward_terms"][key] for key in ["hand_reward","wrist_reward","smoothness_reward"]))
        for span,groups in result["per_intent"].items():
            for label,values in groups.items():
                module,intent=label.split("/")
                selected=[t["tracking"] for t in ticks if t["intent"][module+"_intent"]==intent and (span=="full" or t["tracking"]["steady"])]
                assert len(selected)==values["ticks"]
                if module=="hand":
                    mae=np.mean([t["hand_mae"] for t in selected])
                    rmse=np.sqrt(np.mean([t["hand_mse"] for t in selected]))
                else:
                    mae=np.mean([(t["pitch_abs"]+t["yaw_abs"])/2 for t in selected])
                    rmse=np.sqrt(np.mean([(t["pitch_sq"]+t["yaw_sq"])/2 for t in selected]))
                close(values["mae_rad"],mae)
                close(values["rmse_rad"],rmse)
        for profile,values in result["per_profile"].items():
            selected=[ep["return"] for ep in episodes if ep["profile"]==int(profile[1:])]
            assert len(selected)==20
            close(values["return_mean"],np.mean(selected))
        close(result["mean_native_action_delta_l2"],np.mean([t["tracking"]["action_delta_l2"] for t in ticks]))
        eligible=sum(t["tracking"]["eligible_reversals"] for t in ticks)
        close(result["reversal_rate"],sum(t["tracking"]["reversals"] for t in ticks)/eligible if eligible else 0.)
        for key in ["hand","wrist","pitch","yaw"]:
            ts=[t["tracking"] for t in ticks]
            abs_values=([t["hand_mae"] for t in ts] if key=="hand" else
                        [(t["pitch_abs"]+t["yaw_abs"])/2 for t in ts] if key=="wrist" else [t[key+"_abs"] for t in ts])
            sq_values=([t["hand_mse"] for t in ts] if key=="hand" else
                       [(t["pitch_sq"]+t["yaw_sq"])/2 for t in ts] if key=="wrist" else [t[key+"_sq"] for t in ts])
            close(result["tracking"][key]["mae_rad"],np.mean(abs_values))
            close(result["tracking"][key]["rmse_rad"],np.sqrt(np.mean(sq_values)))
        if not all(np.isfinite(t["reward"]) and np.isfinite(list(t["reward_terms"].values())).all() for t in ticks):
            raise AssertionError("Nonfinite evaluation reward/term")
    return {"status":"passed","controllers":len(metrics["controllers"]),"episodes":count,
            "checks":"Raw returns, reward sums, per-intent full/steady errors, overall tracking, profile returns, native-action deltas and reversal rates recomputed independently from tick logs"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="outputs/mujoco_dual_bci_rl_20261202")
    parser.add_argument("--before",action="store_true")
    args=parser.parse_args()
    output=ROOT/args.output
    env=json.loads((output/"environment_snapshot.json").read_text())
    DualEEGTrialSampler(env)
    before_path=output/"frozen_input_hashes_before.json"
    if args.before:
        if before_path.exists():
            raise FileExistsError("Refusing to replace initial integrity snapshot")
        before_path.write_text(json.dumps(frozen_hashes(),indent=2),encoding="utf-8")
        print("Recorded all frozen hand/wrist files; authenticated pinned inputs read-only.")
        return
    before=json.loads(before_path.read_text())
    after=frozen_hashes()
    assert before==after,"Frozen artifact mutation detected"
    versions={d.metadata["Name"]:d.version for d in importlib.metadata.distributions()}
    assert versions==json.loads((output/"environment_versions.json").read_text())["packages"],"Installed package versions changed"
    for paths in json.loads((output/"checkpoint_manifest.json").read_text()).values():
        for spec in paths.values():
            assert digest(ROOT/spec["path"])==spec["sha256"],"Checkpoint or normalization hash mismatch"
    project=(output/"project_tests.log").read_text(encoding="utf-8")
    mujoco=(output/"mujoco_tests.log").read_text(encoding="utf-8")
    project_result=re.search(r"\d+ passed[^\n]*",project)
    assert project_result and "FAILED" not in project
    assert re.search(r"Ran \d+ tests",mujoco) and re.search(r"\nOK\s*$",mujoco)
    audits=json.loads((output/"read_only_audit_status.json").read_text(encoding="utf-8-sig"))
    assert all(value==0 for value in audits.values())
    report={"frozen_inputs":{"status":"passed","files":len(after),"all_byte_hashes_unchanged":True,
                             "pinned_inputs_authenticated_before_training_and_after_evaluation":True},
            "package_versions_unchanged":True,"checkpoint_hashes":"passed",
            "project_tests":project_result.group(),
            "mujoco_tests":re.search(r"Ran \d+ tests",mujoco).group(),
            "read_only_audits":audits,"independent_metrics":independently_check_metrics(output)}
    (output/"verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    from .train_dual_bci_rl import code_hashes
    (output/"code_hashes_at_end.json").write_text(json.dumps(code_hashes(),indent=2)+"\n",encoding="utf-8")
    (output/"frozen_input_hashes_after.json").write_text(json.dumps(after,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
