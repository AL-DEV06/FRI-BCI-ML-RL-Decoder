"""Freeze the selected reference9_car experiment and calibrated LOSO estimators."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from eeg_decoder.ofner_calibration import rest_whitener
from eeg_decoder.ofner_child_pivots import Participant, fit_lda, fit_source
from eeg_decoder.ofner_child_sweep import Session, fit_parent
from eeg_decoder.ofner_montage_audit import audit


REGISTRY = Path("configs/hand_grasp_reference9_car_v1.json")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify(registry_path=REGISTRY):
    registry = read(registry_path)
    manifest_path = Path(registry["artifact_manifest"]["path"])
    if sha256(manifest_path) != registry["artifact_manifest"]["sha256"]:
        raise ValueError("Frozen artifact manifest changed.")
    manifest = read(manifest_path)
    for entry in manifest["files"]:
        if sha256(manifest_path.parent / entry["path"]) != entry["sha256"]:
            raise ValueError(f"Frozen artifact changed: {entry['path']}")
    print(f"Verified {registry['module_id']}: {len(manifest['files'])} frozen artifacts.")


def freeze(source, destination):
    if destination.exists() or REGISTRY.exists():
        raise FileExistsError("Frozen version already exists; verify it or register a new version explicitly.")
    audit(source)
    protocol = read(source / "protocol.json")
    base, config, primer = protocol["dataset"], protocol["experiment"], protocol["primer"]
    directory = source / "reference9_car"
    data, alignment = {}, {}
    for subject in base["subjects"]:
        records = read(source / f"records_s{subject:02d}.json")
        labels = np.array([r["label_id"] for r in records])
        runs = np.array([r["run"] for r in records])
        with np.load(directory / f"features_s{subject:02d}.npz", allow_pickle=False) as features:
            data[subject] = Participant(records, {"mrcp_early": features["child_source"]},
                {"mrcp_early": features["child_primed"]}, Session(features["parent_source"], features["parent_primed"],
                labels, runs, [r["trial_id"] for r in records]))
            rest = (runs == 1) & (labels == 0)
            alignment[subject] = {"parent_rest_whitener": rest_whitener(features["parent_covariances"][rest]),
                                  "child_rest_temporal_mean": features["temporal_uncentered"][rest].mean(axis=0)}
    destination.mkdir(parents=True)
    for name in ["protocol.json", "channel_audit.json", "baseline_reproduction.json", "independent_audit.json", "verification.json"]:
        shutil.copyfile(source / name, destination / name)
    shutil.copyfile(directory / "metrics.json", destination / "metrics.json")
    shutil.copyfile(directory / "folds.json", destination / "folds.json")
    parents = {(s, "imagery"): p.parent_data for s, p in data.items()}
    with threadpool_limits(limits=1):
        for subject in base["subjects"]:
            target = data[subject]
            labels, runs = target.parent_data.labels, target.parent_data.runs
            donors = [s for s in base["subjects"] if s != subject]
            cal = np.isin(runs, [2, 3, 4]) & (labels != 0)
            test = np.isin(runs, [5, 6, 7, 8, 9, 10])
            parent = fit_parent(parents, donors, base["training_runs"])
            child_source = fit_source(data, donors, base["training_runs"], "mrcp_early")
            child_local = fit_lda(target.primed["mrcp_early"][cal], labels[cal], "mrcp_early")
            scores = parent.predict_proba(target.parent_data.primed[0, test])[:, 1]
            probabilities = .5 * child_source.predict_proba(target.primed["mrcp_early"][test]) + .5 * child_local.predict_proba(target.primed["mrcp_early"][test])
            child = child_source.classes_[probabilities.argmax(axis=1)]
            expected = read(directory / f"held_{subject:03d}" / "predictions.json")
            np.testing.assert_allclose(scores, [r["movement_score"] for r in expected], rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(probabilities, [r["child_probability"] for r in expected], rtol=1e-10, atol=1e-10)
            np.testing.assert_array_equal(child, [r["child"] for r in expected])
            np.testing.assert_array_equal(np.where(scores >= .65, child, 0), [r["output"] for r in expected])
            fold = destination / f"held_{subject:03d}"
            fold.mkdir()
            bundle = {"module_id": "hand_grasp_reference9_car_v1", "task": "hand_open_close",
                      "subject": subject, "channels": base["channels"], "sample_rate_hz": 512,
                      "parent": parent, "child_source": child_source, "child_local": child_local,
                      "local_weight": .5, "movement_threshold": .65, **alignment[subject],
                      "parent_tangent_reference": "identity", "raw_signal_adapter_included": False}
            joblib.dump(bundle, fold / "feature_estimators.joblib")
            for name in ["predictions.json", "split.json"]:
                shutil.copyfile(directory / f"held_{subject:03d}" / name, fold / name)
    files = [{"path": p.relative_to(destination).as_posix(), "sha256": sha256(p)}
             for p in sorted(destination.rglob("*")) if p.is_file()]
    manifest_path = destination / "artifact_manifest.json"
    write(manifest_path, {"module_id": "hand_grasp_reference9_car_v1", "freeze_date": "2026-12-01",
                         "exporter_sha256": sha256(Path(__file__)), "files": files})
    registry = {"module_id": "hand_grasp_reference9_car_v1", "status": "frozen_research_module",
        "frozen_date": "2026-12-01", "selected_variant": "reference9_car", "task": "hand_open_close",
        "class_names": ["REST", "OPEN", "CLOSE"], "emitted_commands": ["HOLD", "OPEN", "CLOSE"],
        "channels": base["channels"], "sample_rate_hz": 512, "reference": "selected_montage_car_before_filtering",
        "filter_order": 4, "processing": "causal", "offline_cleaner": False, "synthetic_training": False,
        "parent": {"band_hz": [8, 30], "window_seconds_after_cue": [1, 3], "covariance": "oas",
                   "alignment": "per_subject_riemannian_rest_to_identity", "classifier": "tangent_space_shrinkage_lda",
                   "class_priors": [.5, .5], "movement_threshold": .65},
        "child": {"band_hz": [.3, 3], "window_seconds_after_cue": [0, 2], "temporal_bins_per_channel": 20,
                  "centering": "per_subject_rest_bin_mean", "classifier": "standard_scaler_shrinkage_lda",
                  "calibration_trials_per_class": 18, "source_weight": .5, "local_weight": .5,
                  "extra_confidence_gate": False, "temporal_smoothing": False},
        "protocol": {"subjects": [1, 2, 3, 4, 5], "evaluation": "5_fold_loso", "source_runs": list(range(1, 9)),
                     "target_rest_run": 1, "target_rest_trials": 6, "target_child_calibration_runs": [2, 3, 4],
                     "target_score_runs": [5, 6, 7, 8, 9, 10], "system_trials": 540, "movement_trials": 360},
        "metrics": read(directory / "metrics.json"), "source_experiment": str(source).replace("\\", "/"),
        "artifact_manifest": {"path": manifest_path.as_posix(), "sha256": sha256(manifest_path)},
        "change_policy": "Keep v1 fixed. Future decoder changes require a separately named version/experiment and explicit promotion.",
        "simulation_connection_changed": False, "raw_signal_adapter_included": False,
        "qualification": "Finalized project research reference; calibration-specific fold estimators, not one universal uncalibrated model or independent validation."}
    write(REGISTRY, registry)
    verify()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--source", type=Path, default=Path("outputs/ofner2017_montage_20261201"))
    parser.add_argument("--output", type=Path, default=Path("outputs/hand_grasp_reference9_car_v1"))
    args = parser.parse_args()
    if args.verify:
        verify()
    else:
        freeze(args.source, args.output)


if __name__ == "__main__":
    main()
