"""Independent saved-artifact checks for the EEG-only wrist benchmark."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from .perezblanco_data import checksum, read_json, write_json
from .wrist_commands import TASK, load_wrist_predictions


def audit(out):
    root = Path(out)
    protocol, results = read_json(root / "protocol.json"), read_json(root / "metrics.json")
    for path, expected in protocol["source_sha256"].items():
        assert checksum(path) == expected, path
    assert checksum("configs/hand_grasp_reference9_car_v1.json") == protocol["hand_registry_sha256"]
    registry = read_json("configs/hand_grasp_reference9_car_v1.json")
    manifest_path = Path(registry["artifact_manifest"]["path"])
    assert checksum(manifest_path) == registry["artifact_manifest"]["sha256"]
    for file in read_json(manifest_path)["files"]:
        assert checksum(manifest_path.parent / file["path"]) == file["sha256"]
    manifest = read_json(root / "download_manifest.json")
    assert manifest["downloaded_subjects"] == [1, 2, 3, 4, 5]
    assert all(row["handedness"] == "r" for row in manifest["cohort"])
    assert manifest["untouched_confirmation_subjects"] == list(range(6, 46))
    raw = read_json(root / "raw_audit.json")
    assert len(raw) == 40
    assert all(r["n_eeg"] == 8 and r["n_emg"] == 0 and len(r["excluded_emg_channels"]) == 8 and r["sample_rate_hz"] == 512 for r in raw)
    for subject in range(1, 6):
        epochs = read_json(root / f"epochs_s{subject:02d}.json")
        assert len(epochs) == 640
        by_id = {r["trial_id"]: r for r in epochs}
        for row in epochs:
            movement, end = row["movement_onset_sample"], row["return_sample"]
            for key in ["parent_bounds_samples", "mrcp_bounds_samples", "beta_bounds_samples"]:
                a, b = row[key]
                assert a < b
                if row["label"] == 0:
                    assert row["fixation_sample"] < row["preview_sample"] <= a < b <= movement
                else:
                    assert movement <= a < b <= end
            # Human-readable time bounds are exact conversions, not nominal cue times.
            for key in ["parent", "mrcp", "beta"]:
                np.testing.assert_array_equal(np.asarray(row[key + "_bounds_samples"])/512, row[key + "_bounds_seconds"])
        for reference in ["car", "native"]:
            with np.load(root / f"features_{reference}_s{subject:02d}.npz", allow_pickle=False) as features:
                assert all(np.isfinite(features[key]).all() for key in features.files)
                assert features["source_mrcp"].shape == features["target_mrcp"].shape == (640, 160)
                assert features["parent_covs"].shape == features["beta_covs"].shape == (640, 8, 8)
                assert np.linalg.eigvalsh(features["parent_covs"]).min() > 0
                assert np.linalg.eigvalsh(features["beta_covs"]).min() > 0
                rest = np.flatnonzero((features["labels"] == 0) & (features["runs"] == 1))[:6]
                np.testing.assert_allclose(features["target_mrcp"], features["temporal_uncentered"] - features["temporal_uncentered"][rest].mean(axis=0), atol=1e-15)
                np.testing.assert_allclose(features["source_mrcp"], features["temporal_uncentered"] - features["temporal_uncentered"][features["labels"] == 0].mean(axis=0), atol=1e-15)
            split = read_json(root / reference / f"held_{subject:02d}" / "split.json")
            assert subject not in split["source_subjects"] and len(split["source_subjects"]) == 4
            groups = [set(split[key]) for key in ["source_parent_fit", "target_rest_alignment", "target_child_calibration", "target_test"]]
            assert [len(group) for group in groups] == [2560, 6, 72, 400]
            assert len(set(split["source_child_fit"])) == 1280
            assert all(not (a & b) for i, a in enumerate(groups) for b in groups[i+1:])
            assert all(":R01:" in key and key.endswith("REST") for key in groups[1])
            assert all(any(f":R{run:02d}:" in key for run in [2, 3]) and key.endswith("MOVE") for key in groups[2])
            assert np.bincount([by_id[key]["label"] for key in groups[2]], minlength=5).tolist() == [0, 18, 18, 18, 18]
            assert all(by_id[key]["run"] in [4, 5, 6, 7, 8] for key in groups[3])
            parent_reference = None
            for method in protocol["config"]["variants"]:
                rows = load_wrist_predictions(root / reference / f"held_{subject:02d}" / f"{method}_predictions.json")
                assert [r["trial_id"] for r in rows] == split["target_test"]
                assert all(r["label"] == by_id[r["trial_id"]]["label"] for r in rows)
                gates = [(r["trial_id"], r["movement_score"], r["output"] > 0) for r in rows]
                if parent_reference is None:
                    parent_reference = gates
                assert gates == parent_reference
                for row in rows:
                    p = np.asarray(row["child_probability"])
                    assert p.shape == (4,) and np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
                    assert abs(p.sum()-1) < 1e-12 and row["child"] == p.argmax()+1
                    assert row["output"] == (row["child"] if row["movement_score"] >= .65 else 0)
    for name, result in results.items():
        rows = load_wrist_predictions(root / f"{name}_predictions.json")
        true, child, output = (np.array([r[key] for r in rows]) for key in ["label", "child", "output"])
        assert len(rows) == 2000 and len(set(r["trial_id"] for r in rows)) == 2000
        assert np.bincount(true).tolist() == [1000, 250, 250, 250, 250]
        active, rest = true > 0, true == 0
        forward = active & (output > 0)
        wrong = forward & (output != true)
        values = {"child_ba": balanced_accuracy_score(true[active], child[active]),
                  "system_ba": balanced_accuracy_score(true, output), "rest_false_activation": np.mean(output[rest] > 0),
                  "movement_hold": np.mean(output[active] == 0), "wrong_per_movement": wrong.sum()/active.sum(),
                  "wrong_per_forwarded": wrong.sum()/forward.sum() if forward.any() else None}
        for key, expected in values.items():
            if expected is None:
                assert result[key] is None
            else:
                assert abs(expected-result[key]) < 1e-12
        matrix = confusion_matrix(true[active], child[active], labels=[1, 2, 3, 4])
        assert matrix.tolist() == result["child_matrix"]
        assert confusion_matrix(true, output, labels=[0, 1, 2, 3, 4]).tolist() == result["system_matrix"]
        per_fold = []
        for subject in range(1, 6):
            mask = active & np.array([r["subject"] == subject for r in rows])
            per_fold.append(balanced_accuracy_score(true[mask], child[mask]))
        np.testing.assert_allclose(per_fold, result["per_fold_child_ba"], atol=1e-12)
        axis = (child[active] <= 2) == (true[active] <= 2)
        same = int(axis.sum())
        correct = int(np.sum(child[active] == true[active]))
        assert abs(axis.mean() - result["axis_diagnostic"]["axis_accuracy"]) < 1e-12
        assert abs(correct/same - result["axis_diagnostic"]["within_correct_axis_polarity_accuracy"]) < 1e-12
    profile = read_json(root / "operating_profile.json")
    assert profile["child_confusion_matrix"] == results[profile["candidate"]]["child_matrix"]
    assert profile["simulation_connected"] is False
    outcome = {"passed": True, "cohort_handedness_verified": True, "only_development_signals_downloaded": True,
               "n_source_edfs": 40, "n_feature_files": 10, "eeg_only": True, "finite_features": True,
               "no_phase_overlap": True, "disjoint_fit_alignment_calibration_test_ids": True,
               "identical_parent_gates_within_reference": True, "independent_metrics_and_axis_recomputed": True,
               "variants": 8, "system_trials_per_variant": 2000, "movement_trials_per_variant": 1000,
               "frozen_hand_artifacts_unchanged": True, "source_hashes_match": True}
    write_json(root / "independent_audit.json", outcome)
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    print(audit(parser.parse_args().directory))


if __name__ == "__main__":
    main()
