"""Independent checks of saved montage artifacts; does not use experiment metrics helpers."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, precision_score, recall_score


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def recompute(rows):
    true, child, output = (np.array([r[key] for r in rows]) for key in ["label", "child", "output"])
    active, rest = true != 0, true == 0
    forwarded = active & (output != 0)
    wrong = forwarded & (output != true)
    return {"child_ba": balanced_accuracy_score(true[active], child[active]),
            "system_ba": balanced_accuracy_score(true, output),
            "child_matrix": confusion_matrix(true[active], child[active], labels=[1, 2]).tolist(),
            "system_matrix": confusion_matrix(true, output, labels=[0, 1, 2]).tolist(),
            "rest_false": np.count_nonzero(rest & (output != 0)) / np.count_nonzero(rest),
            "held_per_movement": np.count_nonzero(active & (output == 0)) / np.count_nonzero(active),
            "wrong_per_movement": np.count_nonzero(wrong) / np.count_nonzero(active),
            "wrong_per_forwarded": np.count_nonzero(wrong) / np.count_nonzero(forwarded) if forwarded.any() else None}


def compare_metrics(rows, claimed):
    calculated = recompute(rows)
    for key, value in calculated.items():
        if value is None:
            assert claimed[key] is None, key
        else:
            np.testing.assert_allclose(value, claimed[key], rtol=0, atol=1e-12, err_msg=key)
    true, child, output = (np.array([r[key] for r in rows]) for key in ["label", "child", "output"])
    for prefix, truth, predicted, classes in [("child", true[true != 0], child[true != 0], [1, 2]),
                                               ("system", true, output, [0, 1, 2])]:
        recall = recall_score(truth, predicted, labels=classes, average=None, zero_division=0)
        precision = precision_score(truth, predicted, labels=classes, average=None, zero_division=0)
        np.testing.assert_allclose(recall, claimed[prefix + "_recall"], rtol=0, atol=1e-12)
        for label, computed, expected in zip(classes, precision, claimed[prefix + "_precision"]):
            if not np.any(predicted == label):
                assert expected is None
            else:
                assert abs(computed - expected) < 1e-12


def audit(directory):
    root = Path(directory)
    protocol, results = read(root / "protocol.json"), read(root / "metrics.json")
    for path, expected in protocol["source_sha256"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected, path
    channels = read(root / "channel_audit.json")
    assert len(channels["files"]) == 50 and channels["all_requested_channels_available"]
    assert channels["substitutions"] == []
    assert all(row["n_eeg"] == 61 and row["sample_rate_hz"] == 512 and not any(row["missing"].values())
               for row in channels["files"])
    baseline = read(root / "baseline_reproduction.json")
    assert baseline["passed"]
    for path, expected in baseline["historical_sha256"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected
    common_tests = {}
    finite_files = 0
    for name, definition in protocol["variants"].items():
        n_channels = len(definition["channels"])
        for subject in range(1, 6):
            with np.load(root / name / f"features_s{subject:02d}.npz", allow_pickle=False) as features:
                assert all(np.isfinite(features[key]).all() for key in features.files)
                assert features["child_source"].shape == features["child_primed"].shape == (180, n_channels * 20)
                covs = features["parent_covariances"]
                assert covs.shape == (180, n_channels, n_channels)
                assert np.linalg.eigvalsh(covs).min() > 0
                records = read(root / f"records_s{subject:02d}.json")
                rest_source = np.array([r["label_id"] == 0 and r["run"] <= 8 for r in records])
                rest_target = np.array([r["label_id"] == 0 and r["run"] == 1 for r in records])
                np.testing.assert_allclose(features["child_source"], features["temporal_uncentered"] -
                                           features["temporal_uncentered"][rest_source].mean(axis=0), rtol=0, atol=1e-15)
                np.testing.assert_allclose(features["child_primed"], features["temporal_uncentered"] -
                                           features["temporal_uncentered"][rest_target].mean(axis=0), rtol=0, atol=1e-15)
                finite_files += 1
    for name, claimed in results.items():
        rows = read(root / name / "predictions.json")
        assert len(rows) == 540 and len({r["trial_id"] for r in rows}) == 540
        assert np.bincount([r["label"] for r in rows]).tolist() == [180, 180, 180]
        compare_metrics(rows, claimed)
        child_folds, system_folds = [], []
        combined = []
        for subject in range(1, 6):
            folder = root / name / f"held_{subject:03d}"
            fold = read(folder / "predictions.json")
            split = read(folder / "split.json")
            assert len(fold) == 108 and np.bincount([r["label"] for r in fold]).tolist() == [36, 36, 36]
            assert [r["trial_id"] for r in fold] == split["target_test"]
            assert all(r["subject"] == subject and r["run"] in [5, 6, 7, 8, 9, 10] for r in fold)
            expected_tests = [(r["trial_id"], r["label"]) for r in fold]
            if subject not in common_tests:
                common_tests[subject] = expected_tests
            assert common_tests[subject] == expected_tests
            groups = [set(split[key]) for key in ["source_parent_fit", "target_rest_alignment", "target_child_calibration", "target_test"]]
            assert [len(group) for group in groups] == [576, 6, 36, 108]
            assert all(not (a & b) for i, a in enumerate(groups) for b in groups[i+1:])
            assert set(split["source_child_fit"]) <= groups[0] and len(set(split["source_child_fit"])) == 384
            assert set(split["source_rest_alignment"]) <= groups[0] and len(set(split["source_rest_alignment"])) == 192
            assert subject not in split["source_subjects"] and len(split["source_subjects"]) == 4
            assert all(f":S{subject:02d}:" not in key for key in split["source_parent_fit"])
            assert all(":R01:" in key for key in split["target_rest_alignment"])
            assert all(any(f":R{run:02d}:" in key for run in [2, 3, 4]) for key in split["target_child_calibration"])
            assert all(any(f":R{run:02d}:" in key for run in range(1, 9)) for key in split["source_parent_fit"])
            for row in fold:
                assert row["child"] in [1, 2]
                probability = np.asarray(row["child_probability"])
                assert probability.shape == (2,) and np.isfinite(probability).all() and ((0 <= probability) & (probability <= 1)).all()
                assert abs(probability.sum() - 1) < 1e-12
                assert row["child"] == int(probability.argmax()) + 1
                assert np.isfinite(row["movement_score"]) and 0 <= row["movement_score"] <= 1
                assert row["output"] == (row["child"] if row["movement_score"] >= .65 else 0)
            values = recompute(fold)
            child_folds.append(values["child_ba"])
            system_folds.append(values["system_ba"])
            combined.extend(fold)
        assert combined == rows
        np.testing.assert_allclose(child_folds, claimed["per_fold_child_ba"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(system_folds, claimed["per_fold_system_ba"], rtol=0, atol=1e-12)
        if name == "reference9_car":
            for subject in range(1, 6):
                old = read(Path(protocol["experiment"]["reference_predictions"]) / f"held_{subject:03d}" /
                           (protocol["experiment"]["reference_method"] + ".json"))
                current = [r for r in rows if r["subject"] == subject]
                for key in ["trial_id", "label", "child", "output"]:
                    assert [r[key] for r in old] == [r[key] for r in current]
                np.testing.assert_allclose([r["movement_score"] for r in old], [r["movement_score"] for r in current], rtol=1e-8, atol=1e-8)
    triggers = read(root / "decoupling_triggers.json")
    for reference, trigger in triggers.items():
        first, second = results[f"tier1_{reference}"], results[f"tier2_{reference}"]
        expected = second["rest_false"] > first["rest_false"] + 1e-12 or second["held_per_movement"] > first["held_per_movement"] + 1e-12
        assert trigger["triggered"] == expected
        combined_name = f"tier1_parent_tier2_child_{reference}"
        assert (combined_name in results) == expected
        if expected:
            parent = read(root / f"tier1_{reference}" / "predictions.json")
            child = read(root / f"tier2_{reference}" / "predictions.json")
            combined = read(root / combined_name / "predictions.json")
            assert [r["movement_score"] for r in combined] == [r["movement_score"] for r in parent]
            assert [r["child_probability"] for r in combined] == [r["child_probability"] for r in child]
    screens = read(root / "screening.json")
    reference = results["reference9_car"]
    for name, result in results.items():
        child_gain = result["child_ba"] - reference["child_ba"]
        forwarded_gain = (reference["wrong_per_forwarded"] - result["wrong_per_forwarded"]
                          if result["wrong_per_forwarded"] is not None and reference["wrong_per_forwarded"] is not None else None)
        eligible = ((child_gain >= .03 - 1e-12 or (forwarded_gain is not None and forwarded_gain >= .03 - 1e-12))
                    and result["rest_false"] <= reference["rest_false"] + .02 + 1e-12
                    and result["system_ba"] >= reference["system_ba"] - 1e-12)
        assert screens[name]["go"] == eligible
    result = {"passed": True, "recordings_audited": 50, "variants": len(results), "folds_per_variant": 5,
              "finite_feature_files": finite_files, "system_trials_per_variant": 540, "movement_trials_per_variant": 360,
              "baseline_reproduced": True, "independent_metrics_recomputed": True, "split_ids_disjoint": True,
              "test_ids_identical_across_variants": True, "conditional_composition_verified": True,
              "screening_independently_recomputed": True, "source_hashes_match": True}
    (root / "independent_audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    print(audit(parser.parse_args().directory))


if __name__ == "__main__":
    main()
