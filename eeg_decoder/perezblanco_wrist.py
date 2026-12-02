"""Separate, causal EEG-only four-direction wrist execution benchmark."""

import argparse
from importlib.metadata import version
from pathlib import Path
import shutil

import numpy as np
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from scipy.signal import butter, sosfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .ofner_calibration import rest_whitener, recenter
from .ofner_child_pivots import temporal_bins
from .perezblanco_data import EEG, TASK, checksum, load_recording, prepare_download, read_json, write_json
from .wrist_commands import WristCommand


def load_config(path):
    config = read_json(path)
    if (config["subjects"] != [1, 2, 3, 4, 5] or config["channels"] != EEG or config["return_all_modalities"] is not False
            or config["sample_rate_hz"] != 512 or config["parent_band_hz"] != [8, 30]
            or config["parent_window_seconds"] != [.5, 2.5] or config["movement_threshold"] != .65
            or config["covariance"] != "lwf" or config["mrcp_band_hz"] != [.3, 3]
            or config["mrcp_window_seconds"] != [0, 2] or config["beta_band_hz"] != [15, 25]
            or config["beta_window_seconds"] != [.5, 2.5] or config["temporal_bins"] != 20
            or config["source_runs"] != list(range(1, 9)) or config["child_calibration_runs"] != [2, 3]
            or config["evaluation_runs"] != [4, 5, 6, 7, 8] or config["target_rest_windows"] != 6
            or config["child_calibration_per_class"] != 18 or config["local_weight"] != .5):
        raise ValueError("Expected the approved frozen wrist protocol; no settings sweep allowed.")
    return config


def filtering(samples, band, reference, config):
    samples = np.asarray(samples, dtype=float)
    if samples.shape[0] != 8 or not np.isfinite(samples).all():
        raise ValueError("Expected eight finite EEG channels.")
    if reference == "car":
        samples = samples - samples.mean(axis=0, keepdims=True)
    elif reference != "native":
        raise ValueError("Unknown reference scheme.")
    return sosfilt(butter(config["filter_order"], band, btype="bandpass", fs=512, output="sos"), samples, axis=-1)


def covariance_windows(filtered, records, key):
    estimator = Covariances(estimator="lwf")
    return np.stack([estimator.transform(filtered[None, :, r[key][0]:r[key][1]])[0] for r in records])


def prepare(config, manifest, out):
    all_data = {reference: {} for reference in config["references"]}
    raw_audit = []
    for person in manifest["subjects"]:
        subject = person["subject"]
        collected = {reference: {"parent": [], "beta": [], "mrcp": []} for reference in config["references"]}
        records = []
        for entry in person["files"]:
            raw, rows = load_recording(entry, return_all_modalities=False)
            try:
                samples = raw.get_data()
                raw_audit.append({**entry, "returned_channels": raw.ch_names, "n_eeg": 8, "n_emg": 0,
                                  "excluded_emg_channels": ["M1L", "M1R", "M2L", "M2R", "M3L", "M3R", "M4L", "M4R"],
                                  "sample_rate_hz": float(raw.info["sfreq"]), "n_samples": int(raw.n_times),
                                  "native_reference": "right ear per original acquisition metadata"})
                for reference in config["references"]:
                    parts = collected[reference]
                    for feature, band, key in [("parent", config["parent_band_hz"], "parent_bounds_samples"),
                                               ("beta", config["beta_band_hz"], "beta_bounds_samples")]:
                        filtered = filtering(samples, band, reference, config)
                        parts[feature].append(covariance_windows(filtered, rows, key))
                    low = filtering(samples, config["mrcp_band_hz"], reference, config)
                    parts["mrcp"].append(np.concatenate([temporal_bins(low[None, :, r["mrcp_bounds_samples"][0]:r["mrcp_bounds_samples"][1]], 20)
                                                        for r in rows]))
                records.extend(rows)
            finally:
                raw.close()
        labels, runs = (np.array([r[key] for r in records]) for key in ["label", "run"])
        source_rest = labels == 0
        target_rest = np.flatnonzero((labels == 0) & (runs == 1))[:6]
        for reference, parts in collected.items():
            parent_covs, beta_covs, temporal = (np.concatenate(parts[key]) for key in ["parent", "beta", "mrcp"])
            tangent = TangentSpace(metric="riemann", tsupdate=False).fit(np.eye(8)[None])
            features = {}
            for role, rest in [("source", source_rest), ("target", target_rest)]:
                features[role + "_parent"] = tangent.transform(recenter(parent_covs, rest_whitener(parent_covs[rest])))
                features[role + "_beta"] = tangent.transform(recenter(beta_covs, rest_whitener(beta_covs[rest])))
                features[role + "_mrcp"] = temporal - temporal[rest].mean(axis=0)
            features.update(labels=labels, runs=runs, parent_covs=parent_covs, beta_covs=beta_covs, temporal_uncentered=temporal)
            if not all(np.isfinite(value).all() for value in features.values()):
                raise ValueError("Nonfinite wrist features.")
            all_data[reference][subject] = {**features, "records": records}
            np.savez_compressed(out / f"features_{reference}_s{subject:02d}.npz", **features)
        write_json(out / f"epochs_s{subject:02d}.json", records)
        print(f"Prepared S{subject:02d}: 320 movements and 320 pre-cue REST windows, EEG only.", flush=True)
    write_json(out / "raw_audit.json", raw_audit)
    return all_data


def split_indices(data, held):
    target = data[held]
    labels, runs = target["labels"], target["runs"]
    rest = np.flatnonzero((labels == 0) & (runs == 1))[:6]
    choices = []
    for label in [1, 2, 3, 4]:
        choices.extend(np.flatnonzero((labels == label) & np.isin(runs, [2, 3]))[:18])
    calibration = np.array(sorted(choices))
    test = np.flatnonzero(np.isin(runs, [4, 5, 6, 7, 8]))
    if len(rest) != 6 or np.bincount(labels[calibration], minlength=5).tolist() != [0, 18, 18, 18, 18]:
        raise ValueError("Target calibration budget mismatch.")
    if np.bincount(labels[test], minlength=5).tolist() != [200, 50, 50, 50, 50]:
        raise ValueError("Target evaluation count mismatch.")
    donors = sorted(set(data) - {held})
    donor_records = [r for s in donors for r in data[s]["records"]]
    select = lambda indices: [target["records"][i]["trial_id"] for i in indices]
    split = {"source_subjects": donors, "source_parent_fit": [r["trial_id"] for r in donor_records],
             "source_child_fit": [r["trial_id"] for r in donor_records if r["label"] != 0],
             "target_rest_alignment": select(rest), "target_child_calibration": select(calibration), "target_test": select(test)}
    groups = [set(split[key]) for key in ["source_parent_fit", "target_rest_alignment", "target_child_calibration", "target_test"]]
    if any(a & b for i, a in enumerate(groups) for b in groups[i+1:]):
        raise ValueError("Wrist split leakage.")
    return split, calibration, test


def estimator(features, labels, beta=False, parent=False):
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[.5, .5] if parent else None)
    return (lda if beta or parent else make_pipeline(StandardScaler(), lda)).fit(features, labels)


def metrics(rows):
    true, child, output = (np.array([r[key] for r in rows]) for key in ["label", "child", "output"])
    active, rest = true > 0, true == 0
    forwarded = active & (output > 0)
    wrong = forwarded & (output != true)
    result = {"n": len(rows), "n_active": int(active.sum()), "n_forwarded_active": int(forwarded.sum()),
              "rest_false_activation": float(np.mean(output[rest] != 0)), "movement_hold": float(np.mean(output[active] == 0)),
              "wrong_per_movement": float(wrong.sum()/active.sum()),
              "wrong_per_forwarded": float(wrong.sum()/forwarded.sum()) if forwarded.any() else None}
    for name, y, predicted, classes in [("child", true[active], child[active], [1, 2, 3, 4]),
                                        ("system", true, output, [0, 1, 2, 3, 4])]:
        matrix = confusion_matrix(y, predicted, labels=classes)
        precision, recall, _, support = precision_recall_fscore_support(y, predicted, labels=classes, zero_division=0)
        result.update({name + "_ba": float(balanced_accuracy_score(y, predicted)), name + "_matrix": matrix.tolist(),
                       name + "_precision": precision.tolist(), name + "_recall": recall.tolist(), name + "_support": support.tolist()})
    return result


def axis_diagnostic(matrix):
    matrix = np.asarray(matrix)
    same_pitch, same_yaw = int(matrix[:2, :2].sum()), int(matrix[2:, 2:].sum())
    correct_pitch, correct_yaw = int(np.trace(matrix[:2, :2])), int(np.trace(matrix[2:, 2:]))
    same, correct, total = same_pitch + same_yaw, int(np.trace(matrix)), int(matrix.sum())
    return {"axis_mapping": {"pitch": ["WRIST_FLEXION", "WRIST_EXTENSION"], "yaw": ["WRIST_RADIAL", "WRIST_ULNAR"]},
            "axis_accuracy": same/total, "within_correct_axis_polarity_accuracy": correct/same if same else None,
            "pitch_polarity_given_correct_axis": correct_pitch/same_pitch if same_pitch else None,
            "yaw_polarity_given_correct_axis": correct_yaw/same_yaw if same_yaw else None,
            "n_correct_direction": correct, "n_opposite_direction_within_axis": same-correct,
            "n_axis_crossing": total-same, "n_movements": total}


def evaluate(all_data, config, out):
    results = {}
    for reference, data in all_data.items():
        pooled = {method: [] for method in config["variants"]}
        per_fold = {method: [] for method in config["variants"]}
        for held in config["subjects"]:
            target = data[held]
            split, calibration, test = split_indices(data, held)
            directory = out / reference / f"held_{held:02d}"
            directory.mkdir(parents=True)
            write_json(directory / "split.json", split)
            donors = split["source_subjects"]
            parent = estimator(np.concatenate([data[s]["source_parent"] for s in donors]),
                               np.concatenate([data[s]["labels"] != 0 for s in donors]), parent=True)
            scores = parent.predict_proba(target["target_parent"][test])[:, 1]
            decisions = {}
            for feature in ["mrcp", "beta"]:
                source = estimator(np.concatenate([data[s]["source_" + feature][data[s]["labels"] != 0] for s in donors]),
                                   np.concatenate([data[s]["labels"][data[s]["labels"] != 0] for s in donors]), beta=feature == "beta")
                local = estimator(target["target_" + feature][calibration], target["labels"][calibration], beta=feature == "beta")
                np.testing.assert_array_equal(source.classes_, [1, 2, 3, 4])
                np.testing.assert_array_equal(local.classes_, source.classes_)
                source_prob = source.predict_proba(target["target_" + feature][test])
                local_prob = local.predict_proba(target["target_" + feature][test])
                decisions[feature + "_blend_18"] = .5 * source_prob + .5 * local_prob
                if feature == "mrcp":
                    decisions["mrcp_zero"], decisions["mrcp_local_18"] = source_prob, local_prob
            gate_reference = None
            for method in config["variants"]:
                probability = decisions[method]
                child = probability.argmax(axis=1) + 1
                output = np.where(scores >= .65, child, 0)
                rows = [{"task": TASK, "trial_id": target["records"][index]["trial_id"], "subject": held,
                         "run": target["records"][index]["run"], "label": int(target["labels"][index]),
                         "label_name": WristCommand(target["labels"][index]).name, "child": int(c),
                         "child_name": WristCommand(c).name, "output": int(cmd), "output_name": WristCommand(cmd).name,
                         "movement_score": float(score), "child_probability": p.tolist()}
                        for index, c, cmd, score, p in zip(test, child, output, scores, probability, strict=True)]
                gates = [(r["trial_id"], r["movement_score"], r["output"] > 0) for r in rows]
                if gate_reference is None:
                    gate_reference = gates
                assert gates == gate_reference
                write_json(directory / f"{method}_predictions.json", rows)
                values = metrics(rows)
                per_fold[method].append({"subject": held, **values})
                pooled[method].extend(rows)
            print(f"Scored {reference} LOSO S{held:02d}; shared parent gate across all four children.", flush=True)
        for method, rows in pooled.items():
            name = reference + "_" + method
            result = metrics(rows)
            result["per_fold_child_ba"] = [r["child_ba"] for r in per_fold[method]]
            result["per_fold_system_ba"] = [r["system_ba"] for r in per_fold[method]]
            result["axis_diagnostic"] = axis_diagnostic(result["child_matrix"])
            write_json(out / f"{name}_predictions.json", rows)
            write_json(out / f"{name}_folds.json", per_fold[method])
            results[name] = result
    write_json(out / "metrics.json", results)
    return results


def report(results, config, out):
    top = max(results, key=lambda name: (results[name]["child_ba"], results[name]["system_ba"]))
    r = results[top]
    profile = {"task": TASK, "candidate": top, "selection": "descriptive highest child BA, then system BA; exploratory",
               "paradigm": "motor execution with continuous visual feedback; not pure motor imagery",
               "class_order": config["classes"][1:], "rest_false_activation": r["rest_false_activation"],
               "movement_hold": r["movement_hold"], "child_confusion_matrix": r["child_matrix"],
               "child_confusion_row_probabilities": (np.asarray(r["child_matrix"])/np.asarray(r["child_matrix"]).sum(axis=1, keepdims=True)).tolist(),
               "child_ba": r["child_ba"], "system_ba": r["system_ba"], "axis_diagnostic": r["axis_diagnostic"],
               "parent_threshold": .65, "n_rest": 1000, "n_movements": 1000, "simulation_connected": False,
               "transfer_limitation": "Measured trial-window statistics; not continuous command rates or evidence of imagery transfer."}
    write_json(out / "operating_profile.json", profile)
    lines = ["# PerezBlanco2026 wrist execution benchmark", "",
             "**Motor execution with continuous visual feedback, not pure motor imagery.** EEG only: eight channels at 512 Hz; "
             "all eight EMG and all state/kinematic channels excluded from model inputs. Participants 01-05 were verified right-handed "
             "in the original Figshare participant table; NEMAR's table has no individual handedness. No other participants' signals were downloaded.", "",
             "Five LOSO folds, donors logical runs 1-8, target six run-1 REST windows, first 18 chronological trials per direction "
             "from runs 2-3, target runs 4-8 evaluation. Eight logical runs are the first eight sorted original task EDFs; "
             "physical filenames have gaps and extra runs. See download_manifest.json for the exact map. "
             "2,000 system trials: 1,000 matched REST and 1,000 movement (250 per direction).", "",
             "Parent: causal 8-30 Hz Ledoit-Wolf covariance, per-person Riemannian REST alignment, shrinkage LDA, gate 0.65. "
             "Approved fixed parent/beta interval +0.5 to +2.5 s; end clipped to recorded return marker. MRCP interval +0 to +2 s. "
             "REST is the trailing up-to-two seconds of the motionless all-target preview immediately before movement. "
             "Measured phase jitter can shorten an interval by a few samples; no padding/resampling or timing sweep. "
             "State edges define epochs only; continuous EEG filtering carries its causal history across trials within a run. "
             "Chronological separation does not eliminate physiological carryover from the preceding movement.", "",
             "CAR averages only eight EEG channels before filtering. Native preserves the right-ear recording reference. "
             "Zero-shot child still receives six REST alignment trials. Calibration is 18/class; blends are 50:50. "
             "The unchanged Ofner module uses OAS; this separate benchmark uses the requested Ledoit-Wolf covariance. "
             "The parent window also differs from Ofner +1 to +3 s by explicit user approval. No cleaner, synthetic signals, sweeps or simulation.", "",
             "Chance references: child BA 25%; five-state system BA 20%. REST has more trials than each movement class; "
             "BA weights classes equally and is not overall sample accuracy.", "",
             "| Variant | Child BA | System BA | REST false | Movement HOLD | Wrong/all movements | Wrong/forwarded movements |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, value in results.items():
        wrong = f"{value['wrong_per_forwarded']:.1%}" if value["wrong_per_forwarded"] is not None else "n/a"
        lines.append(f"| {name} | {value['child_ba']:.1%} | {value['system_ba']:.1%} | {value['rest_false_activation']:.1%} | "
                     f"{value['movement_hold']:.1%} | {value['wrong_per_movement']:.1%} | {wrong} |")
    lines.extend(["", "## Per-fold child BA", "", "| Variant | S01 | S02 | S03 | S04 | S05 |", "|---|---:|---:|---:|---:|---:|"])
    for name, value in results.items():
        lines.append("| " + name + " | " + " | ".join(f"{p:.1%}" for p in value["per_fold_child_ba"]) + " |")
    lines.extend(["", f"## Top descriptive candidate: {top}", "", "Rows true, columns predicted; FLEXION, EXTENSION, RADIAL, ULNAR.", "",
                  "| | FLEXION | EXTENSION | RADIAL | ULNAR |", "|---|---:|---:|---:|---:|"])
    for name, values in zip(config["classes"][1:], r["child_matrix"]):
        lines.append("| " + name + " | " + " | ".join(str(n) for n in values) + " |")
    axis = r["axis_diagnostic"]
    lines.extend(["", f"Pitch-vs-yaw axis accuracy: **{axis['axis_accuracy']:.1%}**. "
                  f"Polarity accuracy **conditional on choosing the correct axis**: **{axis['within_correct_axis_polarity_accuracy']:.1%}**. "
                  "Pitch groups flexion/extension; yaw groups radial/ulnar deviation (functional labels for these two wrist planes). "
                  "This conditional polarity figure excludes axis-crossing mistakes; the four-way BA includes them.", "",
                  f"Correct directions: {axis['n_correct_direction']}; opposite-direction errors within axis: "
                  f"{axis['n_opposite_direction_within_axis']}; axis-crossing errors: {axis['n_axis_crossing']}.", "",
                  "Full exact sample/second bounds are in epochs_s*.json. independent_audit.json checks split IDs, "
                  "metrics, finite features, parent-score identity and frozen-hand integrity. operating_profile.json is a measured "
                  "offline profile for future wrapper work; it is not connected to MuJoCo.", "",
                  "[Original dataset and protocol](https://doi.org/10.1038/s41597-026-07287-z)",
                  "[Original data](https://doi.org/10.6084/m9.figshare.29666735)"])
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return top


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/perezblanco_wrist.json")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    manifest = prepare_download(config) if args.download else read_json(Path(config["data_dir"]) / "verified_manifest.json")
    out = Path(config["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Choose an empty wrist output directory; prior results are never overwritten.")
    frozen = Path("configs/hand_grasp_reference9_car_v1.json")
    scripts = [Path(__file__), Path("eeg_decoder/perezblanco_data.py"), Path("eeg_decoder/perezblanco_wrist_audit.py"),
               Path("eeg_decoder/wrist_commands.py"), Path("eeg_decoder/ofner_calibration.py"), Path("eeg_decoder/ofner_child_pivots.py")]
    write_json(out / "protocol.json", {"config": config, "paradigm": "motor_execution_with_continuous_visual_feedback",
        "source_sha256": {str(p): checksum(p) for p in scripts}, "hand_registry_sha256": checksum(frozen),
        "versions": {p: version(p) for p in ["mne", "numpy", "scipy", "scikit-learn", "pyriemann"]},
        "loader": "Original Figshare source used by official MOABB loader; MOABB not installed, no package upgrades to frozen EEG environment."})
    write_json(out / "download_manifest.json", manifest)
    with threadpool_limits(limits=1):
        data = prepare(config, manifest, out)
        results = evaluate(data, config, out)
        top = report(results, config, out)
        from .perezblanco_wrist_audit import audit
        print(audit(out), flush=True)
        print(f"Top descriptive candidate: {top}, child BA {results[top]['child_ba']:.1%}; report {out / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
