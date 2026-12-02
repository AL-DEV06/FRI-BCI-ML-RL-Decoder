"""Locked causal OPEN/CLOSE MRCP montage and spatial-reference ablations."""

import argparse
from importlib.metadata import version
from pathlib import Path
import re

import mne
import numpy as np
from pyriemann.estimation import Covariances
from scipy.signal import butter, sosfilt
from threadpoolctl import threadpool_limits

from .baseline import preprocess_run, write_json
from .ofner2017 import EOG, load_config, read_json, read_recording, window_records
from .ofner_child_pivots import Participant, fit_lda, fit_source, temporal_bins
from .ofner_child_sweep import Session, fit_parent, make_features, summarize
from .ofner_download import digest


REFERENCE = ["C3", "Cz", "C4", "C1", "C2", "FC1", "FC2", "CP1", "CP2"]
CORE = ["C3", "C1", "Cz", "C2", "C4", "CP3", "CPz", "CP4"]
GRID = ["FC3", "FC1", "FCz", "FC2", "FC4", "C3", "C1", "Cz", "C2", "C4", "CP3", "CP1", "CPz", "CP2", "CP4"]
EXTRA = ["FCC3h", "FCC1h", "CCP3h", "CCP1h", "CPP3h", "P3", "P1"]
FORBIDDEN = re.compile(r"^(Fp|AF|FT|TP|TTP|O|PO|PPO)|^F[5-8]|^T[78](?:$|h)", re.IGNORECASE)


def montage_definitions(config):
    montages = {"reference9": config["reference_montage"], "tier0": config["tier0"],
                "tier1": config["tier1"], "tier2": config["tier1"] + config["tier2_additions"]}
    for name, channels in montages.items():
        if len(channels) != len(set(channels)) or any(FORBIDDEN.search(c) for c in channels):
            raise ValueError(f"Duplicate or excluded electrodes in {name}.")
    return montages


def variants(config):
    montages = montage_definitions(config)
    rows = {name + "_car": {"channels": channels, "reference": "car"} for name, channels in montages.items()}
    rows.update({name + "_native": {"channels": montages[name], "reference": "native"}
                 for name in config["reference_ablation"]})
    return rows


def load_protocol(path):
    config = read_json(path)
    primer = read_json(config["primer"])
    base = load_config(primer["dataset_config"])
    if (config["reference_montage"] != REFERENCE or config["tier0"] != CORE or config["tier1"] != GRID
            or config["tier2_additions"] != EXTRA or base["channels"] != REFERENCE
            or config["calibration_runs"] != [2, 3, 4] or config["evaluation_runs"] != list(range(5, 11))
            or config["trials_per_child_class"] != 18 or config["child_band_hz"] != [.3, 3]
            or config["child_window_seconds_after_cue"] != [0, 2] or config["child_bins"] != 20
            or config["local_probability_weight"] != .5 or config["main_reference"] != "car"
            or config["reference_ablation"] != ["tier1", "tier2"]
            or primer["target_rest_run"] != 1 or primer["parent_band_hz"] != [8, 30]
            or primer["parent_window_seconds_after_cue"] != [1, 3] or primer["movement_threshold"] != .65
            or config["screen"]["minimum_child_ba_gain"] != .03
            or config["screen"]["minimum_forwarded_accuracy_gain"] != .03
            or config["screen"]["maximum_rest_false_increase"] != .02
            or config["screen"]["require_system_ba_not_worse"] is not True):
        raise ValueError("Expected the locked montage comparison; register other settings separately.")
    return config, primer, base


def availability(available, montages):
    return {name: [c for c in channels if c not in available] for name, channels in montages.items()}


def audit_recordings(base, config, published, out):
    records = []
    montages = montage_definitions(config)
    for subject in base["subjects"]:
        for run in base["training_runs"] + base["test_runs"]:
            path = Path(base["data_dir"]) / f"motorimagination_subject{subject}_run{run}.gdf"
            entry = published[path.name]
            algorithm, checksum = entry["checksum"].split(":")
            verified = path.stat().st_size == entry["size"] and digest(path, algorithm) == checksum
            if not verified:
                raise ValueError(f"Publisher checksum mismatch: {path.name}")
            raw = mne.io.read_raw_gdf(path, eog=EOG, misc=list(range(64, 96)), preload=False, verbose="ERROR")
            try:
                channels = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True)]
                records.append({"file": path.name, "subject": subject, "run": run,
                                "eeg_channels": channels, "n_eeg": len(channels), "sample_rate_hz": raw.info["sfreq"],
                                "missing": availability(channels, montages), "publisher_checksum": entry["checksum"],
                                "custom_reference_applied": int(raw.info["custom_ref_applied"]),
                                "excluded_region_labels": [c for c in channels if FORBIDDEN.search(c)]})
            finally:
                raw.close()
    result = {"requested_montages": montages, "files": records,
              "native_definition": "No digital rereferencing; preserve recorded reference. Paper reports right mastoid.",
              "reference_source": "https://doi.org/10.1371/journal.pone.0182578",
              "substitutions": [], "all_requested_channels_available": not any(
                  missing for row in records for missing in row["missing"].values())}
    write_json(out / "channel_audit.json", result)
    if not result["all_requested_channels_available"]:
        raise ValueError("Missing requested electrodes; see channel_audit.json. No substitution performed.")
    if any(r["n_eeg"] != 61 or r["sample_rate_hz"] != 512 or r["custom_reference_applied"] != 0 for r in records):
        raise ValueError("Unexpected EEG layout, sample rate or existing digital reference; inspect audit.")
    print(f"Channel audit: all requested labels present in {len(records)} verified recordings; no substitutions.", flush=True)
    return result


def filter_selected(samples, channels, base, band, reference):
    settings = {**base, "channels": channels, "bandpass_hz": band}
    if reference == "car":
        return preprocess_run(samples, settings)
    if reference != "native":
        raise ValueError("Reference must be native or selected-montage CAR.")
    if samples.shape[0] != len(channels) or not np.isfinite(samples).all():
        raise ValueError("Nonfinite samples or wrong selected montage.")
    sos = butter(base["filter_order"], band, btype="bandpass", fs=base["sample_rate_hz"], output="sos")
    return sosfilt(sos, samples, axis=-1)


def prepare_subject(base, config, primer, subject, definitions, out):
    records = []
    arrays = {name: {"covariances": [], "temporal": []} for name in definitions}
    fs = base["sample_rate_hz"]
    for run in base["training_runs"] + base["test_runs"]:
        path = Path(base["data_dir"]) / f"motorimagination_subject{subject}_run{run}.gdf"
        raw, _ = read_recording(path, base)
        try:
            rows, slices = window_records(raw.annotations, raw.n_times, subject, run, base)
            cue = [round(r["annotation_onset_seconds"] * fs) for r in rows]
            for name, definition in definitions.items():
                channels, reference = definition["channels"], definition["reference"]
                samples = raw.get_data(picks=channels)
                parent = filter_selected(samples, channels, base, primer["parent_band_hz"], reference)
                windows = np.stack([parent[:, start:stop] for start, stop in slices])
                arrays[name]["covariances"].append(Covariances(estimator="oas").transform(windows))
                low = filter_selected(samples, channels, base, config["child_band_hz"], reference)
                early = np.stack([low[:, start:start + 2 * fs] for start in cue])
                arrays[name]["temporal"].append(temporal_bins(early, config["child_bins"]))
            records.extend(rows)
        finally:
            raw.close()
    labels = np.array([r["label_id"] for r in records])
    runs = np.array([r["run"] for r in records])
    source_rest = (labels == 0) & np.isin(runs, base["training_runs"])
    target_rest = (labels == 0) & (runs == primer["target_rest_run"])
    if source_rest.sum() != 48 or target_rest.sum() != 6:
        raise ValueError("Unexpected REST reference counts.")
    people = {}
    for name, parts in arrays.items():
        covs = np.concatenate(parts["covariances"])
        temporal = np.concatenate(parts["temporal"])
        source_parent = make_features(covs[None], source_rest)[0]
        target_parent = make_features(covs[None], target_rest)[0]
        source_child = temporal - temporal[source_rest].mean(axis=0)
        target_child = temporal - temporal[target_rest].mean(axis=0)
        saved = {"parent_source": source_parent[None], "parent_primed": target_parent[None],
                 "child_source": source_child, "child_primed": target_child,
                 "parent_covariances": covs, "temporal_uncentered": temporal}
        if not all(np.isfinite(value).all() for value in saved.values()):
            raise ValueError(f"Nonfinite prepared features: {name} S{subject:02d}")
        np.savez_compressed(out / name / f"features_s{subject:02d}.npz", **saved)
        people[name] = Participant(records, {"mrcp_early": source_child}, {"mrcp_early": target_child},
                                   Session(source_parent[None], target_parent[None], labels, runs,
                                           [r["trial_id"] for r in records]))
    write_json(out / f"records_s{subject:02d}.json", records)
    print(f"Prepared S{subject:02d}: all {len(definitions)} montage/reference variants, {len(records)} trials.", flush=True)
    return people


def split_ids(data, held, base, config, primer):
    target = data[held]
    labels, runs = target.parent_data.labels, target.parent_data.runs
    rest = (runs == primer["target_rest_run"]) & (labels == 0)
    calibration = np.isin(runs, config["calibration_runs"]) & (labels != 0)
    test = np.isin(runs, config["evaluation_runs"])
    if (rest.sum() != 6 or any(np.sum(calibration & (labels == c)) != 18 for c in [1, 2])
            or any(np.sum(test & (labels == c)) != 36 for c in [0, 1, 2])):
        raise ValueError("Unexpected locked split counts.")
    selected = lambda mask: [r["trial_id"] for r, keep in zip(target.records, mask) if keep]
    donors = [s for s in base["subjects"] if s != held]
    source = [r for subject in donors for r in data[subject].records if r["run"] in base["training_runs"]]
    split = {"source_subjects": donors, "source_parent_fit": [r["trial_id"] for r in source],
             "source_child_fit": [r["trial_id"] for r in source if r["label_id"] != 0],
             "source_rest_alignment": [r["trial_id"] for r in source if r["label_id"] == 0],
             "target_rest_alignment": selected(rest), "target_child_calibration": selected(calibration),
             "target_test": selected(test)}
    groups = [set(split[key]) for key in ["source_parent_fit", "target_rest_alignment", "target_child_calibration", "target_test"]]
    if any(a & b for i, a in enumerate(groups) for b in groups[i+1:]):
        raise ValueError("Leakage across donor fitting, target REST, child calibration or evaluation.")
    return split, calibration, test


def fit_variant(name, data, base, config, primer, out):
    rows, folds = [], []
    parents = {(s, "imagery"): person.parent_data for s, person in data.items()}
    for held in base["subjects"]:
        split, calibration, test = split_ids(data, held, base, config, primer)
        target = data[held]
        parent = fit_parent(parents, split["source_subjects"], base["training_runs"])
        scores = parent.predict_proba(target.parent_data.primed[0, test])[:, 1]
        source = fit_source(data, split["source_subjects"], base["training_runs"], "mrcp_early")
        local = fit_lda(target.primed["mrcp_early"][calibration], target.parent_data.labels[calibration], "mrcp_early")
        np.testing.assert_array_equal(source.classes_, [1, 2])
        np.testing.assert_array_equal(local.classes_, source.classes_)
        features = target.primed["mrcp_early"][test]
        probability = .5 * source.predict_proba(features) + .5 * local.predict_proba(features)
        child = source.classes_[probability.argmax(axis=1)]
        output = np.where(scores >= primer["movement_threshold"], child, 0)
        fold_rows = [{"trial_id": r["trial_id"], "subject": held, "run": r["run"], "label": int(r["label_id"]),
                      "child": int(c), "child_probability": p.tolist(), "movement_score": float(score), "output": int(cmd)}
                     for r, c, p, score, cmd in zip([r for r, keep in zip(target.records, test) if keep],
                                                    child, probability, scores, output, strict=True)]
        directory = out / name / f"held_{held:03d}"
        directory.mkdir()
        write_json(directory / "split.json", split)
        write_json(directory / "predictions.json", fold_rows)
        if name == "reference9_car":
            old_path = Path(config["reference_predictions"]) / f"held_{held:03d}" / (config["reference_method"] + ".json")
            old = read_json(old_path)
            if [r["trial_id"] for r in old] != [r["trial_id"] for r in fold_rows]:
                raise RuntimeError("Reference baseline trial IDs do not match the historical run.")
            for key in ["label", "child", "output"]:
                np.testing.assert_array_equal([r[key] for r in fold_rows], [r[key] for r in old])
            np.testing.assert_allclose(scores, [r["movement_score"] for r in old], rtol=1e-8, atol=1e-8)
        rows.extend(fold_rows)
        folds.append({"subject": held, **summarize(fold_rows)})
    write_json(out / name / "predictions.json", rows)
    write_json(out / name / "folds.json", folds)
    result = summarize(rows)
    result["per_fold_child_ba"] = [r["child_ba"] for r in folds]
    result["per_fold_system_ba"] = [r["system_ba"] for r in folds]
    result["mean_subject_child_ba"] = float(np.mean(result["per_fold_child_ba"]))
    write_json(out / name / "metrics.json", result)
    print(f"{name}: child BA {result['child_ba']:.1%}; system BA {result['system_ba']:.1%}; "
          f"rest false {result['rest_false']:.1%}; HOLD {result['held_per_movement']:.1%}", flush=True)
    return result


def needs_decoupling(tier1, tier2):
    return tier2["rest_false"] > tier1["rest_false"] + 1e-12 or tier2["held_per_movement"] > tier1["held_per_movement"] + 1e-12


def decouple(reference, out):
    parent_name, child_name = f"tier1_{reference}", f"tier2_{reference}"
    name = f"tier1_parent_tier2_child_{reference}"
    directory = out / name
    directory.mkdir()
    rows, folds = [], []
    for subject in range(1, 6):
        parent_dir, child_dir = out / parent_name / f"held_{subject:03d}", out / child_name / f"held_{subject:03d}"
        parent, child = read_json(parent_dir / "predictions.json"), read_json(child_dir / "predictions.json")
        if [(r["trial_id"], r["label"]) for r in parent] != [(r["trial_id"], r["label"]) for r in child]:
            raise ValueError("Decoupled stages have different test identities.")
        combined = [{**c, "movement_score": p["movement_score"],
                     "output": c["child"] if p["movement_score"] >= .65 else 0} for p, c in zip(parent, child)]
        fold_dir = directory / f"held_{subject:03d}"
        fold_dir.mkdir()
        split = read_json(child_dir / "split.json")
        if split != read_json(parent_dir / "split.json"):
            raise ValueError("Decoupled stages have different fitting/calibration splits.")
        write_json(fold_dir / "split.json", {**split, "parent_variant": parent_name, "child_variant": child_name})
        write_json(fold_dir / "predictions.json", combined)
        folds.append({"subject": subject, **summarize(combined)})
        rows.extend(combined)
    result = summarize(rows)
    result["per_fold_child_ba"] = [r["child_ba"] for r in folds]
    result["per_fold_system_ba"] = [r["system_ba"] for r in folds]
    result["mean_subject_child_ba"] = float(np.mean(result["per_fold_child_ba"]))
    write_json(directory / "predictions.json", rows)
    write_json(directory / "folds.json", folds)
    write_json(directory / "metrics.json", result)
    return name, result


def screening(candidate, reference, settings):
    child_gain = candidate["child_ba"] - reference["child_ba"]
    forwarded_gain = (reference["wrong_per_forwarded"] - candidate["wrong_per_forwarded"]
                      if reference["wrong_per_forwarded"] is not None and candidate["wrong_per_forwarded"] is not None else None)
    rest_change = candidate["rest_false"] - reference["rest_false"]
    system_change = candidate["system_ba"] - reference["system_ba"]
    gain = child_gain >= settings["minimum_child_ba_gain"] - 1e-12 or (
        forwarded_gain is not None and forwarded_gain >= settings["minimum_forwarded_accuracy_gain"] - 1e-12)
    eligible = gain and rest_change <= settings["maximum_rest_false_increase"] + 1e-12 and system_change >= -1e-12
    return {"go": bool(eligible), "child_ba_gain": child_gain, "forwarded_direction_accuracy_gain": forwarded_gain,
            "rest_false_change": rest_change, "system_ba_change": system_change,
            "movement_hold_change": candidate["held_per_movement"] - reference["held_per_movement"]}


def write_report(results, screens, triggers, out):
    lines = ["# Ofner2017 causal sensorimotor montage comparison", "",
             "Early 0.3-3 Hz MRCP source/local equal-probability blend; 18 OPEN and 18 CLOSE target calibration trials. "
             "Parent 8-30 Hz, REST alignment, fixed 0.65 gate. Five LOSO folds; target runs 5-10; "
             "540 system / 360 movement trials per variant. No cleaner, synthetic signals or simulation.", "",
             "Child chance BA 50%; three-state system chance BA 33.3%. These development-participant comparisons are exploratory.", "",
             "| Variant | Child BA | System BA | REST false | Movement HOLD | Wrong/all movements | Wrong/forwarded movements | Screen |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for name, r in results.items():
        wrong = f"{r['wrong_per_forwarded']:.1%}" if r["wrong_per_forwarded"] is not None else "n/a"
        status = "Reference" if name == "reference9_car" else "GO" if screens[name]["go"] else "NO-GO"
        lines.append(f"| {name} | {r['child_ba']:.1%} | {r['system_ba']:.1%} | {r['rest_false']:.1%} | "
                     f"{r['held_per_movement']:.1%} | {r['wrong_per_movement']:.1%} | {wrong} | {status} |")
    lines.extend(["", "## Per-fold child BA", "", "| Variant | S01 | S02 | S03 | S04 | S05 |", "|---|---:|---:|---:|---:|---:|"])
    for name, r in results.items():
        lines.append("| " + name + " | " + " | ".join(f"{value:.1%}" for value in r["per_fold_child_ba"]) + " |")
    eligible = [name for name in results if name != "reference9_car" and screens[name]["go"]]
    pool = eligible or list(results)
    top = max(pool, key=lambda name: (results[name]["child_ba"], results[name]["system_ba"]))
    lines.extend(["", "## Top candidate and confusion matrix", "",
                  f"Top {'screen-positive candidate' if eligible else 'descriptive variant (no montage passed screening)'}: **{top}**. "
                  "Rows true, columns predicted; OPEN, CLOSE.", "", "| | Predicted OPEN | Predicted CLOSE |", "|---|---:|---:|"])
    matrix = results[top]["child_matrix"]
    lines.extend([f"| True OPEN | {matrix[0][0]} | {matrix[0][1]} |", f"| True CLOSE | {matrix[1][0]} | {matrix[1][1]} |", "",
                  "## Screening and interpretation", "",
                  "GO requires child BA gain >=3.0 percentage points OR forwarded-direction accuracy gain >=3.0 points; "
                  "REST false activation increase <=2.0 points; and no lower system BA, relative to reference9_car. "
                  "The forwarded-accuracy margin is the declared numerical interpretation of meaningful improvement. "
                  "Always inspect forwarding coverage: higher HOLD can make emitted-command accuracy look better.", "",
                  "CAR is computed over the selected montage only, before causal filtering. Native leaves the recorded "
                  "reference unchanged (the paper reports right mastoid). Native and CAR comparisons use the same montage and splits.", "",
                  "The conditional decoupling decision uses the same exploratory evaluation scores. It is an adaptive follow-up, "
                  "not independent confirmation; higher-dimensional covariance is a possible explanation, not established causation.", "",
                  "```json", __import__("json").dumps(triggers, indent=2), "```", "",
                  "The reference reproduction checks all trial IDs, labels, child outputs, system outputs and parent probabilities "
                  "against the previous early MRCP blend. See baseline_reproduction.json and independent_audit.json. "
                  "Per-variant matrices, class precision/recall, predictions, split IDs and finite features are saved separately.", "",
                  "[Original Ofner acquisition/reference description](https://doi.org/10.1371/journal.pone.0182578)"])
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(out / "top_candidate.json", {"variant": top, "screen_positive": top in eligible,
                                            "child_matrix": matrix, "class_order": ["OPEN", "CLOSE"]})
    return top


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/ofner_montage.json")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    config, primer, base = load_protocol(args.config)
    args.output.mkdir(parents=True, exist_ok=False)
    definitions = variants(config)
    sources = [Path(__file__), Path("eeg_decoder/ofner_child_pivots.py"), Path("eeg_decoder/ofner_child_sweep.py"),
               Path("eeg_decoder/ofner2017.py"), Path("eeg_decoder/ofner_calibration.py"), Path("eeg_decoder/baseline.py"),
               Path("eeg_decoder/compare_subjects.py"), Path("eeg_decoder/ofner_montage_audit.py")]
    write_json(args.output / "protocol.json", {"experiment": config, "primer": primer, "dataset": base, "variants": definitions,
               "source_sha256": {str(p): digest(p, "sha256") for p in sources},
               "versions": {p: version(p) for p in ["mne", "numpy", "scipy", "scikit-learn", "pyriemann"]}})
    mne.set_log_level("WARNING")
    published = {r["key"]: r for r in read_json(Path(base["data_dir"]) / "record.json")["files"]}
    with threadpool_limits(limits=1):
        audit_recordings(base, config, published, args.output)
        if args.audit_only:
            return
        for name in definitions:
            (args.output / name).mkdir()
        data = {name: {} for name in definitions}
        for subject in base["subjects"]:
            for name, person in prepare_subject(base, config, primer, subject, definitions, args.output).items():
                data[name][subject] = person
        results = {}
        # Verify the baseline before evaluating any expanded montage.
        results["reference9_car"] = fit_variant("reference9_car", data["reference9_car"], base, config, primer, args.output)
        write_json(args.output / "baseline_reproduction.json", {"passed": True, "folds": 5, "n": 540,
                   "movement_score_tolerance": {"rtol": 1e-8, "atol": 1e-8},
                   "historical_sha256": {str(p): digest(p, "sha256") for p in [
                       Path(config["reference_predictions"]) / f"held_{s:03d}" / (config["reference_method"] + ".json")
                       for s in base["subjects"]]}})
        for name in definitions:
            if name != "reference9_car":
                results[name] = fit_variant(name, data[name], base, config, primer, args.output)
        triggers = {}
        for reference in ["car", "native"]:
            tier1, tier2 = results[f"tier1_{reference}"], results[f"tier2_{reference}"]
            trigger = needs_decoupling(tier1, tier2)
            triggers[reference] = {"triggered": trigger, "rest_false_change": tier2["rest_false"] - tier1["rest_false"],
                                   "hold_change": tier2["held_per_movement"] - tier1["held_per_movement"]}
            if trigger:
                name, result = decouple(reference, args.output)
                results[name] = result
                print(f"Conditional {name}: child BA {result['child_ba']:.1%}; system BA {result['system_ba']:.1%}", flush=True)
        screens = {name: screening(r, results["reference9_car"], config["screen"]) for name, r in results.items()}
        write_json(args.output / "metrics.json", results)
        write_json(args.output / "screening.json", screens)
        write_json(args.output / "decoupling_triggers.json", triggers)
        top = write_report(results, screens, triggers, args.output)
        from .ofner_montage_audit import audit
        print(audit(args.output), flush=True)
        print(f"Top candidate: {top}. Report: {args.output / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
