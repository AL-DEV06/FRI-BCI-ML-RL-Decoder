"""Fixed confidence-gated Ofner hierarchy with a 20-30 Hz movement child."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import mne
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from .baseline import preprocess_run, write_json
from .hierarchy import HierarchicalTangentDecoder
from .ofner2017 import load_config, make_epochs, metrics, read_json, read_recording, window_records
from .ofner_download import digest
from .offline_cleaning import filter_raw, reject_audit


def prepare_bands(base, settings, output):
    source = Path(settings["prepared_source"])
    if read_json(source / "protocol.json") != {"config": base, "with_cleaner": True}:
        raise ValueError("Original Ofner preparation differs from this protocol.")
    for subject in base["subjects"]:
        original = source / f"subject_{subject:03d}"
        folder = output / "bands" / f"subject_{subject:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        checkpoint = read_json(original / "prepared.json")
        for name, key in (("windows.npz", "windows_sha256"), ("metadata.json", "metadata_sha256")):
            if digest(original / name, "sha256") != checkpoint[key]:
                raise ValueError("Original prepared windows or metadata changed.")
        if (folder / "complete.json").exists():
            cache = read_json(folder / "complete.json")
            if cache["source"] != checkpoint or cache["sha256"] != digest(folder / "narrow.npz", "sha256"):
                raise ValueError("Narrow-band cache provenance changed.")
            continue
        records = read_json(original / "metadata.json")
        training_ids = {r["trial_id"] for r in records if r["run"] in base["training_runs"]}
        fit = read_json(original / "cleaning_fit.json")
        ica_review = read_json(original / "ica_review.json")
        if set(fit["fit_trial_ids"]) != training_ids or not set(ica_review["fit_trial_ids"]) <= training_ids:
            raise ValueError("Original cleaner fitting includes unexpected trials.")
        ica = mne.preprocessing.read_ica(original / "cleaning-ica.fif", verbose=False)
        repair = joblib.load(original / "cleaners.joblib")["post"]
        expected_files = {r["file"]: r["sha256"] for r in read_json(original / "audit.json")}
        causal, clean, metadata = [], [], []
        with np.load(original / "windows.npz", allow_pickle=False) as arrays:
            broad = arrays["causal"]
        for run in base["training_runs"] + base["test_runs"]:
            path = Path(base["data_dir"]) / f"motorimagination_subject{subject}_run{run}.gdf"
            if digest(path, "sha256") != expected_files[path.name]:
                raise ValueError("Original GDF file checksum changed.")
            raw, _ = read_recording(path, base)
            rows, slices = window_records(raw.annotations, raw.n_times, subject, run, base)
            selected = raw.get_data(picks=base["channels"])
            control = preprocess_run(selected, base)
            offset = len(metadata)
            np.testing.assert_array_equal(np.stack([control[:, a:b] for a, b in slices]), broad[offset:offset + len(rows)])
            narrow = preprocess_run(selected, {**base, "bandpass_hz": settings["child_test_band_hz"]})
            causal.append(np.stack([narrow[:, a:b] for a, b in slices]))
            # Reuse training-fitted cleaning choices, applying the child band
            # to full recordings. Nothing is filtered from a cropped epoch.
            filter_raw(raw, base["cleaner"]["ica_fit_bandpass_hz"])
            raw.set_eeg_reference("average", projection=False, verbose=False)
            ica.apply(raw, verbose=False)
            filter_raw(raw, settings["child_test_band_hz"])
            clean.append(np.stack([raw.get_data(start=a, stop=b) for a, b in slices]))
            info = raw.info.copy()
            metadata.extend(rows)
            raw.close()
        if metadata != records:
            raise ValueError("Narrow-band windows differ from the original trial IDs or timing.")
        repaired, log = repair.transform(make_epochs(clean, info), return_log=True)
        repaired.pick(base["channels"]).reorder_channels(base["channels"])
        values = repaired.get_data()
        values -= values.mean(axis=1, keepdims=True)
        causal = np.concatenate(causal)
        cleaned = np.full_like(causal, np.nan)
        available = ~log.bad_epochs
        cleaned[available] = values
        np.savez_compressed(folder / "narrow.npz", causal=causal, cleaned=cleaned, available=available)
        write_json(folder / "rejection_log.json", reject_audit(log, records))
        write_json(folder / "complete.json", {"source": checkpoint,
                   "sha256": digest(folder / "narrow.npz", "sha256"),
                   "ica_sha256": digest(original / "cleaning-ica.fif", "sha256"),
                   "cleaner_sha256": digest(original / "cleaners.joblib", "sha256")})
        print(f"S{subject:02d}: aligned {settings['child_test_band_hz']} Hz windows prepared", flush=True)


def load_windows(base, settings, output, processing, subjects):
    broad, narrow, available, records, total = [], [], [], [], []
    for subject in subjects:
        original = Path(settings["prepared_source"]) / f"subject_{subject:03d}"
        metadata = read_json(original / "metadata.json")
        total.extend(metadata)
        with np.load(original / "windows.npz", allow_pickle=False) as arrays:
            indices = np.arange(len(metadata)) if processing == "causal" else arrays["kept_indices"]
            broad.append(arrays[processing])
        records.extend(metadata[i] for i in indices)
        with np.load(output / "bands" / f"subject_{subject:03d}" / "narrow.npz", allow_pickle=False) as arrays:
            narrow.append(arrays[processing][indices])
            available.append(np.ones(len(indices), dtype=bool) if processing == "causal" else arrays["available"][indices])
    return np.concatenate(broad), np.concatenate(narrow), np.concatenate(available), records, total


def split_records(records, fit_runs, score_runs):
    if set(fit_runs) & set(score_runs):
        raise ValueError("Fit and score recordings must be disjoint.")
    train = np.array([i for i, r in enumerate(records) if r["run"] in fit_runs])
    test = np.array([i for i, r in enumerate(records) if r["run"] in score_runs])
    if not len(train) or not len(test):
        raise ValueError("Both fitting and scoring need windows.")
    return train, test


def stage_scores(labels, decision, total, rows):
    result = metrics(labels, decision["predictions"], total, rows)
    movement = labels != 0
    predicted_macro = decision["movement_score"] >= .5
    accepted_movement = decision["forwarded"]
    passed_true_movement = movement & accepted_movement
    result.update({
        "parent_binary_ba_at_0_5": float(balanced_accuracy_score(movement, predicted_macro)),
        "parent_rest_false_movement_at_0_5": float(predicted_macro[~movement].mean()),
        "macro_gate_balanced_accuracy": float(((~accepted_movement)[~movement].mean() + accepted_movement[movement].mean()) / 2),
        "movement_gate_pass_fraction": float(accepted_movement.mean()),
        "true_movement_pass_fraction": float(accepted_movement[movement].mean()),
        "gate_reasons": dict(Counter(decision["reasons"].tolist())),
        "child_accuracy_on_routed_true_movement": (
            float((decision["predictions"][passed_true_movement] == labels[passed_true_movement]).mean())
            if passed_true_movement.any() else None),
        "routed_true_movement_count": int(passed_true_movement.sum()),
    })
    return result


def evaluate(base, settings, output):
    rows = []
    for phase in ("validation", "exploratory_test"):
        fit_runs = settings["validation_fit_runs"] if phase == "validation" else settings["final_fit_runs"]
        score_runs = settings["validation_score_runs"] if phase == "validation" else settings["final_score_runs"]
        # The old cleaner fit runs 1-8, so it cannot give independent validation
        # scores on runs 7/8. Only causal preprocessing enters inner validation.
        processing_arms = ["causal"] if phase == "validation" else settings["processing_arms"]
        for processing in processing_arms:
            for subject in [None, *base["subjects"]]:
                scope = "pooled" if subject is None else f"subject_{subject:03d}"
                subjects = base["subjects"] if subject is None else [subject]
                broad, narrow, available, metadata, original = load_windows(base, settings, output, processing, subjects)
                train, test = split_records(metadata, fit_runs, score_runs)
                labels = np.array([r["label_id"] for r in metadata])
                estimator = HierarchicalTangentDecoder(settings["movement_threshold"], settings["parent_priors"])
                estimator.fit(broad[train], narrow[train], labels[train], available[train])
                destination = output / phase / processing / scope
                destination.mkdir(parents=True, exist_ok=True)
                artifact = {"model": estimator, "dataset": "Ofner2017", "config": base,
                            "hierarchy": settings, "processing": processing,
                            "class_names": base["class_names"], "calibration_subject": subject}
                joblib.dump(artifact, destination / "model.joblib")
                write_json(destination / "training_trial_ids.json", [metadata[i]["trial_id"] for i in train])
                selected = [metadata[i] for i in test]
                total = [r for r in original if r["run"] in score_runs]
                predictions = {}
                for band in ("broad", "narrow"):
                    decision = estimator.decide(broad[test], narrow[test], available[test], band)
                    result = stage_scores(labels[test], decision, total, selected)
                    # Child-only diagnostic on all usable true movement windows.
                    # Ground truth is used only by this evaluator, not routing.
                    child_available = np.ones(len(test), dtype=bool) if band == "broad" else available[test]
                    usable_movement = (labels[test] != 0) & child_available
                    X = broad[test] if band == "broad" else narrow[test]
                    child_predictions = estimator.children_[band].predict(X[usable_movement])
                    result["child_only_open_close_ba"] = float(balanced_accuracy_score(labels[test][usable_movement], child_predictions))
                    result["child_only_movement_windows"] = int(usable_movement.sum())
                    result.update({"phase": phase, "processing": processing, "scope": scope, "child_band": band})
                    rows.append(result)
                    predictions[band] = [{**record, "prediction": int(decision["predictions"][i]),
                                         "movement_score": float(decision["movement_score"][i]),
                                         "gate_reason": str(decision["reasons"][i]),
                                         "conditional_open_close_scores": decision["conditional_scores"][i].tolist()
                                         if decision["forwarded"][i] else None}
                                        for i, record in enumerate(selected)]
                    print(f"{phase} {processing} {scope} {band}: BA={result['balanced_accuracy']:.1%}, "
                          f"rest FA={result['rest_false_movement_fraction']:.1%}", flush=True)
                write_json(destination / "predictions.json", predictions)
    write_json(output / "comparison.json", rows)
    return rows


def write_report(rows, output, settings):
    lines = ["# Ofner hierarchical band comparison", "",
             "Stage 1 uses 8-30 Hz OAS covariance, tangent-space mapping and LDA with equal REST/MOVEMENT priors. Stage 2 distinguishes OPEN/CLOSE, with separate 8-30 Hz control and 20-30 Hz models. Both children use the identical parent and a fixed movement-score gate of 0.70.", "",
             "Below the gate, the output is REST/HOLD. Scores between 0.50 and 0.70 are logged as movement_below_gate. Every held-out window is counted, including movement windows held as REST. These scores are uncalibrated model outputs. The gate is an illustrative fixed setting.", "",
             "Causal validation fits runs 1-6 and scores runs 7-8. The final models fit runs 1-8 and score previously inspected runs 9-10. Cleaned validation is omitted because the existing cleaner fit all runs 1-8. The final cleaned arm reuses that frozen ICA and AutoReject on each band.", "",
             "| Phase | Processing | Model | Child band | BA | Macro gate BA | Rest false movement | True movement passed | Child-only open/close BA |",
             "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for phase in ("validation", "exploratory_test"):
        for processing in ("causal", "cleaned"):
            for band in ("broad", "narrow"):
                group = [r for r in rows if r["phase"] == phase and r["processing"] == processing and r["child_band"] == band]
                if not group:
                    continue
                pooled = next(r for r in group if r["scope"] == "pooled")
                individual = [r for r in group if r["scope"] != "pooled"]
                for name, values in (("pooled", [pooled]), ("mean individual", individual)):
                    averages = [np.mean([r[key] for r in values]) for key in ("balanced_accuracy", "macro_gate_balanced_accuracy", "rest_false_movement_fraction", "true_movement_pass_fraction", "child_only_open_close_ba")]
                    text = " | ".join(f"{value:.1%}" for value in averages)
                    lines.append(f"| {phase} | {processing} | {name} | {'8-30' if band == 'broad' else '20-30'} Hz | {text} |")
    flat = read_json(Path(settings["prepared_source"]) / "comparison.json")
    lines += ["", "## Original flat tangent-space reference", "",
              "| Processing | Pooled BA | Mean individual BA | Pooled rest false movement | Mean individual rest false movement |",
              "|---|---:|---:|---:|---:|"]
    for processing in settings["processing_arms"]:
        group = [r for r in flat if r["family"] == "tangent" and r["preprocessing"] == processing]
        pooled = next(r for r in group if r["scope"] == "pooled")
        individual = [r for r in group if r["scope"] != "pooled"]
        lines.append(f"| {processing} | {pooled['balanced_accuracy']:.1%} | {np.mean([r['balanced_accuracy'] for r in individual]):.1%} | {pooled['rest_false_movement_fraction']:.1%} | {np.mean([r['rest_false_movement_fraction'] for r in individual]):.1%} |")
    lines += ["", "The child-only score uses known movement labels only for an evaluation diagnostic. It describes OPEN/CLOSE decoding before parent gating errors. It differs from full hierarchy performance. Full per-subject metrics, confusion matrices, gate reasons and denominators are in comparison.json. The 20-30 Hz band was specified in advance for this experiment. It was not selected by searching test bands.", "",
              "The two causal filters run independently from the recording start. Narrow-band covariance and subclass prediction run only when the parent passes the gate, using that same two-second window. This is a recorded offline evaluation. The existing simulator command contract is still binary."]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/ofner_hierarchy.json"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    settings = read_json(args.config)
    base = load_config(Path(settings["ofner_config"]))
    if (settings["parent_band_hz"] != base["bandpass_hz"]
            or settings["child_control_band_hz"] != base["bandpass_hz"]
            or settings["child_test_band_hz"] != [20, 30]
            or settings["final_fit_runs"] != base["training_runs"]
            or settings["final_score_runs"] != base["test_runs"]
            or set(settings["validation_fit_runs"]) & set(settings["validation_score_runs"])
            or set(settings["validation_fit_runs"] + settings["validation_score_runs"]) != set(base["training_runs"])):
        raise ValueError("Hierarchy bands or run splits differ from the fixed protocol.")
    protocol = {
        "utc": datetime.now(timezone.utc).isoformat(), "settings": settings, "ofner": base,
        "versions": {name: version(name) for name in ("pyriemann", "scikit-learn", "numpy", "mne")},
        "source_sha256": {name: digest(Path(name), "sha256") for name in
                          ("eeg_decoder/hierarchy.py", "eeg_decoder/ofner_hierarchy.py")},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    saved = args.output / "protocol.json"
    if (args.output / "comparison.json").exists():
        raise FileExistsError("This experiment is already scored. Choose a fresh output directory.")
    if saved.exists():
        previous = read_json(saved)
        if any(previous[key] != protocol[key] for key in ("settings", "ofner", "versions", "source_sha256")):
            raise ValueError("Changed experiment settings or source require a new output directory.")
    else:
        write_json(saved, protocol)
    mne.set_log_level("WARNING")
    with threadpool_limits(limits=1):
        prepare_bands(base, settings, args.output)
        rows = evaluate(base, settings, args.output)
        write_report(rows, args.output, settings)


if __name__ == "__main__":
    main()
