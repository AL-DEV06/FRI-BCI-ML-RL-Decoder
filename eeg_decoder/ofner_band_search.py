"""Training-run selection of child bands and movement gates; score two finalists."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import mne
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from .baseline import write_json
from .hierarchy import HierarchicalTangentDecoder
from .ofner2017 import load_config, read_json
from .ofner_download import digest
from .ofner_hierarchy import load_windows, prepare_bands, split_records, stage_scores


def band_name(band):
    return f"band_{band[0]}_{band[1]}"


def gate_metrics(labels, decision, threshold):
    movement = labels != 0
    below = decision["movement_score"] < threshold
    return {
        "movement_below_threshold_fraction": float(below[movement].mean()),
        "movement_artifact_hold_fraction": float(
            (decision["reasons"][movement] == "child_artifact_hold").mean()),
    }


def summarize(rows):
    pooled = next(r for r in rows if r["scope"] == "pooled")
    individual = [r for r in rows if r["scope"] != "pooled"]
    if not individual:
        raise ValueError("Candidate must include individual models.")
    keys = ("balanced_accuracy", "child_only_open_close_ba", "movement_below_threshold_fraction",
            "rest_false_movement_fraction", "coverage", "movement_artifact_hold_fraction")
    return {"band_hz": pooled["band_hz"], "threshold": pooled["threshold"],
            "processing": pooled["processing"],
            "pooled": {key: pooled[key] for key in keys},
            "mean_individual": {key: float(np.mean([r[key] for r in individual])) for key in keys}}


def select_finalists(rows, count=2):
    # Scores from runs 9/10 and the old cleaner cannot enter band selection.
    validation = [r for r in rows if r["phase"] == "validation" and r["processing"] == "causal"]
    candidates = sorted({(tuple(r["band_hz"]), r["threshold"]) for r in validation})
    summaries = [summarize([r for r in validation if tuple(r["band_hz"]) == band and r["threshold"] == gate])
                 for band, gate in candidates]
    def rank(candidate):
        pooled, individual = candidate["pooled"], candidate["mean_individual"]
        # Round ties at numerical precision, rather than ordering equivalent fractions.
        return (-round(pooled["balanced_accuracy"], 12),
                -round(pooled["child_only_open_close_ba"], 12),
                -round(individual["balanced_accuracy"], 12),
                round(pooled["movement_below_threshold_fraction"], 12),
                tuple(candidate["band_hz"]), candidate["threshold"])
    if len(summaries) < count:
        raise ValueError("Not enough validated candidates.")
    return sorted(summaries, key=rank)[:count]


def score_band(base, hierarchy, folder, output, phase, processing, band, thresholds):
    results = []
    fit_runs = hierarchy["validation_fit_runs"] if phase == "validation" else hierarchy["final_fit_runs"]
    score_runs = hierarchy["validation_score_runs"] if phase == "validation" else hierarchy["final_score_runs"]
    if phase == "validation" and processing != "causal":
        raise ValueError("The existing cleaner cannot enter inner validation.")
    for subject in [None, *base["subjects"]]:
        scope = "pooled" if subject is None else f"subject_{subject:03d}"
        subjects = base["subjects"] if subject is None else [subject]
        broad, narrow, available, records, original = load_windows(base, hierarchy, folder, processing, subjects)
        train, test = split_records(records, fit_runs, score_runs)
        labels = np.array([r["label_id"] for r in records])
        model = HierarchicalTangentDecoder(parent_priors=hierarchy["parent_priors"])
        model.fit(broad[train], narrow[train], labels[train], available[train])
        destination = output / phase / processing / band_name(band) / scope
        destination.mkdir(parents=True, exist_ok=True)
        model.movement_threshold = thresholds[0]
        joblib.dump({"model": model, "dataset": "Ofner2017", "config": base,
                     "band_hz": band, "thresholds_evaluated": thresholds, "processing": processing,
                     "calibration_subject": subject}, destination / "model.joblib")
        write_json(destination / "training_trial_ids.json", [records[i]["trial_id"] for i in train])
        selected = [records[i] for i in test]
        total = [r for r in original if r["run"] in score_runs]
        usable = (labels[test] != 0) & available[test]
        child = model.children_["narrow"]
        child_ba = float(balanced_accuracy_score(labels[test][usable], child.predict(narrow[test][usable])))
        predictions = {}
        for threshold in thresholds:
            model.movement_threshold = threshold
            decision = model.decide(broad[test], narrow[test], available[test])
            row = stage_scores(labels[test], decision, total, selected)
            row.update(gate_metrics(labels[test], decision, threshold))
            row.update({"phase": phase, "processing": processing, "scope": scope,
                        "band_hz": band, "threshold": threshold,
                        "child_only_open_close_ba": child_ba,
                        "child_only_movement_windows": int(usable.sum())})
            results.append(row)
            predictions[str(threshold)] = [
                {**record, "prediction": int(decision["predictions"][i]),
                 "movement_score": float(decision["movement_score"][i]),
                 "gate_reason": str(decision["reasons"][i])} for i, record in enumerate(selected)]
        write_json(destination / "predictions.json", predictions)
    print(f"{phase} {processing} {band}: {len(thresholds)} gate settings scored", flush=True)
    return results


def verify_cache_cleaners(base, hierarchy, folder):
    for subject in base["subjects"]:
        cache = folder / "bands" / f"subject_{subject:03d}" / "complete.json"
        if not cache.exists():
            continue
        saved = read_json(cache)
        original = Path(hierarchy["prepared_source"]) / f"subject_{subject:03d}"
        for name, key in (("cleaning-ica.fif", "ica_sha256"), ("cleaners.joblib", "cleaner_sha256")):
            if saved[key] != digest(original / name, "sha256"):
                raise ValueError("Cached band cleaner changed.")


def write_report(finalists, rows, output):
    lines = ["# Two validation-selected band/gate finalists", "",
             "Selection: causal fits on runs 1-6, validation on runs 7-8; 5 bands x 5 gates. "
             "Pooled three-class BA first, then pooled child-only BA, mean individual BA, and lower pooled missed movement. "
             "Both finalists are locked before runs 9-10 are scored. Cleaner results do not enter selection.", "",
             "Final exploratory comparison fits runs 1-8 and scores the already examined runs 9-10 of Ofner participants 1-5. "
             "The same people appear in fitting and scoring for pooled models. These scores do not establish unseen-person generalization.", "",
             "Missed movement is the percentage of true movement windows below the parent movement-score threshold. "
             "Child BA evaluates OPEN/CLOSE on valid true movement windows without parent errors. "
             "Individual columns are means of five separately fitted models. Thresholds are uncalibrated scores.", "",
             "| Rank | Child band | Gate | Processing | Pooled BA | Individual BA | Pooled child BA | Individual child BA | Pooled movement below gate | Individual movement below gate | Pooled rest false movement | Individual rest false movement |",
             "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    summary = []
    for rank, candidate in enumerate(finalists, 1):
        for processing in ("causal", "cleaned"):
            group = [r for r in rows if r["band_hz"] == candidate["band_hz"]
                     and r["threshold"] == candidate["threshold"] and r["processing"] == processing]
            item = summarize(group)
            item["validation_rank"] = rank
            summary.append(item)
            p, i = item["pooled"], item["mean_individual"]
            values = [p["balanced_accuracy"], i["balanced_accuracy"], p["child_only_open_close_ba"],
                      i["child_only_open_close_ba"], p["movement_below_threshold_fraction"],
                      i["movement_below_threshold_fraction"], p["rest_false_movement_fraction"],
                      i["rest_false_movement_fraction"]]
            lines.append(f"| {rank} | {candidate['band_hz']} Hz | {candidate['threshold']:.0%} | {processing} | "
                         + " | ".join(f"{v:.1%}" for v in values) + " |")
    lines += ["", "Only the two validation-selected combinations are shown. Full search records are retained in validation.json. "
              "The parent band is fixed at 8-30 Hz, so child-band changes alone cannot change threshold misses. "
              "Cleaner transfer uses the frozen runs-1/8 ICA and AutoReject; it includes band-dependent repair. "
              "Coverage and artifact holds are recorded separately in finalists.json and comparison.json."]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(output / "finalists.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/ofner_band_search.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    search = read_json(args.config)
    hierarchy = read_json(Path(search["hierarchy_config"]))
    base = load_config(Path(hierarchy["ofner_config"]))
    if search["bands_hz"] != [[15, 25], [15, 30], [20, 25], [20, 30], [25, 30]] or search["thresholds"] != [.6, .65, .7, .75, .8]:
        raise ValueError("This experiment uses the documented fixed band/gate grid.")
    expected_rank = ["pooled_ba_desc", "pooled_child_ba_desc", "mean_individual_ba_desc", "pooled_movement_missed_asc"]
    if search["ranking"] != expected_rank or search["finalist_count"] != 2:
        raise ValueError("Ranking and finalist count must match the documented protocol.")
    if hierarchy["parent_band_hz"] != [8, 30] or set(hierarchy["validation_fit_runs"] + hierarchy["validation_score_runs"]) != set(base["training_runs"]):
        raise ValueError("Inner selection must stay inside training runs with an 8-30 Hz parent.")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = {"search": search, "hierarchy": hierarchy, "base": base,
                "versions": {name: version(name) for name in ("numpy", "scipy", "mne", "pyriemann", "scikit-learn", "autoreject", "joblib")},
                "source_sha256": {name: digest(Path(name), "sha256") for name in
                                  ("eeg_decoder/ofner_band_search.py", "eeg_decoder/ofner_hierarchy.py",
                                   "eeg_decoder/hierarchy.py", "eeg_decoder/ofner2017.py", "eeg_decoder/baseline.py",
                                   "eeg_decoder/compare_subjects.py", "eeg_decoder/offline_cleaning.py")}}
    saved = args.output / "protocol.json"
    if (args.output / "selection.json").exists():
        raise FileExistsError("Finalist selection is already locked; choose a new output directory.")
    if saved.exists() and read_json(saved)["protocol"] != protocol:
        raise ValueError("Code or settings changed; use a new output directory.")
    if not saved.exists():
        write_json(saved, {"utc": datetime.now(timezone.utc).isoformat(), "protocol": protocol})
    mne.set_log_level("WARNING")
    with threadpool_limits(limits=1):
        folders, validation = {}, []
        for band in search["bands_hz"]:
            folder = (Path(search["existing_20_30_cache"]) if band == [20, 30]
                      else args.output / "prepared" / band_name(band))
            folders[tuple(band)] = folder
            verify_cache_cleaners(base, hierarchy, folder)
            prepare_bands(base, {**hierarchy, "child_test_band_hz": band}, folder)
            validation.extend(score_band(base, hierarchy, folder, args.output, "validation", "causal", band, search["thresholds"]))
        write_json(args.output / "validation.json", validation)
        finalists = select_finalists(validation, search["finalist_count"])
        write_json(args.output / "selection.json", {"utc": datetime.now(timezone.utc).isoformat(),
                   "validation_sha256": digest(args.output / "validation.json", "sha256"), "finalists": finalists})
        final = []
        for candidate in finalists:
            band, threshold = candidate["band_hz"], candidate["threshold"]
            for processing in hierarchy["processing_arms"]:
                # Separate candidate directories also preserve models when a band
                # supplies two finalist thresholds.
                destination = args.output / "final" / f"gate_{threshold:.2f}"
                final.extend(score_band(base, hierarchy, folders[tuple(band)], destination,
                                        "exploratory_test", processing, band, [threshold]))
        write_json(args.output / "comparison.json", final)
        write_report(finalists, final, args.output)
    print(f"Finished: {args.output / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
