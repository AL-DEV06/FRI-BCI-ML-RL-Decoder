"""Exploratory leave-one-subject-out evaluation of the fixed Ofner hierarchy."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mne
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from .baseline import write_json
from .hierarchy import HierarchicalTangentDecoder
from .ofner2017 import load_config, make_epochs, read_json, read_recording, window_records
from .ofner_download import digest
from .ofner_hierarchy import load_windows, stage_scores
from .offline_cleaning import filter_raw


def check_source(base, hierarchy, cached, primary):
    source = Path(hierarchy["prepared_source"])
    if read_json(source / "protocol.json") != {"config": base, "with_cleaner": True}:
        raise ValueError("Prepared Ofner protocol does not match the experiment.")
    protocol = read_json(cached.parent.parent / "protocol.json")["protocol"]
    if (protocol["base"] != base or protocol["hierarchy"] != hierarchy
            or primary["child_band_hz"] not in protocol["search"]["bands_hz"]):
        raise ValueError("Band cache protocol does not match the selected hierarchy.")
    for subject in base["subjects"]:
        name = f"subject_{subject:03d}"
        original = source / name
        checkpoint = read_json(original / "prepared.json")
        band = cached / "bands" / name
        checkpoint_band = read_json(band / "complete.json")
        if checkpoint != checkpoint_band["source"]:
            raise ValueError(f"Window provenance mismatch for {name}.")
        for path, expected in [
            (original / "windows.npz", checkpoint["windows_sha256"]),
            (original / "metadata.json", checkpoint["metadata_sha256"]),
            (band / "narrow.npz", checkpoint_band["sha256"]),
            (original / "cleaning-ica.fif", checkpoint_band["ica_sha256"]),
            (original / "cleaners.joblib", checkpoint_band["cleaner_sha256"]),
        ]:
            if digest(path, "sha256") != expected:
                raise ValueError(f"Input checksum mismatch: {path}")
        records = read_json(original / "metadata.json")
        if any(r["subject"] != subject for r in records):
            raise ValueError(f"Subject metadata mismatch for {name}.")
        eligible = {r["trial_id"] for r in records if r["run"] in primary["fit_runs"]}
        repair_ids = set(read_json(original / "cleaning_fit.json")["fit_trial_ids"])
        ica_ids = set(read_json(original / "ica_review.json")["fit_trial_ids"])
        if repair_ids != eligible or not ica_ids or not ica_ids <= eligible:
            raise ValueError(f"Unexpected cleaner fit trials for {name}.")


def transfer_cleaner(base, hierarchy, primary, subject, donor, records):
    if donor == subject:
        raise ValueError("Cleaner donor cannot be the held-out person.")
    source = Path(hierarchy["prepared_source"])
    donor_path = source / f"subject_{donor:03d}"
    ica = mne.preprocessing.read_ica(donor_path / "cleaning-ica.fif", verbose=False)
    repair = joblib.load(donor_path / "cleaners.joblib")["post"]
    held_path = source / f"subject_{subject:03d}"
    hashes = {r["file"]: r["sha256"] for r in read_json(held_path / "audit.json")}
    bands = [primary["parent_band_hz"], primary["child_band_hz"]]
    windows = [[], []]
    observed = []
    for run in sorted({r["run"] for r in records}):
        path = Path(base["data_dir"]) / f"motorimagination_subject{subject}_run{run}.gdf"
        if digest(path, "sha256") != hashes[path.name]:
            raise ValueError(f"Recording checksum mismatch: {path}")
        raw, _ = read_recording(path, base)
        rows, slices = window_records(raw.annotations, raw.n_times, subject, run, base)
        observed.extend(rows)
        filter_raw(raw, base["cleaner"]["ica_fit_bandpass_hz"])
        raw.set_eeg_reference("average", projection=False, verbose=False)
        ica.apply(raw, verbose=False)
        info = raw.info.copy()
        for band, collected in zip(bands, windows):
            filtered = filter_raw(raw.copy(), band)
            collected.append(np.stack([filtered.get_data(start=a, stop=b) for a, b in slices]))
        raw.close()
    if observed != records:
        raise ValueError("Transferred cleaner windows do not match held-out trial metadata.")

    def repair_band(collected):
        repaired, log = repair.transform(make_epochs(collected, info), return_log=True)
        repaired.pick(base["channels"]).reorder_channels(base["channels"])
        values = repaired.get_data()
        values -= values.mean(axis=1, keepdims=True)
        dense = np.full((len(records), *values.shape[1:]), np.nan)
        dense[~log.bad_epochs] = values
        return dense, ~log.bad_epochs

    (broad, parent_kept), (narrow, child_kept) = map(repair_band, windows)
    return broad, narrow, parent_kept, child_kept, ica.exclude


def evaluate(model, broad, narrow, parent_kept, child_kept, records, threshold, runs):
    use = np.array([r["run"] in runs for r in records])
    selected = use & parent_kept
    total = [r for r, keep in zip(records, use) if keep]
    scored = [r for r, keep in zip(records, selected) if keep]
    labels = np.array([r["label_id"] for r in records])
    decision = model.decide(broad[selected], narrow[selected], child_kept[selected])
    stats = stage_scores(labels[selected], decision, total, scored)
    movement = labels[selected] != 0
    usable = use & child_kept & (labels != 0)
    stats.update({
        "parent_below_gate_fraction": float((decision["movement_score"][movement] < threshold).mean()),
        "child_only_ba": float(balanced_accuracy_score(labels[usable], model.children_["narrow"].predict(narrow[usable]))),
        "n_child_only": int(usable.sum()), "n_test": len(total),
        "rest_false_activation_all": float(np.sum(decision["predictions"][~movement] != 0) / np.sum(use & (labels == 0))),
        "movement_held_all": float(1 - np.sum(decision["forwarded"] & movement) / np.sum(use & (labels != 0))),
    })
    by_id = {r["trial_id"]: (int(p), float(s), str(reason)) for r, p, s, reason in
             zip(scored, decision["predictions"], decision["movement_score"], decision["reasons"])}
    predictions = []
    for row in total:
        prediction, score, reason = by_id.get(row["trial_id"], (None, None, "parent_artifact_hold"))
        predictions.append({**row, "prediction": prediction, "movement_score": score, "reason": reason})
    return stats, predictions


def report(rows, primary, output):
    lines = ["# Ofner leave-one-subject-out evaluation", "",
             f"Fixed parent {primary['parent_band_hz']} Hz, child {primary['child_band_hz']} Hz, "
             f"and gate {primary['movement_threshold']:.2f}. Each model fits runs 1–8 from the other four subjects. "
             "Primary scores cover all ten held-out runs; runs 9–10 are also reported for comparison with the previous split. "
             "Settings were previously chosen using this cohort, making this an exploratory estimate.", "",
             "Cleaned folds retain the original source-person preprocessing and apply the frozen ICA and repair model "
             "of the lowest-numbered training participant to the held-out person. The donor rule uses participant ID alone. "
             "Neither arm fits on held-out recordings. BA counts parent artifact rejections as errors via coverage adjustment. "
             "Movement held includes gate misses and artifact holds. Child BA evaluates OPEN/CLOSE before the parent gate.", ""]
    keys = ["coverage_adjusted_balanced_correct_fraction", "child_only_ba", "rest_false_activation_all",
            "parent_below_gate_fraction", "movement_held_all", "coverage"]
    for view, heading in (("all_runs", "All ten held-out runs"), ("runs_9_10", "Held-out runs 9–10")):
        lines += [f"## {heading}", "", "| Person | Processing | BA | Child BA | Rest activated | Movement below gate | Movement held | Coverage |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for processing in ("causal", "cleaner_transfer"):
            group = [r for r in rows if r["processing"] == processing]
            for row in group:
                lines.append(f"| S{row['held_subject']:02d} | {processing} | "
                             + " | ".join(f"{row[view][k]:.1%}" for k in keys) + " |")
            lines.append(f"| **Mean** | **{processing}** | "
                         + " | ".join(f"**{np.mean([r[view][k] for r in group]):.1%}**" for k in keys) + " |")
        lines.append("")
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    primary = read_json("configs/ofner_primary.json")
    hierarchy = read_json("configs/ofner_hierarchy.json")
    base = load_config(Path(hierarchy["ofner_config"]))
    band = primary["child_band_hz"]
    cached = Path(primary["results"]).parent / "prepared" / f"band_{band[0]}_{band[1]}"
    if (primary["subjects"] != base["subjects"] or primary["fit_runs"] != base["training_runs"]
            or primary["parent_band_hz"] != base["bandpass_hz"] or primary["exploratory_score_runs"] != base["test_runs"]):
        raise ValueError("Primary model and prepared data use different protocols.")
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", {"utc": datetime.now(timezone.utc).isoformat(),
               "primary": primary, "hierarchy": hierarchy, "ofner": base, "band_cache": str(cached),
               "cleaner_donor_rule": "lowest numbered training participant"})
    mne.set_log_level("WARNING")
    check_source(base, hierarchy, cached, primary)
    rows = []
    with threadpool_limits(limits=1):
        for held in primary["subjects"]:
            fit_subjects = [s for s in primary["subjects"] if s != held]
            donor = min(fit_subjects)
            for processing in ("causal", "cleaned"):
                broad, narrow, available, fit_records, _ = load_windows(base, hierarchy, cached, processing, fit_subjects)
                train = np.array([r["run"] in primary["fit_runs"] for r in fit_records])
                used = [r for r, keep in zip(fit_records, train) if keep]
                if {r["subject"] for r in used} != set(fit_subjects):
                    raise ValueError("Unexpected classifier fit subjects.")
                threshold = primary["movement_threshold"]
                model = HierarchicalTangentDecoder(threshold, hierarchy["parent_priors"])
                model.fit(broad[train], narrow[train], np.array([r["label_id"] for r in used]), available[train])
                raw_broad, raw_narrow, raw_available, records, _ = load_windows(base, hierarchy, cached, "causal", [held])
                arm = "causal" if processing == "causal" else "cleaner_transfer"
                result = {"held_subject": held, "fit_subjects": fit_subjects, "processing": arm, "n_train": len(used)}
                if processing == "causal":
                    inputs = raw_broad, raw_narrow, raw_available, raw_available
                else:
                    print(f"S{held:02d}: applying S{donor:02d} training cleaner", flush=True)
                    *inputs, excluded = transfer_cleaner(base, hierarchy, primary, held, donor, records)
                    result.update(cleaner_donor=donor, donor_ica_exclusions=excluded)
                folder = args.output / f"held_{held:03d}" / arm
                folder.mkdir(parents=True)
                write_json(folder / "training_trial_ids.json", [r["trial_id"] for r in used])
                for view, runs in (("all_runs", base["training_runs"] + base["test_runs"]), ("runs_9_10", base["test_runs"])):
                    result[view], predictions = evaluate(model, *inputs, records, threshold, runs)
                    if view == "all_runs":
                        write_json(folder / "predictions.json", predictions)
                write_json(folder / "metrics.json", result)
                rows.append(result)
                print(f"S{held:02d} {arm}: BA={result['all_runs']['coverage_adjusted_balanced_correct_fraction']:.1%}", flush=True)
    write_json(args.output / "comparison.json", rows)
    report(rows, primary, args.output)


if __name__ == "__main__":
    main()
