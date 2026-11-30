"""Compare causal and offline-cleaned tangent-space decoders on development EEG."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import mne
import numpy as np
from threadpoolctl import threadpool_limits

from .baseline import CLASS_NAMES, build_model, load_config, score, write_json
from .compare_subjects import build_riemannian_model
from .offline_cleaning import coverage_metrics, evaluate


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_inputs(config, cleaner):
    source = Path(config["output_dir"])
    settings = read_json(Path("configs/offline_cleaning_150uv.json"))
    if (read_json(source / "prepared_config.json") != config
            or read_json(cleaner / "config.json") != {"baseline": config, "offline": settings}):
        raise ValueError("Prepared inputs must match the fixed baseline and 150 µV configurations.")
    records = read_json(source / "metadata.json")
    paths = [source / "windows.npz"]
    with np.load(paths[0], allow_pickle=False) as arrays:
        causal, labels = arrays["X"], arrays["y"]
    if len(causal) != len(records) or not np.array_equal(labels, [r["label_id"] for r in records]):
        raise ValueError("Baseline arrays and trial metadata disagree.")
    expected_recordings = {(s, r) for s in range(1, 6) for r in (4, 8, 12)}
    if {(r["subject"], r["run"]) for r in records} != expected_recordings:
        raise ValueError("Use only the fixed S001–S005 development recordings.")
    by_id = {r["trial_id"]: i for i, r in enumerate(records)}
    if len(by_id) != len(records):
        raise ValueError("Duplicate baseline trial IDs.")

    clean, clean_records = [], []
    for subject in config["subjects"]:
        folder = cleaner / f"subject_{subject:03d}"
        metadata = read_json(folder / "metadata.json")
        indices = [by_id[r["trial_id"]] for r in metadata]
        expected_indices = {i for i, r in enumerate(records) if r["subject"] == subject}
        if len(indices) != len(expected_indices) or set(indices) != expected_indices or metadata != [records[i] for i in indices]:
            raise ValueError(f"Cleaner metadata differs from baseline for S{subject:03d}.")
        training_ids = {r["trial_id"] for r in metadata if r["run"] in (4, 8)}
        fit = read_json(folder / "cleaning_fit.json")
        ica = read_json(folder / "ica_review.json")
        if (any(set(fit[key]) != training_ids for key in ("fit_trial_ids", "post_fit_trial_ids"))
                or not set(ica["fit_trial_ids"]) <= training_ids):
            raise ValueError(f"Cleaner fit provenance differs from the training split for S{subject:03d}.")
        log = read_json(folder / "rejection_log.json")
        if [r["trial_id"] for r in log] != [r["trial_id"] for r in metadata]:
            raise ValueError("Cleaner rejection log does not match its trial order.")
        paths.append(folder / "windows.npz")
        with np.load(paths[-1], allow_pickle=False) as arrays:
            kept, cleaned = arrays["kept_indices"], arrays["clean"]
            if (not np.array_equal(arrays["causal"], causal[indices])
                    or not np.array_equal(kept, np.flatnonzero([not r["rejected"] for r in log]))
                    or cleaned.shape != (len(kept), *causal.shape[1:])
                    or not np.isfinite(cleaned).all()):
                raise ValueError(f"Cleaner arrays or retention disagree for S{subject:03d}.")
        clean.append(cleaned)
        clean_records.extend(metadata[i] for i in kept)
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    return causal, records, np.concatenate(clean), clean_records, hashes


def summarize(report, total, shared_ids):
    predictions = report["predictions"]
    shared = [p for p in predictions if p["trial_id"] in shared_ids]
    counts = {
        label: {"kept": sum(p["label"] == label for p in predictions),
                "total": sum(r["label"] == label for r in total)}
        for label in CLASS_NAMES
    }
    return {"accepted": report["scores"],
            "shared": score([p["label_id"] for p in shared], [p["prediction"] for p in shared]),
            "coverage_by_class": counts, **coverage_metrics(predictions, total)}


def replay_smoke(config, output):
    from fri_bci_sim.comparison import compare_trace
    from fri_bci_sim.streaming import decode_recording

    from .evaluate_replay import evaluate_files

    edf = (Path(config["data_dir"]) / "MNE-eegbci-data/files/eegmmidb/1.0.0"
           / "S001/S001R12.edf")
    results = []
    for scope in ("pooled", "subject_001"):
        for arm in ("csp_causal", "tangent_causal"):
            folder = output / scope / arm
            trace = folder / "S001R12_estimates.jsonl"
            decisions = folder / "S001R12_decisions.jsonl"
            count = decode_recording(folder / "model.joblib", edf, trace)
            gates = compare_trace(trace, decisions)
            evaluation = evaluate_files(decisions, edf, folder / "S001R12_replay.json")
            results.append({"scope": scope, "arm": arm, "estimates": count,
                            "command_counts": gates, "annotation_metrics": evaluation["evaluation"]})
    write_json(output / "replay_summary.json", results)


def run(output, cleaner, replay=False):
    config = load_config("configs/baseline.json")
    causal, records, clean, retained, hashes = load_inputs(config, cleaner)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", {
        "baseline": config, "cleaner_source": str(cleaner), "input_sha256": hashes,
        "model": "OAS covariance -> Riemannian tangent space (tsupdate=False) -> shrinkage LDA",
        "versions": {name: version(name) for name in ("mne", "numpy", "scipy", "scikit-learn", "pyriemann")},
        "evaluation": "Exploratory run 12 after fitting on runs 4 and 8",
    })
    mne.set_log_level("WARNING")
    results = {}
    with threadpool_limits(limits=1):
        for subject in [None, *config["subjects"]]:
            scope = "pooled" if subject is None else f"subject_{subject:03d}"
            results[scope] = {}
            total = [r for r in records if r["run"] == 12 and (subject is None or r["subject"] == subject)]
            shared_ids = {r["trial_id"] for r in retained if r["run"] == 12}
            for arm in ("csp_causal", "tangent_causal", "tangent_cleaned"):
                family = "csp" if arm == "csp_causal" else "riemannian"
                estimator = build_model(config) if family == "csp" else build_riemannian_model()
                X, metadata = (clean, retained) if arm == "tangent_cleaned" else (causal, records)
                indices = [i for i, r in enumerate(metadata) if subject is None or r["subject"] == subject]
                artifact = None if arm == "tangent_cleaned" else {
                    "config": config, "class_names": CLASS_NAMES, "model_family": family,
                    "calibration_subject": subject, "preprocessing": "causal",
                }
                report = evaluate(X[indices], [metadata[i] for i in indices], estimator,
                                  output / scope / arm, replay_metadata=artifact)
                results[scope][arm] = summarize(report, total, shared_ids)
        write_json(output / "comparison.json", results)
        if replay:
            replay_smoke(config, output)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New results directory")
    parser.add_argument("--cleaner", type=Path, default=Path("outputs/offline_cleaning_150uv"))
    parser.add_argument("--replay", action="store_true", help="Smoke test causal artifacts on S001R12")
    args = parser.parse_args()
    results = run(args.output, args.cleaner, args.replay)
    for scope, arms in results.items():
        for arm, result in arms.items():
            print(f"{scope:>11} {arm:<16} BA={result['accepted']['balanced_accuracy']:.1%} "
                  f"coverage={result['test_coverage']:.1%}")


if __name__ == "__main__":
    main()
