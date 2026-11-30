"""Evaluate causal MRCP, few-shot child adaptation, and a left/right control."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np
from mne.datasets import eegbci
from pyriemann.estimation import Covariances
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .baseline import extract_windows, load_config as load_physionet, preprocess_run, write_json
from .compare_subjects import build_riemannian_model
from .ofner2017 import load_config, read_json, read_recording, window_records
from .ofner_child_sweep import Session, fit_parent, make_features, summarize
from .ofner_download import digest


FEATURES = {
    "beta": "15–25 Hz covariance reference",
    "mrcp": "MRCP +1 to +3 s",
    "mrcp_early": "MRCP +0 to +2 s",
    "hybrid": "Beta + matched MRCP",
}


@dataclass
class Participant:
    records: list
    source: dict
    primed: dict
    parent_data: Session


def temporal_bins(windows, n_bins):
    bins = [samples.mean(axis=-1) for samples in np.array_split(windows, n_bins, axis=-1)]
    return np.stack(bins, axis=-1).reshape(len(windows), -1)


def prepare_subject(base, primer, config, subject, published):
    records, covariances, matched, early = [], [], [], []
    estimator = Covariances(estimator="oas")
    fs = base["sample_rate_hz"]
    for run in base["training_runs"] + base["test_runs"]:
        path = Path(base["data_dir"]) / f"motorimagination_subject{subject}_run{run}.gdf"
        entry = published[path.name]
        algorithm, checksum = entry["checksum"].split(":")
        if path.stat().st_size != entry["size"] or digest(path, algorithm) != checksum:
            raise ValueError(f"Recording failed its publisher checksum: {path.name}")
        raw, _ = read_recording(path, base)
        rows, slices = window_records(raw.annotations, raw.n_times, subject, run, base)
        samples = raw.get_data(picks=base["channels"])
        raw.close()
        stage_covs = []
        for band in (primer["parent_band_hz"], primer["reference_child_band_hz"]):
            filtered = preprocess_run(samples, {**base, "bandpass_hz": band})
            stage_covs.append(estimator.transform(np.stack([filtered[:, start:end] for start, end in slices])))
        covariances.append(np.stack(stage_covs))
        low = preprocess_run(samples, {**base, "bandpass_hz": config["mrcp_band_hz"]})
        matched.append(temporal_bins(np.stack([low[:, start:end] for start, end in slices]), config["mrcp_bins"]))
        start_offset, end_offset = [round(t * fs) for t in config["mrcp_early_window_seconds_after_cue"]]
        cue = [round(row["annotation_onset_seconds"] * fs) for row in rows]
        early.append(temporal_bins(
            np.stack([low[:, sample + start_offset:sample + end_offset] for sample in cue]), config["mrcp_bins"]
        ))
        records.extend(rows)
    labels = np.array([r["label_id"] for r in records])
    runs = np.array([r["run"] for r in records])
    rest_source = (labels == 0) & np.isin(runs, base["training_runs"])
    rest_target = (labels == 0) & (runs == primer["target_rest_run"])
    if rest_target.sum() != 6:
        raise ValueError("Expected six target REST windows in the first run.")
    covariances = np.concatenate(covariances, axis=1)
    matched, early = np.concatenate(matched), np.concatenate(early)

    def features(rest):
        parent, beta = make_features(covariances, rest)
        mrcp = matched - matched[rest].mean(axis=0)
        mrcp_early = early - early[rest].mean(axis=0)
        return parent, {"beta": beta, "mrcp": mrcp, "mrcp_early": mrcp_early,
                        "hybrid": np.column_stack((beta, mrcp))}

    source_parent, source = features(rest_source)
    target_parent, primed = features(rest_target)
    parent = Session(source_parent[None], target_parent[None], labels, runs, [r["trial_id"] for r in records])
    return Participant(records, source, primed, parent)


def fit_lda(features, labels, feature):
    lda = build_riemannian_model().named_steps["lda"]
    estimator = lda if feature == "beta" else make_pipeline(StandardScaler(), lda)
    return estimator.fit(features, labels)


def fit_source(data, sources, train_runs, feature):
    features, labels = [], []
    for s in sources:
        session = data[s]
        keep = np.isin(session.parent_data.runs, train_runs) & (session.parent_data.labels != 0)
        features.append(session.source[feature][keep])
        labels.append(session.parent_data.labels[keep])
    return fit_lda(np.concatenate(features), np.concatenate(labels), feature)


def predict_rows(target, indices, scores, subtype, threshold):
    output = np.where(scores >= threshold, subtype, 0)
    return [{"trial_id": target.records[index]["trial_id"], "run": target.records[index]["run"],
             "label": int(target.parent_data.labels[index]), "child": int(child), "output": int(cmd),
             "movement_score": float(score)}
            for index, score, child, cmd in zip(indices, scores, subtype, output, strict=True)]


def evaluate_ofner(base, primer, config, data, out, few_shot):
    predictions = defaultdict(list)
    folds = []
    threshold = primer["movement_threshold"]
    parents = {(s, "imagery"): subject.parent_data for s, subject in data.items()}
    evaluation_runs = config["few_shot_test_runs"] if few_shot else [r for r in range(1, 11) if r != primer["target_rest_run"]]
    for held in base["subjects"]:
        sources = [s for s in base["subjects"] if s != held]
        target = data[held]
        labels, runs = target.parent_data.labels, target.parent_data.runs
        indices = np.flatnonzero(np.isin(runs, evaluation_runs))
        parent = fit_parent(parents, sources, base["training_runs"])
        scores = parent.predict_proba(target.parent_data.primed[0, indices])[:, 1]
        prior_file = Path(config["reference_predictions"]) / f"held_{held:03d}" / "reference_predictions.json"
        prior = {r["trial_id"]: r for r in read_json(prior_file)}
        overlap = [prior[target.records[index]["trial_id"]] for index in indices]
        np.testing.assert_allclose(scores, [row["movement_score"] for row in overlap], rtol=1e-8, atol=1e-8)
        fold_dir = out / f"held_{held:03d}"
        fold_dir.mkdir()
        split = {"source_subjects": sources, "source_runs": base["training_runs"],
                 "rest_alignment": [target.records[i]["trial_id"] for i in np.flatnonzero((runs == primer["target_rest_run"]) & (labels == 0))],
                 "test": [target.records[i]["trial_id"] for i in indices],
                 "supervised_calibration": {}}
        calibration = {}
        if few_shot:
            for cal_runs in config["few_shot_calibration_runs"]:
                if max(cal_runs) >= min(evaluation_runs) or primer["target_rest_run"] in cal_runs:
                    raise ValueError("Supervised target calibration must precede and be disjoint from all test runs.")
                use = np.isin(runs, cal_runs) & (labels != 0)
                count = 6 * len(cal_runs)
                if (labels[use] == 1).sum() != count or (labels[use] == 2).sum() != count:
                    raise ValueError("Unexpected calibration class counts.")
                calibration[count] = use
                split["supervised_calibration"][count] = [r["trial_id"] for r, keep in zip(target.records, use) if keep]
        write_json(fold_dir / "split.json", split)
        for name in FEATURES:
            source = fit_source(data, sources, base["training_runs"], name)
            test_features = target.primed[name][indices]
            source_prob = source.predict_proba(test_features)
            decisions = {name: source.predict(test_features)}
            if name == "beta":
                np.testing.assert_array_equal(decisions[name], [row["child"] for row in overlap])
            for count, use in calibration.items():
                local = fit_lda(target.primed[name][use], labels[use], name)
                weight = config["few_shot_local_weight"]
                combined = (1 - weight) * source_prob + weight * local.predict_proba(test_features)
                decisions[f"{name}_local_{count}"] = local.predict(test_features)
                decisions[f"{name}_blend_{count}"] = source.classes_[combined.argmax(axis=1)]
            for method, subtype in decisions.items():
                rows = predict_rows(target, indices, scores, subtype, threshold)
                write_json(fold_dir / f"{method}.json", rows)
                predictions[method].extend(rows)
                folds.append({"subject": held, "method": method, **summarize(rows)})
        print(f"{'Few shot' if few_shot else 'MRCP'} S{held:02d} scored", flush=True)
    metrics = {method: summarize(rows) for method, rows in predictions.items()}
    write_json(out / "folds.json", folds)
    write_json(out / "metrics.json", metrics)
    return metrics


def bilateral_control(config, band, out):
    base = load_physionet(config["config"])
    data = Path(base["data_dir"])
    manifest = read_json(data / "manifest.json")
    if set(base["runs"]) != {4, 8, 12} or base["test_run"] != 12 or config["target_rest_run"] not in (4, 8):
        raise ValueError("Control requires the unilateral fist imagery split.")
    files = {(r["subject"], r["run"]): r for r in manifest["files"]}
    subjects = {}
    for subject in base["subjects"]:
        covariances, records = [], []
        for run in base["runs"]:
            entry = files[subject, run]
            path = data / manifest["recording_root"] / entry["path"]
            if path.stat().st_size != entry["size_bytes"] or digest(path, "sha256") != entry["sha256"]:
                raise ValueError(f"Control recording failed verification: {path}")
            raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
            eegbci.standardize(raw)
            if raw.info["sfreq"] != base["sample_rate_hz"]:
                raise ValueError("Control recording has an unexpected sample rate.")
            filtered = preprocess_run(raw.get_data(picks=base["channels"]), {**base, "bandpass_hz": band})
            annotations = [{"description": str(code), "duration": duration, "onset": onset}
                           for onset, duration, code in zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description)]
            raw.close()
            windows, rows, _ = extract_windows(filtered, annotations, subject, run, base)
            covariances.append(Covariances(estimator="oas").transform(windows))
            records.extend(rows)
        labels = np.array([{"T0": 0, "T1": 1, "T2": 2}[r["source_annotation"]] for r in records])
        runs = np.array([r["run"] for r in records])
        covariances = np.concatenate(covariances)[None]
        subjects[subject] = Session(
            make_features(covariances, (labels == 0) & (runs != base["test_run"])),
            make_features(covariances, (labels == 0) & (runs == config["target_rest_run"])),
            labels, runs, [r["trial_id"] for r in records])
    combined = np.zeros((2, 2), dtype=int)
    folds = []
    for held, target in subjects.items():
        source_x, source_y = [], []
        for source, session in subjects.items():
            if source == held:
                continue
            train = (session.runs != base["test_run"]) & (session.labels != 0)
            source_x.append(session.source[0, train])
            source_y.append(session.labels[train])
        model = fit_lda(np.concatenate(source_x), np.concatenate(source_y), "beta")
        test = (target.runs == base["test_run"]) & (target.labels != 0)
        predicted = model.predict(target.primed[0, test])
        matrix = confusion_matrix(target.labels[test], predicted, labels=[1, 2])
        combined += matrix
        folds.append({"subject": held, "training_subjects": [s for s in subjects if s != held],
                      "test_trial_ids": [key for key, keep in zip(target.ids, test) if keep],
                      **binary_metrics(matrix)})
    metrics = {**binary_metrics(combined), "folds": folds}
    write_json(out / "metrics.json", metrics)
    return metrics


def binary_metrics(matrix):
    recall = matrix.diagonal() / matrix.sum(axis=1)
    return {"n": int(matrix.sum()), "ba": float(recall.mean()), "recall": recall.tolist(),
            "precision": [float(a / b) if b else None for a, b in zip(matrix.diagonal(), matrix.sum(axis=0))],
            "confusion": matrix.tolist()}


def advances(candidate, reference, min_gain):
    return (candidate["child_ba"] >= reference["child_ba"] + min_gain - 1e-12
            and candidate["wrong_per_movement"] <= reference["wrong_per_movement"] + 1e-12
            and candidate["system_ba"] >= reference["system_ba"] - 1e-12)


def table_row(name, row):
    values = [row[k] for k in ("child_ba", "wrong_per_movement", "wrong_per_forwarded", "system_ba")]
    return f"| {name} | " + " | ".join(f"{value:.1%}" for value in values) + " |"


def write_comparison(out, metrics, min_gain, few_shot):
    title = "Few-shot child adaptation" if few_shot else "Causal 0.3–3 Hz MRCP child"
    runs = "5–10" if few_shot else "2–10"
    lines = [f"# {title}", "",
             f"Five leave-one-subject-out folds scored on imagery runs {runs}. "
             "The 8–30 Hz parent uses the six run-1 REST windows and gates at 0.65. "
             "Child BA uses every true OPEN/CLOSE trial. Wrong subtype is also reported relative to all true movements "
             "and to the true movements that passed the gate.", "",
             f"Go for follow-up requires at least {min_gain:.0%} absolute child BA gain, no higher wrong-subtype rate "
             "per true movement, and no lower system BA. Few-shot gains use the corresponding zero-shot feature model.", "",
             "| Child | Child BA | Wrong / true movement | Wrong / forwarded movement | System BA |",
             "|---|---:|---:|---:|---:|"]
    qualifying = []
    for name, row in metrics.items():
        lines.append(table_row(name, row))
        if few_shot:
            base_name = name.split("_local_")[0].split("_blend_")[0]
        else:
            base_name = "beta"
        if name != base_name and advances(row, metrics[base_name], min_gain):
            qualifying.append(name)
    verdict = f"Go for follow-up: {', '.join(qualifying)}." if qualifying else "No-go: no variant met the stated criteria."
    lines += ["", verdict, "", "The five Ofner participants previously informed the decoder. These are development results."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return verdict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = read_json("configs/ofner_child_pivots.json")
    primer = read_json(config["primer"])
    base = load_config(Path(primer["dataset_config"]))
    if not (primer["parent_window_seconds_after_cue"] == primer["reference_child_window_seconds_after_cue"] == [1, 3]
            and primer["target_rest_run"] == 1
            and 0 <= config["mrcp_early_window_seconds_after_cue"][0] < config["mrcp_early_window_seconds_after_cue"][1] <= 3):
        raise ValueError("Expected the fixed primer and MRCP intervals within a trial.")
    manifest = read_json(Path(base["data_dir"]) / "record.json")
    published = {r["key"]: r for r in manifest["files"]}
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", {"search": config, "primer": primer, "dataset": base,
               "source_sha256": digest(Path(__file__), "sha256")})
    mne.set_log_level("WARNING")
    with threadpool_limits(limits=1):
        data = {}
        for subject in base["subjects"]:
            data[subject] = prepare_subject(base, primer, config, subject, published)
            print(f"Prepared S{subject:02d} causal beta and MRCP features", flush=True)
        for directory, few_shot in (("01_mrcp", False), ("02_few_shot", True)):
            destination = args.output / directory
            destination.mkdir()
            result = evaluate_ofner(base, primer, config, data, destination, few_shot)
            print(write_comparison(destination, result, config["minimum_child_ba_gain"], few_shot), flush=True)
        destination = args.output / "03_left_right"
        destination.mkdir()
        control = bilateral_control(config["limb_control"], primer["reference_child_band_hz"], destination)
        minimum = config["limb_control"]["min_child_ba"]
        enough_folds = sum(row["ba"] > .5 for row in control["folds"]) >= 4
        verdict = "Go for follow-up on distinct-limb mapping." if control["ba"] >= minimum and enough_folds else "No-go at the prespecified control criterion."
        lines = ["# Left versus right fist imagery", "",
                 "PhysioNet runs 4 and 8 from four source people fit the 15–25 Hz tangent child. "
                 "REST from target run 4 primes the features. Target run 12 tests left/right imagery without the Ofner gate. "
                 "The datasets differ in participants, task cues and recording conditions.", "",
                 f"Pooled BA {control['ba']:.1%} over {control['n']} trials. "
                 f"LEFT recall {control['recall'][0]:.1%} and RIGHT recall {control['recall'][1]:.1%}.", "",
                 f"The control criterion is at least {minimum:.0%} pooled BA and above chance in four of five folds. {verdict}"]
        (destination / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Left/right BA={control['ba']:.1%}. {verdict}", flush=True)


if __name__ == "__main__":
    main()
