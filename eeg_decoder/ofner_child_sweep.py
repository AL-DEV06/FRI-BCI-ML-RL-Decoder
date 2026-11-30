"""Nested participant validation of an independent OPEN/CLOSE imagery decoder."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import joblib
import mne
import numpy as np
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from .baseline import preprocess_run, write_json
from .compare_subjects import build_riemannian_model
from .ofner2017 import load_config, read_json, read_recording, window_records
from .ofner_calibration import rest_whitener, recenter
from .ofner_download import digest


@dataclass
class Session:
    # The two feature sets differ only in the REST windows used for alignment.
    source: np.ndarray
    primed: np.ndarray | None
    labels: np.ndarray
    runs: np.ndarray
    ids: list


def grid(config, primer):
    parent = (*primer["parent_band_hz"], *primer["parent_window_seconds_after_cue"])
    children = [(*band, *window) for band in config["bands_hz"] for window in config["windows_after_cue"]]
    if any(not (0 < a < b and 0 <= start < stop <= 3) for a, b, start, stop in [parent, *children]):
        raise ValueError("Invalid band or interval outside the three-second trial.")
    return [parent, *children]


def extract_session(base, candidates, subject, mode, runs, published):
    data = Path(base["data_dir"])
    label = "motorimagination" if mode == "imagery" else "motorexecution"
    covariances = [[] for _ in candidates]
    all_rows = []
    estimator = Covariances(estimator="oas")
    for run in runs:
        path = data / f"{label}_subject{subject}_run{run}.gdf"
        entry = published[path.name]
        algorithm, checksum = entry["checksum"].split(":")
        if path.stat().st_size != entry["size"] or digest(path, algorithm) != checksum:
            raise ValueError(f"Source recording failed verification: {path.name}")
        raw, _ = read_recording(path, base)
        rows, _ = window_records(raw.annotations, raw.n_times, subject, run, base)
        samples = raw.get_data(picks=base["channels"])
        raw.close()
        for row in rows:
            row["session"] = label
            if mode == "execution":
                row["trial_id"] = row["trial_id"].replace(":MI:", ":ME:")
        fs = base["sample_rate_hz"]
        cue = np.array([round(r["annotation_onset_seconds"] * fs) for r in rows], int)
        ends = np.array([round(r["trial_end_seconds"] * fs) for r in rows], int)
        for band in dict.fromkeys(c[:2] for c in candidates):
            filtered = preprocess_run(samples, {**base, "bandpass_hz": band})
            for i, candidate in enumerate(candidates):
                if candidate[:2] != band:
                    continue
                start = cue + round(candidate[2] * fs)
                stop = cue + round(candidate[3] * fs)
                if np.any(start < cue) or np.any(stop > ends) or np.any(stop > filtered.shape[1]):
                    raise ValueError("A shifted window exceeds its cue interval.")
                windows = np.stack([filtered[:, a:b] for a, b in zip(start, stop)])
                covariances[i].append(estimator.transform(windows))
        all_rows.extend(rows)
    return np.stack([np.concatenate(parts) for parts in covariances]), all_rows


def make_features(covariances, rest):
    identity = np.eye(covariances.shape[-1])
    tangent = TangentSpace(metric="riemann", tsupdate=False).fit(identity[None])
    return np.stack([tangent.transform(recenter(covs, rest_whitener(covs[rest]))) for covs in covariances])


def prepare(base, config, primer, candidates, published, subject, mode):
    runs = base["training_runs"] + base["test_runs"] if mode == "imagery" else config["execution_runs"]
    covs, rows = extract_session(base, candidates, subject, mode, runs, published)
    labels = np.array([r["label_id"] for r in rows])
    run_ids = np.array([r["run"] for r in rows])
    rest = labels == 0
    source = make_features(covs, rest & np.isin(run_ids, base["training_runs"]))
    primed = make_features(covs, rest & (run_ids == primer["target_rest_run"])) if mode == "imagery" else None
    return Session(source, primed, labels, run_ids, [r["trial_id"] for r in rows])


def fit_child(data, subjects, mode, candidate, train_runs):
    modes = ("imagery", "execution") if mode == "combined" else (mode,)
    features, labels = [], []
    for s in subjects:
        for key in modes:
            session = data[s, key]
            active = np.isin(session.runs, train_runs) & (session.labels != 0)
            features.append(session.source[candidate, active])
            labels.append(session.labels[active])
    estimator = build_riemannian_model().named_steps["lda"]
    return estimator.fit(np.concatenate(features), np.concatenate(labels))


def fit_parent(data, subjects, train_runs):
    features, labels = [], []
    for subject in subjects:
        imagery = data[subject, "imagery"]
        train = np.isin(imagery.runs, train_runs)
        features.append(imagery.source[0, train])
        labels.append(imagery.labels[train] != 0)
    estimator = build_riemannian_model().named_steps["lda"].set_params(priors=np.array([.5, .5]))
    return estimator.fit(np.concatenate(features), np.concatenate(labels))


def choose(data, sources, mode, candidates, train_runs, cal_run):
    # Within the four source participants, rotate the validation person.
    scored = []
    for candidate in range(1, len(candidates)):
        recalls = []
        for val in sources:
            model = fit_child(data, [s for s in sources if s != val], mode, candidate, train_runs)
            session = data[val, "imagery"]
            valid = (session.runs != cal_run) & np.isin(session.runs, train_runs) & (session.labels != 0)
            predicted = model.predict(session.primed[candidate, valid])
            matrix = confusion_matrix(session.labels[valid], predicted, labels=[1, 2])
            recalls.append(matrix.diagonal() / matrix.sum(axis=1))
        recalls = np.array(recalls)
        scored.append({"candidate": candidate, "band_and_window": candidates[candidate],
                       "child_ba": float(recalls.mean()), "mean_min_recall": float(recalls.min(axis=1).mean())})
    best = max(scored, key=lambda r: (round(r["child_ba"], 12), round(r["mean_min_recall"], 12), -r["candidate"]))
    return best["candidate"], scored


def summarize(predictions):
    true = np.array([r["label"] for r in predictions])
    child = np.array([r["child"] for r in predictions])
    output = np.array([r["output"] for r in predictions])
    active = true != 0
    forwarded = active & (output != 0)
    wrong = forwarded & (output != true)
    result = {}
    for name, truth, pred, classes in (("child", true[active], child[active], [1, 2]),
                                       ("system", true, output, [0, 1, 2])):
        matrix = confusion_matrix(truth, pred, labels=classes)
        result[name + "_matrix"] = matrix.tolist()
        result[name + "_precision"] = [float(value/n) if n else None for value, n in zip(matrix.diagonal(), matrix.sum(axis=0))]
        recall = matrix.diagonal() / matrix.sum(axis=1)
        result[name + "_recall"] = recall.tolist()
        result[name + "_ba"] = float(recall.mean())
    result.update(n=len(true), n_active=int(active.sum()), n_forwarded_active=int(forwarded.sum()),
                  wrong_per_movement=float(wrong.sum() / active.sum()),
                  wrong_per_forwarded=float(wrong.sum()/forwarded.sum()) if forwarded.any() else None,
                  held_per_movement=float(1-forwarded.sum()/active.sum()),
                  rest_false=float((output[~active] != 0).mean()))
    return result


def run(base, config, primer, candidates, data, out):
    train_runs = base["training_runs"]
    cal_run = primer["target_rest_run"]
    reference = candidates.index((*primer["reference_child_band_hz"], *primer["reference_child_window_seconds_after_cue"]))
    pooled = defaultdict(list)
    folds = []
    for held in base["subjects"]:
        sources = [s for s in base["subjects"] if s != held]
        target = data[held, "imagery"]
        test = target.runs != cal_run
        ids = [key for key, keep in zip(target.ids, test) if keep]
        # Verify the reproduced parent against the prior trial-level audit.
        parent_file = Path(primer["parent_results"]) / f"held_{held:03d}" / primer["processing"] / (primer["method"]+"_predictions.json")
        parent_rows = {r["trial_id"]: r for r in read_json(parent_file)}
        if set(ids) != set(parent_rows) or not np.array_equal([parent_rows[k]["label_id"] for k in ids], target.labels[test]):
            raise ValueError("Parent and child trial identities differ.")
        parent = fit_parent(data, sources, train_runs)
        scores = parent.predict_proba(target.primed[0, test])[:, 1]
        np.testing.assert_allclose(scores, [parent_rows[k]["movement_score"] for k in ids], atol=1e-8, rtol=1e-8)
        gate = scores >= primer["movement_threshold"]
        folder = out / f"held_{held:03d}"
        folder.mkdir()
        selected = {"reference": ("imagery", reference)}
        for mode in config["training_conditions"]:
            candidate, search = choose(data, sources, mode, candidates, train_runs, cal_run)
            write_json(folder / f"{mode}_validation.json", search)
            selected[mode] = (mode, candidate)
        selected["combined_matched"] = ("combined", selected["imagery"][1])
        write_json(folder / "selection.json", {name: candidates[c] for name, (_, c) in selected.items()})
        for name, (mode, candidate) in selected.items():
            model = fit_child(data, sources, mode, candidate, train_runs)
            child = model.predict(target.primed[candidate, test])
            output = np.where(gate, child, 0)
            if name == "reference":
                np.testing.assert_array_equal(child, [parent_rows[k]["child_choice_if_forwarded"] for k in ids])
                np.testing.assert_array_equal(output, [parent_rows[k]["prediction"] for k in ids])
            pred = [dict(trial_id=key, label=int(y), child=int(c), output=int(o), movement_score=float(p))
                    for key, y, c, o, p in zip(ids, target.labels[test], child, output, scores)]
            write_json(folder / f"{name}_predictions.json", pred)
            folds.append({"held": held, "training_subjects": sources, "variant": name,
                          "band_and_window": candidates[candidate], **summarize(pred)})
            pooled[name].extend(pred)
        print(f"Scored held-out S{held:02d}", flush=True)
    write_json(out / "folds.json", folds)
    # Reusable source-trained primer. A new user supplies their own REST anchors.
    joblib.dump({"primer": primer, "channels": base["channels"], "sample_rate_hz": base["sample_rate_hz"],
                 "filter_order": base["filter_order"], "source_subjects": base["subjects"], "fit_runs": train_runs,
                 "feature_space": "OAS covariance, individual band-specific REST whitening, tangent at identity",
                 "parent": fit_parent(data, base["subjects"], train_runs),
                 "reference_child": fit_child(data, base["subjects"], "imagery", reference, train_runs)},
                out / "new_participant_primer.joblib")
    return {name: summarize(pred) for name, pred in pooled.items()}


def report(metrics, out):
    lines = ["# Independent OPEN/CLOSE feature sweep", "",
             "Five outer held-person folds. The parent uses frozen causal, rest-aligned 8–30 Hz scores and a 0.65 gate. "
             "Each target supplies six run-1 imagery REST windows. Runs 2–10 contribute 810 imagery trials, including 540 OPEN/CLOSE trials.", "",
             "Each search ranks configurations by ungated child BA across four inner held-person folds using source imagery runs 2–8. "
             "A candidate is a single band and a single cue-relative interval. Overlapping intervals are alternative feature definitions for the same trial. "
             "Execution supplies runs 1–2 from source people only. Combined matched uses the imagery-selected configuration to isolate adding execution trials.", "",
             "| Training variant | Child BA | OPEN precision / recall | CLOSE precision / recall | Wrong subtype / true movement | Wrong subtype / forwarded movement | System BA |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in metrics.items():
        pr = [f"{p:.1%} / {r:.1%}" for p, r in zip(row["child_precision"], row["child_recall"])]
        lines.append(f"| {name} | {row['child_ba']:.1%} | {pr[0]} | {pr[1]} | {row['wrong_per_movement']:.1%} | "
                     f"{row['wrong_per_forwarded']:.1%} | {row['system_ba']:.1%} |")
    lines += ["", "Child precision and recall use all true movement windows. System metrics include REST holds and movements triggered during REST. "
              "Pooled confusion counts, REST/OPEN/CLOSE system precision and recall are in metrics.json. Per-person counts and selected settings are in folds.json. "
              "This is an exploratory comparison on the existing five-person cohort."]
    (out / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = read_json("configs/ofner_child_sweep.json")
    primer = read_json(config["primer"])
    base = load_config(Path(primer["dataset_config"]))
    candidates = grid(config, primer)
    mne.set_log_level("WARNING")
    record = read_json(Path(base["data_dir"]) / "record.json")
    published = {r["key"]: r for r in record["files"]}
    prior = read_json(Path(primer["parent_results"]) / "protocol.json")
    if (prior["primary"]["parent_band_hz"] != primer["parent_band_hz"] or prior["primary"]["movement_threshold"] != primer["movement_threshold"]
            or prior["calibration_run"] != primer["target_rest_run"]):
        raise ValueError("Saved parent scores came from a different protocol.")
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", {"search": config, "primer": primer, "dataset": base, "candidates": candidates,
               "source_sha256": digest(Path(__file__), "sha256"), "publisher": "10.5281/zenodo.834976"})
    with threadpool_limits(limits=1):
        data = {}
        for mode in ("imagery", "execution"):
            for subject in base["subjects"]:
                data[subject, mode] = prepare(base, config, primer, candidates, published, subject, mode)
                print(f"Prepared S{subject:02d} {mode}", flush=True)
        metrics = run(base, config, primer, candidates, data, args.output)
        write_json(args.output / "metrics.json", metrics)
        report(metrics, args.output)


if __name__ == "__main__":
    main()
