"""Evaluate causal temporal policies on continuous Ofner imagery recordings."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from threadpoolctl import threadpool_limits

from .baseline import preprocess_run, write_json
from .ofner2017 import load_config, read_json, read_recording, window_records
from .ofner_calibration import recenter, rest_whitener
from .ofner_child_sweep import Session, fit_child, fit_parent, make_features
from .ofner_download import digest
from .temporal_gate import apply_policy


@dataclass
class Run:
    ticks: np.ndarray
    n_samples: int
    trials: list
    covariances: np.ndarray
    cue_covariances: np.ndarray


def covariance_windows(samples, ends, width):
    estimator = Covariances(estimator="oas")
    # Bound the temporary stack when processing several minutes of overlapping windows.
    batches = (ends[start:start + 96] for start in range(0, len(ends), 96))
    return np.concatenate([estimator.transform(np.stack([samples[:, end-width:end] for end in batch]))
                           for batch in batches])


def prepare_recording(base, subject, run, bands, width, hop, published, calibration_run):
    path = Path(base["data_dir"]) / f"motorimagination_subject{subject}_run{run}.gdf"
    entry = published[path.name]
    algorithm, checksum = entry["checksum"].split(":")
    if path.stat().st_size != entry["size"] or digest(path, algorithm) != checksum:
        raise ValueError(f"Source recording failed verification: {path.name}")
    raw, _ = read_recording(path, base)
    trials, slices = window_records(raw.annotations, raw.n_times, subject, run, base)
    ticks = np.arange(width, raw.n_times + 1, hop) if run != calibration_run else np.array([], dtype=int)
    samples = raw.get_data(picks=base["channels"])
    raw.close()
    continuous, cue = [], []
    cue_ends = np.array([end for _, end in slices])
    for band in bands:
        filtered = preprocess_run(samples, {**base, "bandpass_hz": band})
        cue.append(covariance_windows(filtered, cue_ends, width))
        if len(ticks):
            continuous.append(covariance_windows(filtered, ticks, width))
    return Run(ticks, samples.shape[1], trials, np.array(continuous), np.array(cue))


def source_features(base, recordings):
    data = {}
    for subject in base["subjects"]:
        runs = [recordings[subject, run] for run in base["training_runs"]]
        labels = np.array([r["label_id"] for run in runs for r in run.trials])
        run_ids = np.array([r["run"] for run in runs for r in run.trials])
        covariances = np.concatenate([run.cue_covariances for run in runs], axis=1)
        data[subject, "imagery"] = Session(make_features(covariances, labels == 0), None, labels, run_ids, [])
    return data


def probabilities(covariances, whitening, models, tangent):
    parent, child = [model.predict_proba(tangent.transform(recenter(covs, anchor)))
                     for model, covs, anchor in zip(models, covariances, whitening, strict=True)]
    return np.column_stack((parent[:, 1], child))


def trial_scores(run, commands, fs, width):
    views = {"cued_ticks": [], "contained_ticks": []}
    intervals = []
    for row in run.trials:
        onset = round(row["annotation_onset_seconds"] * fs)
        end = round(row["trial_end_seconds"] * fs)
        label = row["label_id"]
        mask = (run.ticks > onset) & (run.ticks <= end)
        contained = mask & (run.ticks - width >= onset)
        for key, selected in (("cued_ticks", mask), ("contained_ticks", contained)):
            views[key].extend((label, int(cmd)) for cmd in commands[selected])
        trial_commands = commands[mask]
        correct = run.ticks[mask][trial_commands == label] if label else np.array([])
        intervals.append({
            "trial_id": row["trial_id"], "label": label, "any_command": bool(np.any(trial_commands)),
            "any_wrong_command": bool(np.any((trial_commands != 0) & (trial_commands != label))),
            "first_correct_seconds_after_cue": float((correct[0] - onset) / fs) if len(correct) else None,
        })
    return views, intervals


def event_counts(commands):
    previous = np.concatenate(([0], commands[:-1]))
    changed = commands != previous
    return {
        "transitions": int(changed.sum()),
        "command_starts": int(np.sum(changed & (commands != 0))),
        "direct_reversals": int(np.sum(changed & (commands != 0) & (previous != 0))),
    }


def metrics(pairs):
    labels, output = np.array(pairs).T
    matrix = np.zeros((3, 3), dtype=int)
    np.add.at(matrix, (labels, output), 1)
    movement = labels != 0
    forwarded = movement & (output != 0)
    wrong = int(np.sum(forwarded & (output != labels)))
    return {
        "windows": len(labels), "movement_windows": int(movement.sum()),
        "movement_hold": float(np.mean(output[movement] == 0)),
        "rest_false": float(np.mean(output[~movement] != 0)),
        "wrong_per_movement": wrong / int(movement.sum()),
        "wrong_per_forwarded": wrong / int(forwarded.sum()) if forwarded.any() else None,
        "correct_per_movement": float(np.mean(output[movement] == labels[movement])),
        "balanced_accuracy": float(np.mean(matrix.diagonal() / matrix.sum(axis=1))),
        "confusion": matrix.tolist(),
    }


def trial_metrics(intervals):
    movement = [row for row in intervals if row["label"]]
    rest = [row for row in intervals if not row["label"]]
    delays = [row["first_correct_seconds_after_cue"] for row in movement if row["first_correct_seconds_after_cue"] is not None]
    return {
        "rest_trials_with_false_command": float(np.mean([r["any_command"] for r in rest])),
        "movement_trials_without_command": float(np.mean([not r["any_command"] for r in movement])),
        "movement_trials_with_correct_command": len(delays) / len(movement),
        "movement_trials_with_wrong_command": float(np.mean([r["any_wrong_command"] for r in movement])),
        "median_first_correct_seconds": float(np.median(delays)) if delays else None,
    }


def replay(base, config, primer, recordings, policies, width, out):
    data = source_features(base, recordings)
    totals = defaultdict(lambda: defaultdict(list))
    switches = defaultdict(Counter)
    reasons_totals = defaultdict(Counter)
    minutes = 0.
    fs = base["sample_rate_hz"]
    tangent = TangentSpace(metric="riemann", tsupdate=False).fit(np.eye(len(base["channels"]))[None])
    fold_metrics = []
    for held in base["subjects"]:
        training = [s for s in base["subjects"] if s != held]
        models = (fit_parent(data, training, base["training_runs"]), fit_child(data, training, "imagery", 1, base["training_runs"]))
        calibration = recordings[held, primer["target_rest_run"]]
        rests = np.array([r["label_id"] == 0 for r in calibration.trials])
        if rests.sum() != 6:
            raise ValueError("Target calibration must contain six labeled REST trials.")
        whitening = [rest_whitener(covs[rests]) for covs in calibration.cue_covariances]
        prior_path = Path(config["reference_predictions"]) / f"held_{held:03d}" / "reference_predictions.json"
        prior = {r["trial_id"]: r for r in read_json(prior_path)}
        seen = set()
        fold = defaultdict(lambda: defaultdict(list))
        audit = []
        for run_id in base["training_runs"] + base["test_runs"]:
            if run_id == primer["target_rest_run"]:
                continue
            run = recordings[held, run_id]
            cue_scores = probabilities(run.cue_covariances, whitening, models, tangent)
            cue_commands, _ = apply_policy(cue_scores, policies["raw"])
            for trial, command, score in zip(run.trials, cue_commands, cue_scores, strict=True):
                trial_id = trial["trial_id"]
                old = prior[trial_id]
                if int(command) != old["output"] or not np.isclose(score[0], old["movement_score"], atol=1e-8, rtol=1e-8):
                    raise ValueError(f"Cue-window reference mismatch for {trial_id}.")
                seen.add(trial_id)
                totals["cue_reference"]["cued_ticks"].append((trial["label_id"], int(command)))
            scores = probabilities(run.covariances, whitening, models, tangent)
            minutes += len(run.ticks) * config["hop_seconds"] / 60
            run_audit = {"run": run_id, "first_tick_sample": int(run.ticks[0]), "scores": scores.tolist(), "commands": {}}
            for name, settings in policies.items():
                commands, reasons = apply_policy(scores, settings)
                views, intervals = trial_scores(run, commands, fs, width)
                for view, pairs in views.items():
                    totals[name][view].extend(pairs)
                    fold[name][view].extend(pairs)
                totals[name]["intervals"].extend(intervals)
                fold[name]["intervals"].extend(intervals)
                switches[name].update(event_counts(commands))
                reasons_totals[name].update(reasons)
                run_audit["commands"][name] = commands.tolist()
            audit.append(run_audit)
        if seen != set(prior):
            raise ValueError("Cue replay and prior evaluation covered different trials.")
        write_json(out / f"subject_{held:03d}_replay.json", audit)
        fold_metrics.extend({"subject": held, "policy": name,
                             **{view: metrics(values) for view, values in views.items() if view != "intervals"},
                             "trial_metrics": trial_metrics(views["intervals"])} for name, views in fold.items())
        print(f"Scored held-out S{held:02d}", flush=True)
    write_json(out / "fold_metrics.json", fold_metrics)
    report = {"cue_reference": metrics(totals["cue_reference"]["cued_ticks"]), "continuous_minutes": minutes, "policies": {}}
    for name in policies:
        data = totals[name]
        report["policies"][name] = {
            "cued_ticks": metrics(data["cued_ticks"]),
            "contained_ticks": metrics(data["contained_ticks"]),
            "trial_metrics": trial_metrics(data["intervals"]),
            "per_minute": {key: count / minutes for key, count in switches[name].items()},
            "decision_reasons": dict(reasons_totals[name]),
        }
    return report


def write_report(results, out):
    def pct(value):
        return f"{value:.1%}" if value is not None else "—"

    ref = results["cue_reference"]
    lines = ["# Ofner temporal replay", "",
             f"The reproduced cue reference held {pct(ref['movement_hold'])} of movements and falsely activated on {pct(ref['rest_false'])} of REST trials. "
             "The replay uses trailing two-second windows and emits scores every 250 ms. It runs through entire recordings and resets state at recording boundaries. "
             "All filters use identical overlapping score streams.", ""]
    for key, title in (("contained_ticks", "Windows fully contained in a labeled trial"),
                       ("cued_ticks", "All ticks ending during a labeled trial")):
        lines += [f"## {title}", "",
                  "The table pools ticks. The same recording and trial may contribute multiple correlated windows.", "",
                  "| Policy | Movement held | False REST activation | Wrong subtype / true movement | Wrong subtype / emitted movement | Correct / true movement |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name, row in results["policies"].items():
            m = row[key]
            cells = [pct(m[field]) for field in ("movement_hold", "rest_false", "wrong_per_movement",
                                               "wrong_per_forwarded", "correct_per_movement")]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Whole trials and command transitions", "",
              "| Policy | Movement trials with no command | Movement trials with a correct command | Movement trials with a wrong subtype | REST trials with any command | Median first correct command | Transitions/min |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in results["policies"].items():
        trials = row["trial_metrics"]
        cells = [pct(trials[field]) for field in ("movement_trials_without_command", "movement_trials_with_correct_command",
                                                "movement_trials_with_wrong_command", "rest_trials_with_false_command")]
        delay = trials["median_first_correct_seconds"]
        cells.append(f"{delay:.2f} s" if delay is not None else "—")
        cells.append(f"{row['per_minute']['transitions']:.1f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "A trial can have both a correct and a wrong command. Latency uses cue time and only trials with a correct command. "
              "Transitions count command changes including HOLD across all replay time. Other cue types and intertrial gaps contribute replay time and state but have no REST/OPEN/CLOSE target. "
              "Settings were compared on previously studied participants."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = read_json("configs/ofner_temporal.json")
    primer = read_json(config["primer"])
    base = load_config(Path(primer["dataset_config"]))
    if (primer["parent_window_seconds_after_cue"] != [1, 3]
            or primer["reference_child_window_seconds_after_cue"] != [1, 3]):
        raise ValueError("Continuous comparison requires the fixed two-second reference windows.")
    fs = base["sample_rate_hz"]
    width = round(base["window_seconds"] * fs)
    hop = round(config["hop_seconds"] * fs)
    if hop <= 0 or hop >= width or hop / fs != config["hop_seconds"]:
        raise ValueError("Hop must be sample aligned and shorter than the window.")
    bands = (primer["parent_band_hz"], primer["reference_child_band_hz"])
    policies = {name: {"macro_enter": primer["movement_threshold"], **settings}
                for name, settings in config["policies"].items()}
    manifest = read_json(Path(base["data_dir"]) / "record.json")
    published = {r["key"]: r for r in manifest["files"]}
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", {"search": config, "primer": primer, "dataset": base, "policies": policies,
               "source_sha256": digest(Path(__file__), "sha256"),
               "gate_sha256": digest(Path(__file__).with_name("temporal_gate.py"), "sha256")})
    mne.set_log_level("WARNING")
    with threadpool_limits(limits=1):
        recordings = {}
        for subject in base["subjects"]:
            for run in base["training_runs"] + base["test_runs"]:
                recordings[subject, run] = prepare_recording(base, subject, run, bands, width, hop, published, primer["target_rest_run"])
            print(f"Prepared S{subject:02d} continuous scores and cue reference inputs", flush=True)
        results = replay(base, config, primer, recordings, policies, width, args.output)
        write_json(args.output / "metrics.json", results)
        write_report(results, args.output)


if __name__ == "__main__":
    main()
