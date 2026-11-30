"""Training-run validation followed by a fixed exploratory run-12 comparison."""
import copy
import json
from pathlib import Path

import mne
import numpy as np

from .baseline import build_model, load_config, score, train, validate_config, write_json


def select_settings(X, y, records, config, candidates):
    """Accept ONLY development runs; each fold holds out one complete run."""
    if not candidates:
        raise ValueError("At least one candidate is required.")
    if len(X) != len(y) or len(y) != len(records):
        raise ValueError("Validation arrays and metadata are misaligned.")
    if {r["run"] for r in records} != {4, 8}:
        raise ValueError("Selection accepts only runs 4 and 8.")
    if not np.array_equal(y, [r["label_id"] for r in records]):
        raise ValueError("Validation labels do not match metadata.")
    if len({r["trial_id"] for r in records}) != len(records):
        raise ValueError("Duplicate validation trial IDs.")
    expected_subjects = set(config["subjects"])
    if {r["subject"] for r in records} != expected_subjects:
        raise ValueError("Unexpected subjects in validation.")
    results = []
    for candidate in candidates:
        if set(candidate) != {"csp_components", "csp_regularization"}:
            raise ValueError("This search supports CSP settings only.")
        settings = {**config, **candidate}
        validate_config(settings)
        folds = []
        for training_run, validation_run in ((4, 8), (8, 4)):
            training = np.array([i for i, r in enumerate(records) if r["run"] == training_run])
            validation = np.array([i for i, r in enumerate(records) if r["run"] == validation_run])
            for indices in (training, validation):
                for subject in expected_subjects:
                    labels = {int(y[i]) for i in indices if records[i]["subject"] == subject}
                    if labels != {0, 1}:
                        raise ValueError("Every participant/run must contain both classes.")
            model = build_model(settings)
            model.fit(X[training], y[training])
            predicted = model.predict(X[validation])
            per_subject = {}
            for subject in sorted(expected_subjects):
                mask = np.array([records[i]["subject"] == subject for i in validation])
                per_subject[str(subject)] = score(y[validation][mask], predicted[mask])
            folds.append({
                "training_run": training_run, "validation_run": validation_run,
                "training_trial_ids": [records[i]["trial_id"] for i in training],
                "validation_trial_ids": [records[i]["trial_id"] for i in validation],
                "per_subject": per_subject,
                "mean_balanced_accuracy": float(np.mean([s["balanced_accuracy"] for s in per_subject.values()])),
                "mean_rest_false_activation": float(np.mean([s["rest_false_activation_fraction"] for s in per_subject.values()])),
            })
        results.append({"settings": candidate, "folds": folds,
                        "mean_balanced_accuracy": float(np.mean([f["mean_balanced_accuracy"] for f in folds]))})
    # Stable tie break: the first candidate wins, with the original baseline first.
    winner = max(range(len(results)), key=lambda i: results[i]["mean_balanced_accuracy"])
    return {"selected_settings": dict(results[winner]["settings"]),
            "selected_candidate_index": winner, "candidates": results,
            "selection_rule": "Mean balanced accuracy across both run folds and participants; exact ties use candidate order."}


def main():
    config = load_config("configs/baseline.json")
    plan = json.loads(Path("configs/validation_plan.json").read_text())
    if (config["subjects"] != plan["development_subjects"] or config["test_subjects"]
            or config["runs"] != [4, 8, 12] or config["test_run"] != 12
            or plan["validation_runs"] != [4, 8] or plan["exploratory_run"] != 12
            or set(plan["reserved_confirmation_subjects"]) & set(config["subjects"])):
        raise ValueError("Configuration differs from the development/reservation plan.")
    source = Path(config["output_dir"])
    if json.loads((source / "prepared_config.json").read_text()) != config:
        raise ValueError("Prepared data configuration differs; run the baseline first.")
    records = json.loads((source / "metadata.json").read_text())
    with np.load(source / "windows.npz", allow_pickle=False) as arrays:
        X, y = arrays["X"], arrays["y"]
    if len(X) != len(records) or not np.array_equal(y, [r["label_id"] for r in records]):
        raise ValueError("Prepared data and metadata are misaligned.")
    if any(r["subject"] not in config["subjects"] or r["run"] not in (4, 8, 12) for r in records):
        raise ValueError("Prepared metadata contains unexpected subjects/runs.")
    output = Path("outputs/training_validation")
    output.mkdir(parents=True, exist_ok=True)
    mne.set_log_level("WARNING")
    selections = {}
    scopes = [("pooled", config["subjects"])] + [(f"subject_{s:03d}", [s]) for s in config["subjects"]]
    # Finish and persist every selection before any exploratory run-12 evaluation.
    for name, subjects in scopes:
        indices = [i for i, r in enumerate(records) if r["subject"] in subjects and r["run"] in (4, 8)]
        scope_config = {**config, "subjects": subjects}
        selections[name] = select_settings(X[indices], y[indices], [records[i] for i in indices], scope_config, plan["candidates"])
        print(f"Selected {name}: {selections[name]['selected_settings']}", flush=True)
    write_json(output / "selection.json", {"plan": plan, "selections": selections})
    lines = ["# Training-only validation", "", "Two folds: train run 4 / validate run 8, then reverse. Every fold fits fresh CSP and LDA. Selection averages balanced accuracy across folds and participants; exact ties use candidate order. The grid was fixed before this execution. Validation scores are used for selection and are optimistic estimates of later performance.", "", "Run 12 is an already-inspected exploratory comparison. No new participants are loaded. Planned confirmation participants: 6-10. No artifact exclusions, filter changes, or confidence thresholds were searched.", "", "| Model | Selected CSP components / regularization | Validation balanced accuracy | Exploratory run-12 balanced accuracy | Run-12 rest false activation |", "|---|---|---:|---:|---:|"]
    reports = {}
    for name, subjects in scopes:
        folder = output / name
        folder.mkdir(parents=True, exist_ok=True)
        selected = selections[name]
        experiment = copy.deepcopy(config)
        experiment.update(selected["selected_settings"])
        experiment.update(subjects=subjects, output_dir=str(folder))
        indices = [i for i, r in enumerate(records) if r["subject"] in subjects]
        subset = [records[i] for i in indices]
        np.savez_compressed(folder / "windows.npz", X=X[indices], y=y[indices])
        write_json(folder / "metadata.json", subset)
        write_json(folder / "prepared_config.json", experiment)
        write_json(folder / "config.json", experiment)
        reports[name] = train(experiment)
        settings = selected["selected_settings"]
        cv = selected["candidates"][selected["selected_candidate_index"]]["mean_balanced_accuracy"]
        scores = reports[name]["csp_lda"]
        lines.append(f"| {name} | {settings['csp_components']} / {settings['csp_regularization']} | {cv:.1%} | {scores['balanced_accuracy']:.1%} | {scores['rest_false_activation_fraction']:.1%} |")
    write_json(output / "exploratory_metrics.json", reports)
    lines.extend(["", "Only two validation runs and five development participants are available. Individual models use fewer training windows than the pooled model. Scores do not isolate the effect of pooling. Freeze settings, exclusions, adaptation rules, and success criteria before using the reserved confirmation group. See docs/validation_protocol.md."])
    (output / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
