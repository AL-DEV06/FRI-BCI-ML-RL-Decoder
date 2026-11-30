"""Compare three independent calibration strategies on the Ofner LOSO folds."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import mne
import numpy as np
from pyriemann.utils.base import invsqrtm
from pyriemann.utils.mean import mean_riemann
from scipy.special import expit
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from .baseline import write_json
from .compare_subjects import build_riemannian_model
from .hierarchy import HierarchicalTangentDecoder
from .ofner2017 import load_config, read_json
from .ofner_download import digest
from .ofner_hierarchy import load_windows, stage_scores
from .ofner_loso import check_source, transfer_cleaner


METHODS = {
    "fixed": "Fixed 0.65 gate",
    "rest_alignment": "Riemannian rest alignment",
    "intercept_shift": "Tangent LDA intercept shift",
    "adaptive_gate": "Adaptive threshold",
}
CALIBRATION_RUN = 1
WRONG_ACTION_COST = 2


def rest_whitener(covariances):
    if len(covariances) == 0:
        raise ValueError("At least one usable rest window is required for alignment.")
    return invsqrtm(mean_riemann(covariances))


def recenter(covariances, whitening):
    return whitening @ covariances @ whitening.T


def align_by_subject(source, source_rest, subjects, target, target_rest):
    """Use separate REST anchors for every source person and the calibration person."""
    aligned = np.empty_like(source)
    for subject in np.unique(subjects):
        member = subjects == subject
        aligned[member] = recenter(source[member], rest_whitener(source[member & source_rest]))
    shifted = recenter(target, rest_whitener(target[target_rest]))
    center = mean_riemann(shifted[target_rest])
    identity_error = np.linalg.norm(center - np.eye(center.shape[0]), ord="fro")
    if identity_error > 1e-6:
        raise RuntimeError("Aligned calibration REST mean did not reach identity.")
    return aligned, shifted, float(identity_error)


def fit_aligned_stage(source, labels, binary=False, priors=None):
    """Fit LDA at the common rest origin after alignment in covariance space."""
    pipeline = build_riemannian_model()[1:]
    tangent = pipeline.named_steps["tangent"]
    tangent.fit(np.eye(source.shape[-1])[None])
    lda = pipeline.named_steps["lda"]
    if binary:
        lda.set_params(priors=np.asarray(priors))
    lda.fit(tangent.transform(source), labels)
    return pipeline


def decision_from_scores(scores, child_predictions, child_kept, threshold):
    above = scores >= threshold
    forwarded = above & child_kept
    predictions = np.where(forwarded, child_predictions, 0)
    reasons = np.full(len(scores), "parent_rest", dtype=object)
    reasons[(scores >= .5) & ~above] = "movement_below_gate"
    reasons[above & ~child_kept] = "child_artifact_hold"
    reasons[forwarded] = "movement_accepted"
    return {"predictions": predictions, "movement_score": scores, "forwarded": forwarded, "reasons": reasons}


def action_rates(labels, predicted):
    """Score command mistakes and holds on disjoint denominators by intent."""
    rest = labels == 0
    movement = ~rest
    rest_false = float(np.mean(predicted[rest] > 0))
    wrong = float(np.mean((predicted[movement] > 0) & (predicted[movement] != labels[movement])))
    held = float(np.mean(predicted[movement] <= 0))
    return {"rest_false_activation": rest_false, "wrong_subtype_per_movement": wrong,
            "movement_held": held, "preference_cost": WRONG_ACTION_COST * (rest_false + wrong) + held}


def select_gate(labels, scores, child_predictions, child_kept, fixed_gate):
    """Choose a coarse operating point from labeled calibration windows only."""
    grid = sorted(set(np.arange(0, 101, 5) / 100) | {fixed_gate})
    def rank(threshold):
        pred = decision_from_scores(scores, child_predictions, child_kept, threshold)["predictions"]
        rates = action_rates(labels, pred)
        return (round(rates["preference_cost"], 12),
                round(rates["rest_false_activation"] + rates["wrong_subtype_per_movement"], 12),
                abs(threshold - fixed_gate), -threshold)
    return float(min(grid, key=rank))


def fit_fold_methods(fit_broad, fit_narrow, fit_kept, fit_records, target, records, fixed_gate, priors):
    """Fit the source decoders and return each independent adaptation's outputs."""
    broad, narrow, parent_kept, child_kept = target
    labels = np.array([r["label_id"] for r in records])
    fit_y = np.array([r["label_id"] for r in fit_records])
    subjects = np.array([r["subject"] for r in fit_records])
    calibration = np.array([r["run"] == CALIBRATION_RUN for r in records])
    if set(labels[calibration & parent_kept]) != {0, 1, 2} or not np.any(calibration & child_kept & (labels == 0)):
        raise ValueError("Calibration requires usable REST, OPEN and CLOSE windows.")

    model = HierarchicalTangentDecoder(fixed_gate, priors).fit(fit_broad, fit_narrow, fit_y, fit_kept)
    parent = model.parent_
    child = model.children_["narrow"]
    scores = np.full(len(records), np.nan)
    logits = parent.decision_function(broad[parent_kept])
    scores[parent_kept] = expit(logits)
    predictions = np.zeros(len(records), dtype=int)
    predictions[child_kept] = child.predict(narrow[child_kept])
    source_rest_logit = np.median(parent.decision_function(fit_broad[fit_y == 0]))
    cal_rest = calibration & (labels == 0)
    shift = float(source_rest_logit - np.median(logits[cal_rest[parent_kept]]))
    shifted = scores.copy()
    shifted[parent_kept] = expit(logits + shift)
    usable = calibration & parent_kept
    gate = select_gate(labels[usable], scores[usable], predictions[usable], child_kept[usable], fixed_gate)

    parent_cov = parent.named_steps["covariance"]
    train_broad, target_broad, broad_error = align_by_subject(
        parent_cov.transform(fit_broad), fit_y == 0, subjects,
        parent_cov.transform(broad[parent_kept]), cal_rest[parent_kept],
    )
    aligned_parent = fit_aligned_stage(train_broad, fit_y != 0, binary=True, priors=priors)
    child_cov = child.named_steps["covariance"]
    train_narrow, target_narrow, narrow_error = align_by_subject(
        child_cov.transform(fit_narrow[fit_kept]), (fit_y == 0)[fit_kept], subjects[fit_kept],
        child_cov.transform(narrow[child_kept]), cal_rest[child_kept],
    )
    train_movement = (fit_y != 0)[fit_kept]
    aligned_child = fit_aligned_stage(train_narrow[train_movement], fit_y[fit_kept][train_movement])
    aligned_scores = scores.copy()
    aligned_scores[parent_kept] = aligned_parent.predict_proba(target_broad)[:, 1]
    aligned_predictions = predictions.copy()
    aligned_predictions[child_kept] = aligned_child.predict(target_narrow)
    return {
        "fixed": (scores, predictions, fixed_gate, {}),
        "rest_alignment": (aligned_scores, aligned_predictions, fixed_gate,
                           {"broad_rest_identity_error": broad_error, "child_rest_identity_error": narrow_error}),
        "intercept_shift": (shifted, predictions, fixed_gate,
                            {"logit_intercept_shift": shift, "equivalent_original_gate": float(expit(np.log(fixed_gate / (1 - fixed_gate)) - shift))}),
        "adaptive_gate": (scores, predictions, gate, {}),
    }


def evaluate_method(records, parent_kept, child_kept, scores, child_predictions, threshold):
    test = np.array([r["run"] > CALIBRATION_RUN for r in records])
    usable = test & parent_kept
    labels = np.array([r["label_id"] for r in records])
    total = [r for r, keep in zip(records, test) if keep]
    rows = [r for r, keep in zip(records, usable) if keep]
    decision = decision_from_scores(scores[usable], child_predictions[usable], child_kept[usable], threshold)
    stats = stage_scores(labels[usable], decision, total, rows)
    predictions = np.full(len(records), -1, dtype=int)
    predictions[usable] = decision["predictions"]
    stats.update(action_rates(labels[test], predictions[test]))
    child_test = test & child_kept & (labels > 0)
    stats.update({"child_only_ba": float(balanced_accuracy_score(labels[child_test], child_predictions[child_test])),
                  "n_child_only": int(child_test.sum()), "n_test": int(test.sum()),
                  "movement_below_gate": float(np.mean(scores[usable & (labels > 0)] < threshold))})
    prediction_rows = [{**records[i], "prediction": int(predictions[i]) if parent_kept[i] else None,
                        "movement_score": float(scores[i]) if parent_kept[i] else None,
                        "child_choice_if_forwarded": int(child_predictions[i]) if child_kept[i] else None}
                       for i in np.flatnonzero(test)]
    return stats, prediction_rows


def report(rows, output):
    keys = ("coverage_adjusted_balanced_correct_fraction", "child_only_ba", "rest_false_activation",
            "movement_held", "wrong_subtype_per_movement")
    header = "| Processing | Method | BA | Child BA | Rest falsely activated | Movement held | Wrong OPEN/CLOSE per movement | Cost ↓ |"
    separator = "|---|---|---:|---:|---:|---:|---:|---:|"
    lines = ["# Ofner held-out participant calibration", "",
             "The fold fits runs 1–8 from the other four people. The target's first run supplies six REST and twelve movement windows. "
             "All methods score the same runs 2–10. The prior cohort informed the fixed bands and gate, so this comparison is exploratory.", "",
             "Riemannian alignment brings calibration REST to identity in each band. The intercept shift matches median REST logits to the source. "
             "The adaptive gate selects one threshold per person and fixes it before scoring later runs.", "",
             "Cost = 2 × rest false activation rate + 2 × wrong subtype per true movement + movement hold rate. "
             "Always HOLD has cost 1.00 and three-class BA 33.3% on these balanced windows. "
             "The wrong subtype rate uses all actual movement windows as the denominator and can fall because more windows are held.", "",
             "## Mean across five participants", "", header, separator]
    means = []
    for arm in ("causal", "cleaner_transfer"):
        for method, title in METHODS.items():
            group = [r for r in rows if r["processing"] == arm and r["method"] == method]
            scores = {k: float(np.mean([r[k] for r in group])) for k in (*keys, "preference_cost")}
            means.append({"processing": arm, "method": method, **scores})
            lines.append(f"| {arm} | {title} | " + " | ".join(f"{scores[k]:.1%}" for k in keys)
                         + f" | {scores['preference_cost']:.3f} |")
    for arm in ("causal", "cleaner_transfer"):
        lines += ["", f"## Per participant, {arm}", "", header.replace("Processing", "Participant") + " Gate |",
                  separator + "---:|"]
        for row in (r for r in rows if r["processing"] == arm):
            lines.append(f"| S{row['held_subject']:02d} | {METHODS[row['method']]} | "
                         + " | ".join(f"{row[k]:.1%}" for k in keys)
                         + f" | {row['preference_cost']:.3f} | {row['threshold']:.2f} |")
    write_json(output / "means.json", means)
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    primary = read_json("configs/ofner_primary.json")
    hierarchy = read_json("configs/ofner_hierarchy.json")
    base = load_config(Path(hierarchy["ofner_config"]))
    band = primary["child_band_hz"]
    cache = Path(primary["results"]).parent / "prepared" / f"band_{band[0]}_{band[1]}"
    fixed_gate = primary["movement_threshold"]
    check_source(base, hierarchy, cache, primary)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", {"utc": datetime.now(timezone.utc).isoformat(), "primary": primary,
               "calibration_run": CALIBRATION_RUN, "test_runs": list(range(2, 11)), "wrong_action_cost": WRONG_ACTION_COST,
               "threshold_grid": sorted(set(np.arange(0, 101, 5) / 100) | {fixed_gate}),
               "methods": METHODS, "source_sha256": digest(Path(__file__), "sha256"),
               "versions": {name: version(name) for name in ("mne", "numpy", "pyriemann", "scikit-learn")}})
    mne.set_log_level("WARNING")
    rows = []
    with threadpool_limits(limits=1):
        for held in primary["subjects"]:
            fit_subjects = [s for s in primary["subjects"] if s != held]
            raw_broad, raw_narrow, raw_kept, records, _ = load_windows(base, hierarchy, cache, "causal", [held])
            if {r["subject"] for r in records} != {held} or len(records) != 180:
                raise ValueError("Unexpected held-out participant or trial count.")
            for processing in ("causal", "cleaned"):
                arm = "causal" if processing == "causal" else "cleaner_transfer"
                donor = None if processing == "causal" else min(fit_subjects)
                if donor is None:
                    target = raw_broad, raw_narrow, raw_kept, raw_kept
                else:
                    *target, _ = transfer_cleaner(base, hierarchy, primary, held, donor, records)
                source_broad, source_narrow, source_kept, source_records, _ = load_windows(
                    base, hierarchy, cache, processing, fit_subjects,
                )
                train = np.array([r["run"] in primary["fit_runs"] for r in source_records])
                fit_records = [r for r, keep in zip(source_records, train) if keep]
                if {r["subject"] for r in fit_records} != set(fit_subjects):
                    raise ValueError("Unexpected classifier training subjects.")
                estimates = fit_fold_methods(source_broad[train], source_narrow[train], source_kept[train],
                                             fit_records, target, records, fixed_gate, hierarchy["parent_priors"])
                folder = args.output / f"held_{held:03d}" / arm
                folder.mkdir(parents=True)
                write_json(folder / "split.json", {"source_fit": [r["trial_id"] for r in fit_records],
                           "target_calibration": [r["trial_id"] for r in records if r["run"] == CALIBRATION_RUN],
                           "target_test": [r["trial_id"] for r in records if r["run"] > CALIBRATION_RUN],
                           "cleaner_donor": donor})
                for method, (scores, child_pred, threshold, extra) in estimates.items():
                    metrics, pred_rows = evaluate_method(records, target[2], target[3], scores, child_pred, threshold)
                    rows.append({"held_subject": held, "processing": arm, "method": method,
                                 "threshold": threshold, **extra, **metrics})
                    write_json(folder / f"{method}_predictions.json", pred_rows)
                print(f"S{held:02d} {arm}: four methods scored, adaptive gate={estimates['adaptive_gate'][2]:.2f}", flush=True)
    write_json(args.output / "comparison.json", rows)
    report(rows, args.output)


if __name__ == "__main__":
    main()
