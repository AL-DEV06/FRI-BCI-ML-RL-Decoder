"""Opt-in reproducible Phase 2 evaluation exports, matched controls, and compatibility audits.

Imports frozen training/data primitives from `eeg_decoder.phase2_train` without
modifying `phase2_train.py` or any pinned v2 configuration/checkpoint/notebook hashes.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from .alignment import apply_alignment, fit_alignment
from .phase2_train import (
    DEFAULT_MANIFEST,
    DEFAULT_SPLIT_CFG,
    FEEDBACK_STATES,
    REPO_ROOT,
    Phase2EEGNet,
    _fit_classical_riemannian_lda,
    _verify_ckpt_digest,
    compute_scale_decision,
    detect_compute_profile,
    seed_all,
)
from .stieger import load_stieger_shard, sha256_file, write_json

SCHEMA_MANIFEST = "phase2-eval-v2-detailed-manifest-v1"
SCHEMA_SESSION_SEED = "phase2-eval-v2-session-seed-metrics-v1"
SCHEMA_CONTROLS = "phase2-eval-v2-matched-controls-v1"


def extract_v2_ud_trial_decisions_detailed(
    shard_path: str | Path,
    window_s: float = 2.0,
    end_time_ms: float = 3999.0,
    require_feedback: bool = True,
    allowed_trial_indices: set[int] | None = None,
    bandpass_hz: tuple[float, float] = (8.0, 30.0),
) -> dict[str, Any]:
    """Extract step-matched `sosfilt` UD decisions plus per-trial eligibility & exclusion reasons."""
    from scipy.signal import butter, sosfilt, sosfilt_zi

    sh = load_stieger_shard(shard_path)
    srate = int(sh["srate_hz"])
    w_len = round(float(window_s) * srate)
    sos = butter(4, list(bandpass_hz), btype="bandpass", fs=float(srate), output="sos")
    zi_unit = sosfilt_zi(sos)

    eeg = np.asarray(sh["eeg"], dtype=np.float64)
    tms = np.asarray(sh["times_ms"], dtype=np.float64)
    st = np.asarray(sh["state_id"], dtype=np.int8)
    offs = np.asarray(sh["trial_offsets"], dtype=np.int32)
    tasks = np.asarray(sh["tasknumber"], dtype=np.int16)
    targets = np.asarray(sh["targetnumber"], dtype=np.int16)
    artifact = np.asarray(sh["artifact"], dtype=bool)

    xs, ys, trial_ids, trial_audit = [], [], [], []
    tot_mi, tot_rx, el_mi, el_rx, early_mi, early_rx, art_mi, art_rx = 0, 0, 0, 0, 0, 0, 0, 0

    for tr in range(len(offs) - 1):
        if int(tasks[tr]) != 2 or int(targets[tr]) not in (3, 4):
            continue
        tgt = int(targets[tr])
        lbl = 1 if tgt == 3 else 0
        if allowed_trial_indices is not None and tr not in allowed_trial_indices:
            trial_audit.append({
                "trial_id": tr,
                "targetnumber": tgt,
                "label": lbl,
                "eligible": False,
                "exclusion_reason": "not_in_allowed_trial_ids",
                "window_start_ms": None,
                "window_end_ms": None,
            })
            continue
        if tgt == 3:
            tot_mi += 1
        else:
            tot_rx += 1

        if bool(artifact[tr]):
            if tgt == 3:
                art_mi += 1
            else:
                art_rx += 1
            trial_audit.append({
                "trial_id": tr,
                "targetnumber": tgt,
                "label": lbl,
                "eligible": False,
                "exclusion_reason": "artifact_trial",
                "window_start_ms": None,
                "window_end_ms": None,
            })
            continue

        s, e = int(offs[tr]), int(offs[tr + 1])
        tr_t = tms[s:e]
        tr_st = st[s:e]
        hits = np.where(np.isclose(tr_t, end_time_ms, atol=1e-3))[0]
        if len(hits) == 0:
            if tgt == 3:
                early_mi += 1
            else:
                early_rx += 1
            trial_audit.append({
                "trial_id": tr,
                "targetnumber": tgt,
                "label": lbl,
                "eligible": False,
                "exclusion_reason": "trial_ended_before_endpoint",
                "window_start_ms": None,
                "window_end_ms": None,
            })
            continue

        i_end = int(hits[0])
        i_start = i_end - (w_len - 1)
        w_end_ms = float(tr_t[i_end])
        if i_start < 0:
            if tgt == 3:
                early_mi += 1
            else:
                early_rx += 1
            trial_audit.append({
                "trial_id": tr,
                "targetnumber": tgt,
                "label": lbl,
                "eligible": False,
                "exclusion_reason": "insufficient_window_history",
                "window_start_ms": None,
                "window_end_ms": w_end_ms,
            })
            continue

        w_start_ms = float(tr_t[i_start])
        if require_feedback:
            st_start = int(tr_st[i_start])
            st_end = int(tr_st[i_end])
            if st_start not in FEEDBACK_STATES or st_end not in FEEDBACK_STATES:
                reason = "not_in_feedback_at_window_start" if st_start not in FEEDBACK_STATES else "not_in_feedback_at_window_end"
                if tgt == 3:
                    early_mi += 1
                else:
                    early_rx += 1
                trial_audit.append({
                    "trial_id": tr,
                    "targetnumber": tgt,
                    "label": lbl,
                    "eligible": False,
                    "exclusion_reason": reason,
                    "window_start_ms": w_start_ms,
                    "window_end_ms": w_end_ms,
                })
                continue

        sig_tr = eeg[:, s:e]
        zi = np.einsum("sj,c->scj", zi_unit, sig_tr[:, 0])
        sig_bp, _ = sosfilt(sos, sig_tr, axis=-1, zi=zi)
        xs.append(sig_bp[:, i_start : i_end + 1].astype(np.float32))
        ys.append(lbl)
        trial_ids.append(tr)
        trial_audit.append({
            "trial_id": tr,
            "targetnumber": tgt,
            "label": lbl,
            "eligible": True,
            "exclusion_reason": None,
            "window_start_ms": w_start_ms,
            "window_end_ms": w_end_ms,
        })
        if tgt == 3:
            el_mi += 1
        else:
            el_rx += 1

    n_ch = eeg.shape[0]
    X_out = np.stack(xs, axis=0) if xs else np.empty((0, n_ch, w_len), dtype=np.float32)
    return {
        "session_key": Path(shard_path).stem,
        "subject_id": int(sh["subject_id"]),
        "session_id": int(sh["session_id"]),
        "X": X_out,
        "y": np.asarray(ys, dtype=np.int64),
        "trial_idx": np.asarray(trial_ids, dtype=np.int32),
        "trial_audit": trial_audit,
        "imagery_total": tot_mi,
        "relaxation_total": tot_rx,
        "eligible_imagery": el_mi,
        "eligible_relaxation": el_rx,
        "excluded_early_imagery": early_mi,
        "excluded_early_relaxation": early_rx,
        "excluded_artifact_imagery": art_mi,
        "excluded_artifact_relaxation": art_rx,
        "session_unique_minutes_approx": round(float(eeg.shape[1]) / (float(srate) * 60.0), 3),
    }


def _score_session_probs(y_ev: np.ndarray, probs: np.ndarray) -> tuple[float | None, float | None, str | None]:
    if len(y_ev) == 0:
        return None, None, "no_eligible_eval_trials"
    uniq = set(int(v) for v in np.unique(y_ev).tolist())
    if uniq == {1}:
        return None, None, "single_class_eval_only_mi"
    if uniq == {0}:
        return None, None, "single_class_eval_only_relax"
    if len(uniq) < 2:
        return None, None, "single_class_eval"
    auc_full = float(roc_auc_score(y_ev, probs))
    return auc_full, round(auc_full, 4), None


def _eval_classical_detailed(
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    eval_exts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    clf = _fit_classical_riemannian_lda(X_cal, y_cal)
    out: list[dict[str, Any]] = []
    for ext in eval_exts:
        X_ev = ext["X"]
        y_ev = ext["y"]
        if len(X_ev) == 0:
            probs = np.empty((0,), dtype=np.float64)
        else:
            probs = np.asarray(clf.predict_proba(X_ev.astype(np.float64) * 1e6)[:, 1], dtype=np.float64)
        auc_full, auc_legacy, reason = _score_session_probs(y_ev, probs)
        out.append({
            "session_key": ext["session_key"],
            "probs": probs,
            "auc_full_precision": auc_full,
            "auc_legacy_rounded": auc_legacy,
            "unscorable_reason": reason,
        })
    return out


def _adapt_and_eval_neural_detailed(
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    eval_ea_pairs: list[tuple[str, np.ndarray, np.ndarray]],
    window_samples: int,
    seed: int,
    device: torch.device,
    adapt_updates: int,
    adapt_batch_size: int,
    adapt_lr: float,
    adapt_wd: float,
    arch: dict[str, Any],
    init_ckpt_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Mirror `_adapt_and_eval_neural` exactly while preserving full-precision session probabilities."""
    seed_all(seed)
    model = Phase2EEGNet(
        channels=X_cal.shape[1],
        samples=window_samples,
        f1=int(arch["f1"]),
        depth=int(arch["depth"]),
        f2=int(arch["f2"]),
        dropout=float(arch["dropout"]),
        n_classes=2,
    ).to(device)
    if init_ckpt_path is not None:
        _verify_ckpt_digest(init_ckpt_path, [init_ckpt_path.parent], init_ckpt_path.name)
        ckpt = torch.load(init_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])

    counts = np.maximum(1, np.bincount(y_cal, minlength=2)).astype(np.float64)
    inv_sqrt = 1.0 / np.sqrt(counts)
    weights = torch.tensor(inv_sqrt / inv_sqrt.mean(), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=adapt_lr, weight_decay=adapt_wd)

    rng = np.random.default_rng(seed + 1000)
    model.train()
    n_cal = len(X_cal)
    for _ in range(adapt_updates):
        idx = rng.choice(n_cal, size=min(adapt_batch_size, n_cal), replace=(n_cal < adapt_batch_size))
        xb = torch.from_numpy(X_cal[idx]).to(device)
        yb = torch.from_numpy(y_cal[idx]).to(device)
        opt.zero_grad(set_to_none=True)
        loss = criterion(model(xb), yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        model.constrain_weights()

    model.eval()
    out: list[dict[str, Any]] = []
    with torch.no_grad():
        for sess_key, X_ev, y_ev in eval_ea_pairs:
            if len(X_ev) == 0:
                probs = np.empty((0,), dtype=np.float64)
            else:
                xb = torch.from_numpy(X_ev).to(device)
                probs = torch.softmax(model(xb), dim=1)[:, 1].cpu().numpy().astype(np.float64)
            auc_full, auc_legacy, reason = _score_session_probs(y_ev, probs)
            out.append({
                "session_key": sess_key,
                "probs": probs,
                "auc_full_precision": auc_full,
                "auc_legacy_rounded": auc_legacy,
                "unscorable_reason": reason,
            })
    return out


def reaggregate_session_seed_metrics(session_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Reaggregate `session -> seed -> participant -> equal-participant cohort mean`.

    Preserves both exact full-precision arithmetic and legacy `cmd_eval_v2`
    rounding (`round(sess, 4)` -> unrounded seed mean -> `round(part, 4)` ->
    equal-weighted participant mean).
    """
    by_group: dict[tuple[str, str, str, str | None], list[dict[str, Any]]] = {}
    for row in session_rows:
        gkey = (
            str(row["endpoint"]),
            str(row["diagnostic_regime"]),
            str(row["method"]),
            None if row.get("source_scale") is None else str(row["source_scale"]),
        )
        by_group.setdefault(gkey, []).append(row)

    groups_out: list[dict[str, Any]] = []
    for (endpoint, regime, method, source_scale), grows in sorted(
        by_group.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3] or "")
    ):
        by_sub: dict[int, list[dict[str, Any]]] = {}
        for r in grows:
            by_sub.setdefault(int(r["subject_id"]), []).append(r)

        participant_summaries: list[dict[str, Any]] = []
        cohort_full_vals: list[float] = []
        cohort_legacy_vals: list[float] = []

        for sid in sorted(by_sub):
            srows = by_sub[sid]
            by_seed: dict[int | None, list[dict[str, Any]]] = {}
            for r in srows:
                sd_val = None if r.get("seed") is None else int(r["seed"])
                by_seed.setdefault(sd_val, []).append(r)

            seed_summaries: list[dict[str, Any]] = []
            seed_full_means: list[float] = []
            seed_legacy_means: list[float] = []
            for sd_val in sorted(by_seed, key=lambda v: -1 if v is None else v):
                sd_rows = sorted(by_seed[sd_val], key=lambda x: str(x["eval_session"]))
                valid_full = [float(x["auc_full_precision"]) for x in sd_rows if x["auc_full_precision"] is not None]
                valid_legacy = [float(x["auc_legacy_rounded"]) for x in sd_rows if x["auc_legacy_rounded"] is not None]
                unscorable = [
                    {"session_key": x["eval_session"], "reason": x["unscorable_reason"]}
                    for x in sd_rows
                    if x["auc_full_precision"] is None
                ]
                m_full = float(np.mean(valid_full)) if valid_full else None
                m_legacy = float(np.mean(valid_legacy)) if valid_legacy else None
                if m_full is not None:
                    seed_full_means.append(m_full)
                if m_legacy is not None:
                    seed_legacy_means.append(m_legacy)
                seed_summaries.append({
                    "seed": sd_val,
                    "n_sessions_total": len(sd_rows),
                    "n_sessions_scored": len(valid_full),
                    "unscorable_sessions": unscorable,
                    "mean_auc_full_precision": m_full,
                    "mean_auc_legacy_rounded": round(m_legacy, 4) if m_legacy is not None else None,
                })

            p_full = float(np.mean(seed_full_means)) if seed_full_means else None
            p_legacy = round(float(np.mean(seed_legacy_means)), 4) if seed_legacy_means else None
            if p_full is not None:
                cohort_full_vals.append(p_full)
            if p_legacy is not None:
                cohort_legacy_vals.append(p_legacy)
            participant_summaries.append({
                "subject_id": sid,
                "status": "scored" if p_full is not None else "unscorable",
                "unscorable_reasons": sorted(
                    {str(u["reason"]) for sd in seed_summaries for u in sd["unscorable_sessions"] if u.get("reason")}
                ),
                "n_seeds": len(seed_summaries),
                "n_seeds_scored": len(seed_full_means),
                "mean_auc_full_precision": p_full,
                "mean_auc_legacy_rounded": p_legacy,
                "seeds": seed_summaries,
            })

        groups_out.append({
            "endpoint": endpoint,
            "diagnostic_regime": regime,
            "method": method,
            "source_scale": source_scale,
            "n_participants_total": len(participant_summaries),
            "n_participants_scored": len(cohort_full_vals),
            "cohort_mean_auc_full_precision": float(np.mean(cohort_full_vals)) if cohort_full_vals else None,
            "cohort_mean_auc_legacy_rounded": round(float(np.mean(cohort_legacy_vals)), 4) if cohort_legacy_vals else None,
            "participants": participant_summaries,
        })

    return {"schema_version": SCHEMA_SESSION_SEED, "groups": groups_out}


def inspect_1s_precue_neural_compatibility(
    ckpts_by_scale: dict[str, dict[int, Path]],
    arch: dict[str, Any],
    srate_hz: int = 100,
    target_window_s: float = 1.0,
) -> dict[str, Any]:
    """Inspect whether frozen 2.0 s checkpoints are input/head-compatible with clean 1.0 s pre-cue windows."""
    target_samples = round(float(target_window_s) * int(srate_hz))
    required_flat_features = int(arch["f2"]) * (target_samples // 4 // 8)
    required_head_shape = [int(arch["n_classes"]), required_flat_features]

    per_checkpoint: list[dict[str, Any]] = []
    all_compatible = True
    for scale in sorted(ckpts_by_scale):
        for seed in sorted(ckpts_by_scale[scale]):
            ckpt_p = Path(ckpts_by_scale[scale][seed])
            ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            w = ckpt["model_state"]["backbone.classifier.weight"]
            actual_head_shape = [int(d) for d in w.shape]
            actual_window_s = float(ckpt.get("window_s", 2.0)) if ckpt.get("window_s") is not None else None
            compat = (actual_head_shape == required_head_shape) and (actual_window_s == float(target_window_s))
            if not compat:
                all_compatible = False
            per_checkpoint.append({
                "scale": scale,
                "seed": int(seed),
                "checkpoint_path": str(ckpt_p),
                "checkpoint_sha256": sha256_file(ckpt_p),
                "ckpt_window_s": actual_window_s,
                "actual_classifier_weight_shape": actual_head_shape,
                "required_classifier_weight_shape_for_1s": required_head_shape,
                "compatible": compat,
            })

    if not per_checkpoint:
        all_compatible = False

    exact_mismatch = (
        None
        if all_compatible
        else (
            f"Frozen checkpoints were trained on window_s={per_checkpoint[0]['ckpt_window_s']}s (200 samples at "
            f"{srate_hz} Hz) with backbone.classifier.weight shape {per_checkpoint[0]['actual_classifier_weight_shape']}, "
            f"whereas 1.0 s ({target_samples} samples) yields {required_flat_features} flattened features "
            f"(required classifier weight shape {required_head_shape})."
        )
    )
    return {
        "control_name": "precue_m1ms_clean_1s_neural",
        "window_s": float(target_window_s),
        "window_samples": target_samples,
        "required_classifier_weight_shape": required_head_shape,
        "compatible": all_compatible,
        "status": "supported" if all_compatible else "unexecuted_incompatible",
        "exact_mismatch": exact_mismatch,
        "policy_note": (
            "Explicitly unexecuted because clean 1.0 s pre-cue neural control is incompatible with frozen "
            "2.0 s checkpoints; did not pad, resize, reinitialize classifier heads, alter architecture, or substitute "
            "the contaminated legacy 2.0 s pre-cue window."
        ),
        "per_checkpoint": per_checkpoint,
    }


def _append_trial_rows(
    sink: list[dict[str, Any]],
    subject_id: int,
    cal_session_key: str,
    eval_session_key: str | None,
    role: str,
    method: str,
    source_scale: str | None,
    seed: int | None,
    endpoint: str,
    diagnostic_regime: str,
    window_s: float,
    end_time_ms: float,
    trial_audit: list[dict[str, Any]],
    probs: np.ndarray | None,
) -> None:
    prob_idx = 0
    for item in trial_audit:
        p_val: float | None = None
        if item["eligible"] and probs is not None:
            p_val = float(probs[prob_idx])
            prob_idx += 1
        sink.append({
            "subject_id": subject_id,
            "calibration_session": cal_session_key,
            "eval_session": eval_session_key,
            "role": role,
            "method": method,
            "source_scale": source_scale,
            "seed": seed,
            "endpoint": endpoint,
            "diagnostic_regime": diagnostic_regime,
            "window_s": float(window_s),
            "end_time_ms": float(end_time_ms),
            "trial_id": int(item["trial_id"]),
            "targetnumber": int(item["targetnumber"]),
            "label": int(item["label"]),
            "probability": p_val,
            "eligible": bool(item["eligible"]),
            "exclusion_reason": item["exclusion_reason"],
        })
    if probs is not None and prob_idx != len(probs):
        raise RuntimeError(f"Probability/trial count mismatch for {eval_session_key}: {prob_idx} != {len(probs)}")


def _fmt_auc(val: float | None, decimals: int = 4) -> str:
    return "n/a" if val is None else f"{float(val):.{decimals}f}"


def _calibration_unscorable_reason(y_cal: np.ndarray) -> str | None:
    if len(y_cal) == 0:
        return "no_eligible_calibration_trials"
    uniq = set(int(v) for v in np.unique(y_cal).tolist())
    if len(uniq) >= 2:
        return None
    if uniq == {1}:
        return "single_class_calibration_only_mi"
    if uniq == {0}:
        return "single_class_calibration_only_relax"
    return "single_class_calibration"


def validate_and_hash_eval_shards(
    sess_by_sub: dict[int, list[dict[str, Any]]],
    shard_dir: Path,
    test_subjects: set[int],
) -> dict[str, dict[str, Any]]:
    """Verify actual NPZ shard metadata against manifest & reserved test list before any fitting."""
    shard_hashes: dict[str, dict[str, Any]] = {}
    for sid in sorted(sess_by_sub):
        for r in sess_by_sub[sid]:
            key = str(r["session_key"])
            sp = shard_dir / f"{key}.npz"
            if not sp.is_file():
                raise FileNotFoundError(f"Missing evaluation dev shard: {sp}")
            with np.load(sp, allow_pickle=False) as sh:
                if "subject_id" not in sh or "session_id" not in sh:
                    raise ValueError(f"Shard {sp} missing subject_id/session_id metadata.")
                actual_sid = int(sh["subject_id"])
                actual_sess = int(sh["session_id"])
            if actual_sid in test_subjects:
                raise PermissionError(
                    f"Shard {sp.name} contains reserved test_subjects metadata (subject_id={actual_sid})."
                )
            if actual_sid != int(r["subject_id"]) or actual_sess != int(r["session_id"]):
                raise ValueError(
                    f"Shard {sp.name} metadata mismatch: expected subject_id={r['subject_id']}, "
                    f"session_id={r['session_id']}; got subject_id={actual_sid}, session_id={actual_sess}."
                )
            shard_hashes[key] = {
                "filename": sp.name,
                "subject_id": actual_sid,
                "session_id": actual_sess,
                "bytes": int(sp.stat().st_size),
                "sha256": sha256_file(sp),
            }
    return shard_hashes


def _write_eval_v2_summary_md(
    out_dir: Path,
    participant_rows: list[dict[str, Any]],
    scales: list[str],
    scale_decision: dict[str, Any] | None,
) -> None:
    lines = [
        "# Phase 2 v2 Cued Cross-Day UD Evaluation",
        "",
        "| Participant | Calib Sess (MI/Relax) | Eval Sess Scored | Classical LDA | Scratch EEGNet | "
        + " | ".join(f"Pretrained {s}" for s in scales)
        + " |",
        "|---|---|---:|---:|---:|" + "|".join("---:" for _ in scales) + "|",
    ]
    for r in participant_rows:
        sc_vals = " | ".join(_fmt_auc(r.get(f"pretrained_{sc}")) for sc in scales)
        lines.append(
            f"| `S{r['subject_id']}` | `{r['calibration_session']}` ({r['calibration_mi_relax']}) | "
            f"{r['n_eval_sessions_scored']}/{r['n_eval_sessions_total']} | "
            f"{_fmt_auc(r.get('classical_riemannian_lda'))} | {_fmt_auc(r.get('scratch_eegnet'))} | {sc_vals} |"
        )
    if scale_decision:
        lines.extend([
            "",
            f"- **Stronger baseline:** `{scale_decision['stronger_baseline']}` ({_fmt_auc(scale_decision['stronger_baseline_mean_auc'])})",
            f"- **Candidate `{scale_decision['candidate_method']}`:** {_fmt_auc(scale_decision['candidate_mean_auc'])} "
            f"(gain `{scale_decision['mean_auc_gain_vs_stronger_baseline']:+.4f}`, improved `{scale_decision['n_positive_paired']}/{scale_decision['n_participants']}`)",
            f"- **Decision (`>= +0.02` AND `>= 5/8`):** `{'ADVANCE TO 44 SUBJECTS' if scale_decision['advance_to_scale_100pct_44_subjects'] else 'STOP AT 13 SUBJECTS'}`",
        ])
    (out_dir / "eval_v2_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _write_detailed_eval_summary_md(
    out_dir: Path,
    reagg: dict[str, Any],
    controls_payload: dict[str, Any],
    compat_1s: dict[str, Any],
    n_trial_rows: int,
) -> None:
    lines = [
        "# Phase 2 v2 Detailed Evaluation Records & Matched Diagnostics",
        "",
        f"- **Exported trial-level rows (`trial_records.jsonl.gz`):** `{n_trial_rows}`",
        f"- **Clean 1.0 s pre-cue neural control (`{compat_1s['control_name']}`):** `{compat_1s['status']}` (`compatible={compat_1s['compatible']}`)",
        "",
        "## Reaggregated Endpoint Summary (Equal Participant Weights)",
        "",
        "| Endpoint | Diagnostic Regime | Method | Scale | Scored Subj | Full-Precision Mean AUC | Legacy Rounded Mean AUC |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for g in reagg["groups"]:
        c_full = _fmt_auc(g["cohort_mean_auc_full_precision"], 6)
        c_leg = _fmt_auc(g["cohort_mean_auc_legacy_rounded"], 4)
        lines.append(
            f"| `{g['endpoint']}` | `{g['diagnostic_regime']}` | `{g['method']}` | `{g['source_scale'] or '-'}` | "
            f"{g['n_participants_scored']}/{g['n_participants_total']} | {c_full} | {c_leg} |"
        )
    if controls_payload.get("common_id_vs_full_1s_classical"):
        s = controls_payload["common_id_vs_full_1s_classical"]["cohort_summary"]
        lines.extend([
            "",
            "## Classical +2999 ms (1.0 s) Full-Eligible vs. Common-Trial-ID Sensitivity",
            "",
            f"- **Frozen primary +3999 ms (2.0 s) mean AUC:** `{_fmt_auc(s['primary_2s_mean_auc'])}`",
            f"- **Common-ID +3999 ms (2.0 s, explicit intersection) mean AUC:** `{_fmt_auc(s['common_id_2s_mean_auc'])}`",
            f"- **Full-eligible +2999 ms (1.0 s) mean AUC:** `{_fmt_auc(s['full_eligible_1s_mean_auc'])}` (eval eligible `{s['eval_full_1s_total']}`: MI `{s['eval_full_1s_mi']}`, Relax `{s['eval_full_1s_relax']}`)",
            f"- **Common-ID +2999 ms (1.0 s) mean AUC:** `{_fmt_auc(s['common_id_1s_mean_auc'])}` (eval eligible `{s['eval_common_id_total']}`: MI `{s['eval_common_id_mi']}`, Relax `{s['eval_common_id_relax']}`; primary 2s missing from 1s `{s['eval_primary_missing_from_1s_total']}`)",
            f"- **Matched-session Common-ID 1s vs. 2s:** `1s={_fmt_auc(s['common_id_1s_matched_2s_mean_auc'])}` vs. `2s={_fmt_auc(s['common_id_2s_matched_1s_mean_auc'])}`",
            f"- **Matched-session Full 1s vs. Common-ID 1s:** `full={_fmt_auc(s['full_1s_on_matched_mean_auc'])}` vs. `common={_fmt_auc(s['common_id_1s_on_matched_mean_auc'])}`",
        ])
    lines.extend(["", "## Compatibility Guard", "", f"- {compat_1s['exact_mismatch'] or 'Compatible.'}", f"- {compat_1s['policy_note']}", ""])
    (out_dir / "detailed_eval_summary.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def run_eval_records(args: argparse.Namespace) -> int:
    """Execute v2 evaluation with opt-in detailed records, common-ID 1s sensitivity, and visible-cue neural diagnostics."""
    cfg_path = Path(args.config)
    split_path = Path(args.split_config)
    man_path = Path(args.manifest)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    split_cfg = json.loads(split_path.read_text(encoding="utf-8"))
    manifest = json.loads(man_path.read_text(encoding="utf-8"))

    # Unconditional reserved test exclusion guard BEFORE accessing shards or checkpoints
    eval_subjects = sorted(int(s) for s in (args.subjects or split_cfg["dev_subjects"]))
    test_set = {int(s) for s in split_cfg["test_subjects"]}
    if set(eval_subjects) & test_set:
        raise PermissionError("Refusing to evaluate reserved test_subjects during development.")
    if not args.allow_custom_subjects and set(eval_subjects) != set(int(s) for s in split_cfg["dev_subjects"]):
        raise ValueError("Development comparison must include all 8 dev_subjects unless --allow-custom-subjects.")

    profile = detect_compute_profile(args.device, None, cfg)
    device = profile["device"]
    prep = cfg["preprocessing"]
    pre = cfg["source_pretraining"]
    tgt_cfg = cfg["target_calibration_and_comparison"]
    rule = cfg["aggregation_and_scale_rule"]["advance_13_to_44_rule"]
    seeds = [int(s) for s in pre["seeds"]]
    scales = list(args.scales or pre["pilot_scales"])
    shard_dir = Path(args.shard_dir)
    ckpt_root = Path(args.ckpt_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_name = args.ckpt_filename
    ckpts_by_scale: dict[str, dict[int, Path]] = {}
    ckpt_sha256s: dict[str, dict[str, str]] = {}
    for sc in scales:
        ckpts_by_scale[sc] = {}
        ckpt_sha256s[sc] = {}
        for sd in seeds:
            jid = f"v2_{sc}_seed{sd}_w{float(prep['primary_window_s']):.1f}s"
            p = ckpt_root / jid / ckpt_name
            if not p.is_file():
                raise FileNotFoundError(f"Missing fixed source checkpoint for {sc} seed {sd}: {p}")
            ckpt_sha256s[sc][str(sd)] = _verify_ckpt_digest(p, [p.parent], ckpt_name)
            ckpts_by_scale[sc][sd] = p

    sess_by_sub: dict[int, list[dict[str, Any]]] = {}
    for row in manifest["sessions"]:
        sid = int(row["subject_id"])
        if sid in eval_subjects:
            sess_by_sub.setdefault(sid, []).append(row)
    for sid in eval_subjects:
        if sid not in sess_by_sub:
            raise FileNotFoundError(f"No sessions found in manifest for subject S{sid}.")
        sess_by_sub[sid].sort(key=lambda r: int(r["session_id"]))
    eval_shards_sha256 = validate_and_hash_eval_shards(sess_by_sub, shard_dir, test_set)

    adapt_u = int(args.adapt_updates if args.adapt_updates is not None else tgt_cfg["adapt_updates"])
    adapt_bs = int(tgt_cfg["adapt_batch_size"])
    adapt_lr = float(tgt_cfg["adapt_lr"])
    adapt_wd = float(tgt_cfg["adapt_weight_decay"])

    export_detailed = bool(args.export_detailed)
    include_common_1s = bool(args.include_common_id_1s)
    include_vis_neural = bool(args.include_visible_cue_neural)
    need_extra_artifacts = export_detailed or include_common_1s or include_vis_neural

    participant_rows: list[dict[str, Any]] = []
    control_rows: list[dict[str, Any]] = []
    session_audit_rows: list[dict[str, Any]] = []
    detailed_session_rows: list[dict[str, Any]] = []
    trial_rows: list[dict[str, Any]] = []
    calibration_metadata: list[dict[str, Any]] = []
    common_1s_participants: list[dict[str, Any]] = []
    common_1s_sessions: list[dict[str, Any]] = []
    visible_cue_neural_status: list[dict[str, Any]] = []

    for sid in eval_subjects:
        ordered_paths = [shard_dir / f"{r['session_key']}.npz" for r in sess_by_sub[sid]]
        extracted = [
            extract_v2_ud_trial_decisions_detailed(p, window_s=2.0, end_time_ms=3999.0, require_feedback=True)
            for p in ordered_paths
        ]

        cal_idx = next((idx for idx, ext in enumerate(extracted) if len(np.unique(ext["y"])) == 2), None)
        if cal_idx is None:
            raise ValueError(f"Participant S{sid} has no eligible calibration session with both classes.")

        cal_ext = extracted[cal_idx]
        cal_key = cal_ext["session_key"]
        cal_mat = fit_alignment(cal_ext["X"])
        X_cal_ea = apply_alignment(cal_ext["X"], cal_mat)
        y_cal = cal_ext["y"]
        later_exts = extracted[cal_idx + 1 :]
        if not later_exts:
            raise ValueError(f"Participant S{sid} has no evaluation sessions after calibration {cal_key}.")
        eval_ea_pairs = [(ext["session_key"], apply_alignment(ext["X"], cal_mat), ext["y"]) for ext in later_exts]

        calibration_metadata.append({
            "subject_id": sid,
            "calibration_session": cal_key,
            "full_session_span_minutes_approx": cal_ext["session_unique_minutes_approx"],
            "calibration_trials_eligible": int(len(y_cal)),
            "calibration_eligible_imagery": cal_ext["eligible_imagery"],
            "calibration_eligible_relaxation": cal_ext["eligible_relaxation"],
            "calibration_total_imagery": cal_ext["imagery_total"],
            "calibration_total_relaxation": cal_ext["relaxation_total"],
            "calibration_early_excluded_imagery": cal_ext["excluded_early_imagery"],
            "calibration_early_excluded_relaxation": cal_ext["excluded_early_relaxation"],
            "calibration_artifact_excluded_imagery": cal_ext["excluded_artifact_imagery"],
            "calibration_artifact_excluded_relaxation": cal_ext["excluded_artifact_relaxation"],
        })

        if export_detailed:
            _append_trial_rows(
                trial_rows, sid, cal_key, None, "calibration", "calibration_cohort", None, None,
                "primary_3999ms_2s", "primary_cued", 2.0, 3999.0, cal_ext["trial_audit"], None,
            )

        # Primary Classical LDA
        cls_details = _eval_classical_detailed(cal_ext["X"], y_cal, later_exts)
        single_class_sessions = [d["session_key"] for d, ext in zip(cls_details, later_exts) if len(np.unique(ext["y"])) < 2]
        for ext, d in zip(later_exts, cls_details):
            session_audit_rows.append({
                "subject_id": sid,
                "session_key": ext["session_key"],
                "role": "eval",
                "imagery_total": ext["imagery_total"],
                "relaxation_total": ext["relaxation_total"],
                "eligible_imagery": ext["eligible_imagery"],
                "eligible_relaxation": ext["eligible_relaxation"],
                "excluded_early_imagery": ext["excluded_early_imagery"],
                "excluded_early_relaxation": ext["excluded_early_relaxation"],
                "classical_auc": d["auc_legacy_rounded"],
            })
            if need_extra_artifacts:
                detailed_session_rows.append({
                    "subject_id": sid,
                    "calibration_session": cal_key,
                    "eval_session": ext["session_key"],
                    "method": "classical_riemannian_lda",
                    "source_scale": None,
                    "seed": None,
                    "endpoint": "primary_3999ms_2s",
                    "diagnostic_regime": "primary_cued",
                    "n_eligible_imagery": ext["eligible_imagery"],
                    "n_eligible_relaxation": ext["eligible_relaxation"],
                    "auc_full_precision": d["auc_full_precision"],
                    "auc_legacy_rounded": d["auc_legacy_rounded"],
                    "unscorable_reason": d["unscorable_reason"],
                })
            if export_detailed:
                _append_trial_rows(
                    trial_rows, sid, cal_key, ext["session_key"], "eval", "classical_riemannian_lda",
                    None, None, "primary_3999ms_2s", "primary_cued", 2.0, 3999.0, ext["trial_audit"], d["probs"],
                )

        session_audit_rows.append({
            "subject_id": sid,
            "session_key": cal_key,
            "role": "calibration",
            "imagery_total": cal_ext["imagery_total"],
            "relaxation_total": cal_ext["relaxation_total"],
            "eligible_imagery": cal_ext["eligible_imagery"],
            "eligible_relaxation": cal_ext["eligible_relaxation"],
            "excluded_early_imagery": cal_ext["excluded_early_imagery"],
            "excluded_early_relaxation": cal_ext["excluded_early_relaxation"],
            "classical_auc": None,
        })

        valid_cls = [d["auc_legacy_rounded"] for d in cls_details if d["auc_legacy_rounded"] is not None]
        cls_mean = round(float(np.mean(valid_cls)), 4) if valid_cls else None

        # Primary Scratch EEGNet (seeds 0, 1, 2)
        scr_seed_means = []
        for sd in seeds:
            sd_det = _adapt_and_eval_neural_detailed(
                X_cal_ea, y_cal, eval_ea_pairs, round(2.0 * 100), sd, device,
                adapt_u, adapt_bs, adapt_lr, adapt_wd, pre["architecture"], None,
            )
            vals = [d["auc_legacy_rounded"] for d in sd_det if d["auc_legacy_rounded"] is not None]
            if vals:
                scr_seed_means.append(float(np.mean(vals)))
            for ext, d in zip(later_exts, sd_det):
                if need_extra_artifacts:
                    detailed_session_rows.append({
                        "subject_id": sid,
                        "calibration_session": cal_key,
                        "eval_session": ext["session_key"],
                        "method": "scratch_eegnet",
                        "source_scale": None,
                        "seed": sd,
                        "endpoint": "primary_3999ms_2s",
                        "diagnostic_regime": "primary_cued",
                        "n_eligible_imagery": ext["eligible_imagery"],
                        "n_eligible_relaxation": ext["eligible_relaxation"],
                        "auc_full_precision": d["auc_full_precision"],
                        "auc_legacy_rounded": d["auc_legacy_rounded"],
                        "unscorable_reason": d["unscorable_reason"],
                    })
                if export_detailed:
                    _append_trial_rows(
                        trial_rows, sid, cal_key, ext["session_key"], "eval", "scratch_eegnet",
                        None, sd, "primary_3999ms_2s", "primary_cued", 2.0, 3999.0, ext["trial_audit"], d["probs"],
                    )
        scr_mean = round(float(np.mean(scr_seed_means)), 4) if scr_seed_means else None

        row_p: dict[str, Any] = {
            "subject_id": sid,
            "calibration_session": cal_key,
            "calibration_minutes_approx": cal_ext["session_unique_minutes_approx"],
            "calibration_trials_eligible": int(len(y_cal)),
            "calibration_mi_relax": f"{cal_ext['eligible_imagery']}/{cal_ext['eligible_relaxation']}",
            "n_eval_sessions_total": len(later_exts),
            "n_eval_sessions_scored": len(valid_cls),
            "single_class_or_missing_sessions": single_class_sessions,
            "classical_riemannian_lda": cls_mean,
            "scratch_eegnet": scr_mean,
        }

        # Primary Pretrained EEGNet (scales x seeds)
        for sc in scales:
            pre_seed_means = []
            for sd in seeds:
                sd_det = _adapt_and_eval_neural_detailed(
                    X_cal_ea, y_cal, eval_ea_pairs, round(2.0 * 100), sd, device,
                    adapt_u, adapt_bs, adapt_lr, adapt_wd, pre["architecture"], ckpts_by_scale[sc][sd],
                )
                vals = [d["auc_legacy_rounded"] for d in sd_det if d["auc_legacy_rounded"] is not None]
                if vals:
                    pre_seed_means.append(float(np.mean(vals)))
                for ext, d in zip(later_exts, sd_det):
                    if need_extra_artifacts:
                        detailed_session_rows.append({
                            "subject_id": sid,
                            "calibration_session": cal_key,
                            "eval_session": ext["session_key"],
                            "method": "pretrained_eegnet",
                            "source_scale": sc,
                            "seed": sd,
                            "endpoint": "primary_3999ms_2s",
                            "diagnostic_regime": "primary_cued",
                            "n_eligible_imagery": ext["eligible_imagery"],
                            "n_eligible_relaxation": ext["eligible_relaxation"],
                            "auc_full_precision": d["auc_full_precision"],
                            "auc_legacy_rounded": d["auc_legacy_rounded"],
                            "unscorable_reason": d["unscorable_reason"],
                        })
                    if export_detailed:
                        _append_trial_rows(
                            trial_rows, sid, cal_key, ext["session_key"], "eval", "pretrained_eegnet",
                            sc, sd, "primary_3999ms_2s", "primary_cued", 2.0, 3999.0, ext["trial_audit"], d["probs"],
                        )
            row_p[f"pretrained_{sc}"] = round(float(np.mean(pre_seed_means)), 4) if pre_seed_means else None
        participant_rows.append(row_p)

        # Classical controls & sensitivity (exact legacy set + optional common-ID 1s & detailed exports)
        ctrl_entry: dict[str, Any] = {"subject_id": sid}
        eligible_id_sets = [set(ext["trial_idx"].tolist()) for ext in extracted]
        full_1s_exts: list[dict[str, Any]] | None = None
        vis_cue_exts: list[dict[str, Any]] | None = None

        for cname, w_s, t_end_ms, req_fb, use_same_ids in (
            ("sens_2999ms_1s", 1.0, 2999.0, True, False),
            ("precue_m1ms_clean_1s", 1.0, -1.0, False, True),
            ("precue_m1ms_legacy_endpoint_only_2s", 2.0, -1.0, False, True),
            ("visible_cue_p1999ms_2s", 2.0, 1999.0, False, True),
        ):
            c_exts = [
                extract_v2_ud_trial_decisions_detailed(
                    p,
                    window_s=w_s,
                    end_time_ms=t_end_ms,
                    require_feedback=req_fb,
                    allowed_trial_indices=(eligible_id_sets[idx] if use_same_ids else None),
                )
                for idx, p in enumerate(ordered_paths)
            ]
            if cname == "sens_2999ms_1s":
                full_1s_exts = c_exts
            elif cname == "visible_cue_p1999ms_2s":
                vis_cue_exts = c_exts

            c_cal = c_exts[cal_idx]
            c_later = c_exts[cal_idx + 1 :]
            c_cal_reason = _calibration_unscorable_reason(c_cal["y"])
            if c_cal_reason is not None:
                ctrl_entry[cname] = None
                c_det = [
                    {
                        "session_key": c_ext["session_key"],
                        "probs": None,
                        "auc_full_precision": None,
                        "auc_legacy_rounded": None,
                        "unscorable_reason": c_cal_reason,
                    }
                    for c_ext in c_later
                ]
            else:
                c_det = _eval_classical_detailed(c_cal["X"], c_cal["y"], c_later)
                c_aucs = [d["auc_full_precision"] for d in c_det if d["auc_full_precision"] is not None]
                ctrl_entry[cname] = round(float(np.mean(c_aucs)), 4) if c_aucs else None

            if need_extra_artifacts:
                regime_c = "classical_sensitivity" if cname == "sens_2999ms_1s" else "classical_control"
                for c_ext, d in zip(c_later, c_det):
                    detailed_session_rows.append({
                        "subject_id": sid,
                        "calibration_session": cal_key,
                        "eval_session": c_ext["session_key"],
                        "method": "classical_riemannian_lda",
                        "source_scale": None,
                        "seed": None,
                        "endpoint": cname,
                        "diagnostic_regime": regime_c,
                        "n_eligible_imagery": c_ext["eligible_imagery"],
                        "n_eligible_relaxation": c_ext["eligible_relaxation"],
                        "auc_full_precision": d["auc_full_precision"],
                        "auc_legacy_rounded": d["auc_legacy_rounded"],
                        "unscorable_reason": d["unscorable_reason"],
                    })
                if export_detailed:
                    _append_trial_rows(
                        trial_rows, sid, cal_key, None, "calibration", "calibration_cohort", None, None,
                        cname, regime_c, w_s, t_end_ms, c_cal["trial_audit"], None,
                    )
                    for c_ext, d in zip(c_later, c_det):
                        _append_trial_rows(
                            trial_rows, sid, cal_key, c_ext["session_key"], "eval", "classical_riemannian_lda",
                            None, None, cname, regime_c, w_s, t_end_ms, c_ext["trial_audit"], d["probs"],
                        )
        control_rows.append(ctrl_entry)

        # Opt-in: Truly matched Common-trial-ID comparison (BOTH 1s and 2s fitted & scored on explicit intersection)
        if include_common_1s and full_1s_exts is not None:
            common_id_sets = [
                eligible_id_sets[idx] & set(full_1s_exts[idx]["trial_idx"].tolist())
                for idx in range(len(ordered_paths))
            ]
            cid_1s_exts = [
                extract_v2_ud_trial_decisions_detailed(
                    p,
                    window_s=1.0,
                    end_time_ms=2999.0,
                    require_feedback=True,
                    allowed_trial_indices=common_id_sets[idx],
                )
                for idx, p in enumerate(ordered_paths)
            ]
            cid_2s_exts = [
                extract_v2_ud_trial_decisions_detailed(
                    p,
                    window_s=2.0,
                    end_time_ms=3999.0,
                    require_feedback=True,
                    allowed_trial_indices=common_id_sets[idx],
                )
                for idx, p in enumerate(ordered_paths)
            ]
            for idx_s in range(len(ordered_paths)):
                ids_1 = set(cid_1s_exts[idx_s]["trial_idx"].tolist())
                ids_2 = set(cid_2s_exts[idx_s]["trial_idx"].tolist())
                if ids_1 != common_id_sets[idx_s] or ids_2 != common_id_sets[idx_s]:
                    raise RuntimeError(f"Common-ID intersection mismatch in {ordered_paths[idx_s].name}")

            cid_1s_cal = cid_1s_exts[cal_idx]
            cid_2s_cal = cid_2s_exts[cal_idx]
            full_cal = full_1s_exts[cal_idx]
            cid_1s_later = cid_1s_exts[cal_idx + 1 :]
            cid_2s_later = cid_2s_exts[cal_idx + 1 :]
            full_later = full_1s_exts[cal_idx + 1 :]

            cid_cal_reason = _calibration_unscorable_reason(cid_1s_cal["y"])
            if cid_cal_reason is None:
                cid_1s_det = _eval_classical_detailed(cid_1s_cal["X"], cid_1s_cal["y"], cid_1s_later)
                cid_2s_det = _eval_classical_detailed(cid_2s_cal["X"], cid_2s_cal["y"], cid_2s_later)
            else:
                cid_1s_det = [
                    {
                        "session_key": e["session_key"],
                        "probs": None,
                        "auc_full_precision": None,
                        "auc_legacy_rounded": None,
                        "unscorable_reason": cid_cal_reason,
                    }
                    for e in cid_1s_later
                ]
                cid_2s_det = [
                    {
                        "session_key": e["session_key"],
                        "probs": None,
                        "auc_full_precision": None,
                        "auc_legacy_rounded": None,
                        "unscorable_reason": cid_cal_reason,
                    }
                    for e in cid_2s_later
                ]

            cal_missing_from_1s = len(eligible_id_sets[cal_idx] - common_id_sets[cal_idx])
            common_1s_sessions.append({
                "subject_id": sid,
                "session_key": cal_key,
                "role": "calibration",
                "primary_2s_mi": cal_ext["eligible_imagery"],
                "primary_2s_relax": cal_ext["eligible_relaxation"],
                "primary_2s_total": int(len(cal_ext["y"])),
                "primary_2s_missing_from_1s": int(cal_missing_from_1s),
                "full_1s_mi": full_cal["eligible_imagery"],
                "full_1s_relax": full_cal["eligible_relaxation"],
                "full_1s_total": int(len(full_cal["y"])),
                "common_id_mi": cid_1s_cal["eligible_imagery"],
                "common_id_relax": cid_1s_cal["eligible_relaxation"],
                "common_id_1s_total": int(len(cid_1s_cal["y"])),
                "common_id_2s_total": int(len(cid_2s_cal["y"])),
                "full_1s_classical_auc": None,
                "common_id_1s_classical_auc": None,
                "common_id_2s_classical_auc": None,
            })

            matched_1s_2s_pairs: list[tuple[str, float, float]] = []
            matched_full_common_pairs: list[tuple[str, float, float]] = []
            sessions_full_only: list[str] = []
            sessions_common_1s_only: list[str] = []
            sessions_common_2s_only: list[str] = []
            eval_missing_from_1s_total = 0

            for idx_s, (p_ext, f_ext, c1_ext, c2_ext, d1, d2) in enumerate(
                zip(later_exts, full_later, cid_1s_later, cid_2s_later, cid_1s_det, cid_2s_det)
            ):
                sess_idx_global = cal_idx + 1 + idx_s
                miss_cnt = len(eligible_id_sets[sess_idx_global] - common_id_sets[sess_idx_global])
                eval_missing_from_1s_total += int(miss_cnt)
                f_auc = next(
                    (
                        r["auc_full_precision"]
                        for r in detailed_session_rows
                        if r["subject_id"] == sid
                        and r["eval_session"] == f_ext["session_key"]
                        and r["endpoint"] == "sens_2999ms_1s"
                        and r["method"] == "classical_riemannian_lda"
                    ),
                    None,
                )
                a1 = d1["auc_full_precision"]
                a2 = d2["auc_full_precision"]
                if a1 is not None and a2 is not None:
                    matched_1s_2s_pairs.append((c1_ext["session_key"], float(a1), float(a2)))
                elif a1 is not None:
                    sessions_common_1s_only.append(c1_ext["session_key"])
                elif a2 is not None:
                    sessions_common_2s_only.append(c1_ext["session_key"])

                if f_auc is not None and a1 is not None:
                    matched_full_common_pairs.append((c1_ext["session_key"], float(f_auc), float(a1)))
                elif f_auc is not None:
                    sessions_full_only.append(c1_ext["session_key"])
                elif a1 is not None and f_auc is None:
                    sessions_common_1s_only.append(c1_ext["session_key"])

                common_1s_sessions.append({
                    "subject_id": sid,
                    "session_key": c1_ext["session_key"],
                    "role": "eval",
                    "primary_2s_mi": p_ext["eligible_imagery"],
                    "primary_2s_relax": p_ext["eligible_relaxation"],
                    "primary_2s_total": int(len(p_ext["y"])),
                    "primary_2s_missing_from_1s": int(miss_cnt),
                    "full_1s_mi": f_ext["eligible_imagery"],
                    "full_1s_relax": f_ext["eligible_relaxation"],
                    "full_1s_total": int(len(f_ext["y"])),
                    "common_id_mi": c1_ext["eligible_imagery"],
                    "common_id_relax": c1_ext["eligible_relaxation"],
                    "common_id_1s_total": int(len(c1_ext["y"])),
                    "common_id_2s_total": int(len(c2_ext["y"])),
                    "full_1s_classical_auc": f_auc,
                    "common_id_1s_classical_auc": a1,
                    "common_id_2s_classical_auc": a2,
                })

                for ep_name, c_ext, d_obj, win_s, end_ms in (
                    ("sens_2999ms_1s_common_id", c1_ext, d1, 1.0, 2999.0),
                    ("common_id_3999ms_2s", c2_ext, d2, 2.0, 3999.0),
                ):
                    detailed_session_rows.append({
                        "subject_id": sid,
                        "calibration_session": cal_key,
                        "eval_session": c_ext["session_key"],
                        "method": "classical_riemannian_lda",
                        "source_scale": None,
                        "seed": None,
                        "endpoint": ep_name,
                        "diagnostic_regime": "classical_sensitivity_common_id",
                        "n_eligible_imagery": c_ext["eligible_imagery"],
                        "n_eligible_relaxation": c_ext["eligible_relaxation"],
                        "auc_full_precision": d_obj["auc_full_precision"],
                        "auc_legacy_rounded": d_obj["auc_legacy_rounded"],
                        "unscorable_reason": d_obj["unscorable_reason"],
                    })
                    if export_detailed:
                        _append_trial_rows(
                            trial_rows, sid, cal_key, c_ext["session_key"], "eval", "classical_riemannian_lda",
                            None, None, ep_name, "classical_sensitivity_common_id",
                            win_s, end_ms, c_ext["trial_audit"], d_obj["probs"],
                        )
            if export_detailed:
                _append_trial_rows(
                    trial_rows, sid, cal_key, None, "calibration", "calibration_cohort",
                    None, None, "sens_2999ms_1s_common_id", "classical_sensitivity_common_id",
                    1.0, 2999.0, cid_1s_cal["trial_audit"], None,
                )
                _append_trial_rows(
                    trial_rows, sid, cal_key, None, "calibration", "calibration_cohort",
                    None, None, "common_id_3999ms_2s", "classical_sensitivity_common_id",
                    2.0, 3999.0, cid_2s_cal["trial_audit"], None,
                )

            c1_aucs = [d["auc_full_precision"] for d in cid_1s_det if d["auc_full_precision"] is not None]
            c2_aucs = [d["auc_full_precision"] for d in cid_2s_det if d["auc_full_precision"] is not None]
            c1_mean = round(float(np.mean(c1_aucs)), 4) if c1_aucs else None
            c2_mean = round(float(np.mean(c2_aucs)), 4) if c2_aucs else None
            full_1s_auc_p = ctrl_entry["sens_2999ms_1s"]

            m1_vals = [p[1] for p in matched_1s_2s_pairs]
            m2_vals = [p[2] for p in matched_1s_2s_pairs]
            mf_vals = [p[1] for p in matched_full_common_pairs]
            mc_vals = [p[2] for p in matched_full_common_pairs]

            common_1s_participants.append({
                "subject_id": sid,
                "status": "scored" if (c1_mean is not None or c2_mean is not None) else "unscorable",
                "unscorable_reason": cid_cal_reason,
                "primary_2s_classical_auc": cls_mean,
                "common_id_2s_classical_auc": c2_mean,
                "full_eligible_1s_classical_auc": full_1s_auc_p,
                "common_id_1s_classical_auc": c1_mean,
                "n_matched_sessions_common_1s_vs_2s": len(matched_1s_2s_pairs),
                "common_id_1s_matched_2s_auc": round(float(np.mean(m1_vals)), 4) if m1_vals else None,
                "common_id_2s_matched_1s_auc": round(float(np.mean(m2_vals)), 4) if m2_vals else None,
                "diff_common_id_1s_minus_common_id_2s": round(float(np.mean(np.array(m1_vals) - np.array(m2_vals))), 4) if m1_vals else None,
                "n_matched_sessions_full_vs_common_1s": len(matched_full_common_pairs),
                "full_1s_on_matched_sessions_auc": round(float(np.mean(mf_vals)), 4) if mf_vals else None,
                "common_id_1s_on_matched_sessions_auc": round(float(np.mean(mc_vals)), 4) if mc_vals else None,
                "diff_full_1s_minus_common_id_1s_matched_sessions": round(float(np.mean(np.array(mf_vals) - np.array(mc_vals))), 4) if mf_vals else None,
                "sessions_scorable_full_1s_only": sorted(set(sessions_full_only)),
                "sessions_scorable_common_1s_only": sorted(set(sessions_common_1s_only)),
                "sessions_scorable_common_2s_only": sorted(set(sessions_common_2s_only)),
                "cal_primary_2s_total": int(len(cal_ext["y"])),
                "cal_primary_2s_missing_from_1s": int(cal_missing_from_1s),
                "cal_full_1s_total": int(len(full_cal["y"])),
                "cal_common_id_total": int(len(cid_1s_cal["y"])),
                "eval_primary_2s_total": int(sum(len(e["y"]) for e in later_exts)),
                "eval_primary_2s_missing_from_1s": int(eval_missing_from_1s_total),
                "eval_full_1s_total": int(sum(len(e["y"]) for e in full_later)),
                "eval_common_id_total": int(sum(len(e["y"]) for e in cid_1s_later)),
            })

        # Opt-in: Separately calibrated 2.0 s visible-cue neural diagnostic (EA fitted ONLY on visible-cue cal windows)
        if include_vis_neural and vis_cue_exts is not None:
            v_cal = vis_cue_exts[cal_idx]
            v_later = vis_cue_exts[cal_idx + 1 :]
            regime_vis = "separately_calibrated_neural_diagnostic"
            ep_vis = "visible_cue_p1999ms_2s"
            v_cal_reason = _calibration_unscorable_reason(v_cal["y"])
            visible_cue_neural_status.append({
                "subject_id": sid,
                "calibration_session": cal_key,
                "status": "scored" if v_cal_reason is None else "unscorable",
                "unscorable_reason": v_cal_reason,
                "n_cal_mi": v_cal["eligible_imagery"],
                "n_cal_relax": v_cal["eligible_relaxation"],
            })

            if export_detailed:
                _append_trial_rows(
                    trial_rows, sid, cal_key, None, "calibration", "calibration_cohort", None, None,
                    ep_vis, regime_vis, 2.0, 1999.0, v_cal["trial_audit"], None,
                )

            if v_cal_reason is None:
                v_cal_mat = fit_alignment(v_cal["X"])
                X_v_cal_ea = apply_alignment(v_cal["X"], v_cal_mat)
                y_v_cal = v_cal["y"]
                v_eval_ea = [(ext["session_key"], apply_alignment(ext["X"], v_cal_mat), ext["y"]) for ext in v_later]
            else:
                X_v_cal_ea = y_v_cal = v_eval_ea = None

            for m_name, sc_val in [("scratch_eegnet", None)] + [("pretrained_eegnet", sc) for sc in scales]:
                for sd in seeds:
                    if v_cal_reason is None:
                        ck_p = None if sc_val is None else ckpts_by_scale[sc_val][sd]
                        v_det = _adapt_and_eval_neural_detailed(
                            X_v_cal_ea, y_v_cal, v_eval_ea, round(2.0 * 100), sd, device,
                            adapt_u, adapt_bs, adapt_lr, adapt_wd, pre["architecture"], ck_p,
                        )
                    else:
                        v_det = [
                            {
                                "session_key": v_ext["session_key"],
                                "probs": None,
                                "auc_full_precision": None,
                                "auc_legacy_rounded": None,
                                "unscorable_reason": v_cal_reason,
                            }
                            for v_ext in v_later
                        ]
                    for v_ext, d in zip(v_later, v_det):
                        detailed_session_rows.append({
                            "subject_id": sid,
                            "calibration_session": cal_key,
                            "eval_session": v_ext["session_key"],
                            "method": m_name,
                            "source_scale": sc_val,
                            "seed": sd,
                            "endpoint": ep_vis,
                            "diagnostic_regime": regime_vis,
                            "n_eligible_imagery": v_ext["eligible_imagery"],
                            "n_eligible_relaxation": v_ext["eligible_relaxation"],
                            "auc_full_precision": d["auc_full_precision"],
                            "auc_legacy_rounded": d["auc_legacy_rounded"],
                            "unscorable_reason": d["unscorable_reason"],
                        })
                        if export_detailed:
                            _append_trial_rows(
                                trial_rows, sid, cal_key, v_ext["session_key"], "eval", m_name, sc_val, sd,
                                ep_vis, regime_vis, 2.0, 1999.0, v_ext["trial_audit"], d["probs"],
                            )

    scale_decision = None
    if f"pretrained_{rule['source_scale_candidate']}" in participant_rows[0]:
        scale_decision = compute_scale_decision(
            participant_rows,
            candidate_method=f"pretrained_{rule['source_scale_candidate']}",
            min_gain=float(rule["min_mean_auc_gain_over_stronger_baseline"]),
            min_pos_count=int(rule["min_positive_paired_participants"]),
            expected_n=len(eval_subjects),
        )

    # Always preserve legacy outputs unchanged
    legacy_results = {
        "schema_version": "phase2-eval-v2-results",
        "endpoint": cfg["endpoint_name"],
        "scales_evaluated": scales,
        "participants": participant_rows,
        "controls_and_sensitivity_classical": control_rows,
        "session_level_audit": session_audit_rows,
        "scale_decision": scale_decision,
    }
    write_json(out_dir / "eval_v2_results.json", legacy_results)
    _write_eval_v2_summary_md(out_dir, participant_rows, scales, scale_decision)

    if not need_extra_artifacts:
        print(f"Saved v2 evaluation (legacy mode) to {out_dir}", flush=True)
        return 0

    reagg = reaggregate_session_seed_metrics(detailed_session_rows)
    compat_1s = inspect_1s_precue_neural_compatibility(ckpts_by_scale, pre["architecture"], srate_hz=100, target_window_s=1.0)

    controls_payload: dict[str, Any] = {
        "schema_version": SCHEMA_CONTROLS,
        "visible_cue_neural_diagnostic_note": (
            "visible_cue_p1999ms_2s neural results are labeled diagnostic_regime='separately_calibrated_neural_diagnostic': "
            "each model fits Euclidean Alignment and adapts for 200 updates solely on visible-cue calibration windows; "
            "this is NOT the frozen primary feedback model evaluated on shifted windows."
            if include_vis_neural
            else "Not requested (--include-visible-cue-neural was not set)."
        ),
        "visible_cue_neural_participant_status": visible_cue_neural_status if include_vis_neural else None,
        "precue_1s_neural_compatibility": compat_1s,
        "common_id_vs_full_1s_classical": None,
    }
    if include_common_1s:
        eval_cid_sess = [s for s in common_1s_sessions if s["role"] == "eval"]
        p2_vals = [p["primary_2s_classical_auc"] for p in common_1s_participants if p["primary_2s_classical_auc"] is not None]
        c2_vals = [p["common_id_2s_classical_auc"] for p in common_1s_participants if p["common_id_2s_classical_auc"] is not None]
        f1_vals = [p["full_eligible_1s_classical_auc"] for p in common_1s_participants if p["full_eligible_1s_classical_auc"] is not None]
        c1_vals = [p["common_id_1s_classical_auc"] for p in common_1s_participants if p["common_id_1s_classical_auc"] is not None]
        m1_vals = [p["common_id_1s_matched_2s_auc"] for p in common_1s_participants if p["common_id_1s_matched_2s_auc"] is not None]
        m2_vals = [p["common_id_2s_matched_1s_auc"] for p in common_1s_participants if p["common_id_2s_matched_1s_auc"] is not None]
        mdiff_12 = [p["diff_common_id_1s_minus_common_id_2s"] for p in common_1s_participants if p["diff_common_id_1s_minus_common_id_2s"] is not None]
        mf_vals = [p["full_1s_on_matched_sessions_auc"] for p in common_1s_participants if p["full_1s_on_matched_sessions_auc"] is not None]
        mc_vals = [p["common_id_1s_on_matched_sessions_auc"] for p in common_1s_participants if p["common_id_1s_on_matched_sessions_auc"] is not None]
        mdiff_fc = [p["diff_full_1s_minus_common_id_1s_matched_sessions"] for p in common_1s_participants if p["diff_full_1s_minus_common_id_1s_matched_sessions"] is not None]
        controls_payload["common_id_vs_full_1s_classical"] = {
            "cohort_summary": {
                "primary_2s_mean_auc": round(float(np.mean(p2_vals)), 4) if p2_vals else None,
                "common_id_2s_mean_auc": round(float(np.mean(c2_vals)), 4) if c2_vals else None,
                "full_eligible_1s_mean_auc": round(float(np.mean(f1_vals)), 4) if f1_vals else None,
                "common_id_1s_mean_auc": round(float(np.mean(c1_vals)), 4) if c1_vals else None,
                "common_id_1s_matched_2s_mean_auc": round(float(np.mean(m1_vals)), 4) if m1_vals else None,
                "common_id_2s_matched_1s_mean_auc": round(float(np.mean(m2_vals)), 4) if m2_vals else None,
                "mean_diff_common_1s_minus_common_2s_matched_sessions": round(float(np.mean(mdiff_12)), 4) if mdiff_12 else None,
                "full_1s_on_matched_mean_auc": round(float(np.mean(mf_vals)), 4) if mf_vals else None,
                "common_id_1s_on_matched_mean_auc": round(float(np.mean(mc_vals)), 4) if mc_vals else None,
                "mean_diff_full_1s_minus_common_1s_matched_sessions": round(float(np.mean(mdiff_fc)), 4) if mdiff_fc else None,
                "eval_primary_2s_total": int(sum(s["primary_2s_total"] for s in eval_cid_sess)),
                "eval_primary_missing_from_1s_total": int(sum(s["primary_2s_missing_from_1s"] for s in eval_cid_sess)),
                "eval_full_1s_total": int(sum(s["full_1s_total"] for s in eval_cid_sess)),
                "eval_full_1s_mi": int(sum(s["full_1s_mi"] for s in eval_cid_sess)),
                "eval_full_1s_relax": int(sum(s["full_1s_relax"] for s in eval_cid_sess)),
                "eval_common_id_total": int(sum(s["common_id_1s_total"] for s in eval_cid_sess)),
                "eval_common_id_mi": int(sum(s["common_id_mi"] for s in eval_cid_sess)),
                "eval_common_id_relax": int(sum(s["common_id_relax"] for s in eval_cid_sess)),
            },
            "participants": common_1s_participants,
            "sessions": common_1s_sessions,
        }

    write_json(
        out_dir / "session_seed_metrics.json",
        {**reagg, "session_rows": detailed_session_rows},
    )
    write_json(out_dir / "matched_controls_and_diagnostics.json", controls_payload)
    _write_detailed_eval_summary_md(out_dir, reagg, controls_payload, compat_1s, len(trial_rows))

    if export_detailed:
        gz_path = out_dir / "trial_records.jsonl.gz"
        tmp_gz = out_dir / "trial_records.jsonl.gz.partial"
        with gzip.open(tmp_gz, "wt", encoding="utf-8", newline="\n") as gz:
            for row in trial_rows:
                gz.write(json.dumps(row, allow_nan=False) + "\n")
        tmp_gz.replace(gz_path)

    artifact_hashes: dict[str, str] = {}
    for fname in (
        "eval_v2_results.json",
        "eval_v2_summary.md",
        "session_seed_metrics.json",
        "matched_controls_and_diagnostics.json",
        "detailed_eval_summary.md",
        *(("trial_records.jsonl.gz",) if export_detailed else ()),
    ):
        fpath = out_dir / fname
        artifact_hashes[fname] = sha256_file(fpath)

    manifest_payload = {
        "schema_version": SCHEMA_MANIFEST,
        "endpoint": cfg["endpoint_name"],
        "scales_evaluated": scales,
        "seeds": seeds,
        "dev_subjects_evaluated": eval_subjects,
        "reserved_test_subjects_untouched": sorted(test_set),
        "input_hashes": {
            "config_path": str(cfg_path),
            "config_sha256": sha256_file(cfg_path),
            "split_config_path": str(split_path),
            "split_config_sha256": sha256_file(split_path),
            "figshare_manifest_path": str(man_path),
            "figshare_manifest_sha256": sha256_file(man_path),
            "evaluator_code_path": str(Path(__file__)),
            "evaluator_code_sha256": sha256_file(Path(__file__)),
            "evaluator_code_norm_sha256": hashlib.sha256(Path(__file__).read_text(encoding="utf-8").encode()).hexdigest(),
            "eval_shards_sha256": eval_shards_sha256,
            "source_checkpoints_sha256": ckpt_sha256s,
        },
        "options": {
            "export_detailed": export_detailed,
            "include_common_id_1s": include_common_1s,
            "include_visible_cue_neural": include_vis_neural,
            "adapt_updates": adapt_u,
            "adapt_batch_size": adapt_bs,
            "adapt_lr": adapt_lr,
            "adapt_weight_decay": adapt_wd,
        },
        "supported_and_unexecuted_diagnostics": {
            "primary_3999ms_2s": "executed",
            "classical_controls_and_full_1s_sensitivity": "executed",
            "classical_common_id_1s_sensitivity": "executed" if include_common_1s else "not_requested",
            "visible_cue_2s_separately_calibrated_neural": "executed" if include_vis_neural else "not_requested",
            "precue_m1ms_clean_1s_neural": compat_1s["status"],
        },
        "precue_1s_neural_compatibility": compat_1s,
        "calibration_summary_by_subject": calibration_metadata,
        "n_trial_rows_exported": len(trial_rows),
        "output_artifacts_sha256": artifact_hashes,
    }
    write_json(out_dir / "detailed_eval_manifest.json", manifest_payload)
    print(f"Saved detailed v2 evaluation ({len(trial_rows)} trial rows) to {out_dir}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Opt-in reproducible detailed Phase 2 v2 evaluation & matched controls.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "phase2_training_v2.json")
    parser.add_argument("--split-config", type=Path, default=DEFAULT_SPLIT_CFG)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--shard-dir", type=Path, required=True)
    parser.add_argument("--ckpt-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--scales", nargs="+", default=None)
    parser.add_argument("--ckpt-filename", type=str, default="ckpt_final.pt")
    parser.add_argument("--adapt-updates", type=int, default=None)
    parser.add_argument("--subjects", nargs="+", type=int, default=None)
    parser.add_argument("--allow-custom-subjects", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--export-detailed", action="store_true")
    parser.add_argument("--include-common-id-1s", action="store_true")
    parser.add_argument("--include-visible-cue-neural", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_eval_records(args)


if __name__ == "__main__":
    raise SystemExit(main())
