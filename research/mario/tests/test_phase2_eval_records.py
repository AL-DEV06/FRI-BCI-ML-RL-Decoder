"""Focused tests for reproducible Phase 2 detailed evaluation records and matched controls."""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eeg_decoder import phase2_eval_records, phase2_train  # noqa: E402
from eeg_decoder.stieger import (  # noqa: E402
    CANONICAL_9_CHANNELS,
    STATE_CUE_ACTIVE_MI,
    STATE_CUE_DELIBERATE_RELAX,
    STATE_FEEDBACK_ACTIVE_MI,
    STATE_FEEDBACK_DELIBERATE_RELAX,
    STATE_INTERTRIAL_IDLE,
    STATE_POST_TRIAL_OUTCOME,
    sha256_file,
)


def _make_custom_synthetic_shard(
    path: Path,
    subject_id: int,
    session_id: int,
    seed: int,
    short_fb_trial_indices: set[int] | None = None,
    cue_scale: float = 1.0,
    perturb_post_cue: bool = False,
    shift_2999_trials: set[int] | None = None,
    shift_1999_trials: set[int] | None = None,
) -> Path:
    """Create a 100 Hz synthetic Stieger shard with controllable early-hit UD trials."""
    rng = np.random.default_rng(seed)
    n_trials = 24
    srate = 100
    n_ch = 9
    short_fb = short_fb_trial_indices or set()
    shift_2999 = shift_2999_trials or set()
    shift_1999 = shift_1999_trials or set()
    chunks_eeg, chunks_t, chunks_s, offsets = [], [], [], [0]
    resind_100, targets, tasks, runs = [], [], [], []

    for k in range(n_trials):
        n_t = 900  # -1991..-1, 9..1999 (cue), 2009..5999 (fb), 6009..6999 (outcome)
        t_ms = np.arange(-1991, -1991 + n_t * 10, 10, dtype=np.float32)
        if k in shift_2999:
            t_ms[499] = 2995.0  # remove exact +2999ms sample while preserving +3999ms
        if k in shift_1999:
            t_ms[399] = 1995.0  # remove exact +1999ms sample while preserving +3999ms
        t_s = np.arange(n_t, dtype=np.float64) / srate
        tgt = [1, 2, 3, 4][k % 4]
        freq = 12.0 if tgt in (1, 2, 3) else 10.0
        amp = (3.0e-6 if tgt in (1, 2, 3) else 1.5e-6) * cue_scale
        sig = np.vstack([
            amp * np.sin(2 * np.pi * freq * t_s + 0.3 * c + 0.1 * k) + 0.5e-6 * rng.standard_normal(n_t)
            for c in range(n_ch)
        ]).astype(np.float32)

        if perturb_post_cue:
            rng_pert = np.random.default_rng(seed + 50000 + k)
            sig[:, t_ms >= 2000] += 50.0e-6 * rng_pert.standard_normal((n_ch, int(np.sum(t_ms >= 2000)))).astype(np.float32)

        st = np.full(n_t, STATE_POST_TRIAL_OUTCOME, dtype=np.int8)
        st[t_ms < 0] = STATE_INTERTRIAL_IDLE
        is_relax = tgt == 4
        st[(t_ms >= 0) & (t_ms < 2000)] = STATE_CUE_DELIBERATE_RELAX if is_relax else STATE_CUE_ACTIVE_MI
        fb_end_idx = 540 if k in short_fb else 800  # idx 539 = +3399ms (<3999ms, >=2999ms)
        st[(t_ms >= 2000) & (np.arange(n_t) < fb_end_idx)] = (
            STATE_FEEDBACK_DELIBERATE_RELAX if is_relax else STATE_FEEDBACK_ACTIVE_MI
        )
        chunks_eeg.append(sig)
        chunks_t.append(t_ms)
        chunks_s.append(st)
        offsets.append(offsets[-1] + n_t)
        resind_100.append(fb_end_idx - 1)
        targets.append(tgt)
        tasks.append(1 if tgt in (1, 2) else 2)
        runs.append(1 if k < 12 else 2)

    np.savez(
        path,
        eeg=np.concatenate(chunks_eeg, axis=1),
        times_ms=np.concatenate(chunks_t, axis=0),
        state_id=np.concatenate(chunks_s, axis=0),
        trial_offsets=np.asarray(offsets, dtype=np.int32),
        channels=np.asarray(CANONICAL_9_CHANNELS),
        subject_id=np.int32(subject_id),
        session_id=np.int32(session_id),
        srate_hz=np.int32(srate),
        tasknumber=np.asarray(tasks, dtype=np.int16),
        runnumber=np.asarray(runs, dtype=np.int16),
        trialnumber=np.arange(1, n_trials + 1, dtype=np.int32),
        targetnumber=np.asarray(targets, dtype=np.int16),
        triallength_s=np.asarray([(r - 399) / 100.0 for r in resind_100], dtype=np.float32),
        targethitnumber=np.asarray(targets, dtype=np.int16),
        resultind=np.asarray(resind_100, dtype=np.int32),
        result=np.ones(n_trials, dtype=np.int16),
        forcedresult=np.ones(n_trials, dtype=np.int16),
        artifact=np.zeros(n_trials, dtype=bool),
    )
    return path


def _build_synthetic_campaign(
    tmp_path: Path,
    dev_ids: list[int],
    sessions_per_dev: tuple[int, ...] = (1, 2, 3),
    short_fb_trials: set[int] | None = None,
) -> tuple[Path, Path, Path, Path]:
    sh_dir = tmp_path / "sh"
    sh_dir.mkdir(parents=True, exist_ok=True)
    src_ids = [39, 57, 21, 37]
    sessions_man = []
    for sid in src_ids:
        k = f"S{sid}_Session_1"
        _make_custom_synthetic_shard(sh_dir / f"{k}.npz", sid, 1, seed=sid)
        sessions_man.append({"session_key": k, "subject_id": sid, "session_id": 1})
    for sid in dev_ids:
        for sess in sessions_per_dev:
            k = f"S{sid}_Session_{sess}"
            _make_custom_synthetic_shard(
                sh_dir / f"{k}.npz", sid, sess, seed=sid * 100 + sess, short_fb_trial_indices=short_fb_trials
            )
            sessions_man.append({"session_key": k, "subject_id": sid, "session_id": sess})

    syn_split = {
        "dev_subjects": [1, 2, 10, 11, 17, 22, 46, 53],
        "test_subjects": [5, 6, 15, 18, 20, 27, 28, 34, 50, 54],
        "source_train_subjects_order": src_ids,
        "source_scales": {"scale_10pct": src_ids, "scale_30pct": src_ids, "scale_100pct": src_ids},
    }
    split_p = tmp_path / "split.json"
    man_p = tmp_path / "man.json"
    split_p.write_text(json.dumps(syn_split), encoding="utf-8")
    man_p.write_text(json.dumps({"sessions": sessions_man}), encoding="utf-8")

    ckpt_root = tmp_path / "ckpts"
    for sc in ("scale_10pct", "scale_30pct"):
        for sd in (0, 1, 2):
            rc = phase2_train.main([
                "train",
                "--config", str(REPO_ROOT / "configs" / "phase2_training_v2.json"),
                "--split-config", str(split_p),
                "--manifest", str(man_p),
                "--shard-dir", str(sh_dir),
                "--work-dir", str(ckpt_root),
                "--scale", sc,
                "--seed", str(sd),
                "--max-updates", "2", "--checkpoint-every", "2", "--eval-every", "2",
                "--batch-size", "16", "--effective-batch-size", "16", "--device", "cpu",
            ])
            assert rc == 0
    return sh_dir, ckpt_root, split_p, man_p


def test_detailed_eval_matches_legacy_cmd_eval_v2_and_row_alignment(tmp_path):
    dev_ids = [1, 2, 10, 11, 17, 22, 46, 53]
    # Trials 6 (target 3) and 7 (target 4) end early at +3399 ms
    sh_dir, ckpt_root, split_p, man_p = _build_synthetic_campaign(
        tmp_path, dev_ids=dev_ids, sessions_per_dev=(1, 2), short_fb_trials={6, 7}
    )

    legacy_out = tmp_path / "legacy_out"
    rc_leg = phase2_train.main([
        "eval-v2",
        "--config", str(REPO_ROOT / "configs" / "phase2_training_v2.json"),
        "--split-config", str(split_p),
        "--manifest", str(man_p),
        "--shard-dir", str(sh_dir),
        "--ckpt-root", str(ckpt_root),
        "--out-dir", str(legacy_out),
        "--scales", "scale_10pct", "scale_30pct",
        "--adapt-updates", "3",
        "--device", "cpu",
    ])
    assert rc_leg == 0

    default_rec_out = tmp_path / "default_rec_out"
    rc_def = phase2_eval_records.main([
        "--config", str(REPO_ROOT / "configs" / "phase2_training_v2.json"),
        "--split-config", str(split_p),
        "--manifest", str(man_p),
        "--shard-dir", str(sh_dir),
        "--ckpt-root", str(ckpt_root),
        "--out-dir", str(default_rec_out),
        "--scales", "scale_10pct", "scale_30pct",
        "--adapt-updates", "3",
        "--device", "cpu",
    ])
    assert rc_def == 0
    assert sorted(p.name for p in default_rec_out.iterdir()) == ["eval_v2_results.json", "eval_v2_summary.md"]
    assert (default_rec_out / "eval_v2_results.json").read_text(encoding="utf-8") == (
        legacy_out / "eval_v2_results.json"
    ).read_text(encoding="utf-8")

    det_out = tmp_path / "det_out"
    t0 = time.perf_counter()
    rc_det = phase2_eval_records.main([
        "--config", str(REPO_ROOT / "configs" / "phase2_training_v2.json"),
        "--split-config", str(split_p),
        "--manifest", str(man_p),
        "--shard-dir", str(sh_dir),
        "--ckpt-root", str(ckpt_root),
        "--out-dir", str(det_out),
        "--scales", "scale_10pct", "scale_30pct",
        "--adapt-updates", "3",
        "--export-detailed",
        "--include-common-id-1s",
        "--include-visible-cue-neural",
        "--device", "cpu",
    ])
    elapsed_s = time.perf_counter() - t0
    assert rc_det == 0
    print(f"SYNTHETIC_8SUBJ_DETAILED_CPU_SECONDS={elapsed_s:.3f}")

    # Legacy output remains byte-for-byte identical even with all opt-in flags active
    assert json.loads((det_out / "eval_v2_results.json").read_text(encoding="utf-8")) == json.loads(
        (legacy_out / "eval_v2_results.json").read_text(encoding="utf-8")
    )

    # Read trial_records.jsonl.gz and verify full-precision AUC alignment against session_seed_metrics.json
    with gzip.open(det_out / "trial_records.jsonl.gz", "rt", encoding="utf-8") as gz:
        rows = [json.loads(line) for line in gz]

    by_sess_group: dict[tuple, list[dict]] = {}
    for r in rows:
        if r["role"] == "eval" and r["eligible"]:
            assert r["probability"] is not None
            k = (r["subject_id"], r["eval_session"], r["method"], r["source_scale"], r["seed"], r["endpoint"], r["diagnostic_regime"])
            by_sess_group.setdefault(k, []).append(r)

    ssm = json.loads((det_out / "session_seed_metrics.json").read_text(encoding="utf-8"))
    for sr in ssm["session_rows"]:
        k = (sr["subject_id"], sr["eval_session"], sr["method"], sr["source_scale"], sr["seed"], sr["endpoint"], sr["diagnostic_regime"])
        trows = by_sess_group[k]
        ys = [x["label"] for x in trows]
        ps = [x["probability"] for x in trows]
        assert sr["auc_full_precision"] == pytest.approx(float(roc_auc_score(ys, ps)), abs=1e-12)

    manifest = json.loads((det_out / "detailed_eval_manifest.json").read_text(encoding="utf-8"))
    assert manifest["input_hashes"]["split_config_sha256"] == sha256_file(split_p)
    assert manifest["calibration_summary_by_subject"][0]["calibration_trials_eligible"] == 10
    for fname, expected_sha in manifest["output_artifacts_sha256"].items():
        assert sha256_file(det_out / fname) == expected_sha


def test_reaggregate_session_seed_hierarchy_and_unscorable_reasons():
    rows = [
        # Subject 1, 2 seeds, 2 eval sessions (unequal session count vs Subject 2)
        {"subject_id": 1, "calibration_session": "S1_Session_1", "eval_session": "S1_Session_2", "method": "pretrained_eegnet", "source_scale": "scale_30pct", "seed": 0, "endpoint": "primary_3999ms_2s", "diagnostic_regime": "primary_cued", "auc_full_precision": 0.80004, "auc_legacy_rounded": 0.8000, "unscorable_reason": None},
        {"subject_id": 1, "calibration_session": "S1_Session_1", "eval_session": "S1_Session_3", "method": "pretrained_eegnet", "source_scale": "scale_30pct", "seed": 0, "endpoint": "primary_3999ms_2s", "diagnostic_regime": "primary_cued", "auc_full_precision": 0.90004, "auc_legacy_rounded": 0.9000, "unscorable_reason": None},
        {"subject_id": 1, "calibration_session": "S1_Session_1", "eval_session": "S1_Session_2", "method": "pretrained_eegnet", "source_scale": "scale_30pct", "seed": 1, "endpoint": "primary_3999ms_2s", "diagnostic_regime": "primary_cued", "auc_full_precision": 0.70004, "auc_legacy_rounded": 0.7000, "unscorable_reason": None},
        {"subject_id": 1, "calibration_session": "S1_Session_1", "eval_session": "S1_Session_3", "method": "pretrained_eegnet", "source_scale": "scale_30pct", "seed": 1, "endpoint": "primary_3999ms_2s", "diagnostic_regime": "primary_cued", "auc_full_precision": 0.80004, "auc_legacy_rounded": 0.8000, "unscorable_reason": None},
        # Subject 2, 1 scored session + 1 single-class unscorable session per seed (equal participant weight!)
        {"subject_id": 2, "calibration_session": "S2_Session_1", "eval_session": "S2_Session_2", "method": "pretrained_eegnet", "source_scale": "scale_30pct", "seed": 0, "endpoint": "primary_3999ms_2s", "diagnostic_regime": "primary_cued", "auc_full_precision": 0.60004, "auc_legacy_rounded": 0.6000, "unscorable_reason": None},
        {"subject_id": 2, "calibration_session": "S2_Session_1", "eval_session": "S2_Session_3", "method": "pretrained_eegnet", "source_scale": "scale_30pct", "seed": 0, "endpoint": "primary_3999ms_2s", "diagnostic_regime": "primary_cued", "auc_full_precision": None, "auc_legacy_rounded": None, "unscorable_reason": "single_class_eval_only_mi"},
        {"subject_id": 2, "calibration_session": "S2_Session_1", "eval_session": "S2_Session_2", "method": "pretrained_eegnet", "source_scale": "scale_30pct", "seed": 1, "endpoint": "primary_3999ms_2s", "diagnostic_regime": "primary_cued", "auc_full_precision": 0.50004, "auc_legacy_rounded": 0.5000, "unscorable_reason": None},
        {"subject_id": 2, "calibration_session": "S2_Session_1", "eval_session": "S2_Session_3", "method": "pretrained_eegnet", "source_scale": "scale_30pct", "seed": 1, "endpoint": "primary_3999ms_2s", "diagnostic_regime": "primary_cued", "auc_full_precision": None, "auc_legacy_rounded": None, "unscorable_reason": "single_class_eval_only_mi"},
    ]
    agg = phase2_eval_records.reaggregate_session_seed_metrics(rows)
    grp = agg["groups"][0]
    p1, p2 = grp["participants"]
    assert p1["mean_auc_legacy_rounded"] == 0.8
    assert p2["mean_auc_legacy_rounded"] == 0.55
    assert grp["cohort_mean_auc_legacy_rounded"] == 0.675
    assert grp["cohort_mean_auc_full_precision"] == pytest.approx(0.67504, abs=1e-12)
    assert p2["seeds"][0]["unscorable_sessions"] == [
        {"session_key": "S2_Session_3", "reason": "single_class_eval_only_mi"}
    ]


def test_common_id_1s_sensitivity_independent_intersections(tmp_path):
    # Trials 2, 3 (UD targets 3, 4) end at +3399ms: eligible for full 1s (+2999ms) but excluded at +3999ms (2s)
    sh_dir, ckpt_root, split_p, man_p = _build_synthetic_campaign(
        tmp_path, dev_ids=[1, 2], sessions_per_dev=(1, 2), short_fb_trials={2, 3}
    )
    out_dir = tmp_path / "cid_out"
    rc = phase2_eval_records.main([
        "--config", str(REPO_ROOT / "configs" / "phase2_training_v2.json"),
        "--split-config", str(split_p),
        "--manifest", str(man_p),
        "--shard-dir", str(sh_dir),
        "--ckpt-root", str(ckpt_root),
        "--out-dir", str(out_dir),
        "--scales", "scale_10pct", "scale_30pct",
        "--subjects", "1", "2", "--allow-custom-subjects",
        "--adapt-updates", "2",
        "--include-common-id-1s",
        "--device", "cpu",
    ])
    assert rc == 0
    diag = json.loads((out_dir / "matched_controls_and_diagnostics.json").read_text(encoding="utf-8"))
    cid = diag["common_id_vs_full_1s_classical"]
    assert cid is not None
    # Each 24-trial shard has 12 UD trials: 2 short UD trials excluded at 2s => full_1s=12 > common_id=10 == primary=10
    for s in cid["sessions"]:
        assert s["full_1s_total"] == 12
        assert s["common_id_1s_total"] == 10
        assert s["primary_2s_total"] == 10
    for p in cid["participants"]:
        assert p["cal_full_1s_total"] == 12 and p["cal_common_id_total"] == 10
        assert p["eval_full_1s_total"] == 12 and p["eval_common_id_total"] == 10
        assert p["common_id_1s_classical_auc"] is not None
        assert p["common_id_2s_classical_auc"] is not None
        assert p["full_eligible_1s_classical_auc"] is not None


def test_visible_cue_neural_diagnostic_calibration_only_ea_and_labeling(tmp_path):
    sh_base, ckpt_root, split_p, _ = _build_synthetic_campaign(
        tmp_path / "run_a", dev_ids=[1], sessions_per_dev=(1, 2, 3)
    )

    def _run_case(case_dir: Path, perturb_s1_fb: bool, perturb_s2_seed: int | None) -> tuple[list[dict], dict]:
        sh_case = case_dir / "shards"
        sh_case.mkdir(parents=True, exist_ok=True)
        man_case = case_dir / "man.json"
        sessions_man = []
        for sid in (39, 57, 21, 37):
            k = f"S{sid}_Session_1"
            (sh_case / f"{k}.npz").write_bytes((sh_base / f"{k}.npz").read_bytes())
            sessions_man.append({"session_key": k, "subject_id": sid, "session_id": 1})
        for sess in (1, 2, 3):
            k = f"S1_Session_{sess}"
            if sess == 1 and perturb_s1_fb:
                _make_custom_synthetic_shard(sh_case / f"{k}.npz", 1, 1, seed=101, perturb_post_cue=True)
            elif sess == 2 and perturb_s2_seed is not None:
                _make_custom_synthetic_shard(sh_case / f"{k}.npz", 1, 2, seed=perturb_s2_seed, cue_scale=10.0)
            else:
                _make_custom_synthetic_shard(sh_case / f"{k}.npz", 1, sess, seed=100 + sess)
            sessions_man.append({"session_key": k, "subject_id": 1, "session_id": sess})
        man_case.write_text(json.dumps({"sessions": sessions_man}), encoding="utf-8")
        out_case = case_dir / "out"
        rc = phase2_eval_records.main([
            "--config", str(REPO_ROOT / "configs" / "phase2_training_v2.json"),
            "--split-config", str(split_p),
            "--manifest", str(man_case),
            "--shard-dir", str(sh_case),
            "--ckpt-root", str(ckpt_root),
            "--out-dir", str(out_case),
            "--scales", "scale_10pct", "scale_30pct",
            "--subjects", "1", "--allow-custom-subjects",
            "--adapt-updates", "3",
            "--export-detailed",
            "--include-visible-cue-neural",
            "--device", "cpu",
        ])
        assert rc == 0
        with gzip.open(out_case / "trial_records.jsonl.gz", "rt", encoding="utf-8") as gz:
            trows = [json.loads(line) for line in gz]
        s3_vis = [
            r
            for r in trows
            if r["eval_session"] == "S1_Session_3"
            and r["endpoint"] == "visible_cue_p1999ms_2s"
            and r["method"] in ("scratch_eegnet", "pretrained_eegnet")
            and r["eligible"]
        ]
        ssm = json.loads((out_case / "session_seed_metrics.json").read_text(encoding="utf-8"))
        return s3_vis, ssm

    rows_a, ssm_a = _run_case(tmp_path / "case_a", perturb_s1_fb=False, perturb_s2_seed=None)
    rows_b, _ = _run_case(tmp_path / "case_b", perturb_s1_fb=True, perturb_s2_seed=9999)

    assert len(rows_a) > 0 and len(rows_a) == len(rows_b)
    for ra, rb in zip(rows_a, rows_b):
        assert ra["diagnostic_regime"] == "separately_calibrated_neural_diagnostic"
        assert ra["trial_id"] == rb["trial_id"]
        assert ra["probability"] == rb["probability"]

    vis_groups = [g for g in ssm_a["groups"] if g["endpoint"] == "visible_cue_p1999ms_2s" and g["method"] != "classical_riemannian_lda"]
    assert len(vis_groups) == 3  # scratch + scale_10pct + scale_30pct
    assert all(g["diagnostic_regime"] == "separately_calibrated_neural_diagnostic" for g in vis_groups)


def test_1s_precue_neural_compatibility_reports_mismatch_and_skips(tmp_path):
    sh_dir, ckpt_root, split_p, man_p = _build_synthetic_campaign(tmp_path, dev_ids=[1], sessions_per_dev=(1, 2))
    cfg = json.loads((REPO_ROOT / "configs" / "phase2_training_v2.json").read_text(encoding="utf-8"))
    ckpts = {
        sc: {sd: ckpt_root / f"v2_{sc}_seed{sd}_w2.0s" / "ckpt_final.pt" for sd in (0, 1, 2)}
        for sc in ("scale_10pct", "scale_30pct")
    }
    compat = phase2_eval_records.inspect_1s_precue_neural_compatibility(ckpts, cfg["source_pretraining"]["architecture"])
    assert compat["compatible"] is False
    assert compat["status"] == "unexecuted_incompatible"
    assert "[2, 96]" in compat["exact_mismatch"] and "[2, 48]" in compat["exact_mismatch"]

    real_ckpt = (
        REPO_ROOT / "outputs" / "phase2_v2_cued_ud_2026-11-21" / "v2_scale_30pct_seed0_w2.0s" / "ckpt_final.pt"
    )
    if real_ckpt.is_file():
        real_compat = phase2_eval_records.inspect_1s_precue_neural_compatibility(
            {"scale_30pct": {0: real_ckpt}}, cfg["source_pretraining"]["architecture"]
        )
        assert real_compat["compatible"] is False
        assert real_compat["per_checkpoint"][0]["actual_classifier_weight_shape"] == [2, 96]

    out_dir = tmp_path / "compat_out"
    rc = phase2_eval_records.main([
        "--config", str(REPO_ROOT / "configs" / "phase2_training_v2.json"),
        "--split-config", str(split_p),
        "--manifest", str(man_p),
        "--shard-dir", str(sh_dir),
        "--ckpt-root", str(ckpt_root),
        "--out-dir", str(out_dir),
        "--scales", "scale_10pct", "scale_30pct",
        "--subjects", "1", "--allow-custom-subjects",
        "--adapt-updates", "2",
        "--export-detailed",
        "--device", "cpu",
    ])
    assert rc == 0
    with gzip.open(out_dir / "trial_records.jsonl.gz", "rt", encoding="utf-8") as gz:
        rows = [json.loads(line) for line in gz]
    assert not any(
        r["endpoint"] == "precue_m1ms_clean_1s" and r["method"] in ("scratch_eegnet", "pretrained_eegnet")
        for r in rows
    )
    assert all(
        r["probability"] is None
        for r in rows
        if r["endpoint"] == "precue_m1ms_clean_1s" and r["method"] != "classical_riemannian_lda"
    )


def test_eval_records_refuses_reserved_test_subjects(tmp_path):
    sh_dir = tmp_path / "empty_shards"
    sh_dir.mkdir()
    for allow in (False, True):
        argv = [
            "--config", str(REPO_ROOT / "configs" / "phase2_training_v2.json"),
            "--split-config", str(REPO_ROOT / "configs" / "phase2_stieger_split.json"),
            "--manifest", str(REPO_ROOT / "results" / "phase2_stieger_audit_2026-11-19" / "stieger_figshare_manifest.json"),
            "--shard-dir", str(sh_dir),
            "--ckpt-root", str(tmp_path / "ck"),
            "--out-dir", str(tmp_path / "out"),
            "--subjects", "5",
        ]
        if allow:
            argv.append("--allow-custom-subjects")
        with pytest.raises(PermissionError, match="reserved test_subjects"):
            phase2_eval_records.main(argv)


def test_colab_cell_pinned_commit_checkout_both_clone_and_fetch_paths(tmp_path):
    doc_text = (REPO_ROOT / "docs" / "coordination" / "002_colab_eval_records_cell.md").read_text(encoding="utf-8")
    m = re.search(r"```python\n(.*?)```", doc_text, flags=re.DOTALL)
    assert m is not None
    cell_code = m.group(1)

    # Confirm guide digest matches live phase2_eval_records.py
    norm_sha = hashlib.sha256(
        (REPO_ROOT / "eeg_decoder" / "phase2_eval_records.py").read_text(encoding="utf-8").encode()
    ).hexdigest()
    assert norm_sha in cell_code

    # Isolate the clone/fetch/checkout/HEAD-check snippet from the guide text and execute both paths
    snippet_m = re.search(r"(if not REPO\.exists\(\):.*?assert head == want.*?)\n\nEXPECTED_FILES", cell_code, flags=re.DOTALL)
    assert snippet_m is not None
    checkout_snippet = snippet_m.group(1)

    for repo_exists in (False, True):
        calls: list[list[str]] = []
        fake_repo = mock.MagicMock()
        fake_repo.exists.return_value = repo_exists
        fake_repo.__str__ = lambda self: "/content/FRI-BCI-Phase2"

        def _run(cmd, check=True):
            calls.append(list(cmd))

        def _chk_out(cmd, text=True):
            return "deadbeef12345678\n"

        ns = {
            "REPO": fake_repo,
            "REF": "codex/robot-learning-design",
            "URL": "https://example.invalid/repo.git",
            "PINNED_COMMIT": "deadbeef12345678",
            "os": mock.MagicMock(),
            "subprocess": SimpleNamespace(run=_run, check_output=_chk_out),
        }
        exec(checkout_snippet, ns)
        if not repo_exists:
            assert calls[0][0:2] == ["git", "clone"]
        else:
            assert calls[0][0:4] == ["git", "-C", "/content/FRI-BCI-Phase2", "fetch"]
        assert calls[1] == ["git", "-C", "/content/FRI-BCI-Phase2", "checkout", "deadbeef12345678"]

    # Negative check: mismatched HEAD raises AssertionError
    fake_repo_bad = mock.MagicMock()
    fake_repo_bad.exists.return_value = False
    fake_repo_bad.__str__ = lambda self: "/content/FRI-BCI-Phase2"
    ns_bad = {
        "REPO": fake_repo_bad,
        "REF": "codex/robot-learning-design",
        "URL": "https://example.invalid/repo.git",
        "PINNED_COMMIT": "deadbeef12345678",
        "os": mock.MagicMock(),
        "subprocess": SimpleNamespace(
            run=lambda cmd, check=True: None,
            check_output=lambda cmd, text=True: ("othercommit\n" if cmd[-1] == "HEAD" else "deadbeef12345678\n"),
        ),
    }
    with pytest.raises(AssertionError, match="HEAD mismatch"):
        exec(checkout_snippet, ns_bad)


def test_common_id_trial_eligible_at_3999ms_missing_exact_2999ms_sample_and_matched_sessions(tmp_path):
    sh_dir, ckpt_root, split_p, _ = _build_synthetic_campaign(tmp_path, dev_ids=[1], sessions_per_dev=(1,))
    sh_case = tmp_path / "case_sh"
    sh_case.mkdir()
    for f in sh_dir.glob("S*_Session_1.npz"):
        (sh_case / f.name).write_bytes(f.read_bytes())

    # S1_Session_1 (cal) & S1_Session_2 (eval): trial 2 (UD MI) eligible at +3999ms, missing exact +2999ms
    _make_custom_synthetic_shard(sh_case / "S1_Session_1.npz", 1, 1, seed=101, shift_2999_trials={2})
    _make_custom_synthetic_shard(sh_case / "S1_Session_2.npz", 1, 2, seed=102, shift_2999_trials={2})
    # S1_Session_3 (eval): all target==4 trials {3,7,11,15,19,23} end at +3399ms => full_1s scorable (both classes), common_id single-class MI!
    _make_custom_synthetic_shard(sh_case / "S1_Session_3.npz", 1, 3, seed=103, short_fb_trial_indices={3, 7, 11, 15, 19, 23})

    sessions_man = [{"session_key": f"S{sid}_Session_1", "subject_id": sid, "session_id": 1} for sid in (39, 57, 21, 37)]
    sessions_man.extend([{"session_key": f"S1_Session_{s}", "subject_id": 1, "session_id": s} for s in (1, 2, 3)])
    man_p = tmp_path / "case_man.json"
    man_p.write_text(json.dumps({"sessions": sessions_man}), encoding="utf-8")

    out_dir = tmp_path / "case_out"
    rc = phase2_eval_records.main([
        "--config", str(REPO_ROOT / "configs" / "phase2_training_v2.json"),
        "--split-config", str(split_p),
        "--manifest", str(man_p),
        "--shard-dir", str(sh_case),
        "--ckpt-root", str(ckpt_root),
        "--out-dir", str(out_dir),
        "--scales", "scale_10pct", "scale_30pct",
        "--subjects", "1", "--allow-custom-subjects",
        "--adapt-updates", "2",
        "--export-detailed",
        "--include-common-id-1s",
        "--device", "cpu",
    ])
    assert rc == 0
    diag = json.loads((out_dir / "matched_controls_and_diagnostics.json").read_text(encoding="utf-8"))
    cid = diag["common_id_vs_full_1s_classical"]
    p_row = cid["participants"][0]
    s_by_key = {s["session_key"]: s for s in cid["sessions"]}

    # Primary 2s keeps trial 2 (12 UD), while common_id excludes trial 2 (11 UD) on Session 1 & 2
    assert s_by_key["S1_Session_1"]["primary_2s_total"] == 12
    assert s_by_key["S1_Session_1"]["primary_2s_missing_from_1s"] == 1
    assert s_by_key["S1_Session_1"]["common_id_1s_total"] == 11
    assert s_by_key["S1_Session_1"]["common_id_2s_total"] == 11
    assert s_by_key["S1_Session_2"]["primary_2s_total"] == 12
    assert s_by_key["S1_Session_2"]["primary_2s_missing_from_1s"] == 1
    assert s_by_key["S1_Session_2"]["common_id_1s_total"] == 11
    assert s_by_key["S1_Session_2"]["common_id_2s_total"] == 11

    # Session 3 is scorable in full_1s ONLY (all relax trials ended early before +3999ms)
    assert s_by_key["S1_Session_3"]["full_1s_classical_auc"] is not None
    assert s_by_key["S1_Session_3"]["common_id_1s_classical_auc"] is None
    assert s_by_key["S1_Session_3"]["common_id_2s_classical_auc"] is None
    assert p_row["sessions_scorable_full_1s_only"] == ["S1_Session_3"]
    assert p_row["n_matched_sessions_full_vs_common_1s"] == 1
    assert p_row["n_matched_sessions_common_1s_vs_2s"] == 1

    # Original frozen primary session_audit unchanged (keeps all 12 UD trials in S1_Session_2)
    leg = json.loads((out_dir / "eval_v2_results.json").read_text(encoding="utf-8"))
    leg_s2 = next(r for r in leg["session_level_audit"] if r["session_key"] == "S1_Session_2")
    assert leg_s2["eligible_imagery"] + leg_s2["eligible_relaxation"] == 12


def test_mislabeled_shard_metadata_blocks_reserved_subject_and_records_shard_hashes(tmp_path):
    sh_dir, ckpt_root, split_p, man_p = _build_synthetic_campaign(tmp_path, dev_ids=[1], sessions_per_dev=(1, 2))

    # Mislabeled dev shard filename carrying reserved test subject_id=5 metadata inside NPZ
    bad_sh_dir = tmp_path / "bad_shards"
    bad_sh_dir.mkdir()
    _make_custom_synthetic_shard(bad_sh_dir / "S1_Session_1.npz", subject_id=5, session_id=1, seed=101)
    _make_custom_synthetic_shard(bad_sh_dir / "S1_Session_2.npz", subject_id=1, session_id=2, seed=102)
    with pytest.raises(PermissionError, match="reserved test_subjects metadata"):
        phase2_eval_records.main([
            "--config", str(REPO_ROOT / "configs" / "phase2_training_v2.json"),
            "--split-config", str(split_p),
            "--manifest", str(man_p),
            "--shard-dir", str(bad_sh_dir),
            "--ckpt-root", str(ckpt_root),
            "--out-dir", str(tmp_path / "bad_out1"),
            "--scales", "scale_10pct", "scale_30pct",
            "--subjects", "1", "--allow-custom-subjects",
            "--adapt-updates", "2",
            "--device", "cpu",
        ])

    # Mislabeled dev shard filename carrying mismatched dev subject_id=2
    _make_custom_synthetic_shard(bad_sh_dir / "S1_Session_1.npz", subject_id=2, session_id=1, seed=101)
    with pytest.raises(ValueError, match="metadata mismatch"):
        phase2_eval_records.main([
            "--config", str(REPO_ROOT / "configs" / "phase2_training_v2.json"),
            "--split-config", str(split_p),
            "--manifest", str(man_p),
            "--shard-dir", str(bad_sh_dir),
            "--ckpt-root", str(ckpt_root),
            "--out-dir", str(tmp_path / "bad_out2"),
            "--scales", "scale_10pct", "scale_30pct",
            "--subjects", "1", "--allow-custom-subjects",
            "--adapt-updates", "2",
            "--device", "cpu",
        ])

    # Valid run records hashes of actual loaded NPZ shards & evaluator code
    ok_out = tmp_path / "ok_out"
    rc = phase2_eval_records.main([
        "--config", str(REPO_ROOT / "configs" / "phase2_training_v2.json"),
        "--split-config", str(split_p),
        "--manifest", str(man_p),
        "--shard-dir", str(sh_dir),
        "--ckpt-root", str(ckpt_root),
        "--out-dir", str(ok_out),
        "--scales", "scale_10pct", "scale_30pct",
        "--subjects", "1", "--allow-custom-subjects",
        "--adapt-updates", "2",
        "--export-detailed",
        "--device", "cpu",
    ])
    assert rc == 0
    manifest = json.loads((ok_out / "detailed_eval_manifest.json").read_text(encoding="utf-8"))
    ih = manifest["input_hashes"]
    assert ih["eval_shards_sha256"]["S1_Session_1"]["sha256"] == sha256_file(sh_dir / "S1_Session_1.npz")
    assert ih["eval_shards_sha256"]["S1_Session_2"]["sha256"] == sha256_file(sh_dir / "S1_Session_2.npz")
    eval_path = REPO_ROOT / "eeg_decoder" / "phase2_eval_records.py"
    assert ih["evaluator_code_norm_sha256"] == hashlib.sha256(eval_path.read_text(encoding="utf-8").encode()).hexdigest()


def test_single_class_diagnostic_calibration_reports_unscorable_without_crash(tmp_path):
    sh_dir, ckpt_root, split_p, man_p = _build_synthetic_campaign(tmp_path, dev_ids=[1], sessions_per_dev=(1, 2))
    # Remove exact +1999ms and +2999ms from ALL target==4 UD trials {3,7,11,15,19,23} in S1_Session_1
    # Primary +3999ms retains both classes, while visible_cue_p1999ms_2s & sens_2999ms_1s calibration have only MI!
    _make_custom_synthetic_shard(
        sh_dir / "S1_Session_1.npz",
        subject_id=1,
        session_id=1,
        seed=101,
        shift_1999_trials={3, 7, 11, 15, 19, 23},
        shift_2999_trials={3, 7, 11, 15, 19, 23},
    )

    out_dir = tmp_path / "unscorable_cal_out"
    rc = phase2_eval_records.main([
        "--config", str(REPO_ROOT / "configs" / "phase2_training_v2.json"),
        "--split-config", str(split_p),
        "--manifest", str(man_p),
        "--shard-dir", str(sh_dir),
        "--ckpt-root", str(ckpt_root),
        "--out-dir", str(out_dir),
        "--scales", "scale_10pct", "scale_30pct",
        "--subjects", "1", "--allow-custom-subjects",
        "--adapt-updates", "2",
        "--export-detailed",
        "--include-common-id-1s",
        "--include-visible-cue-neural",
        "--device", "cpu",
    ])
    assert rc == 0
    summary_md = (out_dir / "detailed_eval_summary.md").read_text(encoding="utf-8")
    assert "n/a" in summary_md  # rendered cleanly without None:.4f formatting crash

    diag = json.loads((out_dir / "matched_controls_and_diagnostics.json").read_text(encoding="utf-8"))
    vstat = diag["visible_cue_neural_participant_status"][0]
    assert vstat["status"] == "unscorable"
    assert vstat["unscorable_reason"] == "single_class_calibration_only_mi"
    assert diag["common_id_vs_full_1s_classical"]["participants"][0]["status"] == "unscorable"
    assert diag["common_id_vs_full_1s_classical"]["participants"][0]["unscorable_reason"] == "single_class_calibration_only_mi"

    ssm = json.loads((out_dir / "session_seed_metrics.json").read_text(encoding="utf-8"))
    vis_neural_rows = [
        r for r in ssm["session_rows"] if r["endpoint"] == "visible_cue_p1999ms_2s" and r["method"] != "classical_riemannian_lda"
    ]
    assert len(vis_neural_rows) == 9  # 3 neural methods x 3 seeds on S1_Session_2
    assert all(r["unscorable_reason"] == "single_class_calibration_only_mi" and r["auc_full_precision"] is None for r in vis_neural_rows)
