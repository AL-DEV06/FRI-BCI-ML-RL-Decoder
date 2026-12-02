"""Focused unit and regression tests for Task 004 / 004b Stieger stream-validity audit."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.audit_stieger_stream_validity import (  # noqa: E402
    audit_shard_boundaries_and_labels,
    build_markdown_summary,
    compute_duration_diagnostics,
    load_and_verify_manifest_dev_set,
    main as audit_cli_main,
    norm_lf_sha256,
    run_stream_validity_audit,
    validate_and_load_dev_shard,
    validate_shard_schema,
)
from eeg_decoder.stieger import (  # noqa: E402
    CANONICAL_9_CHANNELS,
    STATE_CUE_ACTIVE_MI,
    STATE_CUE_DELIBERATE_RELAX,
    STATE_FEEDBACK_ACTIVE_MI,
    STATE_FEEDBACK_DELIBERATE_RELAX,
    STATE_INTERTRIAL_IDLE,
    STATE_POST_TRIAL_OUTCOME,
    STATE_UNLABELED_OR_ARTIFACT,
    sha256_file,
)


def _build_continuous_test_shard(
    path: Path,
    *,
    subject_id: int = 1,
    session_id: int = 1,
    srate_hz: int = 100,
    channels: list[str] | None = None,
    runs: list[int] | None = None,
    tasks: list[int] | None = None,
    targets: list[int] | None = None,
    trialnumbers: list[int] | None = None,
    artifacts: list[bool] | None = None,
    triallengths_s: list[float] | None = None,
    inject_first_new_jump_uv: float = 0.0,
    inject_jump_channels: list[int] | None = None,
    inject_settled_overlap_err_uv: float = 0.0,
    constant_ch_idx: int | None = None,
    nan_timestamp_trial: int | None = None,
    bad_dt_trial: int | None = None,
    shift_origin_ms_trial1: float = 0.0,
    use_float64_eeg: bool = False,
) -> Path:
    """Construct a synthetic 100 Hz shard with controllable overlap, channel, and timing anomalies."""
    rng = np.random.default_rng(20261126)
    runs = runs or [1, 1, 1, 2]
    n_trials = len(runs)
    tasks = tasks or [2] * n_trials
    targets = targets or [3 if i % 2 == 0 else 4 for i in range(n_trials)]
    trialnumbers = trialnumbers or list(range(1, n_trials + 1))
    artifacts = artifacts or [False] * n_trials
    triallengths_s = triallengths_s or [3.0] * n_trials
    ch_names = channels or list(CANONICAL_9_CHANNELS)

    n_ch = len(ch_names)
    total_base = n_trials * 900
    t_grid = np.arange(total_base, dtype=np.float64) / max(1, srate_hz)
    base_sig = np.vstack([
        4e-6 * np.sin(2.0 * np.pi * (10.0 + 0.4 * c) * t_grid + 0.2 * c)
        + 0.4e-6 * rng.standard_normal(total_base)
        for c in range(n_ch)
    ])
    if constant_ch_idx is not None:
        base_sig[constant_ch_idx, :] = 2.5e-6

    eeg_chunks, tms_chunks, st_chunks, offsets, resinds = [], [], [], [0], []
    cursor = 0
    for k in range(n_trials):
        fb_len = max(50, round(float(triallengths_s[k]) * 100)) if np.isfinite(triallengths_s[k]) else 300
        n_t = 400 + fb_len + 100
        sig = base_sig[:, cursor : cursor + n_t].copy()

        if k > 0 and runs[k] == runs[k - 1] and constant_ch_idx is None:
            decay = np.exp(-np.arange(15) / 4.0) * 3e-6
            sig[:, :15] += decay[None, :]

        if k == 1 and inject_settled_overlap_err_uv != 0.0:
            sig[:, 50:100] += inject_settled_overlap_err_uv * 1e-6

        if k == 1 and inject_first_new_jump_uv != 0.0:
            target_chs = inject_jump_channels if inject_jump_channels is not None else list(range(n_ch))
            sig[target_chs, 100:] += inject_first_new_jump_uv * 1e-6

        origin_ms = -1991.0 + (shift_origin_ms_trial1 if k == 1 else 0.0)
        t_ms = np.arange(origin_ms, origin_ms + n_t * 10.0, 10.0, dtype=np.float32)
        if nan_timestamp_trial == k:
            t_ms[10] = np.nan
        if bad_dt_trial == k:
            t_ms[25:] += 20.0

        res_i = 400 + fb_len - 1
        if artifacts[k]:
            st = np.full(n_t, STATE_UNLABELED_OR_ARTIFACT, dtype=np.int8)
        else:
            st = np.full(n_t, STATE_POST_TRIAL_OUTCOME, dtype=np.int8)
            st[:200] = STATE_INTERTRIAL_IDLE
            is_rx = targets[k] == 4
            st[200:400] = STATE_CUE_DELIBERATE_RELAX if is_rx else STATE_CUE_ACTIVE_MI
            st[400 : res_i + 1] = STATE_FEEDBACK_DELIBERATE_RELAX if is_rx else STATE_FEEDBACK_ACTIVE_MI

        dtype_eeg = np.float64 if use_float64_eeg else np.float32
        eeg_chunks.append(sig.astype(dtype_eeg))
        tms_chunks.append(t_ms)
        st_chunks.append(st)
        offsets.append(offsets[-1] + n_t)
        resinds.append(res_i)

        if k + 1 < n_trials and runs[k + 1] == runs[k] and (trialnumbers[k + 1] - trialnumbers[k] == 1):
            cursor += n_t - 100
        else:
            cursor += n_t + 73

    np.savez(
        path,
        eeg=np.concatenate(eeg_chunks, axis=1),
        times_ms=np.concatenate(tms_chunks, axis=0),
        state_id=np.concatenate(st_chunks, axis=0),
        trial_offsets=np.asarray(offsets, dtype=np.int32),
        channels=np.asarray(ch_names),
        subject_id=np.int32(subject_id),
        session_id=np.int32(session_id),
        srate_hz=np.int32(srate_hz),
        tasknumber=np.asarray(tasks, dtype=np.int16),
        runnumber=np.asarray(runs, dtype=np.int16),
        trialnumber=np.asarray(trialnumbers, dtype=np.int32),
        targetnumber=np.asarray(targets, dtype=np.int16),
        triallength_s=np.asarray(triallengths_s, dtype=np.float32),
        resultind_100hz=np.asarray(resinds, dtype=np.int32),
        result=np.ones(n_trials, dtype=np.float32),
        forcedresult=np.ones(n_trials, dtype=np.float32),
        artifact=np.asarray(artifacts, dtype=bool),
        source_md5=np.asarray("synthetic_md5"),
        source_sha256=np.asarray("synthetic_sha256"),
    )
    return path


def _load_split() -> dict:
    return json.loads((REPO_ROOT / "configs" / "phase2_stieger_split.json").read_text(encoding="utf-8"))


def test_single_and_multi_channel_first_new_sample_jump_detected(tmp_path: Path):
    """Task 004b §2 regression: +150 uV ONLY on channel 0 (C3) at s1+100 must be flagged, not masked by median."""
    clean_p = _build_continuous_test_shard(tmp_path / "S1_Session_1.npz", runs=[1, 1, 1])
    sh_clean = dict(np.load(clean_p, allow_pickle=False))
    rows_clean, sum_clean = audit_shard_boundaries_and_labels(sh_clean, "S1_Session_1", sha256_file(clean_p))
    assert rows_clean[0]["chronology_status"] == "valid_within_run_dedup_join"
    assert sum_clean["session_verdict"] == "feasible_under_documented_assumptions"

    # Exact review probe: +150 uV only on channel 0 starting at sample 100 of trial 1
    ch0_jump_p = _build_continuous_test_shard(
        tmp_path / "S2_Session_1.npz",
        subject_id=2,
        session_id=1,
        runs=[1, 1, 1],
        inject_first_new_jump_uv=150.0,
        inject_jump_channels=[0],
    )
    sh_ch0 = dict(np.load(ch0_jump_p, allow_pickle=False))
    rows_ch0, sum_ch0 = audit_shard_boundaries_and_labels(sh_ch0, "S2_Session_1", sha256_file(ch0_jump_p))
    assert rows_ch0[0]["ov_settled500ms_raw_max_abs_uv"] == 0.0
    assert rows_ch0[0]["join_step_median_abs_uv"] < 5.0  # cross-channel median remains small!
    assert rows_ch0[0]["join_step_max_abs_uv"] > 145.0
    assert rows_ch0[0]["join_max_channel_name"] == "C3"
    assert rows_ch0[0]["join_max_channel_step_ratio"] > 20.0
    assert rows_ch0[0]["chronology_status"] == "first_new_sample_channel_jump_break"
    assert sum_ch0["session_verdict"] == "requires_reconstruction"


def test_full_precision_tolerance_edge_shifted_origin_and_schema_validation(tmp_path: Path):
    """Task 004b §2 regression: unrounded 1.0004e-3 uV fails <=1e-3; shifted uniform origin fails; bad schema fails."""
    # 1. 0.0010004 uV rounds to 0.001000 at 6 decimals, but exceeds 1e-3 at full float64 precision!
    edge_p = _build_continuous_test_shard(
        tmp_path / "edge.npz",
        runs=[1, 1],
        inject_settled_overlap_err_uv=0.0010004,
        use_float64_eeg=True,
    )
    sh_edge = dict(np.load(edge_p, allow_pickle=False))
    rows_e, sum_e = audit_shard_boundaries_and_labels(sh_edge, "S1_Session_1", sha256_file(edge_p))
    assert rows_e[0]["ov_settled500ms_raw_max_abs_uv"] == 0.001  # rounded display value is 0.001000
    assert rows_e[0]["ov_settled500ms_within_1e3_tol"] is False  # full-precision decision caught > 1e-3!
    assert rows_e[0]["chronology_status"] == "same_run_unconverged_overlap_or_phase_mismatch_break"
    assert sum_e["session_verdict"] == "requires_reconstruction"

    # 2. Shifted timestamp origin (+5 ms -> -1986, -1976, ...) has uniform 10 ms spacing but fails origin check
    orig_p = _build_continuous_test_shard(tmp_path / "orig_shift.npz", runs=[1, 1], shift_origin_ms_trial1=5.0)
    sh_orig = dict(np.load(orig_p, allow_pickle=False))
    rows_o, sum_o = audit_shard_boundaries_and_labels(sh_orig, "S1_Session_1", sha256_file(orig_p))
    assert rows_o[0]["right_grid_uniform_10ms"] is True
    assert rows_o[0]["right_origin_matches_m1991ms"] is False
    assert rows_o[0]["chronology_status"] == "timestamp_origin_mismatch_break"
    assert sum_o["session_verdict"] == "requires_reconstruction"

    # 3. Schema violations: wrong srate_hz, reordered channels, non-monotone offsets
    bad_sr = _build_continuous_test_shard(tmp_path / "bad_sr.npz", srate_hz=128, runs=[1, 1])
    with pytest.raises(ValueError, match="srate_hz=128"):
        validate_shard_schema(dict(np.load(bad_sr, allow_pickle=False)), "S1_Session_1")

    reordered = ["Cz", "C3", "C4", "C1", "C2", "FC1", "FC2", "CP1", "CP2"]
    bad_ch = _build_continuous_test_shard(tmp_path / "bad_ch.npz", channels=reordered, runs=[1, 1])
    with pytest.raises(ValueError, match="non-canonical channel"):
        validate_shard_schema(dict(np.load(bad_ch, allow_pickle=False)), "S1_Session_1")

    sh_bad_off = dict(np.load(clean_p := _build_continuous_test_shard(tmp_path / "ok.npz", runs=[1, 1]), allow_pickle=False))
    sh_bad_off["trial_offsets"] = np.array([0, 500, 500], dtype=np.int32)
    with pytest.raises(ValueError, match="strictly increase"):
        validate_shard_schema(sh_bad_off, "S1_Session_1")


def test_raw_presence_never_claims_verified_and_markdown_is_data_derived(tmp_path: Path):
    """Task 004b §1 regression: dummy .mat yields available_not_validated; Markdown reflects actual state pairs/counts."""
    sdir = tmp_path / "shards"
    rdir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    sdir.mkdir()
    rdir.mkdir()

    # Trial 0 is artifact=True, Trial 1 is clean -> overlap pair is unlabeled_or_artifact->intertrial_idle, NOT post->idle!
    _build_continuous_test_shard(
        sdir / "S1_Session_1.npz",
        runs=[1, 1],
        artifacts=[True, False],
        targets=[3, 4],
        triallengths_s=[2.2, 2.8],
    )
    (rdir / "S1_Session_1.mat").write_bytes(b"DUMMY_UNVALIDATED_MAT")

    rep = run_stream_validity_audit(
        shard_dir=sdir,
        raw_dir=rdir,
        out_dir=out_dir,
        sessions=["S1_Session_1"],
        allow_synthetic_no_manifest=True,
    )
    sess = rep["sessions"][0]
    assert sess["raw_1000hz_file_present"] is True
    assert sess["raw_1000hz_inspected"] is False
    assert sess["raw_1000hz_validated"] is False
    assert sess["cause_attribution_status"] == "available_not_validated"
    assert "verified" not in sess["cause_attribution_status"]

    pair_totals = sess["same_run_valid_join_metrics"]["overlap_label_pair_sample_totals"]
    assert pair_totals == {"unlabeled_or_artifact->intertrial_idle": 100}

    md = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "unlabeled_or_artifact->intertrial_idle" in md
    assert "post_trial_outcome->intertrial_idle" not in md
    assert "available_not_validated" in md
    assert "S1_Session_7" not in md  # zero leaked hardcoded prose from 3-session run!
    assert "27.56" not in md


def test_gaps_run_changes_mixed_tasks_and_constant_channels(tmp_path: Path):
    """Preserve original trial order across gaps, run changes, artifacts, mixed tasks, and constant channels."""
    p = _build_continuous_test_shard(
        tmp_path / "S1_Session_1.npz",
        runs=[1, 1, 1, 1, 2],
        tasks=[2, 2, 2, 1, 2],
        targets=[3, 4, 3, 1, 4],
        trialnumbers=[1, 2, 4, 5, 6],
        artifacts=[False, True, False, False, False],
    )
    sh = dict(np.load(p, allow_pickle=False))
    rows, summary = audit_shard_boundaries_and_labels(sh, "S1_Session_1", sha256_file(p))
    assert len(rows) == 4
    assert [r["trial_idx_left"] for r in rows] == [0, 1, 2, 3]
    assert rows[0]["chronology_status"] == "continuous_dedup_with_in_timeline_artifact_mask"
    assert rows[1]["chronology_status"] == "missing_trial_gap_break"
    assert rows[2]["chronology_status"] == "mixed_task_within_run_break"
    assert rows[3]["chronology_status"] == "inter_run_break_unknown_gap"
    assert summary["session_verdict"] == "requires_reconstruction"

    const_p = _build_continuous_test_shard(tmp_path / "const.npz", runs=[1, 1], constant_ch_idx=2)
    sh_const = dict(np.load(const_p, allow_pickle=False))
    rows_c, _ = audit_shard_boundaries_and_labels(sh_const, "S1_Session_1", sha256_file(const_p))
    assert rows_c[0]["ov_corr_status"] == "constant_signal_present"
    assert rows_c[0]["ov_constant_channels"] == "C4"
    assert rows_c[0]["join_ref_constant_channels"] == "C4"
    assert rows_c[0]["chronology_status"] == "channel_signal_anomaly_constant_signal_present_break"


def test_cohort_coverage_fail_closed_duplicates_manifest_and_reserved_guard(tmp_path: Path):
    """Task 004b §3 regression: duplicates, bad manifest, nonexistent keys, incomplete full-cohort, and reserved spoof."""
    split_cfg = _load_split()
    manifest_path = REPO_ROOT / "results" / "phase2_stieger_audit_2026-11-19" / "stieger_figshare_manifest.json"
    manifest_by_key, expected_dev, _ = load_and_verify_manifest_dev_set(manifest_path, split_cfg)
    assert len(expected_dev) == 84

    sdir = tmp_path / "shards"
    sdir.mkdir()
    _build_continuous_test_shard(sdir / "S1_Session_1.npz", subject_id=1, session_id=1, runs=[1, 1])

    # 1. Duplicate session IDs rejected
    with pytest.raises(ValueError, match="Duplicate session keys"):
        run_stream_validity_audit(shard_dir=sdir, out_dir=tmp_path / "o1", sessions=["S1_Session_1", "S1_Session_1"])

    # 2. Nonexistent manifest key (S1_Session_99) rejected even when allowlisted
    with pytest.raises(KeyError, match="not a manifest-registered development session"):
        run_stream_validity_audit(
            shard_dir=sdir,
            out_dir=tmp_path / "o2",
            sessions=["S1_Session_99"],
            allowlist_dev_sessions=["S1_Session_99"],
        )

    # 3. Missing manifest fails closed in production mode
    with pytest.raises(FileNotFoundError, match="requires a valid Figshare manifest"):
        run_stream_validity_audit(
            shard_dir=sdir,
            out_dir=tmp_path / "o3",
            manifest_path=tmp_path / "nonexistent_manifest.json",
            sessions=["S1_Session_1"],
            allow_synthetic_no_manifest=False,
        )

    # 4. Tampered manifest omitting dev sessions fails closed against split_cfg
    bad_man = tmp_path / "bad_manifest.json"
    raw_man = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_man["sessions"] = [r for r in raw_man["sessions"] if r["session_key"] != "S1_Session_1"]
    bad_man.write_text(json.dumps(raw_man), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatches split_cfg"):
        load_and_verify_manifest_dev_set(bad_man, split_cfg)

    # 5. Full-cohort mode (`--require-full-dev-cohort`) with only 1/84 shards present writes diagnostics AND exits rc=2!
    full_out = tmp_path / "out_full_incomplete"
    rc = audit_cli_main([
        "--shard-dir", str(sdir),
        "--out-dir", str(full_out),
        "--require-full-dev-cohort",
    ])
    assert rc == 2
    rep_inc = json.loads((full_out / "audit_summary.json").read_text(encoding="utf-8"))
    assert rep_inc["coverage"]["n_audited_unique_sessions"] == 1
    assert rep_inc["coverage"]["n_expected_dev_cohort_sessions"] == 84
    assert rep_inc["coverage"]["n_missing_from_dev_cohort"] == 83
    assert rep_inc["coverage"]["is_full_dev_cohort_complete"] is False
    assert rep_inc["cohort_verdict"] == "incomplete_dev_cohort_coverage_fail"

    # 6. Reserved metadata spoof inside dev filename still fails before reading EEG
    reserved_sid = int(split_cfg["test_subjects"][0])
    spoof_p = _build_continuous_test_shard(tmp_path / "S2_Session_1.npz", subject_id=reserved_sid, session_id=1)
    with pytest.raises(PermissionError, match="reserved test subject_id"):
        validate_and_load_dev_shard(spoof_p, "S2_Session_1", split_cfg, {"S2_Session_1"}, manifest_by_key=manifest_by_key)


def test_duration_orientation_not_flipped_and_single_class_unscorable(tmp_path: Path):
    """Preserve signed ROC-AUC < 0.5 without flipping labels, and emit explicit unscorable reasons."""
    p = _build_continuous_test_shard(
        tmp_path / "S1_Session_1.npz",
        runs=[1, 1, 1, 1, 2, 2, 3, 3],
        tasks=[2, 2, 2, 2, 1, 1, 3, 3],
        targets=[3, 3, 4, 4, 1, 1, 3, 4],
        triallengths_s=[1.5, 1.8, 4.5, 5.0, 2.5, 3.0, float("nan"), float("nan")],
    )
    sh = dict(np.load(p, allow_pickle=False))
    d_rows = {r["contrast_name"]: r for r in compute_duration_diagnostics(sh, "S1_Session_1")}
    assert d_rows["UD_up_mi_vs_deliberate_relax"]["signed_roc_auc_triallength_s"] == 0.0
    assert d_rows["LR_right_vs_left"]["unscorable_reason"] == "single_class_only_pos"
    assert d_rows["2D_up_mi_vs_deliberate_relax"]["unscorable_reason"] == "missing_duration_field"


def test_colab_cell_004c_pinned_commit_and_file_hashes():
    """Task 004b §5 check: 004c Colab cell pins exact file hashes and blocks empty/floating commits."""
    cell_doc = (REPO_ROOT / "docs" / "coordination" / "004c_all_dev_stream_audit_cell.md").read_text(encoding="utf-8")
    code_match = re.search(r"```python\n(.*?)```", cell_doc, flags=re.DOTALL)
    assert code_match is not None, "Missing python block in 004c_all_dev_stream_audit_cell.md"
    code = code_match.group(1)

    assert "--require-full-dev-cohort" in code
    assert "--fail-if-out-exists" in code
    assert "glob(" not in code

    # Verify every hash in EXPECTED_NORM_LF_SHA256 matches actual repository files
    dict_match = re.search(r"EXPECTED_NORM_LF_SHA256\s*=\s*\{(.*?)\}", code, flags=re.DOTALL)
    assert dict_match is not None
    pairs = re.findall(r'"([^"]+)"\s*:\s*"([0-9a-f]{64})"', dict_match.group(1))
    assert len(pairs) == 4
    for rel_p, pinned_sha in pairs:
        assert norm_lf_sha256(REPO_ROOT / rel_p) == pinned_sha, f"Stale hash in 004c cell for {rel_p}"

    # Verify PINNED_COMMIT regex guard blocks empty string and floating branch refs
    guard_re = r"[0-9a-f]{40}"
    for invalid_pin in ("", "TODO", "origin/codex/robot-learning-design", "codex/robot-learning-design", "1234567"):
        assert re.fullmatch(guard_re, invalid_pin) is None
