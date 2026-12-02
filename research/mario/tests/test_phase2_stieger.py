"""Tests for Phase 2 Stieger manifest, strict causality adapter, resumable trainer, and notebook."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.io import savemat

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.audit_phase2_v2_bundle import audit_reserved_test_isolation  # noqa: E402
from eeg_decoder import phase2_train  # noqa: E402
from eeg_decoder.stieger import (  # noqa: E402
    CANONICAL_9_CHANNELS,
    STATE_CUE_ACTIVE_MI,
    STATE_CUE_DELIBERATE_RELAX,
    STATE_FEEDBACK_ACTIVE_MI,
    STATE_FEEDBACK_DELIBERATE_RELAX,
    STATE_INTERTRIAL_IDLE,
    STATE_POST_TRIAL_OUTCOME,
    STATE_UNLABELED_OR_ARTIFACT,
    extract_causal_windows,
    inspect_and_convert_mat,
    load_stieger_shard,
    sha256_file,
    validate_split_config,
)


def _make_synthetic_stieger_mat(
    path: Path,
    rng: np.random.Generator,
    perturb_trial0_after_idx: int | None = None,
) -> Path:
    n_ch = 62
    labels = [f"CH{i+1}" for i in range(n_ch)]
    # Place canonical channels using lowercase 'Cz' to test case-insensitive matching
    placed = [17, 19, 25, 26, 27, 28, 29, 35, 37]
    names = ["FC1", "FC2", "C3", "C1", "Cz", "C2", "C4", "CP1", "CP2"]
    for idx, nm in zip(placed, names):
        labels[idx] = "cz" if nm == "Cz" else nm

    targets = [1, 4, 2, 3]  # Right(MI), Down(Deliberate Relax), Left(MI), Up(MI)
    runs = [1, 1, 2, 2]
    artifacts = [0, 0, 0, 1]
    resinds = [7000, 6800, 7200, 6500]  # feedback 3.0s, 2.8s, 3.2s, 2.5s

    data_cells = np.empty((1, 4), dtype=object)
    time_cells = np.empty((1, 4), dtype=object)
    px_cells = np.empty((1, 4), dtype=object)
    py_cells = np.empty((1, 4), dtype=object)
    td_recs = []

    for k in range(4):
        n_t = resinds[k] + 1000
        tms = np.arange(-2000, -2000 + n_t, dtype=np.float64)
        # Smooth oscillatory EEG in 10-20 Hz so covariance & filters behave realistically
        t_s = np.arange(n_t, dtype=np.float64) / 1000.0
        sig = np.vstack([
            10.0 * np.sin(2.0 * np.pi * (10.0 + 0.3 * c) * t_s + 0.2 * c + k)
            + 2.0 * rng.standard_normal(n_t)
            for c in range(n_ch)
        ])
        if k == 0 and perturb_trial0_after_idx is not None:
            sig[:, perturb_trial0_after_idx:] += 500.0
        px = np.full(n_t, np.nan)
        py = np.full(n_t, np.nan)
        px[4000 : resinds[k]] = 0.5
        py[4000 : resinds[k]] = 0.5

        data_cells[0, k] = sig
        time_cells[0, k] = tms.reshape(1, -1)
        px_cells[0, k] = px.reshape(1, -1)
        py_cells[0, k] = py.reshape(1, -1)
        td_recs.append((
            np.array([[1 if k < 2 else 2]], dtype=np.int16),
            np.array([[runs[k]]], dtype=np.int16),
            np.array([[k + 1]], dtype=np.int16),
            np.array([[targets[k]]], dtype=np.int16),
            np.array([[(resinds[k] - 4000) / 1000.0]]),
            np.array([[targets[k]]], dtype=np.float64),
            np.array([[resinds[k]]], dtype=np.int32),
            np.array([[1.0]]),
            np.array([[1.0]]),
            np.array([[artifacts[k]]], dtype=np.uint8),
        ))

    td_dtype = np.dtype([
        ("tasknumber", "O"),
        ("runnumber", "O"),
        ("trialnumber", "O"),
        ("targetnumber", "O"),
        ("triallength", "O"),
        ("targethitnumber", "O"),
        ("resultind", "O"),
        ("result", "O"),
        ("forcedresult", "O"),
        ("artifact", "O"),
    ])
    td_arr = np.array([td_recs], dtype=td_dtype)
    label_arr = np.empty((len(labels), 1), dtype=object)
    for idx, lb in enumerate(labels):
        label_arr[idx, 0] = lb
    chaninfo = {"label": label_arr, "noisechan": np.array([["6"]], dtype=object)}
    meta = {"age": 30, "gender": "F", "handedness": "R", "MBSRsubject": 1, "date": "20200101", "time": 10}
    bci = {
        "data": data_cells,
        "time": time_cells,
        "positionx": px_cells,
        "positiony": py_cells,
        "SRATE": np.array([[1000.0]]),
        "TrialData": td_arr,
        "metadata": meta,
        "chaninfo": chaninfo,
    }
    savemat(str(path), {"BCI": bci})
    return path


def _make_synthetic_shard(path: Path, subject_id: int, session_id: int, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    n_trials = 20
    srate = 100
    n_ch = 9
    chunks_eeg, chunks_t, chunks_s, offsets = [], [], [], [0]
    resind_100, targets, tasks, runs = [], [], [], []
    for k in range(n_trials):
        n_t = 900  # 9.0s aligned to 100 Hz decim_start=9 (-1991..-1, 9..1999, 2009..5999, 6009..6999)
        t_ms = np.arange(-1991, -1991 + n_t * 10, 10, dtype=np.float32)
        t_s = np.arange(n_t, dtype=np.float64) / srate
        tgt = [1, 2, 3, 4][k % 4]
        freq = 12.0 if tgt in (1, 2, 3) else 10.0
        sig = np.vstack([
            (3e-6 if tgt in (1, 2, 3) else 1.5e-6) * np.sin(2 * np.pi * freq * t_s + 0.3 * c + 0.1 * k)
            + 0.5e-6 * rng.standard_normal(n_t)
            for c in range(n_ch)
        ]).astype(np.float32)
        st = np.full(n_t, STATE_POST_TRIAL_OUTCOME, dtype=np.int8)
        st[t_ms < 0] = STATE_INTERTRIAL_IDLE
        is_relax = tgt == 4
        st[(t_ms >= 0) & (t_ms < 2000)] = STATE_CUE_DELIBERATE_RELAX if is_relax else STATE_CUE_ACTIVE_MI
        st[(t_ms >= 2000) & (np.arange(n_t) < 800)] = (
            STATE_FEEDBACK_DELIBERATE_RELAX if is_relax else STATE_FEEDBACK_ACTIVE_MI
        )
        chunks_eeg.append(sig)
        chunks_t.append(t_ms)
        chunks_s.append(st)
        offsets.append(offsets[-1] + n_t)
        resind_100.append(799)
        targets.append(tgt)
        tasks.append(1 if tgt in (1, 2) else 2)
        runs.append(1 if k < 10 else 2)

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
        triallength_s=np.full(n_trials, 4.0, dtype=np.float32),
        resultind_100hz=np.asarray(resind_100, dtype=np.int32),
        result=np.ones(n_trials, dtype=np.float32),
        forcedresult=np.ones(n_trials, dtype=np.float32),
        artifact=np.zeros(n_trials, dtype=bool),
        source_md5=np.asarray("synthetic"),
        source_sha256=np.asarray("synthetic"),
    )
    return path


def test_stieger_split_and_training_configs_invariants():
    split_cfg = json.loads((REPO_ROOT / "configs" / "phase2_stieger_split.json").read_text(encoding="utf-8"))
    validate_split_config(split_cfg)
    assert len(split_cfg["dev_subjects"]) == 8
    assert len(split_cfg["test_subjects"]) == 10
    assert len(split_cfg["source_train_subjects_order"]) == 44
    assert len(split_cfg["source_scales"]["scale_10pct"]) == 4
    assert len(split_cfg["source_scales"]["scale_30pct"]) == 13
    assert len(split_cfg["source_scales"]["scale_100pct"]) == 44

    train_cfg = json.loads((REPO_ROOT / "configs" / "phase2_training.json").read_text(encoding="utf-8"))
    assert train_cfg["preprocessing"]["channels"] == CANONICAL_9_CHANNELS
    assert train_cfg["preprocessing"]["primary_window_s"] == 2.0
    assert set(train_cfg["source_pretraining"]["classes"].keys()) == {"0", "1", "2"}
    assert train_cfg["source_pretraining"]["scales"] == ["scale_10pct", "scale_30pct", "scale_100pct"]
    assert train_cfg["source_pretraining"]["seeds"] == [0, 1, 2]
    assert "BCICIV-1" in train_cfg["target_calibration_and_evaluation"]["evaluation_endpoints"]["historical_dev_reference"]


def test_audit_artifacts_and_sha256_manifest():
    audit_dir = REPO_ROOT / "results" / "phase2_stieger_audit_2026-11-19"
    sums_path = audit_dir / "SHA256SUMS.json"
    assert sums_path.is_file()
    sums = json.loads(sums_path.read_text(encoding="utf-8"))
    expected_files = {"stieger_figshare_manifest.json", "audit_metrics.json", "summary.md", "cpu_smoke_test.json"}
    assert expected_files <= set(sums["files"].keys())
    for rel, expected_sha in sums["files"].items():
        fp = audit_dir / rel
        assert fp.is_file(), f"Missing audited artifact {fp}"
        assert sha256_file(fp) == expected_sha

    audit = json.loads((audit_dir / "audit_metrics.json").read_text(encoding="utf-8"))
    assert audit["audited_session_keys"] == ["S1_Session_1", "S1_Session_7", "S2_Session_1"]
    assert audit["corpus_summary"]["n_subjects"] == 62
    assert audit["corpus_summary"]["n_sessions"] == 598
    for sess in audit["sessions"]:
        assert sess["non_finite_canonical_samples"] == 0
        assert sess["state_minutes"]["feedback_deliberate_relax"] > 0.0
        assert sess["state_minutes"]["feedback_active_mi"] > 0.0
        assert sess["state_minutes"]["intertrial_idle"] > 0.0


def test_synthetic_stieger_mat_roundtrip_and_strict_causality(tmp_path):
    rng = np.random.default_rng(12345)
    t_cut_1000hz = 6200  # corresponds to t_ms = 4200 ms inside feedback of trial 0
    mat_orig = _make_synthetic_stieger_mat(tmp_path / "orig.mat", rng)
    rng_same = np.random.default_rng(12345)
    mat_pert = _make_synthetic_stieger_mat(tmp_path / "pert.mat", rng_same, perturb_trial0_after_idx=t_cut_1000hz)

    rep_o = inspect_and_convert_mat(mat_orig, tmp_path / "orig.npz", subject_id=99, session_id=1)
    rep_p = inspect_and_convert_mat(mat_pert, tmp_path / "pert.npz", subject_id=99, session_id=1)
    assert rep_o["noisechan_resolved"] == ["CH6"]
    assert rep_o["noisy_canonical_channels"] == []
    assert rep_o["artifact_trials"] == 1

    sh_o = load_stieger_shard(tmp_path / "orig.npz")
    sh_p = load_stieger_shard(tmp_path / "pert.npz")
    states = set(sh_o["state_id"].tolist())
    assert {
        STATE_INTERTRIAL_IDLE,
        STATE_CUE_ACTIVE_MI,
        STATE_CUE_DELIBERATE_RELAX,
        STATE_FEEDBACK_ACTIVE_MI,
        STATE_FEEDBACK_DELIBERATE_RELAX,
        STATE_POST_TRIAL_OUTCOME,
        STATE_UNLABELED_OR_ARTIFACT,
    } == states

    # Strictly verify future samples beyond 100 Hz cutoff in trial 0 cause ZERO change <= cutoff
    s0, e0 = int(sh_o["trial_offsets"][0]), int(sh_o["trial_offsets"][1])
    t0 = sh_o["times_ms"][s0:e0]
    cutoff_ms = float(sh_o["times_ms"][s0 + (t_cut_1000hz - 10) // 10 - 1])
    le_mask = np.zeros(sh_o["eeg"].shape[1], dtype=bool)
    le_mask[s0:e0] = t0 <= cutoff_ms
    assert np.max(np.abs(sh_o["eeg"][:, le_mask] - sh_p["eeg"][:, le_mask])) == 0.0

    # Windowed extraction also preserves exact 0.0 causality for all windows ending <= cutoff_ms
    w_o = extract_causal_windows(sh_o, window_s=1.0, step_s=0.25, use_step_zi=True)
    w_p = extract_causal_windows(sh_p, window_s=1.0, step_s=0.25, use_step_zi=True)
    w_mask = (w_o["trial_idx"] == 0) & (w_o["times_ms"] <= cutoff_ms)
    assert np.any(w_mask)
    assert np.max(np.abs(w_o["X"][w_mask] - w_p["X"][w_mask])) == 0.0


def test_phase2_train_checkpoint_verify_and_resume_equivalence(tmp_path):
    sh_dir = tmp_path / "shards"
    work_dir = tmp_path / "work"
    drive_dir = tmp_path / "drive"
    sh_dir.mkdir()
    tr1 = _make_synthetic_shard(sh_dir / "S90_Session_1.npz", 90, 1, seed=10)
    tr2 = _make_synthetic_shard(sh_dir / "S91_Session_1.npz", 91, 1, seed=20)
    va1 = _make_synthetic_shard(sh_dir / "S92_Session_1.npz", 92, 1, seed=30)

    # First run: stop cleanly after 2 updates
    rc1 = phase2_train.main([
        "train",
        "--shard-dir", str(sh_dir),
        "--work-dir", str(work_dir),
        "--drive-dir", str(drive_dir),
        "--train-shards", str(tr1), str(tr2),
        "--val-shards", str(va1),
        "--job-id", "unit_test_job",
        "--seed", "0",
        "--window-s", "1.0",
        "--max-updates", "4",
        "--stop-after-updates", "2",
        "--checkpoint-every", "2",
        "--eval-every", "2",
        "--batch-size", "16",
        "--device", "cpu",
    ])
    assert rc1 == 0
    st1 = json.loads((drive_dir / "unit_test_job" / "job_state.json").read_text(encoding="utf-8"))
    assert st1["step"] == 2
    assert st1["status"] == "in_progress"
    assert st1["drive_verified"] is True
    assert sha256_file(drive_dir / "unit_test_job" / "ckpt_latest.pt") == st1["ckpt_latest_sha256"]

    # Second run: resume in fresh state to step 4
    rc2 = phase2_train.main([
        "train",
        "--shard-dir", str(sh_dir),
        "--work-dir", str(work_dir),
        "--drive-dir", str(drive_dir),
        "--train-shards", str(tr1), str(tr2),
        "--val-shards", str(va1),
        "--job-id", "unit_test_job",
        "--seed", "0",
        "--window-s", "1.0",
        "--max-updates", "4",
        "--checkpoint-every", "2",
        "--eval-every", "2",
        "--batch-size", "16",
        "--device", "cpu",
        "--resume",
    ])
    assert rc2 == 0
    st2 = json.loads((drive_dir / "unit_test_job" / "job_state.json").read_text(encoding="utf-8"))
    assert st2["step"] == 4
    assert st2["status"] == "completed"
    assert st2["drive_verified"] is True
    assert sha256_file(drive_dir / "unit_test_job" / "ckpt_latest.pt") == st2["ckpt_latest_sha256"]
    assert np.isfinite(st2["val_metrics"]["val_loss"])


def test_phase2_notebook_valid_json_ast_and_pinned_hashes():
    nb_path = REPO_ROOT / "notebooks" / "FRI_BCI_Phase2_EEG_Scaling.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    cells = nb["cells"]
    assert len(cells) >= 6
    code_sources = []
    for idx, cell in enumerate(cells):
        src = "".join(cell["source"])
        if cell["cell_type"] == "code":
            ast.parse(src, filename=f"{nb_path.name}:cell_{idx}")
            code_sources.append(src)
    joined_code = "\n".join(code_sources)
    assert "RUN_CAMPAIGN = False" in joined_code
    assert "RUN_EVAL_V2 = False" in joined_code
    for rel in (
        "eeg_decoder/neural.py",
        "eeg_decoder/stieger.py",
        "eeg_decoder/phase2_train.py",
        "analysis/audit_stieger_endpoints_v2.py",
        "configs/phase2_stieger_split.json",
        "configs/phase2_training.json",
        "configs/phase2_training_v2.json",
    ):
        norm_sha = hashlib.sha256((REPO_ROOT / rel).read_text(encoding="utf-8").encode()).hexdigest()
        assert norm_sha in joined_code


def test_v2_endpoint_audit_fixtures_and_config():
    v2_cfg = json.loads((REPO_ROOT / "configs" / "phase2_training_v2.json").read_text(encoding="utf-8"))
    assert v2_cfg["source_pretraining"]["task_type"] == "v2_binary_ud"
    assert v2_cfg["source_pretraining"]["matched_update_budget"] == 20000
    assert v2_cfg["source_pretraining"]["effective_batch_size"] == 256
    rule = v2_cfg["aggregation_and_scale_rule"]["advance_13_to_44_rule"]
    assert rule["min_mean_auc_gain_over_stronger_baseline"] == 0.02
    assert rule["min_positive_paired_participants"] == 5

    v2_dir = REPO_ROOT / "results" / "phase2_stieger_audit_v2_2026-11-21"
    sums = json.loads((v2_dir / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for name, expected_sha in sums["files"].items():
        fp = v2_dir / name
        assert fp.is_file()
        assert sha256_file(fp) == expected_sha

    with (v2_dir / "per_trial_audit.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1350

    audit_sum = json.loads((v2_dir / "endpoint_audit_summary.json").read_text(encoding="utf-8"))
    by_sess = {s["session_key"]: s for s in audit_sum["sessions"]}
    expected = {
        "S1_Session_1": (450, 450, 56, 53, 71, 65),
        "S1_Session_7": (450, 450, 64, 41, 72, 61),
        "S2_Session_1": (450, 450, 60, 67, 70, 68),
    }
    for key, (v1_r, v1_all, mi39, rx39, mi29, rx29) in expected.items():
        s = by_sess[key]
        assert s["v1_idle_2s_windows_reaching_before_m1000"] == v1_r
        assert s["v1_idle_2s_windows_labeled_idle"] == v1_all
        ud = s["ud_counts"]
        assert (ud["primary_3999ms_imagery"], ud["primary_3999ms_relaxation"]) == (mi39, rx39)
        assert (ud["sens1s_2999ms_imagery"], ud["sens1s_2999ms_relaxation"]) == (mi29, rx29)


def test_phase2_cold_drive_only_resume_and_negative_guards(tmp_path):
    sh_dir = tmp_path / "shards"
    work_a = tmp_path / "work_a"
    work_b_empty = tmp_path / "work_b_empty"
    work_empty_missing = tmp_path / "work_missing"
    drive_dir = tmp_path / "drive"
    drive_empty = tmp_path / "drive_empty"
    sh_dir.mkdir()
    work_b_empty.mkdir()
    work_empty_missing.mkdir()
    drive_empty.mkdir()

    tr1 = _make_synthetic_shard(sh_dir / "S90_Session_1.npz", 90, 1, seed=101)
    va1 = _make_synthetic_shard(sh_dir / "S92_Session_1.npz", 92, 1, seed=102)

    # Negative 1: --resume with no checkpoint anywhere fails explicitly
    with pytest.raises(FileNotFoundError, match="Cannot --resume"):
        phase2_train.main([
            "train",
            "--config", str(REPO_ROOT / "configs" / "phase2_training_v2.json"),
            "--shard-dir", str(sh_dir),
            "--work-dir", str(work_empty_missing),
            "--drive-dir", str(drive_empty),
            "--train-shards", str(tr1),
            "--val-shards", str(va1),
            "--job-id", "missing_ckpt_job",
            "--seed", "0", "--max-updates", "4", "--batch-size", "16", "--effective-batch-size", "16",
            "--device", "cpu", "--resume",
        ])

    # Positive Part 1: train to step 2 in work_a
    rc1 = phase2_train.main([
        "train",
        "--config", str(REPO_ROOT / "configs" / "phase2_training_v2.json"),
        "--shard-dir", str(sh_dir),
        "--work-dir", str(work_a),
        "--drive-dir", str(drive_dir),
        "--train-shards", str(tr1),
        "--val-shards", str(va1),
        "--job-id", "cold_restore_job",
        "--seed", "0", "--window-s", "2.0", "--max-updates", "4", "--stop-after-updates", "2",
        "--checkpoint-every", "2", "--eval-every", "2", "--batch-size", "16", "--effective-batch-size", "16",
        "--device", "cpu",
    ])
    assert rc1 == 0
    assert (drive_dir / "cold_restore_job" / "ckpt_latest.pt").is_file()

    # Negative 3: wrong seed on --resume fails explicitly
    with pytest.raises(ValueError, match="seed"):
        phase2_train.main([
            "train",
            "--config", str(REPO_ROOT / "configs" / "phase2_training_v2.json"),
            "--shard-dir", str(sh_dir),
            "--work-dir", str(work_b_empty),
            "--drive-dir", str(drive_dir),
            "--train-shards", str(tr1),
            "--val-shards", str(va1),
            "--job-id", "cold_restore_job",
            "--seed", "1", "--window-s", "2.0", "--max-updates", "4",
            "--batch-size", "16", "--effective-batch-size", "16",
            "--device", "cpu", "--resume",
        ])

    # Positive Drive-only cold restore into fresh empty work_b_empty (clean up after checking)
    work_cold = tmp_path / "work_cold_clean"
    rc2 = phase2_train.main([
        "train",
        "--config", str(REPO_ROOT / "configs" / "phase2_training_v2.json"),
        "--shard-dir", str(sh_dir),
        "--work-dir", str(work_cold),
        "--drive-dir", str(drive_dir),
        "--train-shards", str(tr1),
        "--val-shards", str(va1),
        "--job-id", "cold_restore_job",
        "--seed", "0", "--window-s", "2.0", "--max-updates", "4",
        "--checkpoint-every", "2", "--eval-every", "2", "--batch-size", "16", "--effective-batch-size", "16",
        "--device", "cpu", "--resume",
    ])
    assert rc2 == 0
    st_fin = json.loads((drive_dir / "cold_restore_job" / "job_state.json").read_text(encoding="utf-8"))
    assert st_fin["step"] == 4 and st_fin["status"] == "completed" and st_fin["drive_verified"]
    assert st_fin["runtime"]["peak_host_ram_mb"] >= 0.0

    # Negative 4: mutated Drive checkpoint byte fails SHA-256 verification before loading
    ckpt_bytes = bytearray((drive_dir / "cold_restore_job" / "ckpt_latest.pt").read_bytes())
    ckpt_bytes[-1] ^= 0xFF
    (drive_dir / "cold_restore_job" / "ckpt_latest.pt").write_bytes(bytes(ckpt_bytes))
    work_tamper = tmp_path / "work_tamper"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        phase2_train.main([
            "train",
            "--config", str(REPO_ROOT / "configs" / "phase2_training_v2.json"),
            "--shard-dir", str(sh_dir),
            "--work-dir", str(work_tamper),
            "--drive-dir", str(drive_dir),
            "--train-shards", str(tr1),
            "--val-shards", str(va1),
            "--job-id", "cold_restore_job",
            "--seed", "0", "--window-s", "2.0", "--max-updates", "4",
            "--batch-size", "16", "--effective-batch-size", "16",
            "--device", "cpu", "--resume",
        ])

    # Negative 2: missing 1 dev shard out of 84 (real split & manifest) fails explicitly
    real_split = json.loads((REPO_ROOT / "configs" / "phase2_stieger_split.json").read_text(encoding="utf-8"))
    real_man = json.loads((REPO_ROOT / "results" / "phase2_stieger_audit_2026-11-19" / "stieger_figshare_manifest.json").read_text(encoding="utf-8"))
    sh_man_dir = tmp_path / "real_manifest_shards"
    sh_man_dir.mkdir()
    src10 = set(real_split["source_scales"]["scale_10pct"])
    dev_subs = set(real_split["dev_subjects"])
    dev_rows = [r for r in real_man["sessions"] if int(r["subject_id"]) in dev_subs]
    src_rows = [r for r in real_man["sessions"] if int(r["subject_id"]) in src10]
    for r in src_rows + dev_rows[:-1]:  # Leave out exactly 1 of 84 dev shards!
        (sh_man_dir / f"{r['session_key']}.npz").write_bytes(b"stub")
    ns = phase2_train.build_parser().parse_args([
        "train", "--scale", "scale_10pct", "--shard-dir", str(sh_man_dir), "--work-dir", str(tmp_path / "w_neg2")
    ])
    with pytest.raises(FileNotFoundError, match=r"Missing 1/84 dev shards"):
        phase2_train._resolve_job_shards(ns, real_split, real_man)


def test_phase2_v2_eval_and_scale_decision_synthetic(tmp_path):
    # Verify scale-to-44 decision thresholds directly
    rows_pass = [
        {"subject_id": s, "classical_riemannian_lda": 0.60, "scratch_eegnet": 0.58, "pretrained_scale_30pct": (0.63 if i < 5 else 0.59)}
        for i, s in enumerate([1, 2, 10, 11, 17, 22, 46, 53])
    ]
    dec_pass = phase2_train.compute_scale_decision(rows_pass)
    # 5*0.63 + 3*0.59 = 4.92 / 8 = 0.615 -> +0.015 (< 0.02!) -> should NOT pass!
    assert dec_pass["advance_to_scale_100pct_44_subjects"] is False

    rows_pass2 = [
        {"subject_id": s, "classical_riemannian_lda": 0.60, "scratch_eegnet": 0.58, "pretrained_scale_30pct": (0.64 if i < 5 else 0.595)}
        for i, s in enumerate([1, 2, 10, 11, 17, 22, 46, 53])
    ]
    dec_pass2 = phase2_train.compute_scale_decision(rows_pass2)
    # 5*0.64 + 3*0.595 = 4.985 / 8 = 0.6231 -> gain +0.0231 >= 0.02 AND 5/8 improved -> True!
    assert dec_pass2["n_positive_paired"] == 5
    assert dec_pass2["advance_to_scale_100pct_44_subjects"] is True

    # End-to-end synthetic eval-v2 across 8 dev subjects with 2 sessions each + fixed 2-update checkpoints
    sh_dir = tmp_path / "sh"
    sh_dir.mkdir()
    dev_ids = [1, 2, 10, 11, 17, 22, 46, 53]
    src_ids = [39, 57, 21, 37]
    sessions_man = []
    for sid in src_ids:
        k = f"S{sid}_Session_1"
        _make_synthetic_shard(sh_dir / f"{k}.npz", sid, 1, seed=sid)
        sessions_man.append({"session_key": k, "subject_id": sid, "session_id": 1})
    for sid in dev_ids:
        for sess in (1, 2):
            k = f"S{sid}_Session_{sess}"
            _make_synthetic_shard(sh_dir / f"{k}.npz", sid, sess, seed=sid * 10 + sess)
            sessions_man.append({"session_key": k, "subject_id": sid, "session_id": sess})

    syn_split = {
        "dev_subjects": dev_ids,
        "test_subjects": [5, 6],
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

    eval_out = tmp_path / "eval_out"
    rc_e = phase2_train.main([
        "eval-v2",
        "--config", str(REPO_ROOT / "configs" / "phase2_training_v2.json"),
        "--split-config", str(split_p),
        "--manifest", str(man_p),
        "--shard-dir", str(sh_dir),
        "--ckpt-root", str(ckpt_root),
        "--out-dir", str(eval_out),
        "--scales", "scale_10pct", "scale_30pct",
        "--adapt-updates", "3",
        "--device", "cpu",
    ])
    assert rc_e == 0
    res = json.loads((eval_out / "eval_v2_results.json").read_text(encoding="utf-8"))
    assert len(res["participants"]) == 8
    assert res["scale_decision"] is not None
    assert (eval_out / "eval_v2_summary.md").is_file()


def test_phase2_v2_results_bundle_hashes_and_audit():
    res_dir = REPO_ROOT / "results" / "phase2_v2_cued_ud_2026-11-21"
    sums_path = res_dir / "SHA256SUMS.json"
    assert sums_path.is_file()
    assert not list(res_dir.rglob("*.pt")), "Binary checkpoints must not live inside tracked results/"

    sums = json.loads(sums_path.read_text(encoding="utf-8"))["files"]
    for rel, expected_sha in sums.items():
        fpath = res_dir / rel
        assert fpath.is_file(), f"Missing tracked audit file: {rel}"
        assert sha256_file(fpath) == expected_sha, f"SHA-256 mismatch for {rel}"

    audit = json.loads((res_dir / "protocol_and_control_audit.json").read_text(encoding="utf-8"))
    assert audit["reserved_test_isolation"]["reserved_test_untouched"] is True
    assert audit["reserved_test_isolation"]["test_subject_overlap"] == []
    sd = audit["scale_decision_recomputed"]
    assert sd["advance_to_scale_100pct_44_subjects"] is True
    assert sd["candidate_mean_auc"] == 0.7142
    assert sd["stronger_baseline_mean_auc"] == 0.6883
    assert sd["n_positive_paired"] == 7

    inv = json.loads((res_dir / "drive_inventory_and_hashes.json").read_text(encoding="utf-8"))
    assert len(inv["checkpoint_verifications"]) == 18
    assert all(
        c["sidecar_match"] and c["job_state_match"] and c["ledger_match"]
        for c in inv["checkpoint_verifications"]
    )
    assert len(inv["pytorch_load_checks"]) == 6
    assert all(c["load_state_dict_ok"] and c["all_weights_finite"] for c in inv["pytorch_load_checks"])


def test_phase2_v2_reserved_test_isolation_guard(tmp_path):
    split_cfg = json.loads((REPO_ROOT / "configs" / "phase2_stieger_split.json").read_text(encoding="utf-8"))
    dev_ids = split_cfg["dev_subjects"]
    res = audit_reserved_test_isolation(
        split_cfg=split_cfg,
        eval_results={
            "participants": [{"subject_id": s} for s in dev_ids],
            "controls_and_sensitivity_classical": [{"subject_id": s} for s in dev_ids],
            "session_level_audit": [{"subject_id": s} for s in dev_ids],
        },
        shard_manifest={"shards": {"S1_Session_1": {"subject_id": 1}}},
        drive_shards_listing={
            "folder_id": "synthetic",
            "items": [
                {"name": "S1_Session_1.npz"},
                {"name": "S5_Session_1.npz"},
                {"name": "shard_manifest.json"},
            ],
        },
        pilot_log_text="Staging session S1_Session_1",
        repo_root=tmp_path,
    )
    assert res["reserved_test_untouched"] is False
    assert 5 in res["test_subject_overlap"]
    assert 5 in res["sources"]["drive_shards_listing"]["overlap_with_test"]
