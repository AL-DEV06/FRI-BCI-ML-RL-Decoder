"""Focused regression tests for Task 006B v2 unified launcher, auto-recovery, and phase2_train fixes."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from eeg_decoder import phase2_train as pt

REPO = Path(__file__).resolve().parents[1]
BRIDGE = REPO / "outputs" / "agent_bridge"
CHANNELS = ["C3", "Cz", "C4", "C1", "C2", "FC1", "FC2", "CP1", "CP2"]
RESERVED = {5, 6, 15, 18, 20, 27, 28, 34, 50, 54}


@pytest.fixture(scope="module")
def v2():
    spec = importlib.util.spec_from_file_location("run_006b_v2", BRIDGE / "RUN_006B_V2_COLAB.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def start_v2():
    spec = importlib.util.spec_from_file_location("start_006b_v2", BRIDGE / "START_006B_V2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_shard(path: Path, sid: int, sess: int, md5: str = "a" * 32, payload: float = 1.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        np.savez(
            f,
            eeg=np.full((9, 20), payload, dtype=np.float32),
            times_ms=np.arange(20, dtype=np.float32) * 10.0,
            state_id=np.ones(20, dtype=np.int8),
            trial_offsets=np.array([0, 20], dtype=np.int32),
            tasknumber=np.array([2], dtype=np.int16),
            targetnumber=np.array([3], dtype=np.int16),
            artifact=np.array([False], dtype=bool),
            subject_id=np.int64(sid),
            session_id=np.int64(sess),
            srate_hz=np.int64(100),
            channels=np.array(CHANNELS),
            source_md5=np.array(md5),
        )
    return path


def _ledger_entry(path: Path, sid: int, sess: int, md5: str = "a" * 32) -> dict:
    return {
        "session_key": path.stem,
        "subject_id": sid,
        "session_id": sess,
        "partition": "source_train" if sid != 1 else "dev",
        "shard_bytes": path.stat().st_size,
        "shard_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_md5": md5,
    }


def _row(sid: int, sess: int, md5: str = "a" * 32) -> dict:
    return {
        "session_key": f"S{sid}_Session_{sess}",
        "subject_id": sid,
        "session_id": sess,
        "filename": f"S{sid}_Session_{sess}.mat",
        "size_bytes": 1024,
        "computed_md5": md5,
    }


def test_bootstrap_verifies_both_v2_zip_and_v1_plus_delta(v2, start_v2, tmp_path):
    # Path 1: direct v2 zip
    d1 = tmp_path / "d1"
    d1.mkdir()
    shutil.copy2(BRIDGE / "FRI_006B_V2_COLAB_UPLOAD.zip", d1 / "FRI_006B_V2_COLAB_UPLOAD.zip")
    r1 = start_v2.bootstrap_source_tree(d1, tmp_path / "src1")
    v2.verify_source_bundle(r1.parent)

    # Path 2: zero-extra-upload fallback atop already-on-Drive v1 zip
    d2 = tmp_path / "d2"
    d2.mkdir()
    shutil.copy2(BRIDGE / "FRI_006B_COLAB_UPLOAD.zip", d2 / "FRI_006B_COLAB_UPLOAD.zip")
    r2 = start_v2.bootstrap_source_tree(d2, tmp_path / "src2")
    v2.verify_source_bundle(r2.parent)
    assert r1.read_bytes() == r2.read_bytes()


def test_conditional_scale_scheduling_preserves_default_pilot_and_enables_100pct(tmp_path):
    cfg = json.loads((REPO / "configs" / "phase2_training_v2.json").read_text(encoding="utf-8"))
    default_jobs = pt.build_campaign_schedule(cfg)
    assert [j["scale"] for j in default_jobs] == ["scale_10pct"] * 3 + ["scale_30pct"] * 3

    cond_jobs = pt.build_campaign_schedule(cfg, explicit_scale="scale_100pct")
    assert [j["job_id"] for j in cond_jobs] == [f"v2_scale_100pct_seed{s}_w2.0s" for s in (0, 1, 2)]

    with pytest.raises(ValueError, match="not declared"):
        pt.build_campaign_schedule(cfg, explicit_scale="scale_nonexistent")

    args = pt.build_parser().parse_args([
        "status",
        "--config", str(REPO / "configs" / "phase2_training_v2.json"),
        "--scale", "scale_100pct",
        "--work-dir", str(tmp_path / "w"),
    ])
    assert pt.cmd_next_job(args) == 0


def test_cmd_ingest_subset_preserves_existing_drive_ledger_entries(tmp_path):
    drive_shards = tmp_path / "drive_shards"
    local_shards = tmp_path / "local_shards"
    p_s21 = _make_shard(drive_shards / "S21_Session_1.npz", 21, 1, md5="45ebea0cf9d23cd4681fe9ca7c788792")
    p_s1 = _make_shard(drive_shards / "S1_Session_1.npz", 1, 1, md5="bd8c2b01bd0f9a0d247d6c960c33436b", payload=2.0)
    (drive_shards / "shard_manifest.json").write_text(
        json.dumps({
            "schema_version": "phase2-stieger-shards-v1",
            "shards": {
                "S21_Session_1": _ledger_entry(p_s21, 21, 1, "45ebea0cf9d23cd4681fe9ca7c788792"),
                "S1_Session_1": _ledger_entry(p_s1, 1, 1, "bd8c2b01bd0f9a0d247d6c960c33436b"),
            },
        }),
        encoding="utf-8",
    )
    # Run subset ingest for ONLY S1_Session_1 into a fresh empty local_shards directory
    args = pt.build_parser().parse_args([
        "ingest",
        "--sessions", "S1_Session_1",
        "--shard-dir", str(local_shards),
        "--raw-dir", str(tmp_path / "raw"),
        "--drive-shard-dir", str(drive_shards),
    ])
    assert pt.cmd_ingest(args) == 0
    merged = json.loads((drive_shards / "shard_manifest.json").read_text(encoding="utf-8"))["shards"]
    assert "S21_Session_1" in merged and "S1_Session_1" in merged


def test_s21_repair_reuse_and_automatic_interrupted_recovery(v2, tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    local_shards = tmp_path / "local"
    raw_dir = tmp_path / "raw"
    root = tmp_path / "campaign"

    # 1) S1_Session_1: ledgered dev shard (reused)
    s1 = _make_shard(shared / "S1_Session_1.npz", 1, 1, payload=1.0)
    e_s1 = _ledger_entry(s1, 1, 1)
    # 2) S21_Session_1: unledgered pilot shard (simulates exact 006B failure -> repaired add-only & reused!)
    s21 = _make_shard(shared / "S21_Session_1.npz", 21, 1, payload=2.0)
    e_s21 = _ledger_entry(s21, 21, 1)
    # 3) S12_Session_1: interrupted unledgered non-pilot shard + stale .partial file -> quarantined & restaged!
    _make_shard(shared / "S12_Session_1.npz", 12, 1, payload=99.0)
    (shared / "S12_Session_1.npz.partial").write_bytes(b"stale")
    # 4) S13_Session_1: corrupted non-pilot shard (digest disagrees with ledger) -> quarantined & restaged!
    s13 = _make_shard(shared / "S13_Session_1.npz", 13, 1, payload=3.0)
    e_s13_old = _ledger_entry(s13, 13, 1)
    (shared / "S13_Session_1.npz").write_bytes(b"corrupted_truncated_bytes")

    (shared / "shard_manifest.json").write_text(
        json.dumps({"schema_version": "phase2-stieger-shards-v1", "shards": {"S1_Session_1": e_s1, "S13_Session_1": e_s13_old}}),
        encoding="utf-8",
    )

    custom_table = {"S21_Session_1": e_s21}
    monkeypatch.setattr(v2, "RESTORE_TABLE_CANONICAL_SHA256", v2.canonical_hash(custom_table))
    ckpts = {}
    for sd in (0, 1, 2):
        cp = tmp_path / f"ck{sd}.pt"
        cp.write_bytes(f"pilot_seed_{sd}".encode())
        ckpts[sd] = cp
    monkeypatch.setattr(v2, "PILOT_CKPT_FINAL_SHA256", {sd: v2.sha(p) for sd, p in ckpts.items()})
    ckpt_loader = lambda p: {
        "scale": "scale_30pct",
        "seed": int(Path(p).stem[-1]),
        "train_shards_manifest": [{"session_key": "S21_Session_1", "sha256": e_s21["shard_sha256"]}],
    }

    restaged_calls = []

    def fake_ingest_one(key: str) -> None:
        restaged_calls.append(key)
        sid, sess = int(key.split("_")[0][1:]), int(key.rsplit("_", 1)[1])
        lp = _make_shard(local_shards / f"{key}.npz", sid, sess, payload=42.0)
        pt.copy_with_sha256_verify(lp, shared / f"{key}.npz")
        led = json.loads((local_shards / "shard_manifest.json").read_text(encoding="utf-8"))
        led["shards"][key] = _ledger_entry(lp, sid, sess)
        (local_shards / "shard_manifest.json").write_text(json.dumps(led), encoding="utf-8")
        pt.copy_with_sha256_verify(local_shards / "shard_manifest.json", shared / "shard_manifest.json")

    rows = [_row(1, 1), _row(12, 1), _row(13, 1), _row(21, 1)]
    hashes, statuses = v2.reconcile_and_stage_shards(
        rows=rows,
        shared=shared,
        local_shards=local_shards,
        raw_dir=raw_dir,
        root=root,
        channels=CHANNELS,
        reserved=RESERVED,
        immutable_pilot_keys={"S1_Session_1", "S21_Session_1"},
        restore_table=custom_table,
        pilot_ckpt_paths=ckpts,
        ckpt_loader=ckpt_loader,
        md5_lookup=lambda r: r["computed_md5"],
        ingest_one_fn=fake_ingest_one,
        copy_verify_fn=pt.copy_with_sha256_verify,
        min_free_headroom_bytes=1024,
        stamp="test",
        log=lambda _: None,
    )

    # S1 and S21 were verified & reused WITHOUT Figshare downloads; S12 and S13 recovered automatically!
    assert restaged_calls == ["S12_Session_1", "S13_Session_1"]
    assert statuses["S1_Session_1"] == "restored_drive_verified"
    assert statuses["S21_Session_1"] == "restored_drive_verified"
    assert statuses["S12_Session_1"] == "staged_from_figshare"
    assert statuses["S13_Session_1"] == "staged_from_figshare"
    assert not (shared / "S12_Session_1.npz.partial").exists()
    qlog = (root / "quarantine_interrupted" / "quarantine_log.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(qlog) == 2

    # Second run (resume): zero downloads, all 4 reused directly from verified local shards!
    restaged_calls.clear()
    hashes2, statuses2 = v2.reconcile_and_stage_shards(
        rows=rows,
        shared=shared,
        local_shards=local_shards,
        raw_dir=raw_dir,
        root=root,
        channels=CHANNELS,
        reserved=RESERVED,
        immutable_pilot_keys={"S1_Session_1", "S21_Session_1"},
        restore_table=custom_table,
        pilot_ckpt_paths=ckpts,
        ckpt_loader=ckpt_loader,
        md5_lookup=lambda r: r["computed_md5"],
        ingest_one_fn=fake_ingest_one,
        copy_verify_fn=pt.copy_with_sha256_verify,
        min_free_headroom_bytes=1024,
        stamp="test2",
        log=lambda _: None,
    )
    assert restaged_calls == []
    assert hashes2 == hashes
    assert all(v == "reused_local_verified" for v in statuses2.values())

    # Immutable pilot corruption fails closed (never silently overwritten)
    (local_shards / "S21_Session_1.npz").unlink()
    (shared / "S21_Session_1.npz").write_bytes(b"corrupt_pilot")
    with pytest.raises(RuntimeError, match="Immutable"):
        v2.reconcile_and_stage_shards(
            rows=rows,
            shared=shared,
            local_shards=local_shards,
            raw_dir=raw_dir,
            root=root,
            channels=CHANNELS,
            reserved=RESERVED,
            immutable_pilot_keys={"S1_Session_1", "S21_Session_1"},
            restore_table=custom_table,
            pilot_ckpt_paths=ckpts,
            ckpt_loader=ckpt_loader,
            md5_lookup=lambda r: r["computed_md5"],
            ingest_one_fn=fake_ingest_one,
            copy_verify_fn=pt.copy_with_sha256_verify,
            min_free_headroom_bytes=1024,
            stamp="test3",
            log=lambda _: None,
        )


def test_recipe_isolation_wrong_arch_budget_resume_rejection_and_preflight(v2, tmp_path):
    rman = json.loads((REPO / "configs" / "phase2_006b_recipes" / "recipe_manifest.json").read_text(encoding="utf-8"))
    canon_hashes = [r["config_canonical_sha256"] for r in rman["recipes"]]
    assert len(set(canon_hashes)) == 4  # All 4 recipes have distinct canonical config hashes

    # Verify wrong-budget (20k vs 100k) and wrong-width (8/16 vs 32/64) resume rejection
    base_contract = {
        "config_sha256": canon_hashes[0],
        "split_sha256": "s",
        "manifest_sha256": "m",
        "train_shards_manifest": [],
        "val_shards_manifest": [],
        "seed": 0,
        "task_mode": "v2_binary_ud",
        "window_samples": 200,
        "effective_batch_size": 256,
        "amp_mode": "bf16",
        "optimizer_schedule": {"lr": 0.001, "weight_decay": 0.0001, "max_updates": 20000, "scheduler": "CosineAnnealingLR"},
    }
    ckpt_a = copy.deepcopy(base_contract)
    exp_b = copy.deepcopy(base_contract)
    exp_b["config_sha256"] = canon_hashes[1]
    exp_b["optimizer_schedule"]["max_updates"] = 100000
    with pytest.raises(ValueError, match="config_sha256.*optimizer_schedule"):
        pt._assert_resume_contract(ckpt_a, exp_b)

    exp_c = copy.deepcopy(base_contract)
    exp_c["config_sha256"] = canon_hashes[2]
    with pytest.raises(ValueError, match="config_sha256"):
        pt._assert_resume_contract(ckpt_a, exp_c)

    # Verify numerical + checkpoint roundtrip preflight on CPU for both widths (1,418 and 8,738 params)
    pf = v2.run_gpu_preflight(tmp_path, device_str="cpu")
    assert pf["small_8_16"]["trainable_params"] == 1418
    assert pf["wide_32_64"]["trainable_params"] == 8738


def test_comparison_report_builder_computes_contrasts_and_compute(v2, tmp_path):
    eval_dirs, ckpt_dirs = {}, {}
    for idx, (name, f1, f2, steps, _) in enumerate(v2.RECIPES):
        ed = tmp_path / name / "eval"
        cd = tmp_path / name / "ckpts"
        ed.mkdir(parents=True)
        cd.mkdir(parents=True)
        base_auc = 0.72 + 0.01 * idx
        scr_auc = 0.69 + (0.005 if f1 == 32 else 0.0)
        cls_auc = 0.644249

        def _mk_group(ep, m, sc, val, seeded):
            parts = []
            for sid in (1, 2, 10, 11, 17, 22, 46, 53):
                seeds = (
                    [{"seed": sd, "mean_auc_full_precision": val + 0.001 * (sd - 1), "mean_auc_legacy_rounded": round(val, 4)} for sd in (0, 1, 2)]
                    if seeded
                    else [{"seed": None, "mean_auc_full_precision": val, "mean_auc_legacy_rounded": round(val, 4)}]
                )
                parts.append({
                    "subject_id": sid,
                    "mean_auc_full_precision": val,
                    "mean_auc_legacy_rounded": round(val, 4),
                    "seeds": seeds,
                })
            return {
                "endpoint": ep,
                "method": m,
                "source_scale": sc,
                "cohort_mean_auc_full_precision": val,
                "cohort_mean_auc_legacy_rounded": round(val, 4),
                "participants": parts,
            }

        (ed / "session_seed_metrics.json").write_text(
            json.dumps({
                "groups": [
                    _mk_group("primary_3999ms_2s", "pretrained_eegnet", "scale_100pct", base_auc, True),
                    _mk_group("primary_3999ms_2s", "scratch_eegnet", None, scr_auc, True),
                    _mk_group("primary_3999ms_2s", "classical_riemannian_lda", None, cls_auc, False),
                ]
            }),
            encoding="utf-8",
        )
        jobs = {}
        for sd in (0, 1, 2):
            jobs[f"v2_scale_100pct_seed{sd}_w2.0s"] = {
                "step": steps,
                "epoch": 15,
                "examples_seen": steps * 256,
                "best_score": 0.61,
                "val_metrics": {"val_auc_ud_mi_vs_relax": 0.605, "train_loss": 0.51},
                "data_meta": {"train_windows": 350000},
                "runtime": {
                    "device_name": "NVIDIA A100-SXM4-40GB",
                    "amp_mode": "bf16",
                    "updates_per_sec": 150.0,
                    "data_load_s": 60.0,
                    "peak_vram_mb": 120.0 if f1 == 8 else 420.0,
                    "peak_host_ram_mb": 9500.0,
                },
            }
        (cd / "campaign_ledger.json").write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
        eval_dirs[name] = ed
        ckpt_dirs[name] = cd

    payload, md = v2.build_comparison_report(eval_dirs, ckpt_dirs)
    assert payload["planned_contrasts"]["Q2_budget_at_small_width_B_minus_A"] == pytest.approx(0.01)
    assert payload["planned_contrasts"]["Q3_width_at_20k_budget_C_minus_A"] == pytest.approx(0.02)
    assert "A_small_20k" in md and "D_wide_100k" in md
