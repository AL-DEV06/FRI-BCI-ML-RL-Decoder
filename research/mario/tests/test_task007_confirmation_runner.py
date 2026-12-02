"""Focused regression suite for Task 007 confirmation protocol, freeze manifest, and runner."""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from eeg_decoder import phase2_confirm as pc
from eeg_decoder import phase2_eval_records as per
from eeg_decoder import phase2_train as pt
from eeg_decoder.stieger import (
    CANONICAL_9_CHANNELS,
    STATE_CUE_ACTIVE_MI,
    STATE_CUE_DELIBERATE_RELAX,
    STATE_FEEDBACK_ACTIVE_MI,
    STATE_FEEDBACK_DELIBERATE_RELAX,
    STATE_INTERTRIAL_IDLE,
    sha256_file,
)

REPO = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = REPO / "configs" / "phase2_007_confirmation_protocol.json"
FREEZE_PATH = REPO / "configs" / "phase2_007_freeze_manifest.json"
CODEX_REVIEW_PATH = REPO / "outputs" / "agent_bridge" / "007_codex_campaign_review_2026-11-30.json"
NVME_DEV_SHARDS = Path(r"C:\Users\mario\.gemini\antigravity\scratch\fri_006b_nvme\FRI_BCI\phase2_stieger_scaling\shards_100hz_9ch")


def _write_synthetic_ud_shard(
    path: Path,
    subject_id: int,
    session_id: int,
    trial_specs: list[tuple[int, bool, bool]],
    seed: int = 0,
    md5: str = "b" * 32,
    channels: list[str] | None = None,
) -> dict:
    """Create a realistic synthetic 100 Hz 9-ch shard.

    Each entry in `trial_specs` is `(targetnumber in {3, 4}, survive_to_3999ms, is_artifact)`.
    """
    rng = np.random.default_rng(seed + subject_id * 100 + session_id)
    ch_list = channels or list(CANONICAL_9_CHANNELS)
    eeg_parts, t_parts, st_parts = [], [], []
    offsets = [0]
    tasks, targets, artifacts, runs = [], [], [], []

    t_full = (np.arange(-1991, 4100, 10, dtype=np.float32))  # contains -1, 1999, 2999, 3999
    t_short = (np.arange(-1991, 3100, 10, dtype=np.float32))  # ends before 3999, survives 2999

    for tr_i, (tgt, full_len, is_art) in enumerate(trial_specs):
        tr_t = t_full if full_len else t_short
        n_s = len(tr_t)
        st = np.zeros(n_s, dtype=np.int8)
        st[tr_t < 0] = STATE_INTERTRIAL_IDLE
        cue_mask = (tr_t >= 0) & (tr_t < 2000)
        fb_mask = tr_t >= 2000
        st[cue_mask] = STATE_CUE_ACTIVE_MI if tgt == 3 else STATE_CUE_DELIBERATE_RELAX
        st[fb_mask] = STATE_FEEDBACK_ACTIVE_MI if tgt == 3 else STATE_FEEDBACK_DELIBERATE_RELAX

        # Class-modulated 12 Hz alpha/mu amplitude so covariance & EEGNet have finite signal
        t_sec = np.arange(n_s, dtype=np.float32) / 100.0
        amp = 1.6e-5 if tgt == 3 else 0.8e-5
        osc = amp * np.sin(2.0 * np.pi * 12.0 * t_sec)[None, :]
        noise = rng.normal(0.0, 0.5e-5, size=(len(ch_list), n_s)).astype(np.float32)
        sig = (noise + osc).astype(np.float32)

        eeg_parts.append(sig)
        t_parts.append(tr_t)
        st_parts.append(st)
        offsets.append(offsets[-1] + n_s)
        tasks.append(2)
        targets.append(tgt)
        artifacts.append(is_art)
        runs.append(1 + (tr_i // 10))

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        eeg=np.concatenate(eeg_parts, axis=1),
        times_ms=np.concatenate(t_parts, axis=0),
        state_id=np.concatenate(st_parts, axis=0),
        trial_offsets=np.asarray(offsets, dtype=np.int32),
        channels=np.asarray(ch_list),
        subject_id=np.int32(subject_id),
        session_id=np.int32(session_id),
        srate_hz=np.int32(100),
        tasknumber=np.asarray(tasks, dtype=np.int16),
        runnumber=np.asarray(runs, dtype=np.int16),
        trialnumber=np.arange(1, len(trial_specs) + 1, dtype=np.int32),
        targetnumber=np.asarray(targets, dtype=np.int16),
        triallength_s=np.asarray([4.1 if fl else 3.1 for _, fl, _ in trial_specs], dtype=np.float32),
        resultind_100hz=np.full(len(trial_specs), -1, dtype=np.int32),
        result=np.ones(len(trial_specs), dtype=np.float32),
        forcedresult=np.ones(len(trial_specs), dtype=np.float32),
        artifact=np.asarray(artifacts, dtype=bool),
        source_md5=np.asarray(md5),
        source_sha256=np.asarray("c" * 64),
    )
    return {
        "file_id": subject_id * 100 + session_id,
        "filename": f"S{subject_id}_Session_{session_id}.mat",
        "session_key": f"S{subject_id}_Session_{session_id}",
        "subject_id": subject_id,
        "session_id": session_id,
        "partition": "test",
        "size_bytes": 1024,
        "computed_md5": md5,
        "download_url": f"https://example.invalid/S{subject_id}_{session_id}.mat",
    }


def _fast_test_protocol(base_protocol: dict) -> dict:
    p = copy.deepcopy(base_protocol)
    p["endpoint_calibration_and_runtime_policy"]["calibration_and_scoring"]["adapt_updates"] = 4
    p["endpoint_calibration_and_runtime_policy"]["secondary_diagnostics_and_controls"] = {
        "include_classical_controls_and_full_1s": True,
        "include_common_id_1s_vs_2s_classical": True,
        "include_visible_cue_neural_separately_calibrated": False,
        "include_precue_1s_neural_compatibility_guard": True,
    }
    return p


def test_protocol_and_freeze_manifest_self_consistency_and_tie_breakers():
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    sel = pc.verify_protocol_self_consistency(protocol)
    assert sel["selected_candidate"]["recipe_id"] == "A_small_20k"
    assert sel["primary_comparator"]["method_key"] == "scratch_wide_32_64"
    assert [b["method_key"] for b in sel["secondary_comparators"]] == [
        "scratch_small_8_16",
        "classical_riemannian_lda",
    ]

    freeze_doc = pc.verify_freeze_manifest(FREEZE_PATH, PROTOCOL_PATH, repo_root=REPO, enforce_code_hashes=True)
    assert freeze_doc["reserved_signals_opened_during_freeze"] is False
    assert freeze_doc["reserved_inventory_metadata_only"]["expected_sessions_total"] == 98
    assert freeze_doc["reserved_inventory_metadata_only"]["present_cached_reserved_shards"] == 0

    # Verify exact tie-break priority: fewer updates -> fewer params -> fewer sources -> recipe_id
    tied_cands = [
        {"recipe_id": "Z_100k", "dev_mean_auc_full_precision": 0.75, "source_updates": 100000, "trainable_parameters": 1418, "n_source_participants": 44},
        {"recipe_id": "Y_wide", "dev_mean_auc_full_precision": 0.75, "source_updates": 20000, "trainable_parameters": 8738, "n_source_participants": 44},
        {"recipe_id": "X_44src", "dev_mean_auc_full_precision": 0.75, "source_updates": 20000, "trainable_parameters": 1418, "n_source_participants": 44},
        {"recipe_id": "B_13src", "dev_mean_auc_full_precision": 0.75, "source_updates": 20000, "trainable_parameters": 1418, "n_source_participants": 13},
        {"recipe_id": "A_13src", "dev_mean_auc_full_precision": 0.75, "source_updates": 20000, "trainable_parameters": 1418, "n_source_participants": 13},
    ]
    tie_res = pc.select_confirmation_protocol_from_dev(
        tied_cands, protocol["comparator_selection_rule"]["candidate_baseline_families"]
    )
    assert [c["recipe_id"] for c in tie_res["ranked_candidates"]] == [
        "A_13src",
        "B_13src",
        "X_44src",
        "Y_wide",
        "Z_100k",
    ]


def test_dev_evaluators_preserve_reserved_refusal_and_confirm_requires_unblind(tmp_path):
    # 1. Existing development evaluators MUST still refuse reserved test_subjects unconditionally
    dev_args = argparse.Namespace(
        config=REPO / "configs" / "phase2_training_v2.json",
        split_config=REPO / "configs" / "phase2_stieger_split.json",
        manifest=REPO / "results" / "phase2_stieger_audit_2026-11-19" / "stieger_figshare_manifest.json",
        shard_dir=tmp_path,
        ckpt_root=tmp_path,
        out_dir=tmp_path / "out",
        scales=["scale_100pct"],
        ckpt_filename="ckpt_final.pt",
        adapt_updates=2,
        subjects=[5],
        allow_custom_subjects=False,
        device="cpu",
        export_detailed=True,
        include_common_id_1s=False,
        include_visible_cue_neural=False,
    )
    with pytest.raises(PermissionError, match="Refusing to evaluate reserved test_subjects"):
        per.run_eval_records(dev_args)
    with pytest.raises(PermissionError, match="Refusing to evaluate reserved test_subjects"):
        pt.cmd_eval_v2(dev_args)

    # 2. Confirmation stage & execute MUST refuse reserved_test without --confirm-unblind
    with pytest.raises(PermissionError, match="--confirm-unblind"):
        pc.stage_reserved_sessions(
            protocol_path=PROTOCOL_PATH,
            freeze_path=FREEZE_PATH,
            shard_dir=tmp_path / "sh",
            raw_dir=tmp_path / "raw",
            confirm_unblind=False,
        )
    with pytest.raises(PermissionError, match="--confirm-unblind"):
        pc.execute_confirmation(
            protocol_path=PROTOCOL_PATH,
            freeze_path=FREEZE_PATH,
            shard_dir=tmp_path / "sh",
            out_dir=tmp_path / "out_c",
            cohort_mode="reserved_test",
            confirm_unblind=False,
            device_name="cpu",
        )


def test_forbidden_cohort_overlap_and_wrong_shard_metadata_rejected(tmp_path):
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    split_cfg = json.loads((REPO / "configs" / "phase2_stieger_split.json").read_text(encoding="utf-8"))
    man = json.loads((REPO / "results" / "phase2_stieger_audit_2026-11-19" / "stieger_figshare_manifest.json").read_text(encoding="utf-8"))

    bad_split_1 = copy.deepcopy(split_cfg)
    bad_split_1["dev_subjects"].append(5)
    with pytest.raises(PermissionError, match="Forbidden split overlap"):
        pc.verify_split_and_manifest_invariants(protocol, bad_split_1, man, cohort_mode="reserved_test")

    bad_split_2 = copy.deepcopy(split_cfg)
    bad_split_2["source_scales"]["scale_10pct"].append(18)
    with pytest.raises(PermissionError, match="Forbidden split overlap"):
        pc.verify_split_and_manifest_invariants(protocol, bad_split_2, man, cohort_mode="reserved_test")

    # Wrong internal subject_id inside shard file
    sh_dir = tmp_path / "shards"
    row = _write_synthetic_ud_shard(sh_dir / "S901_Session_1.npz", subject_id=1, session_id=1, trial_specs=[(3, True, False), (4, True, False)])
    row["subject_id"] = 901
    row["session_key"] = "S901_Session_1"
    with pytest.raises(PermissionError, match="forbidden subject_id"):
        pc.validate_and_hash_target_shards(
            sess_by_sub={901: [row]},
            shard_dir=sh_dir,
            expected_channels=CANONICAL_9_CHANNELS,
            allowed_subjects={901},
            forbidden_subjects={1},
        )


def test_wrong_checkpoint_hash_step_and_architecture_rejected(tmp_path):
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))

    # 1. Tampered freeze manifest body hash
    bad_frz = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    bad_frz["reserved_inventory_metadata_only"]["expected_sessions_total"] = 97
    bad_frz_p = tmp_path / "bad_freeze.json"
    bad_frz_p.write_text(json.dumps(bad_frz), encoding="utf-8")
    with pytest.raises(ValueError, match="Freeze manifest integrity hash mismatch"):
        pc.verify_freeze_manifest(bad_frz_p, PROTOCOL_PATH, repo_root=REPO)

    # 2. Tampered protocol hash vs freeze manifest
    mod_proto = copy.deepcopy(protocol)
    mod_proto["defined_date"] = "2099-01-01"
    mod_proto_p = tmp_path / "mod_proto.json"
    mod_proto_p.write_text(json.dumps(mod_proto), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match freeze manifest hash"):
        pc.verify_freeze_manifest(FREEZE_PATH, mod_proto_p, repo_root=REPO)

    # 3. Wrong-width checkpoint (C_wide_20k [2, 384] passed where A_small_20k [2, 96] is required)
    wide_ckpts = {
        sd: REPO / f"results/phase2_capacity_budget_006B_v2_2026-11-30/C_wide_20k/checkpoints/v2_scale_100pct_seed{sd}_w2.0s/ckpt_final.pt"
        for sd in (0, 1, 2)
    }
    with pytest.raises(ValueError, match="classifier weight shape"):
        pc.verify_selected_checkpoints(protocol, repo_root=REPO, ckpt_override_map=wide_ckpts)

    # 4. Incomplete step count in checkpoint / job_state
    fake_dir = tmp_path / "incomplete_ckpt"
    fake_dir.mkdir(parents=True)
    real_ck0 = REPO / protocol["pretrained_selection_rule"]["selected_checkpoints"]["0"]["path"]
    payload = torch.load(real_ck0, map_location="cpu", weights_only=False)
    payload["step"] = 5000
    ck_p = fake_dir / "ckpt_final.pt"
    sha = pt._atomic_save_ckpt(ck_p, payload)
    (fake_dir / "job_state.json").write_text(
        json.dumps({"status": "completed", "step": 5000, "ckpt_final_sha256": sha}), encoding="utf-8"
    )
    bad_map = {
        0: ck_p,
        1: REPO / protocol["pretrained_selection_rule"]["selected_checkpoints"]["1"]["path"],
        2: REPO / protocol["pretrained_selection_rule"]["selected_checkpoints"]["2"]["path"],
    }
    with pytest.raises(ValueError, match="not completed at 20000 steps"):
        pc.verify_selected_checkpoints(protocol, repo_root=REPO, ckpt_override_map=bad_map)


def test_skipped_calibration_single_class_missing_calibration_and_bootstrap(tmp_path):
    base_proto = _fast_test_protocol(json.loads(PROTOCOL_PATH.read_text(encoding="utf-8")))
    proto_p = tmp_path / "proto_fast.json"
    proto_p.write_text(json.dumps(base_proto, indent=2), encoding="utf-8")

    sh_dir = tmp_path / "fixture_shards"
    rows = []
    balanced_20 = [(3, True, False), (4, True, False)] * 10
    balanced_6 = [(3, True, False), (4, True, False)] * 3 + [(3, False, False), (4, True, True)]
    only_relax = [(4, True, False)] * 8
    only_mi = [(3, True, False)] * 8

    # S901: Session 1 single-class (skipped pre-calibration), Session 2 calibration, Session 3 scorable (20 trials), Session 4 single-class eval
    rows.append(_write_synthetic_ud_shard(sh_dir / "S901_Session_1.npz", 901, 1, only_relax, seed=1))
    rows.append(_write_synthetic_ud_shard(sh_dir / "S901_Session_2.npz", 901, 2, balanced_20, seed=2))
    rows.append(_write_synthetic_ud_shard(sh_dir / "S901_Session_3.npz", 901, 3, balanced_20, seed=3))
    rows.append(_write_synthetic_ud_shard(sh_dir / "S901_Session_4.npz", 901, 4, only_mi, seed=4))

    # S902: Session 1 calibration, Session 2 small scorable (6 eligible trials)
    rows.append(_write_synthetic_ud_shard(sh_dir / "S902_Session_1.npz", 902, 1, balanced_20, seed=5))
    rows.append(_write_synthetic_ud_shard(sh_dir / "S902_Session_2.npz", 902, 2, balanced_6, seed=6))

    # S903: Session 1 calibration, Session 2 scorable
    rows.append(_write_synthetic_ud_shard(sh_dir / "S903_Session_1.npz", 903, 1, balanced_20, seed=7))
    rows.append(_write_synthetic_ud_shard(sh_dir / "S903_Session_2.npz", 903, 2, balanced_20, seed=8))

    # S904: ALL sessions single-class -> participant lacks valid calibration -> incomplete cohort!
    rows.append(_write_synthetic_ud_shard(sh_dir / "S904_Session_1.npz", 904, 1, only_relax, seed=9))
    rows.append(_write_synthetic_ud_shard(sh_dir / "S904_Session_2.npz", 904, 2, only_relax, seed=10))

    split_p = tmp_path / "split_fix.json"
    split_p.write_text(
        json.dumps({
            "dev_subjects": [1, 2],
            "test_subjects": [901, 902, 903, 904],
            "source_scales": {"scale_100pct": [39, 57]},
        }),
        encoding="utf-8",
    )
    man_p = tmp_path / "man_fix.json"
    man_p.write_text(json.dumps({"sessions": rows}), encoding="utf-8")

    # Case A: All 4 subjects including unscorable S904 -> incomplete_cohort_confirmation
    out_inc = tmp_path / "out_incomplete"
    inf_inc = pc.execute_confirmation(
        protocol_path=proto_p,
        freeze_path=None,
        shard_dir=sh_dir,
        out_dir=out_inc,
        cohort_mode="fixture_test",
        device_name="cpu",
        split_override_path=split_p,
        manifest_override_path=man_p,
    )
    prim_inc = inf_inc["primary_contrast"]
    assert prim_inc["is_full_cohort_complete"] is False
    assert prim_inc["n_participants_expected"] == 4
    assert prim_inc["n_participants_valid_paired"] == 3
    assert prim_inc["verdict"] == "incomplete_cohort_confirmation"
    assert prim_inc["full_cohort_inference"] is None
    assert prim_inc["available_case_inference"]["n_participants_scored"] == 3

    denom = json.loads((out_inc / "cohort_denominator_and_eligibility.json").read_text(encoding="utf-8"))
    assert denom["expected_sessions_total"] == 10
    assert len(denom["sessions"]) == 10
    assert denom["unscorable_participants"] == [{"subject_id": 904, "reason": "no_dual_class_calibration_session"}]
    s901_meta = next(p for p in denom["participants"] if p["subject_id"] == 901)
    assert s901_meta["calibration_session"] == "S901_Session_2"
    assert len(s901_meta["skipped_earlier_sessions"]) == 1
    assert s901_meta["skipped_earlier_sessions"][0]["session_key"] == "S901_Session_1"
    assert s901_meta["skipped_earlier_sessions"][0]["reason"] == "single_class_calibration_only_relax"
    assert s901_meta["n_eval_sessions_total"] == 2
    assert s901_meta["n_eval_sessions_scored"] == 1
    assert s901_meta["single_class_or_empty_eval_sessions"] == [
        {"session_key": "S901_Session_4", "reason": "single_class_eval_only_mi"}
    ]

    # Case B: Exact deterministic paired participant bootstrap math verification (seed 20261130, 20,000 reps)
    subs_10 = [5, 6, 15, 18, 20, 27, 28, 34, 50, 54]
    cand_10 = {s: 0.72 + 0.005 * i for i, s in enumerate(subs_10)}
    comp_10 = {s: 0.69 + 0.004 * i for i, s in enumerate(subs_10)}
    boot_res = pc.compute_paired_bootstrap_contrast(
        subject_ids=subs_10,
        cand_by_sub=cand_10,
        comp_by_sub=comp_10,
        contrast_name="test_pos",
        candidate_method="A_small_20k_pretrained",
        comparator_method="scratch_wide_32_64",
        n_replicates=20000,
        bootstrap_seed=20261130,
        is_primary=True,
    )
    assert boot_res["verdict"] == "supported_improvement_on_declared_endpoint"
    diffs_manual = np.array([cand_10[s] - comp_10[s] for s in subs_10], dtype=np.float64)
    rng_m = np.random.default_rng(20261130)
    idx_m = rng_m.integers(0, 10, size=(20000, 10))
    ci_lo_m, ci_hi_m = np.percentile(diffs_manual[idx_m].mean(axis=1), [2.5, 97.5])
    assert boot_res["full_cohort_inference"]["ci_95_low"] == float(ci_lo_m)
    assert boot_res["full_cohort_inference"]["ci_95_high"] == float(ci_hi_m)

    # Spanning-zero inconclusive check
    comp_mixed = {s: cand_10[s] + (0.04 if i % 2 == 0 else -0.04) for i, s in enumerate(subs_10)}
    boot_inc = pc.compute_paired_bootstrap_contrast(
        subject_ids=subs_10,
        cand_by_sub=cand_10,
        comp_by_sub=comp_mixed,
        contrast_name="test_inc",
        candidate_method="A_small_20k_pretrained",
        comparator_method="scratch_wide_32_64",
        n_replicates=20000,
        bootstrap_seed=20261130,
        is_primary=True,
    )
    assert boot_inc["verdict"] == "inconclusive_interval_spans_zero"


def test_immutable_resume_signature_and_interrupted_output_recovery(tmp_path):
    base_proto = _fast_test_protocol(json.loads(PROTOCOL_PATH.read_text(encoding="utf-8")))
    proto_p = tmp_path / "proto_res.json"
    proto_p.write_text(json.dumps(base_proto, indent=2), encoding="utf-8")

    sh_dir = tmp_path / "res_shards"
    balanced = [(3, True, False), (4, True, False)] * 8
    rows = []
    for sid in (911, 912, 913):
        for sess in (1, 2):
            rows.append(_write_synthetic_ud_shard(sh_dir / f"S{sid}_Session_{sess}.npz", sid, sess, balanced, seed=sid + sess))

    split_p = tmp_path / "split_res.json"
    split_p.write_text(
        json.dumps({"dev_subjects": [1], "test_subjects": [911, 912, 913], "source_scales": {"scale_100pct": [39]}}),
        encoding="utf-8",
    )
    man_p = tmp_path / "man_res.json"
    man_p.write_text(json.dumps({"sessions": rows}), encoding="utf-8")

    # Clean reference run
    out_clean = tmp_path / "out_clean"
    inf_clean = pc.execute_confirmation(
        protocol_path=proto_p,
        freeze_path=None,
        shard_dir=sh_dir,
        out_dir=out_clean,
        cohort_mode="fixture_test",
        device_name="cpu",
        split_override_path=split_p,
        manifest_override_path=man_p,
    )

    # Simulate interrupted run: copy S911 & S912 progress + signature, omit S913, plant .partial files
    out_res = tmp_path / "out_resumed"
    prog_res = out_res / "per_participant_progress"
    prog_res.mkdir(parents=True)
    (out_res / "confirmation_run_signature.json").write_bytes((out_clean / "confirmation_run_signature.json").read_bytes())
    for sid in (911, 912):
        for suf in (".json", "_trials.jsonl.gz", ".sha256"):
            src_f = out_clean / "per_participant_progress" / f"S{sid}{suf}"
            (prog_res / src_f.name).write_bytes(src_f.read_bytes())
    (prog_res / "S913.json.partial").write_text("corrupt partial", encoding="utf-8")
    (out_res / "trial_records.jsonl.gz.partial").write_bytes(b"corrupt")

    # Tampered protocol (changed adapt_lr) MUST be rejected by immutable resume signature
    bad_proto = copy.deepcopy(base_proto)
    bad_proto["endpoint_calibration_and_runtime_policy"]["calibration_and_scoring"]["adapt_lr"] = 0.001
    bad_proto_p = tmp_path / "proto_bad.json"
    bad_proto_p.write_text(json.dumps(bad_proto, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="immutable signature mismatch"):
        pc.execute_confirmation(
            protocol_path=bad_proto_p,
            freeze_path=None,
            shard_dir=sh_dir,
            out_dir=out_res,
            cohort_mode="fixture_test",
            device_name="cpu",
            split_override_path=split_p,
            manifest_override_path=man_p,
        )

    # Valid resume cleans up .partial, reuses S911 & S912, computes S913, and matches clean run exactly
    inf_res = pc.execute_confirmation(
        protocol_path=proto_p,
        freeze_path=None,
        shard_dir=sh_dir,
        out_dir=out_res,
        cohort_mode="fixture_test",
        device_name="cpu",
        split_override_path=split_p,
        manifest_override_path=man_p,
    )
    assert not list(prog_res.glob("*.partial"))
    assert not list(out_res.glob("*.partial"))
    assert inf_res["primary_contrast"] == inf_clean["primary_contrast"]
    assert sha256_file(out_res / "trial_records.jsonl.gz") == sha256_file(out_clean / "trial_records.jsonl.gz")


@pytest.mark.skipif(not NVME_DEV_SHARDS.is_dir(), reason="Local NVMe verified dev shard cache not present")
def test_real_dev_shard_s22_dry_run_matches_codex_verified_006b_aucs(tmp_path):
    """Run confirmation pipeline on real dev participant S22 (zero reserved access) and verify parity with Codex audit."""
    dev_out = tmp_path / "dev_s22_dry_run"
    dev_device = "cuda" if torch.cuda.is_available() else "cpu"
    inf = pc.execute_confirmation(
        protocol_path=PROTOCOL_PATH,
        freeze_path=FREEZE_PATH,
        shard_dir=NVME_DEV_SHARDS,
        out_dir=dev_out,
        cohort_mode="dev_dry_run",
        device_name=dev_device,
        subjects_subset=[22],
    )
    codex_rev = json.loads(CODEX_REVIEW_PATH.read_text(encoding="utf-8"))
    means = inf["method_cohort_means_full_precision"]

    # Classical LDA is device-independent and deterministic
    assert abs(means["classical_riemannian_lda"] - codex_rev["recipes"]["A_small_20k"]["participant_auc"]["classical_riemannian_lda"]["22"]) < 1e-12
    # Neural methods on CUDA match Codex's 006B RTX 5060 values tightly
    assert abs(means["A_small_20k_pretrained"] - codex_rev["recipes"]["A_small_20k"]["participant_auc"]["pretrained_eegnet"]["22"]) < 5e-4
    assert abs(means["scratch_small_8_16"] - codex_rev["recipes"]["A_small_20k"]["participant_auc"]["scratch_eegnet"]["22"]) < 5e-4
    assert abs(means["scratch_wide_32_64"] - codex_rev["recipes"]["C_wide_20k"]["participant_auc"]["scratch_eegnet"]["22"]) < 5e-4

    # Verify zero reserved subject rows in exported trial_records.jsonl.gz
    reserved = {5, 6, 15, 18, 20, 27, 28, 34, 50, 54}
    with gzip.open(dev_out / "trial_records.jsonl.gz", "rt", encoding="utf-8") as gz:
        for line in gz:
            row = json.loads(line)
            assert int(row["subject_id"]) == 22
            assert int(row["subject_id"]) not in reserved


def test_build_dec2_3study_manuscript_artifacts_verifies_all_118_hashes(tmp_path, monkeypatch):
    from analysis.build_dec2_manuscript_artifacts import build_dec2_artifacts

    res = build_dec2_artifacts(REPO, tmp_path / "dec2_out", skip_hash_check=False)
    mv = res["tables"]["manifest_verification"]
    assert mv == {
        "study2_manifest_files_verified": 6,
        "study1_core_files_verified": 7,
        "campaign_006b_files_verified": 93,
        "pilot_005_files_verified": 6,
        "stream_004c_files_verified": 6,
    }
    s3 = res["tables"]["study3_stieger_transfer"] if "study3_stieger_transfer" in res["tables"] else res["tables"]["study3_stieger_cued_transfer"]
    # This integration check must work both before and after the approved run.
    # Compare the executed payload exactly; do not require a positive outcome.
    from analysis import build_dec2_manuscript_artifacts as builder
    actual_path = REPO / builder.CONFIRM_008_REL / "confirmation_inference.json"
    if actual_path.is_file():
        assert s3["study3_reserved_confirmation"] == {
            "status": "executed",
            "inference": json.loads(actual_path.read_text(encoding="utf-8")),
        }
    else:
        assert s3["study3_reserved_confirmation"]["status"] == "pending_task008_execution"
    # Keep the no-results path covered without moving real evidence.
    monkeypatch.setattr(builder, "CONFIRM_008_REL", tmp_path / "absent_confirmation")
    pending = builder.extract_study3_tables(REPO)["study3_reserved_confirmation"]
    assert pending["status"] == "pending_task008_execution"
    assert "inference" not in pending
    assert s3["stream_audit_004c_84dev"]["n_audited_sessions"] == 84
    assert Path(res["study3_figure_path"]).is_file()

