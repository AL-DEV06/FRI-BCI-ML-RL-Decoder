"""Deterministic Task 005 integrity & full-precision reaggregation verifier.

Audits results/phase2_v2_detailed_eval_2026-11-23 against:
- configs/phase2_training_v2.json
- configs/phase2_stieger_split.json
- results/phase2_stieger_audit_2026-11-19/stieger_figshare_manifest.json
- eeg_decoder/phase2_eval_records.py
- results/phase2_v2_cued_ud_2026-11-21/{shard_manifest_snapshot.json,campaign_ledger.json,eval_v2_results.json}

Reaggregates all 294,600 trial rows (trial -> session -> seed -> participant -> equal-cohort)
in float64 and writes task005_audit_verification.json.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import gzip
import hashlib
import json
import math
import statistics
from typing import Any

from sklearn.metrics import roc_auc_score


REPO = Path(__file__).resolve().parents[1]
DETAILED_DIR = REPO / "results" / "phase2_v2_detailed_eval_2026-11-23"
PILOT_DIR = REPO / "results" / "phase2_v2_cued_ud_2026-11-21"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_norm_lf(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def run_audit(detailed_dir: Path = DETAILED_DIR, pilot_dir: Path = PILOT_DIR) -> dict[str, Any]:
    manifest = json.loads((detailed_dir / "detailed_eval_manifest.json").read_text(encoding="utf-8"))
    session_metrics = json.loads((detailed_dir / "session_seed_metrics.json").read_text(encoding="utf-8"))
    controls = json.loads((detailed_dir / "matched_controls_and_diagnostics.json").read_text(encoding="utf-8"))
    detailed_legacy = json.loads((detailed_dir / "eval_v2_results.json").read_text(encoding="utf-8"))

    pilot_legacy = json.loads((pilot_dir / "eval_v2_results.json").read_text(encoding="utf-8"))
    pilot_shards = json.loads((pilot_dir / "shard_manifest_snapshot.json").read_text(encoding="utf-8"))["shards"]
    pilot_ledger = json.loads((pilot_dir / "campaign_ledger.json").read_text(encoding="utf-8"))["jobs"]
    split_cfg = json.loads((REPO / "configs" / "phase2_stieger_split.json").read_text(encoding="utf-8"))

    checks: dict[str, str] = {}

    # 1. Artifact recovery hashes
    for fname, want_sha in manifest["output_artifacts_sha256"].items():
        got_sha = sha256_file(detailed_dir / fname)
        if got_sha != want_sha:
            raise RuntimeError(f"Artifact hash mismatch for {fname}: {got_sha} != {want_sha}")
    checks["artifact_recovery_hashes"] = "PASS"

    # 2. Code, config, split, Figshare manifest, shard, and checkpoint provenance
    ih = manifest["input_hashes"]
    assert ih["config_sha256"] == sha256_file(REPO / "configs" / "phase2_training_v2.json")
    assert ih["split_config_sha256"] == sha256_file(REPO / "configs" / "phase2_stieger_split.json")
    assert ih["figshare_manifest_sha256"] == sha256_file(
        REPO / "results" / "phase2_stieger_audit_2026-11-19" / "stieger_figshare_manifest.json"
    )
    assert ih["evaluator_code_norm_sha256"] == sha256_norm_lf(REPO / "eeg_decoder" / "phase2_eval_records.py")
    checks["code_and_config_provenance"] = "PASS"

    eval_shards = ih["eval_shards_sha256"]
    assert len(eval_shards) == 84
    for key, meta in eval_shards.items():
        assert key in pilot_shards, f"Shard {key} missing in pilot snapshot"
        assert meta["sha256"] == pilot_shards[key]["shard_sha256"], f"Shard SHA mismatch: {key}"
    checks["eval_shards_provenance_84_of_84"] = "PASS"

    ckpts_in = ih["source_checkpoints_sha256"]
    ckpt_count = 0
    for sc in ("scale_10pct", "scale_30pct"):
        for sd in ("0", "1", "2"):
            job_id = f"v2_{sc}_seed{sd}_w2.0s"
            got = ckpts_in[sc][sd]["sha256"] if isinstance(ckpts_in[sc][sd], dict) else ckpts_in[sc][sd]
            want = pilot_ledger[job_id]["ckpt_final_sha256"]
            assert got == want, f"Checkpoint SHA mismatch for {job_id}: {got} != {want}"
            ckpt_count += 1
    assert ckpt_count == 6
    checks["source_checkpoints_provenance_6_of_6"] = "PASS"

    # 3. Cohort disjointness and reserved test exclusion
    dev_subs = sorted(int(x) for x in split_cfg["dev_subjects"])
    reserved_subs = set(int(x) for x in split_cfg["test_subjects"])
    assert manifest["dev_subjects_evaluated"] == dev_subs == [1, 2, 10, 11, 17, 22, 46, 53]
    assert sorted(manifest["reserved_test_subjects_untouched"]) == sorted(reserved_subs)
    assert not (set(dev_subs) & reserved_subs)

    # 4. Stream trial_records.jsonl.gz and verify calibration isolation + full-precision reaggregation
    n_rows = 0
    role_counts: dict[str, int] = defaultdict(int)
    cal_eligible_ids: dict[tuple[str, int, str], set[int]] = defaultdict(set)
    eval_eligible_ids: dict[tuple[str, int, str], set[int]] = defaultdict(set)
    scored_trials: dict[tuple[str, str, str | None, int, str, int | None], list[tuple[int, float]]] = defaultdict(list)

    with gzip.open(detailed_dir / "trial_records.jsonl.gz", "rt", encoding="utf-8") as gz:
        for line in gz:
            n_rows += 1
            r = json.loads(line)
            sid = int(r["subject_id"])
            if sid in reserved_subs:
                raise PermissionError(f"Reserved test subject {sid} found in trial_records!")
            if sid not in dev_subs:
                raise RuntimeError(f"Unexpected subject {sid} in trial_records!")
            role = r["role"]
            role_counts[role] += 1
            if role == "calibration":
                if r["eval_session"] is not None or r["probability"] is not None:
                    raise RuntimeError(f"Calibration isolation violated on row {n_rows}: {r}")
                if r["eligible"] and r["method"] == "calibration_cohort":
                    cal_eligible_ids[(r["endpoint"], sid, r["calibration_session"])].add(int(r["trial_id"]))
            elif role == "eval":
                if not r["eval_session"] or r["eval_session"] == r["calibration_session"]:
                    raise RuntimeError(f"Eval session collides with calibration session on row {n_rows}: {r}")
                if r["eligible"]:
                    if r["probability"] is None or not math.isfinite(float(r["probability"])):
                        raise RuntimeError(f"Missing/non-finite probability on eligible eval row {n_rows}: {r}")
                    key = (
                        r["endpoint"],
                        r["method"],
                        r["source_scale"],
                        sid,
                        r["eval_session"],
                        r["seed"],
                    )
                    scored_trials[key].append((int(r["label"]), float(r["probability"])))
                    if r["method"] == "classical_riemannian_lda":
                        eval_eligible_ids[(r["endpoint"], sid, r["eval_session"])].add(int(r["trial_id"]))
                else:
                    if r["probability"] is not None:
                        raise RuntimeError(f"Ineligible eval row has non-null probability on row {n_rows}: {r}")
            else:
                raise RuntimeError(f"Unknown role {role}")

    assert n_rows == manifest["n_trial_rows_exported"] == 294600
    checks["reserved_cohort_excluded_294600_rows"] = "PASS"
    checks["calibration_isolation_verified"] = "PASS"

    # Recompute session AUCs and verify against session_seed_metrics.json["session_rows"]
    max_session_auc_diff = 0.0
    unscorable_session_rows = []
    for sr in session_metrics["session_rows"]:
        skey = (
            sr["endpoint"],
            sr["method"],
            sr["source_scale"],
            int(sr["subject_id"]),
            sr["eval_session"],
            sr["seed"],
        )
        pairs = scored_trials.get(skey, [])
        n_pos = sum(y == 1 for y, _ in pairs)
        n_neg = sum(y == 0 for y, _ in pairs)
        assert n_pos == sr["n_eligible_imagery"] and n_neg == sr["n_eligible_relaxation"], f"Count mismatch {skey}"
        if n_pos == 0 or n_neg == 0:
            assert sr["auc_full_precision"] is None and sr["unscorable_reason"] is not None
            unscorable_session_rows.append(sr)
        else:
            ys = [y for y, _ in pairs]
            ps = [p for _, p in pairs]
            auc_fp = float(roc_auc_score(ys, ps))
            diff = abs(auc_fp - float(sr["auc_full_precision"]))
            max_session_auc_diff = max(max_session_auc_diff, diff)
            assert diff <= 1e-12, f"Session AUC diff {diff} on {skey}"
            assert round(auc_fp, 4) == sr["auc_legacy_rounded"]

    # Reaggregate session -> seed -> participant -> equal-cohort for every group
    group_summaries = []
    max_group_auc_diff = 0.0
    sr_by_group: dict[tuple[str, str, str | None], list[dict[str, Any]]] = defaultdict(list)
    for sr in session_metrics["session_rows"]:
        sr_by_group[(sr["endpoint"], sr["method"], sr["source_scale"])].append(sr)

    for g in session_metrics["groups"]:
        gkey = (g["endpoint"], g["method"], g["source_scale"])
        rows_g = sr_by_group[gkey]
        part_fp_vals = []
        part_leg_vals = []
        seed_cohort_means: dict[str, float] = {}
        per_participant_out: dict[str, float] = {}

        # Collect per-seed participant AUCs if seeded
        seeds_present = sorted({r["seed"] for r in rows_g if r["seed"] is not None})
        seed_part_map: dict[int, list[float]] = defaultdict(list)

        for p_rec in g["participants"]:
            sid = int(p_rec["subject_id"])
            rows_p = [r for r in rows_g if int(r["subject_id"]) == sid]
            if seeds_present:
                s_fp_list, s_leg_list = [], []
                for sd_rec in p_rec["seeds"]:
                    sd = int(sd_rec["seed"])
                    rows_ps = [r for r in rows_p if r["seed"] == sd and r["auc_full_precision"] is not None]
                    m_fp = sum(float(r["auc_full_precision"]) for r in rows_ps) / len(rows_ps)
                    m_leg_raw = sum(float(r["auc_legacy_rounded"]) for r in rows_ps) / len(rows_ps)
                    assert abs(m_fp - float(sd_rec["mean_auc_full_precision"])) <= 1e-12
                    assert abs(round(m_leg_raw, 4) - float(sd_rec["mean_auc_legacy_rounded"])) <= 1e-4 + 1e-12
                    s_fp_list.append(m_fp)
                    s_leg_list.append(m_leg_raw)
                    seed_part_map[sd].append(m_fp)
                p_fp = sum(s_fp_list) / len(s_fp_list)
                p_leg = round(sum(s_leg_list) / len(s_leg_list), 4)
            else:
                rows_ps = [r for r in rows_p if r["auc_full_precision"] is not None]
                p_fp = sum(float(r["auc_full_precision"]) for r in rows_ps) / len(rows_ps)
                p_leg = round(sum(float(r["auc_legacy_rounded"]) for r in rows_ps) / len(rows_ps), 4)

            assert abs(p_fp - float(p_rec["mean_auc_full_precision"])) <= 1e-12
            assert abs(p_leg - float(p_rec["mean_auc_legacy_rounded"])) <= 1e-4 + 1e-12
            part_fp_vals.append(p_fp)
            part_leg_vals.append(float(p_rec["mean_auc_legacy_rounded"]))
            per_participant_out[str(sid)] = round(p_fp, 6)

        cohort_fp = sum(part_fp_vals) / len(part_fp_vals)
        cohort_leg = round(sum(part_leg_vals) / len(part_leg_vals), 4)
        diff_g = abs(cohort_fp - float(g["cohort_mean_auc_full_precision"]))
        max_group_auc_diff = max(max_group_auc_diff, diff_g)
        assert diff_g <= 1e-12
        assert abs(cohort_leg - float(g["cohort_mean_auc_legacy_rounded"])) <= 1e-4 + 1e-12

        for sd, vals in sorted(seed_part_map.items()):
            seed_cohort_means[str(sd)] = round(sum(vals) / len(vals), 6)

        seed_disp = None
        if len(seed_cohort_means) > 1:
            sv = list(seed_cohort_means.values())
            seed_disp = {
                "seed_means": seed_cohort_means,
                "min": round(min(sv), 6),
                "max": round(max(sv), 6),
                "range": round(max(sv) - min(sv), 6),
                "sample_sd": round(statistics.stdev(sv), 6),
            }

        group_summaries.append({
            "endpoint": g["endpoint"],
            "diagnostic_regime": g["diagnostic_regime"],
            "method": g["method"],
            "source_scale": g["source_scale"],
            "n_participants_scored": g["n_participants_scored"],
            "cohort_mean_auc_full_precision": round(cohort_fp, 6),
            "cohort_mean_auc_legacy_rounded": cohort_leg,
            "per_participant_auc": per_participant_out,
            "seed_dispersion": seed_disp,
        })

    checks["trial_to_cohort_reaggregation_exact"] = "PASS"

    # 5. Primary parity against frozen pilot eval_v2_results.json
    p_old = {int(r["subject_id"]): r for r in pilot_legacy["participants"]}
    p_new = {int(r["subject_id"]): r for r in detailed_legacy["participants"]}
    assert set(p_old) == set(p_new) == set(dev_subs)
    max_classical_parity_diff = 0.0
    max_neural_parity_diff = 0.0
    parity_cohort_diffs: dict[str, float] = {}
    for mkey in ("classical_riemannian_lda", "scratch_eegnet", "pretrained_scale_10pct", "pretrained_scale_30pct"):
        old_m = round(sum(float(p_old[sid][mkey]) for sid in dev_subs) / len(dev_subs), 4)
        new_m = round(sum(float(p_new[sid][mkey]) for sid in dev_subs) / len(dev_subs), 4)
        parity_cohort_diffs[mkey] = round(new_m - old_m, 6)
        assert abs(new_m - old_m) <= 1e-4 + 1e-12, f"Cohort parity drift {mkey}: {old_m} vs {new_m}"
        for sid in dev_subs:
            d = abs(float(p_new[sid][mkey]) - float(p_old[sid][mkey]))
            if mkey == "classical_riemannian_lda":
                max_classical_parity_diff = max(max_classical_parity_diff, d)
                assert d == 0.0, f"Classical parity mismatch S{sid}: {d}"
            else:
                max_neural_parity_diff = max(max_neural_parity_diff, d)
                assert d <= 5e-4, f"Neural parity drift > 5e-4 S{sid} {mkey}: {d}"
    checks["primary_parity_with_frozen_pilot"] = "PASS"

    # 6. Verify 1s/2s common-ID matching on BOTH calibration and evaluation cohorts
    for sid in dev_subs:
        cal_sess = f"S{sid}_Session_1"
        c_prim = cal_eligible_ids[("primary_3999ms_2s", sid, cal_sess)]
        c_c2 = cal_eligible_ids[("common_id_3999ms_2s", sid, cal_sess)]
        c_c1 = cal_eligible_ids[("sens_2999ms_1s_common_id", sid, cal_sess)]
        c_f1 = cal_eligible_ids[("sens_2999ms_1s", sid, cal_sess)]
        assert c_prim == c_c2 == c_c1 and c_c1.issubset(c_f1) and len(c_prim) > 0

    eval_sess_keys = sorted({k[2] for k in eval_eligible_ids if k[0] == "primary_3999ms_2s"})
    assert len(eval_sess_keys) == 76
    total_common_eval = 0
    total_full1s_eval = 0
    for es in eval_sess_keys:
        sid = int(es.split("_")[0][1:])
        e_prim = eval_eligible_ids[("primary_3999ms_2s", sid, es)]
        e_c2 = eval_eligible_ids[("common_id_3999ms_2s", sid, es)]
        e_c1 = eval_eligible_ids[("sens_2999ms_1s_common_id", sid, es)]
        e_f1 = eval_eligible_ids[("sens_2999ms_1s", sid, es)]
        assert e_prim == e_c2 == e_c1 and e_c1.issubset(e_f1)
        total_common_eval += len(e_c1)
        total_full1s_eval += len(e_f1)
    assert total_common_eval == 7253 and total_full1s_eval == 9848
    checks["common_id_1s_2s_calibration_and_eval_matching"] = "PASS"

    # 7. Verify 1s pre-cue neural guard and visible-cue diagnostic labeling
    pc_guard = controls["precue_1s_neural_compatibility"]
    assert pc_guard["compatible"] is False and pc_guard["status"] == "unexecuted_incompatible"
    checks["unsupported_1s_precue_neural_unexecuted"] = "PASS"

    vc_groups = [g for g in group_summaries if g["endpoint"] == "visible_cue_p1999ms_2s"]
    assert len(vc_groups) == 4
    for g in vc_groups:
        if g["method"] != "classical_riemannian_lda":
            assert g["diagnostic_regime"] == "separately_calibrated_neural_diagnostic"
    checks["visible_cue_diagnostic_labeled_and_scored"] = "PASS"

    # 8. Pilot campaign ledger exposure & throughput summary
    pilot_training_diagnostics = {}
    for job_id, j in sorted(pilot_ledger.items()):
        if not job_id.startswith("v2_scale_"):
            continue
        tw = int(j["data_meta"]["train_windows"])
        ex = int(j["examples_seen"])
        pilot_training_diagnostics[job_id] = {
            "scale": j["scale"],
            "seed": j["seed"],
            "steps": j["step"],
            "loop_epoch_counter": j["epoch"],
            "examples_seen": ex,
            "train_windows": tw,
            "approx_exposure_passes": round(ex / tw, 2),
            "updates_per_sec": j["runtime"]["updates_per_sec"],
            "peak_host_ram_mb": j["runtime"]["peak_host_ram_mb"],
            "peak_vram_mb": j["runtime"]["peak_vram_mb"],
            "pooled_source_val_auc_best": j["best_score"],
            "pooled_source_val_auc_final": j["val_metrics"]["val_auc_ud_mi_vs_relax"],
            "last_minibatch_train_loss": j["val_metrics"]["train_loss"],
        }

    report = {
        "overall_gate_status": "PASS",
        "checklist": checks,
        "n_trial_rows_verified": n_rows,
        "role_row_counts": dict(role_counts),
        "max_session_auc_abs_diff": max_session_auc_diff,
        "max_group_auc_abs_diff": max_group_auc_diff,
        "primary_parity_vs_frozen_pilot": {
            "max_classical_participant_abs_diff": round(max_classical_parity_diff, 6),
            "max_neural_participant_abs_diff": round(max_neural_parity_diff, 6),
            "cohort_mean_diffs_4dp": parity_cohort_diffs,
        },
        "unscorable_session_rows_count": len(unscorable_session_rows),
        "unscorable_session_rows": unscorable_session_rows,
        "common_id_cohort_counts": {
            "eval_sessions": 76,
            "common_id_eval_trials": total_common_eval,
            "full_1s_eval_trials": total_full1s_eval,
            "extra_early_ended_1s_trials": total_full1s_eval - total_common_eval,
        },
        "reaggregated_groups": group_summaries,
        "pilot_training_diagnostics": pilot_training_diagnostics,
    }
    out_path = detailed_dir / "task005_audit_verification.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


if __name__ == "__main__":
    rep = run_audit()
    print("GATE:", rep["overall_gate_status"])
    print("Checklist:", json.dumps(rep["checklist"], indent=2))
    print("Unscorable session rows:", rep["unscorable_session_rows_count"])
    print("Max session diff:", rep["max_session_auc_abs_diff"], "Max group diff:", rep["max_group_auc_abs_diff"])
    for g in rep["reaggregated_groups"]:
        if g["endpoint"] in ("primary_3999ms_2s", "visible_cue_p1999ms_2s", "sens_2999ms_1s", "sens_2999ms_1s_common_id", "precue_m1ms_clean_1s"):
            print(g["endpoint"], g["method"], g["source_scale"], "fp:", g["cohort_mean_auc_full_precision"], "seed_disp:", g["seed_dispersion"])
