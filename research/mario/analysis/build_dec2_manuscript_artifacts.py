"""Verify all completed Study 1, Study 2, and Study 3 (Stieger 005/006B/004c/007) manifests
and generate reproducible figures and JSON tables for the December 2 manuscript package.

Reads committed/packaged evidence from:
- Study 1: `results/bounded_eeg_robot_2026-11-14/` + `results/project_review_2026-11-18/`
- Study 2: `results/bciciv_ds1_request_pilot_2026-11-19/` + `report/final/bciciv_ds1_clock_audit.json`
- Study 3 (Stieger dev + factorial + controls + stream audit + locked protocol):
  - `results/phase2_v2_detailed_eval_2026-11-23/`
  - `results/phase2_capacity_budget_006B_v2_2026-11-30/`
  - `outputs/stream_validity_audit_004c_84dev/`
  - `configs/phase2_007_confirmation_protocol.json`
  - `configs/phase2_007_freeze_manifest.json`
  - (Optional post-Task-008): `results/phase2_008_reserved_confirmation/confirmation_inference.json`

Never estimates or fabricates pending confirmation numbers; when Task 008 has not executed yet,
`study3_reserved_confirmation` is explicitly recorded as `{"status": "pending_task008_execution"}`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

from .build_final_report_artifacts import build_artifacts as build_study12_artifacts

PILOT_DETAILED_REL = Path("results/phase2_v2_detailed_eval_2026-11-23")
CAMPAIGN_006B_REL = Path("results/phase2_capacity_budget_006B_v2_2026-11-30")
STREAM_004C_REL = Path("outputs/stream_validity_audit_004c_84dev")
PROTOCOL_007_REL = Path("configs/phase2_007_confirmation_protocol.json")
FREEZE_007_REL = Path("configs/phase2_007_freeze_manifest.json")
CONFIRM_008_REL = Path("results/phase2_008_reserved_confirmation")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_study3_manifests(repo_root: Path) -> dict[str, Any]:
    """Verify SHA-256 manifests for all completed Study 3 development and stream-audit bundles."""
    # 1. 93-file 006B_v2 bundle
    c_dir = repo_root / CAMPAIGN_006B_REL
    sums_006b = json.loads((c_dir / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for rel, want in sums_006b["files"].items():
        p = c_dir / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing 006B_v2 file: {p}")
        got = _sha256(p)
        if got != want:
            raise ValueError(f"006B_v2 SHA-256 mismatch on {rel}: {got} != {want}")

    # 2. Task 005 detailed pilot bundle (6 core files in detailed_eval_manifest.json)
    p_dir = repo_root / PILOT_DETAILED_REL
    man_005 = json.loads((p_dir / "detailed_eval_manifest.json").read_text(encoding="utf-8"))
    for rel, want in man_005["output_artifacts_sha256"].items():
        p = p_dir / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing Task 005 pilot file: {p}")
        got = _sha256(p)
        if got != want:
            raise ValueError(f"Task 005 SHA-256 mismatch on {rel}: {got} != {want}")

    # 3. Task 004c 84-session stream audit
    s_dir = repo_root / STREAM_004C_REL
    sums_004c = json.loads((s_dir / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for rel, want in sums_004c["generated_files"].items():
        p = s_dir / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing Task 004c stream-audit file: {p}")
        got = _sha256(p)
        if got != want:
            raise ValueError(f"Task 004c SHA-256 mismatch on {rel}: {got} != {want}")

    return {
        "campaign_006b_files_verified": len(sums_006b["files"]),
        "pilot_005_files_verified": len(man_005["output_artifacts_sha256"]),
        "stream_004c_files_verified": len(sums_004c["generated_files"]),
    }


def extract_study3_tables(repo_root: Path) -> dict[str, Any]:
    comp = json.loads((repo_root / CAMPAIGN_006B_REL / "comparison_summary.json").read_text(encoding="utf-8"))
    t005 = json.loads((repo_root / PILOT_DETAILED_REL / "task005_audit_verification.json").read_text(encoding="utf-8"))
    a_controls = json.loads(
        (repo_root / CAMPAIGN_006B_REL / "A_small_20k" / "evaluation" / "matched_controls_and_diagnostics.json").read_text(encoding="utf-8")
    )
    a_ssm = json.loads(
        (repo_root / CAMPAIGN_006B_REL / "A_small_20k" / "evaluation" / "session_seed_metrics.json").read_text(encoding="utf-8")
    )
    s004c = json.loads((repo_root / STREAM_004C_REL / "audit_summary.json").read_text(encoding="utf-8"))
    proto_007 = json.loads((repo_root / PROTOCOL_007_REL).read_text(encoding="utf-8"))
    freeze_007 = json.loads((repo_root / FREEZE_007_REL).read_text(encoding="utf-8"))

    # Extract pilot 10% and 30% per-participant AUCs
    pilot_groups = {
        (g["endpoint"], g["diagnostic_regime"], g["method"], g["source_scale"]): g
        for g in t005["reaggregated_groups"]
    }
    p10 = pilot_groups[("primary_3999ms_2s", "primary_cued", "pretrained_eegnet", "scale_10pct")]
    p30 = pilot_groups[("primary_3999ms_2s", "primary_cued", "pretrained_eegnet", "scale_30pct")]

    a_groups = {
        (g["endpoint"], g["diagnostic_regime"], g["method"], g["source_scale"]): g
        for g in a_ssm["groups"]
    }

    # Stream audit boundary totals across 84 dev sessions
    boundary_totals: dict[str, int] = {}
    verdict_counts: dict[str, int] = {}
    reconstruct_sessions: list[str] = []
    for sess in s004c["sessions"]:
        v = str(sess["session_verdict"])
        verdict_counts[v] = verdict_counts.get(v, 0) + 1
        if v == "requires_reconstruction":
            reconstruct_sessions.append(str(sess["session_key"]))
        for bk, bv in sess["boundary_status_counts"].items():
            boundary_totals[bk] = boundary_totals.get(bk, 0) + int(bv)

    confirm_inf_path = repo_root / CONFIRM_008_REL / "confirmation_inference.json"
    if confirm_inf_path.is_file():
        confirm_section: dict[str, Any] = {
            "status": "executed",
            "inference": json.loads(confirm_inf_path.read_text(encoding="utf-8")),
        }
    else:
        confirm_section = {
            "status": "pending_task008_execution",
            "selected_recipe_id": proto_007["pretrained_selection_rule"]["selected_recipe_id"],
            "primary_comparator": proto_007["comparator_selection_rule"]["primary_comparator"]["method_key"],
            "secondary_comparators": [
                c["method_key"] for c in proto_007["comparator_selection_rule"]["secondary_comparators"]
            ],
            "reserved_subjects": proto_007["reserved_cohort_and_manifests"]["reserved_test_subjects"],
            "expected_reserved_sessions": proto_007["reserved_cohort_and_manifests"]["expected_reserved_sessions"],
            "bootstrap_replicates": proto_007["primary_inference_and_decision"]["primary_contrast"]["bootstrap_replicates"],
            "bootstrap_seed": proto_007["primary_inference_and_decision"]["primary_contrast"]["bootstrap_seed"],
            "freeze_manifest_body_sha256": freeze_007["freeze_manifest_body_sha256"],
        }

    return {
        "scaling_curve_8dev": {
            "classical_riemannian_lda": comp["frozen_pilot_references"]["classical_riemannian_lda"],
            "scratch_small_8_16": comp["recipes"]["A_small_20k"]["primary_matched_scratch"]["mean_auc_full_precision"],
            "scratch_wide_32_64": comp["recipes"]["C_wide_20k"]["primary_matched_scratch"]["mean_auc_full_precision"],
            "pretrained_4src_20k": p10["cohort_mean_auc_full_precision"],
            "pretrained_13src_20k": p30["cohort_mean_auc_full_precision"],
            "pretrained_44src_20k_A": comp["recipes"]["A_small_20k"]["primary_pretrained_100pct"]["mean_auc_full_precision"],
            "per_participant_4src": p10["per_participant_auc"],
            "per_participant_13src": p30["per_participant_auc"],
        },
        "factorial_44src_recipes": comp["recipes"],
        "planned_contrasts": comp["planned_contrasts"],
        "matched_controls_A_small_20k": {
            "precue_m1ms_clean_1s_classical": a_groups[("precue_m1ms_clean_1s", "classical_control", "classical_riemannian_lda", None)]["cohort_mean_auc_full_precision"],
            "precue_m1ms_legacy_2s_classical": a_groups[("precue_m1ms_legacy_endpoint_only_2s", "classical_control", "classical_riemannian_lda", None)]["cohort_mean_auc_full_precision"],
            "sens_2999ms_full_1s_classical": a_groups[("sens_2999ms_1s", "classical_sensitivity", "classical_riemannian_lda", None)]["cohort_mean_auc_full_precision"],
            "sens_2999ms_common_id_1s_classical": a_groups[("sens_2999ms_1s_common_id", "classical_sensitivity_common_id", "classical_riemannian_lda", None)]["cohort_mean_auc_full_precision"],
            "common_id_3999ms_2s_classical": a_groups[("common_id_3999ms_2s", "classical_sensitivity_common_id", "classical_riemannian_lda", None)]["cohort_mean_auc_full_precision"],
            "visible_cue_p1999ms_2s_classical": a_groups[("visible_cue_p1999ms_2s", "classical_control", "classical_riemannian_lda", None)]["cohort_mean_auc_full_precision"],
            "visible_cue_p1999ms_2s_scratch_8_16": a_groups[("visible_cue_p1999ms_2s", "separately_calibrated_neural_diagnostic", "scratch_eegnet", None)]["cohort_mean_auc_full_precision"],
            "visible_cue_p1999ms_2s_A_small_20k": a_groups[("visible_cue_p1999ms_2s", "separately_calibrated_neural_diagnostic", "pretrained_eegnet", "scale_100pct")]["cohort_mean_auc_full_precision"],
            "common_id_cohort_counts": a_controls["common_id_vs_full_1s_classical"]["cohort_summary"],
            "precue_1s_neural_status": a_controls["precue_1s_neural_compatibility"]["status"],
        },
        "stream_audit_004c_84dev": {
            "cohort_verdict": s004c["cohort_verdict"],
            "n_audited_sessions": s004c["coverage"]["n_audited_unique_sessions"],
            "n_expected_dev_sessions": s004c["coverage"]["n_expected_dev_cohort_sessions"],
            "verdict_counts": verdict_counts,
            "requires_reconstruction_sessions": reconstruct_sessions,
            "boundary_totals": boundary_totals,
        },
        "study3_reserved_confirmation": confirm_section,
    }


def plot_study3_scaling_and_factorial(study3: dict[str, Any], out_path: Path) -> None:
    """Render publication-grade 3-panel figure for Study 3 development scaling, 2x2 factorial, and controls."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 8.4,
            "axes.titlesize": 9.2,
            "axes.labelsize": 8.4,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.2,
        }
    )

    fig = plt.figure(figsize=(13.8, 4.6), dpi=300)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.06, 1.12, 1.02], wspace=0.38)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    sc = study3["scaling_curve_8dev"]
    rec = study3["factorial_44src_recipes"]
    ctrl = study3["matched_controls_A_small_20k"]

    # ---------------- PANEL (a): Source Participant Scaling (0 -> 4 -> 13 -> 44) ----------------
    x_pos = np.array([0, 1, 2, 3], dtype=float)
    x_lbls = ["0 sources\n(Scratch 8/16)", "4 sources\n(10% pilot)", "13 sources\n(30% pilot)", "44 sources\n(A: 100% 20k)"]
    means_curve = [
        sc["scratch_small_8_16"],
        sc["pretrained_4src_20k"],
        sc["pretrained_13src_20k"],
        sc["pretrained_44src_20k_A"],
    ]

    dev_sids = ["1", "2", "10", "11", "17", "22", "46", "53"]
    subj_trajs = {
        sid: [
            rec["A_small_20k"]["primary_matched_scratch"]["per_participant_auc"][sid],
            sc["per_participant_4src"][sid],
            sc["per_participant_13src"][sid],
            rec["A_small_20k"]["primary_pretrained_100pct"]["per_participant_auc"][sid],
        ]
        for sid in dev_sids
    }
    for sid, vals in subj_trajs.items():
        ax1.plot(x_pos, vals, color="#94A3B8", alpha=0.38, linewidth=0.9, marker="o", markersize=2.8, zorder=2)

    ax1.axhline(sc["classical_riemannian_lda"], color="#64748B", linestyle=":", linewidth=1.1, label=f"Classical LDA ({sc['classical_riemannian_lda']:.4f})")
    ax1.axhline(sc["scratch_wide_32_64"], color="#D97706", linestyle="--", linewidth=1.1, label=f"Wide scratch 32/64 ({sc['scratch_wide_32_64']:.4f})")
    ax1.plot(
        x_pos,
        means_curve,
        color="#0072B2",
        linewidth=2.3,
        marker="o",
        markersize=6.2,
        markerfacecolor="#0072B2",
        markeredgecolor="white",
        markeredgewidth=0.9,
        zorder=5,
        label="Equal-8-subj mean (EEGNet 8/16, 20k)",
    )
    for xi, mv in zip(x_pos, means_curve):
        ax1.text(xi, mv + 0.014, f"{mv:.4f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#0A3A5E")

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_lbls)
    ax1.set_ylim(0.44, 0.96)
    ax1.set_ylabel("Cross-day UD ROC-AUC (+3999 ms, 2.0 s)")
    ax1.set_title("(a) Cross-participant source scaling\n(8 dev people; 8/8 gain at 44 sources)", fontweight="bold", pad=7)
    ax1.grid(axis="y", color="#EAECEF", linewidth=0.7, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D0D7DE")

    # ---------------- PANEL (b): 44-Source 2x2 Width x Budget Factorial ----------------
    r_keys = ["A_small_20k", "B_small_100k", "C_wide_20k", "D_wide_100k"]
    r_labels = ["A: 8/16\n20k (12.7m)", "B: 8/16\n100k (55.1m)", "C: 32/64\n20k (18.7m)", "D: 32/64\n100k (82.6m)"]
    xr = np.arange(len(r_keys), dtype=float)
    w = 0.34

    pre_vals = [rec[k]["primary_pretrained_100pct"]["mean_auc_full_precision"] for k in r_keys]
    scr_vals = [rec[k]["primary_matched_scratch"]["mean_auc_full_precision"] for k in r_keys]
    pre_mins = [rec[k]["primary_pretrained_100pct"]["seed_min"] for k in r_keys]
    pre_maxs = [rec[k]["primary_pretrained_100pct"]["seed_max"] for k in r_keys]

    ax2.bar(xr - w / 2, scr_vals, width=w, color="#CBD5E1", edgecolor="#334155", linewidth=0.7, label="Matched-width scratch")
    ax2.bar(xr + w / 2, pre_vals, width=w, color="#0072B2", edgecolor="#0F172A", linewidth=0.7, label="44-source pretrained")
    yerr_low = np.array(pre_vals) - np.array(pre_mins)
    yerr_high = np.array(pre_maxs) - np.array(pre_vals)
    ax2.errorbar(
        xr + w / 2,
        pre_vals,
        yerr=[yerr_low, yerr_high],
        fmt="none",
        ecolor="#0F172A",
        elinewidth=1.1,
        capsize=3,
        zorder=6,
    )
    for xi, sv, pv, k in zip(xr, scr_vals, pre_vals, r_keys):
        diff = rec[k]["pretrained_minus_matched_scratch_mean_auc"]
        d_col = "#065F46" if diff > 0 else "#991B1B"
        ax2.text(xi - w / 2, sv - 0.012, f"{sv:.3f}", ha="center", va="top", fontsize=6.7, fontweight="bold", color="#1E293B")
        ax2.text(xi + w / 2, max(pv, rec[k]["primary_pretrained_100pct"]["seed_max"]) + 0.005, f"{pv:.4f}\n({diff:+.3f})", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=d_col)

    ax2.set_xticks(xr)
    ax2.set_xticklabels(r_labels)
    ax2.set_ylim(0.62, 0.775)
    ax2.set_ylabel("Equal-8-subj mean ROC-AUC (whiskers: seed min..max)")
    ax2.set_title("(b) 44-source capacity x budget factorial\n(RTX 5060 GPU wall-time in labels)", fontweight="bold", pad=7)
    ax2.grid(axis="y", color="#EAECEF", linewidth=0.7, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D0D7DE")

    # ---------------- PANEL (c): Eligibility, Survival & Cue Controls ----------------
    c_names = [
        "Pre-cue clean\n(-1 ms, 1.0 s)\nClassical",
        "Visible cue\n(+1999 ms, 2.0 s)\nClassical",
        "Visible cue\n(+1999 ms, 2.0 s)\nA_small (sep. cal.)",
        "Feedback 1.0 s\n(+2999 ms, full\n9,848 trials)",
        "Feedback 1.0 s\n(+2999 ms, common\n7,253 trials)",
        "Primary 2.0 s\n(+3999 ms, common\n7,253 trials)",
        "Primary 2.0 s\n(+3999 ms)\nA_small_20k",
    ]
    c_vals = [
        ctrl["precue_m1ms_clean_1s_classical"],
        ctrl["visible_cue_p1999ms_2s_classical"],
        ctrl["visible_cue_p1999ms_2s_A_small_20k"],
        ctrl["sens_2999ms_full_1s_classical"],
        ctrl["sens_2999ms_common_id_1s_classical"],
        ctrl["common_id_3999ms_2s_classical"],
        sc["pretrained_44src_20k_A"],
    ]
    c_cols = ["#94A3B8", "#F59E0B", "#D97706", "#60A5FA", "#2563EB", "#1D4ED8", "#0072B2"]
    yc = np.arange(len(c_names))[::-1]

    ax3.axvline(0.50, color="#64748B", linestyle="--", linewidth=0.9, zorder=1)
    ax3.barh(yc, c_vals, height=0.62, color=c_cols, edgecolor="#1E293B", linewidth=0.6, zorder=3)
    for yi, cv in zip(yc, c_vals):
        ax3.text(cv + 0.006, yi, f"{cv:.4f}", ha="left", va="center", fontsize=7.0, fontweight="bold", color="#0F172A")

    ax3.set_yticks(yc)
    ax3.set_yticklabels(c_names, fontsize=6.9)
    ax3.set_xlim(0.44, 0.80)
    ax3.set_xlabel("Equal-8-subj mean ROC-AUC")
    ax3.set_title("(c) Matched survival & cue diagnostics\n(common-ID 1s=0.5847 vs 2s=0.6442)", fontweight="bold", pad=7)
    ax3.grid(axis="x", color="#EAECEF", linewidth=0.7, zorder=0)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def build_dec2_artifacts(repo_root: Path, out_dir: Path, skip_hash_check: bool = False) -> dict[str, Any]:
    s12 = build_study12_artifacts(repo_root, out_dir, skip_hash_check=skip_hash_check)
    s3_manifest_counts = verify_study3_manifests(repo_root) if not skip_hash_check else {}
    s3_tables = extract_study3_tables(repo_root)

    fig3_path = out_dir / "study3_stieger_scaling_and_factorial.png"
    plot_study3_scaling_and_factorial(s3_tables, fig3_path)

    combined = {
        "schema_version": "fri-bci-dec2-verified-3study-tables-v1",
        "manifest_verification": {
            **s12["tables"]["manifest_verification"],
            **s3_manifest_counts,
        },
        "study1_physionet": s12["tables"]["study1_physionet"],
        "review_2026_11_18": s12["tables"]["review_2026_11_18"],
        "study2_bciciv_ds1": s12["tables"]["study2_bciciv_ds1"],
        "study3_stieger_cued_transfer": s3_tables,
    }
    combined_path = out_dir / "verified_dec2_3study_tables.json"
    combined_path.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8", newline="\n")
    return {
        "study2_figure_path": s12["figure_path"],
        "study3_figure_path": str(fig3_path),
        "tables_path": str(combined_path),
        "tables": combined,
    }


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument("--out-dir", type=Path, default=repo_root / "report" / "final_dec2" / "figures")
    parser.add_argument("--skip-hash-check", action="store_true")
    args = parser.parse_args(argv)

    res = build_dec2_artifacts(args.repo_root.resolve(), args.out_dir.resolve(), skip_hash_check=args.skip_hash_check)
    print("Wrote Study 2 figure:", res["study2_figure_path"])
    print("Wrote Study 3 figure:", res["study3_figure_path"])
    print("Wrote 3-study tables:", res["tables_path"])
    print("Manifest check:", json.dumps(res["tables"]["manifest_verification"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
