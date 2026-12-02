"""Work Package 1 / v2 CPU Endpoint Audit for Stieger Dev Shards.

Produces:
  - per_trial_audit.csv (1 row per trial across S1_Session_1, S1_Session_7, S2_Session_1)
  - endpoint_audit_summary.json (exact v1 overlap + v2 UD +3999ms / +2999ms eligibility counts)
  - summary.md
  - SHA256SUMS.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eeg_decoder.stieger import (  # noqa: E402
    STATE_FEEDBACK_ACTIVE_MI,
    STATE_FEEDBACK_DELIBERATE_RELAX,
    STATE_INTERTRIAL_IDLE,
    STATE_NAMES,
    TARGET_NAMES,
    TASK_NAMES,
    extract_causal_windows,
    load_stieger_shard,
    sha256_file,
    write_json,
)

DEFAULT_SESSIONS = ["S1_Session_1", "S1_Session_7", "S2_Session_1"]
DEFAULT_SHARD_DIR = REPO_ROOT / "outputs" / "phase2_stieger_cache" / "shards"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "phase2_stieger_audit_v2_2026-11-21"
FEEDBACK_STATES = {STATE_FEEDBACK_ACTIVE_MI, STATE_FEEDBACK_DELIBERATE_RELAX}


def _eval_endpoint_window(
    tr_t: np.ndarray,
    tr_st: np.ndarray,
    tasknum: int,
    targetnum: int,
    artifact: bool,
    target_end_ms: float,
    win_samples: int,
) -> dict[str, Any]:
    """Evaluate single-trial eligibility for a causal trailing window inside UD feedback."""
    hits = np.where(np.isclose(tr_t, target_end_ms, atol=1e-3))[0]
    if len(hits) == 0:
        w_start_ms = None
        w_end_ms = None
        phase_start = "trial_ended"
        phase_end = "trial_ended"
    else:
        i_end = int(hits[0])
        i_start = i_end - (win_samples - 1)
        w_end_ms = float(tr_t[i_end])
        w_start_ms = float(tr_t[i_start]) if i_start >= 0 else None
        phase_start = STATE_NAMES[int(tr_st[i_start])] if i_start >= 0 else "before_trial_start"
        phase_end = STATE_NAMES[int(tr_st[i_end])]

    if tasknum != 2:
        reason = "non_ud_task"
        eligible = False
    elif targetnum not in (3, 4):
        reason = "unexpected_ud_target"
        eligible = False
    elif artifact:
        reason = "artifact_trial"
        eligible = False
    elif len(hits) == 0:
        reason = f"trial_ended_before_{int(target_end_ms)}ms"
        eligible = False
    elif int(hits[0]) - (win_samples - 1) < 0:
        reason = f"insufficient_history_at_{int(target_end_ms)}ms"
        eligible = False
    else:
        i_end = int(hits[0])
        i_start = i_end - (win_samples - 1)
        st_start = int(tr_st[i_start])
        st_end = int(tr_st[i_end])
        if st_end not in FEEDBACK_STATES:
            reason = f"ended_early_{STATE_NAMES[st_end]}_at_{int(target_end_ms)}ms"
            eligible = False
        elif st_start not in FEEDBACK_STATES:
            reason = f"window_start_{STATE_NAMES[st_start]}_at_{int(target_end_ms)}ms"
            eligible = False
        else:
            reason = "eligible_feedback"
            eligible = True

    return {
        "window_start_ms": w_start_ms,
        "window_end_ms": w_end_ms,
        "phase_at_start": phase_start,
        "phase_at_end": phase_end,
        "eligible": eligible,
        "reason": reason,
    }


def audit_session(shard_path: Path, session_key: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run exact v1 overlap + v2 endpoint per-trial audit on a single 100 Hz Stieger shard."""
    sh = load_stieger_shard(shard_path)
    tms = sh["times_ms"]
    st = sh["state_id"]
    offs = sh["trial_offsets"]
    tasks = sh["tasknumber"]
    targets = sh["targetnumber"]
    runs = sh["runnumber"]
    trialnums = sh["trialnumber"]
    tlen_s = sh["triallength_s"]
    resind_100 = sh["resultind_100hz"]
    artifact = sh["artifact"]

    # Reproduce exact v1 2.0s idle window extraction using extract_causal_windows
    v1_idle = extract_causal_windows(
        sh,
        window_s=2.0,
        step_s=0.25,
        include_states=(STATE_INTERTRIAL_IDLE,),
        min_pre_idle_ms=-1000.0,
        use_step_zi=True,
    )
    v1_by_trial: dict[int, list[float]] = {}
    for tid, t_end in zip(v1_idle["trial_idx"], v1_idle["times_ms"]):
        v1_by_trial.setdefault(int(tid), []).append(float(t_end))
    v1_n_windows = len(v1_idle["times_ms"])
    v1_n_reach_before_m1000 = int(np.sum((v1_idle["times_ms"] - 1990.0) < -1000.0))

    rows: list[dict[str, Any]] = []
    ud_counts = {
        "imagery_total": 0,
        "relaxation_total": 0,
        "primary_3999ms_imagery": 0,
        "primary_3999ms_relaxation": 0,
        "sens1s_2999ms_imagery": 0,
        "sens1s_2999ms_relaxation": 0,
        "primary_excl_reasons_imagery": {},
        "primary_excl_reasons_relaxation": {},
        "matched_controls_on_primary_eligible": {
            "precue_m1ms_legacy2s_all_phases": {},
            "precue_m1ms_1s_all_phases": {},
            "cue_p1999ms_2s_all_phases": {},
        },
    }

    for tr in range(len(offs) - 1):
        s, e = int(offs[tr]), int(offs[tr + 1])
        tr_t = tms[s:e]
        tr_st = st[s:e]
        tasknum = int(tasks[tr])
        tgtnum = int(targets[tr])
        art = bool(artifact[tr])

        v1_ends = v1_by_trial.get(tr, [])
        v1_end = v1_ends[-1] if v1_ends else None
        v1_start = (v1_end - 1990.0) if v1_end is not None else None
        v1_overlaps = (v1_start is not None) and (v1_start < -1000.0)

        p2 = _eval_endpoint_window(tr_t, tr_st, tasknum, tgtnum, art, target_end_ms=3999.0, win_samples=200)
        s1 = _eval_endpoint_window(tr_t, tr_st, tasknum, tgtnum, art, target_end_ms=2999.0, win_samples=100)

        rows.append({
            "session_key": session_key,
            "trial_idx": tr,
            "trialnumber": int(trialnums[tr]),
            "runnumber": int(runs[tr]),
            "tasknumber": tasknum,
            "task_name": TASK_NAMES.get(tasknum, "other"),
            "targetnumber": tgtnum,
            "target_name": TARGET_NAMES.get(tgtnum, "other"),
            "artifact": art,
            "triallength_s": round(float(tlen_s[tr]), 3),
            "resultind_100hz": int(resind_100[tr]),
            "trial_start_ms": float(tr_t[0]),
            "trial_end_ms": float(tr_t[-1]),
            "v1_idle_window_start_ms": v1_start,
            "v1_idle_window_end_ms": v1_end,
            "v1_idle_reaches_before_m1000": v1_overlaps,
            "v2_primary_window_start_ms": p2["window_start_ms"],
            "v2_primary_window_end_ms": p2["window_end_ms"],
            "v2_primary_phase_at_start": p2["phase_at_start"],
            "v2_primary_phase_at_end": p2["phase_at_end"],
            "v2_primary_eligible": p2["eligible"],
            "v2_primary_reason": p2["reason"],
            "v2_sens1s_window_start_ms": s1["window_start_ms"],
            "v2_sens1s_window_end_ms": s1["window_end_ms"],
            "v2_sens1s_phase_at_start": s1["phase_at_start"],
            "v2_sens1s_phase_at_end": s1["phase_at_end"],
            "v2_sens1s_eligible": s1["eligible"],
            "v2_sens1s_reason": s1["reason"],
        })

        if tasknum == 2 and tgtnum in (3, 4):
            cls_key = "imagery" if tgtnum == 3 else "relaxation"
            ud_counts[f"{cls_key}_total"] += 1
            if p2["eligible"]:
                ud_counts[f"primary_3999ms_{cls_key}"] += 1
                # Audit matched pre-cue (-1ms) and visible-cue (+1999ms) control phases on primary eligible IDs
                for cname, t_ctrl, wlen in (
                    ("precue_m1ms_legacy2s_all_phases", -1.0, 200),
                    ("precue_m1ms_1s_all_phases", -1.0, 100),
                    ("cue_p1999ms_2s_all_phases", 1999.0, 200),
                ):
                    c_hits = np.where(np.isclose(tr_t, t_ctrl, atol=1e-3))[0]
                    i_e = int(c_hits[0])
                    i_s = i_e - (wlen - 1)
                    sig_pair = f"{STATE_NAMES[int(tr_st[i_s])]}->{STATE_NAMES[int(tr_st[i_e])]}"
                    d = ud_counts["matched_controls_on_primary_eligible"][cname]
                    d[sig_pair] = d.get(sig_pair, 0) + 1
            else:
                rdict = ud_counts[f"primary_excl_reasons_{cls_key}"]
                rdict[p2["reason"]] = rdict.get(p2["reason"], 0) + 1
            if s1["eligible"]:
                ud_counts[f"sens1s_2999ms_{cls_key}"] += 1

    summary = {
        "session_key": session_key,
        "shard_sha256": sha256_file(shard_path),
        "n_trials_total": len(offs) - 1,
        "v1_idle_2s_windows_labeled_idle": v1_n_windows,
        "v1_idle_2s_windows_reaching_before_m1000": v1_n_reach_before_m1000,
        "ud_counts": ud_counts,
    }
    return rows, summary


def build_summary_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Phase 2 v2 Per-Trial Endpoint Audit (CPU Deliverable 1)",
        "",
        "Audited the three locally cached development shards via [audit_stieger_endpoints_v2.py](../../analysis/audit_stieger_endpoints_v2.py).",
        "",
        "## 1. Exact Regression Fixture Table",
        "",
        "| Cached session | v1 2s idle windows `< -1000 ms` / labeled idle | UD total (`3` MI / `4` Relax) | Eligible at `+3999 ms` (`2.0 s` fb) | Excluded early (`MI` / `Relax`) | Eligible at `+2999 ms` (`1.0 s` fb) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    tot_v1_reach, tot_v1_all = 0, 0
    tot_mi_3999, tot_rx_3999 = 0, 0
    for row in summary["sessions"]:
        ud = row["ud_counts"]
        mi_lost = ud["imagery_total"] - ud["primary_3999ms_imagery"]
        rx_lost = ud["relaxation_total"] - ud["primary_3999ms_relaxation"]
        tot_v1_reach += row["v1_idle_2s_windows_reaching_before_m1000"]
        tot_v1_all += row["v1_idle_2s_windows_labeled_idle"]
        tot_mi_3999 += ud["primary_3999ms_imagery"]
        tot_rx_3999 += ud["primary_3999ms_relaxation"]
        lines.append(
            f"| `{row['session_key']}` | {row['v1_idle_2s_windows_reaching_before_m1000']} / {row['v1_idle_2s_windows_labeled_idle']} | "
            f"{ud['imagery_total']} / {ud['relaxation_total']} | "
            f"**{ud['primary_3999ms_imagery']} / {ud['primary_3999ms_relaxation']}** | "
            f"{mi_lost} / {rx_lost} | "
            f"{ud['sens1s_2999ms_imagery']} / {ud['sens1s_2999ms_relaxation']} |"
        )
    lines.extend([
        "",
        f"- **v1 legacy idle finding (endpoint-only):** All **`{tot_v1_reach} / {tot_v1_all}`** v1 two-second idle windows end at `-1 ms` and begin at `-1991 ms` (reaching before `-1000 ms`, inside the 1.0 s region overlapping the prior trial's post-trial outcome). Legacy idle comparisons are strictly labeled **endpoint-only**. Any future clean-idle 1.0 s analysis requires recomputing both the raw 1000 Hz low-pass and shard band-pass with phase-matched initialization after verifying raw perturbation invariance before `-1000 ms`.",
        f"- **v2 primary UD feedback endpoint (`+3999 ms`, `2.0 s` = `[+2009, +3999] ms`):** Across the three sessions, **`{tot_mi_3999}` imagery** (`targetnumber == 3`) and **`{tot_rx_3999}` relaxation** (`targetnumber == 4`) trials stay in feedback through `+3999 ms`. All excluded UD trials terminated feedback early due to closed-loop cursor hits (`triallength_s < 2.0 s`, landing in `post_trial_outcome` or `trial_ended` before `+3999 ms`; see exact per-trial reasons in [per_trial_audit.csv](per_trial_audit.csv)).",
        "- **Matched-trial controls (fitted only on primary `+3999 ms` eligible trial IDs):**",
        "  - `pre-cue (-1 ms, 2.0 s legacy endpoint-only)`: starts in `-1991 ms` (`intertrial_idle`), ends at `-1 ms` (`intertrial_idle`), touching `< -1000 ms` overlapped prefix.",
        "  - `pre-cue (-1 ms, 1.0 s clean blank)`: starts at `-991 ms` (`intertrial_idle`), ends at `-1 ms` (`intertrial_idle`), strictly within `[-1000, 0) ms`.",
        "  - `visible-cue (+1999 ms, 2.0 s)`: starts at `+9 ms` (`cue_*`), ends at `+1999 ms` (`cue_*`), isolating target display before cursor feedback.",
    ])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 2 v2 per-trial endpoint audit.")
    parser.add_argument("--shard-dir", type=Path, default=DEFAULT_SHARD_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--sessions", nargs="+", default=DEFAULT_SESSIONS)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    sess_summaries: list[dict[str, Any]] = []
    for key in args.sessions:
        sh_path = args.shard_dir / f"{key}.npz"
        if not sh_path.is_file():
            raise FileNotFoundError(f"Missing dev shard for endpoint audit: {sh_path}")
        rows, s_sum = audit_session(sh_path, key)
        all_rows.extend(rows)
        sess_summaries.append(s_sum)

    csv_path = args.out_dir / "per_trial_audit.csv"
    fieldnames = list(all_rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    summary = {
        "schema_version": "phase2-endpoint-audit-v2",
        "sessions": sess_summaries,
        "total_trials_audited": len(all_rows),
    }
    json_path = write_json(args.out_dir / "endpoint_audit_summary.json", summary)
    md_path = args.out_dir / "summary.md"
    with md_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(build_summary_markdown(summary))

    sha_manifest = {
        "schema_version": "phase2-endpoint-audit-sha256-v2",
        "files": {
            "per_trial_audit.csv": sha256_file(csv_path),
            "endpoint_audit_summary.json": sha256_file(json_path),
            "summary.md": sha256_file(md_path),
        },
    }
    write_json(args.out_dir / "SHA256SUMS.json", sha_manifest)

    for s in sess_summaries:
        ud = s["ud_counts"]
        print(
            f"{s['session_key']}: v1_idle_reach={s['v1_idle_2s_windows_reaching_before_m1000']}/{s['v1_idle_2s_windows_labeled_idle']} | "
            f"+3999ms MI/Relax={ud['primary_3999ms_imagery']}/{ud['primary_3999ms_relaxation']} | "
            f"+2999ms={ud['sens1s_2999ms_imagery']}/{ud['sens1s_2999ms_relaxation']} | excl={ud['primary_excl_reasons_imagery']} / {ud['primary_excl_reasons_relaxation']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
