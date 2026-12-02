"""Task 004b: Development-stream validity and task-structure confound audit for Stieger shards.

Read-only CPU audit over Stieger development shards (default local subset: S1_Session_1,
S1_Session_7, S2_Session_1; full-cohort mode `--require-full-dev-cohort` audits all 84
manifest-declared development sessions).

Key invariants enforced:
  - Validates filename, manifest membership/role, schema, and internal NPZ metadata BEFORE
    decompressing EEG/timestamp sample arrays; hard-blocks reserved `test_subjects`.
  - Uses full IEEE-754 float64 precision for all pass/fail comparisons; rounds only for output.
  - Checks per-channel splice step ratios against per-channel settled step medians (catching
    single-channel jumps) with explicit constant/near-zero reference handling.
  - Validates converter timestamp origins (`-1991 ms` start, `-991 ms` post-overlap, `+9 ms` cue)
    in addition to uniform `10 ms` spacing; never claims raw 1000 Hz phase or raw causation
    without actual raw-signal validation (`available_not_validated` vs `unresolved_without_raw_1000hz_mat`).
  - Derives every Markdown/JSON summary claim strictly from audited rows and preserves
    interrupt-safe partial diagnostics without ever labeling partial coverage a cohort pass.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import re
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eeg_decoder.stieger import (  # noqa: E402
    CANONICAL_9_CHANNELS,
    STATE_CUE_ACTIVE_MI,
    STATE_CUE_DELIBERATE_RELAX,
    STATE_FEEDBACK_ACTIVE_MI,
    STATE_FEEDBACK_DELIBERATE_RELAX,
    STATE_INTERTRIAL_IDLE,
    STATE_NAMES,
    STATE_POST_TRIAL_OUTCOME,
    STATE_UNLABELED_OR_ARTIFACT,
    TARGET_NAMES,
    TASK_NAMES,
    sha256_file,
    validate_split_config,
    write_json,
)

SCHEMA_VERSION = "stieger-stream-validity-audit-004b-v2"
DEFAULT_SESSIONS = ("S1_Session_1", "S1_Session_7", "S2_Session_1")
DEFAULT_SHARD_DIR = REPO_ROOT / "outputs" / "phase2_stieger_cache" / "shards"
DEFAULT_RAW_DIR = REPO_ROOT / "outputs" / "phase2_stieger_cache" / "raw"
DEFAULT_OUT_DIR = REPO_ROOT / "outputs" / "stream_validity_audit_004b"
DEFAULT_SPLIT_CFG = REPO_ROOT / "configs" / "phase2_stieger_split.json"
DEFAULT_TRAIN_V1_CFG = REPO_ROOT / "configs" / "phase2_training.json"
DEFAULT_TRAIN_V2_CFG = REPO_ROOT / "configs" / "phase2_training_v2.json"
DEFAULT_MANIFEST = REPO_ROOT / "results" / "phase2_stieger_audit_2026-11-19" / "stieger_figshare_manifest.json"

SESSION_KEY_RE = re.compile(r"^S(\d+)_Session_(\d+)$")

# Documented engineering diagnostic thresholds (not physiological proofs):
EXPECTED_SHARD_SRATE_HZ = 100
SETTLED_OVERLAP_TOL_UV = 1e-3            # Full-precision max |tail - head| on 500-1000 ms overlap
GRID_ATOL_MS = 1e-2                      # 10.0 ms sample spacing & converter origin tolerance
EXPECTED_TRIAL_START_MS = -1991.0        # Converter decim_start=9 on [-2000..+T) ms 1000 Hz cell
EXPECTED_FIRST_NEW_SAMPLE_MS = -991.0    # Sample index 100 after 100-sample (1.0 s) overlap
EXPECTED_CUE_FIRST_SAMPLE_MS = 9.0       # Sample index 200 (first causal 100 Hz sample in [0, 2000) ms)
CONST_SIGNAL_STD_TOL_UV = 1e-12          # Zero/near-zero variance threshold for correlation
CONST_STEP_REF_TOL_UV = 1e-9             # Near-zero within-channel median step guard
JOIN_MAX_CHANNEL_STEP_RATIO_TOL = 20.0   # Engineering cap on max_c(|jump_c| / within_med_step_c)
WARMUP_SAMPLES_100HZ = 200               # 2.0 s startup warmup per continuous within-run segment


def norm_lf_sha256(path: str | Path) -> str:
    """Compute SHA-256 over LF-normalized bytes for cross-OS reproducibility."""
    raw = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def _clean_float(val: float | None, digits: int = 6) -> float | None:
    if val is None or not math.isfinite(float(val)):
        return None
    return round(float(val), digits)


def collect_git_provenance(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Record current Git HEAD revision and working-tree dirty state without modifying files."""
    try:
        head = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        porcelain = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        modified_tracked = []
        untracked_count = 0
        for line in porcelain:
            if not line:
                continue
            if line.startswith("?? "):
                untracked_count += 1
            else:
                modified_tracked.append(line[3:].strip())
        return {
            "git_available": True,
            "head_commit": head,
            "is_dirty": bool(porcelain),
            "modified_tracked_count": len(modified_tracked),
            "untracked_count": untracked_count,
            "modified_tracked_paths": modified_tracked[:50],
        }
    except Exception as exc:
        return {
            "git_available": False,
            "head_commit": None,
            "is_dirty": None,
            "error": str(exc),
        }


def parse_session_key(session_key: str) -> tuple[int, int]:
    """Parse `S<subject>_Session_<session>` strictly."""
    match = SESSION_KEY_RE.match(session_key.strip())
    if not match:
        raise ValueError(f"Malformed Stieger session key: {session_key!r}")
    return int(match.group(1)), int(match.group(2))


def load_and_verify_manifest_dev_set(
    manifest_path: Path | None,
    split_cfg: dict[str, Any],
    allow_synthetic_no_manifest: bool = False,
) -> tuple[dict[str, dict[str, Any]] | None, list[str], str | None]:
    """Load Figshare manifest and verify exact agreement with split_cfg development cohort.

    Fails closed if manifest is missing, malformed, or disagrees with `split_cfg` unless
    `allow_synthetic_no_manifest=True` is explicitly passed for synthetic unit-test fixtures.
    """
    validate_split_config(split_cfg)
    dev_subjects = {int(x) for x in split_cfg["dev_subjects"]}
    test_subjects = {int(x) for x in split_cfg["test_subjects"]}
    src_subjects = {int(x) for x in split_cfg["source_train_subjects_order"]}

    if manifest_path is None or not Path(manifest_path).is_file():
        if allow_synthetic_no_manifest:
            return None, [], None
        raise FileNotFoundError(
            f"Production stream audit requires a valid Figshare manifest at {manifest_path}; "
            "pass allow_synthetic_no_manifest=True ONLY for synthetic test fixtures."
        )

    try:
        manifest_data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Malformed JSON in manifest {manifest_path}: {exc}") from exc

    sessions_list = manifest_data.get("sessions")
    if not isinstance(sessions_list, list) or not sessions_list:
        raise ValueError(f"Manifest {manifest_path} must contain a non-empty 'sessions' list.")

    by_key: dict[str, dict[str, Any]] = {}
    dev_keys: list[tuple[int, int, str]] = []
    manifest_dev_subjects: set[int] = set()

    for idx, row in enumerate(sessions_list):
        if not isinstance(row, dict) or "session_key" not in row or "subject_id" not in row or "session_id" not in row:
            raise ValueError(f"Manifest row {idx} missing required keys (session_key/subject_id/session_id).")
        skey = str(row["session_key"])
        if skey in by_key:
            raise ValueError(f"Duplicate session_key {skey!r} in manifest {manifest_path}.")
        fn_subj, fn_sess = parse_session_key(skey)
        r_subj = int(row["subject_id"])
        r_sess = int(row["session_id"])
        if (fn_subj, fn_sess) != (r_subj, r_sess):
            raise ValueError(f"Manifest key {skey!r} disagrees with subject_id={r_subj}, session_id={r_sess}.")
        if r_subj not in (dev_subjects | test_subjects | src_subjects):
            raise ValueError(f"Manifest subject S{r_subj} not present in split_cfg partitions.")

        expected_part = "dev" if r_subj in dev_subjects else "test" if r_subj in test_subjects else "source_train"
        if "partition" in row and str(row["partition"]) != expected_part:
            raise ValueError(
                f"Manifest partition mismatch for {skey}: got {row['partition']!r}, split_cfg expects {expected_part!r}."
            )
        norm_row = {**row, "partition": expected_part}
        by_key[skey] = norm_row
        if expected_part == "dev":
            dev_keys.append((r_subj, r_sess, skey))
            manifest_dev_subjects.add(r_subj)

    if manifest_dev_subjects != dev_subjects:
        missing_dev_s = sorted(dev_subjects - manifest_dev_subjects)
        raise ValueError(f"Manifest missing development subjects from split_cfg: {missing_dev_s}")

    expected_n_dev = int(split_cfg.get("counts", {}).get("dev", {}).get("n_sessions", len(dev_keys)))
    if len(dev_keys) != expected_n_dev:
        raise ValueError(
            f"Manifest dev session count ({len(dev_keys)}) mismatches split_cfg counts.dev.n_sessions ({expected_n_dev})."
        )

    dev_keys.sort(key=lambda t: (t[0], t[1]))
    ordered_dev_keys = [t[2] for t in dev_keys]
    return by_key, ordered_dev_keys, sha256_file(manifest_path)


def validate_shard_schema(sh: dict[str, Any], session_key: str) -> None:
    """Validate assumed 100 Hz converter schema, canonical channel order, shapes, and metadata."""
    required_keys = {
        "eeg", "times_ms", "state_id", "trial_offsets", "channels",
        "subject_id", "session_id", "srate_hz", "tasknumber", "runnumber",
        "trialnumber", "targetnumber", "triallength_s", "resultind_100hz", "artifact",
    }
    missing = required_keys - set(sh.keys())
    if missing:
        raise ValueError(f"{session_key}: shard missing required schema keys: {sorted(missing)}")

    srate_raw = np.asarray(sh["srate_hz"])
    if srate_raw.size != 1 or not np.isfinite(srate_raw.item()):
        raise ValueError(f"{session_key}: non-scalar or non-finite srate_hz.")
    srate = int(srate_raw.item())
    if srate != EXPECTED_SHARD_SRATE_HZ:
        raise ValueError(
            f"{session_key}: unsupported shard srate_hz={srate}; audit schema requires {EXPECTED_SHARD_SRATE_HZ} Hz."
        )

    channels = [str(c) for c in np.asarray(sh["channels"]).tolist()]
    if channels != list(CANONICAL_9_CHANNELS):
        raise ValueError(
            f"{session_key}: non-canonical channel list/order {channels}; expected {list(CANONICAL_9_CHANNELS)}."
        )

    eeg = np.asarray(sh["eeg"])
    tms = np.asarray(sh["times_ms"])
    st = np.asarray(sh["state_id"])
    offs = np.asarray(sh["trial_offsets"])

    if eeg.ndim != 2 or eeg.shape[0] != len(CANONICAL_9_CHANNELS):
        raise ValueError(f"{session_key}: invalid eeg shape {eeg.shape}; expected (9, n_samples).")
    if tms.ndim != 1 or st.ndim != 1 or len(tms) != eeg.shape[1] or len(st) != eeg.shape[1]:
        raise ValueError(
            f"{session_key}: sample length mismatch across eeg ({eeg.shape[1]}), times_ms ({len(tms)}), state_id ({len(st)})."
        )
    if offs.ndim != 1 or len(offs) < 2 or not np.all(np.isfinite(offs)):
        raise ValueError(f"{session_key}: trial_offsets must be 1D finite with len >= 2.")
    offs_i = offs.astype(np.int64)
    if int(offs_i[0]) != 0 or int(offs_i[-1]) != eeg.shape[1] or not np.all(np.diff(offs_i) > 0):
        raise ValueError(
            f"{session_key}: trial_offsets must start at 0, end at {eeg.shape[1]}, and strictly increase."
        )

    n_trials = len(offs_i) - 1
    for meta_key in ("tasknumber", "runnumber", "trialnumber", "targetnumber", "resultind_100hz", "artifact"):
        arr = np.asarray(sh[meta_key])
        if arr.ndim != 1 or len(arr) != n_trials:
            raise ValueError(f"{session_key}: {meta_key} length {len(arr)} != n_trials ({n_trials}).")
        if not np.all(np.isfinite(arr.astype(np.float64))):
            raise ValueError(f"{session_key}: {meta_key} contains non-finite metadata entries.")

    tl = np.asarray(sh["triallength_s"])
    if tl.ndim != 1 or len(tl) != n_trials:
        raise ValueError(f"{session_key}: triallength_s length {len(tl)} != n_trials ({n_trials}).")


def validate_and_load_dev_shard(
    shard_path: Path,
    expected_session_key: str,
    split_cfg: dict[str, Any],
    allowed_dev_sessions: set[str],
    manifest_by_key: dict[str, dict[str, Any]] | None = None,
    allow_synthetic_no_manifest: bool = False,
) -> dict[str, Any]:
    """Validate filename, manifest membership/role, AND internal metadata before loading EEG arrays."""
    validate_split_config(split_cfg)
    dev_subjects = {int(x) for x in split_cfg["dev_subjects"]}
    test_subjects = {int(x) for x in split_cfg["test_subjects"]}

    fn_stem = shard_path.stem
    if fn_stem != expected_session_key:
        raise ValueError(f"Shard filename stem {fn_stem!r} does not match requested {expected_session_key!r}.")

    fn_subj, fn_sess = parse_session_key(fn_stem)
    if fn_subj in test_subjects:
        raise PermissionError(
            f"Refusing reserved test participant S{fn_subj} from filename {shard_path.name}."
        )
    if fn_subj not in dev_subjects:
        raise PermissionError(
            f"Refusing non-development participant S{fn_subj} ({shard_path.name}); dev_subjects={sorted(dev_subjects)}."
        )
    if expected_session_key not in allowed_dev_sessions:
        raise PermissionError(
            f"Session {expected_session_key} is not in the authorized development session allowlist."
        )

    if manifest_by_key is None:
        if not allow_synthetic_no_manifest:
            raise ValueError("Production shard loading requires verified manifest_by_key.")
    else:
        if expected_session_key not in manifest_by_key:
            raise KeyError(f"Requested session {expected_session_key!r} does not exist in Figshare manifest.")
        mrow = manifest_by_key[expected_session_key]
        if str(mrow.get("partition")) != "dev":
            raise PermissionError(
                f"Manifest partition for {expected_session_key} is {mrow.get('partition')!r}, expected 'dev'."
            )
        if int(mrow["subject_id"]) != fn_subj or int(mrow["session_id"]) != fn_sess:
            raise ValueError(f"Manifest subject/session mismatch for {expected_session_key}.")

    # Lazy NPZ open: inspect scalar metadata keys BEFORE decompressing EEG/timestamp arrays.
    with np.load(shard_path, allow_pickle=False) as z:
        required_meta = {"subject_id", "session_id", "srate_hz", "channels"}
        missing_meta = required_meta - set(z.files)
        if missing_meta:
            raise KeyError(f"Shard {shard_path.name} missing required metadata keys: {sorted(missing_meta)}")

        sub_arr = np.asarray(z["subject_id"])
        ses_arr = np.asarray(z["session_id"])
        if sub_arr.size != 1 or ses_arr.size != 1 or not (np.isfinite(sub_arr.item()) and np.isfinite(ses_arr.item())):
            raise ValueError(f"Shard {shard_path.name} has non-scalar or non-finite subject_id/session_id.")
        meta_subj = int(sub_arr.item())
        meta_sess = int(ses_arr.item())

        if meta_subj in test_subjects:
            raise PermissionError(
                f"CRITICAL: {shard_path.name} internal metadata contains reserved test subject_id={meta_subj}!"
            )
        if meta_subj not in dev_subjects:
            raise PermissionError(
                f"Shard {shard_path.name} internal subject_id={meta_subj} is not in dev_subjects."
            )
        if meta_subj != fn_subj or meta_sess != fn_sess:
            raise ValueError(
                f"Shard {shard_path.name} internal metadata (S{meta_subj}_Session_{meta_sess}) "
                f"mismatches filename {expected_session_key}."
            )

        loaded = {k: z[k] for k in z.files}

    validate_shard_schema(loaded, expected_session_key)
    return loaded


def _channel_correlations(
    a_uv: np.ndarray,
    b_uv: np.ndarray,
    channel_names: list[str],
    const_tol_uv: float = CONST_SIGNAL_STD_TOL_UV,
) -> dict[str, Any]:
    """Compute per-channel Pearson correlations with explicit constant/non-finite handling."""
    if a_uv.shape != b_uv.shape or a_uv.ndim != 2 or a_uv.shape[1] < 2:
        return {
            "status": "not_applicable",
            "constant_channel_count": 0,
            "constant_channels": "",
            "nonfinite_channel_count": 0,
            "min": None,
            "median": None,
            "max": None,
            "per_channel": {},
        }

    const_chs: list[str] = []
    nonfinite_chs: list[str] = []
    valid_corrs: list[float] = []
    per_ch: dict[str, float | None] = {}

    for c_idx, ch_name in enumerate(channel_names):
        va = a_uv[c_idx]
        vb = b_uv[c_idx]
        if not (np.all(np.isfinite(va)) and np.all(np.isfinite(vb))):
            nonfinite_chs.append(ch_name)
            per_ch[ch_name] = None
            continue
        da = va - float(np.mean(va))
        db = vb - float(np.mean(vb))
        na = float(np.linalg.norm(da))
        nb = float(np.linalg.norm(db))
        if na <= const_tol_uv or nb <= const_tol_uv:
            const_chs.append(ch_name)
            per_ch[ch_name] = None
            continue
        r = float(np.clip(np.dot(da, db) / (na * nb), -1.0, 1.0))
        valid_corrs.append(r)
        per_ch[ch_name] = round(r, 6)

    if nonfinite_chs:
        status = "nonfinite_signal_present"
    elif const_chs:
        status = "constant_signal_present"
    else:
        status = "ok"

    return {
        "status": status,
        "constant_channel_count": len(const_chs),
        "constant_channels": ";".join(const_chs),
        "nonfinite_channel_count": len(nonfinite_chs),
        "min": float(np.min(valid_corrs)) if valid_corrs else None,
        "median": float(np.median(valid_corrs)) if valid_corrs else None,
        "max": float(np.max(valid_corrs)) if valid_corrs else None,
        "per_channel": per_ch,
    }


def _check_trial_grid_and_origin(
    tr_t: np.ndarray,
    expected_dt_ms: float = 10.0,
) -> dict[str, Any]:
    """Validate uniform 10 ms sample spacing AND converter relative timestamp origin conventions."""
    nonfinite = int(np.sum(~np.isfinite(tr_t)))
    if nonfinite > 0 or len(tr_t) < 2:
        return {
            "uniform_10ms": False,
            "origin_matches_converter": False,
            "nonfinite_count": nonfinite,
            "dt_min_ms": None,
            "dt_max_ms": None,
        }
    dts = np.diff(tr_t.astype(np.float64))
    dt_min = float(np.min(dts))
    dt_max = float(np.max(dts))
    uniform = bool(np.all(np.abs(dts - expected_dt_ms) <= GRID_ATOL_MS))

    # Converter convention (`stieger.py` decim_start=9 on 1000 Hz [-2000..T) ms):
    # idx 0 -> -1991.0 ms; idx 100 -> -991.0 ms (if present); idx 200 -> +9.0 ms (if present).
    origin_ok = abs(float(tr_t[0]) - EXPECTED_TRIAL_START_MS) <= GRID_ATOL_MS
    if len(tr_t) > 100:
        origin_ok = origin_ok and (abs(float(tr_t[100]) - EXPECTED_FIRST_NEW_SAMPLE_MS) <= GRID_ATOL_MS)
    if len(tr_t) > 200:
        origin_ok = origin_ok and (abs(float(tr_t[200]) - EXPECTED_CUE_FIRST_SAMPLE_MS) <= GRID_ATOL_MS)

    return {
        "uniform_10ms": uniform,
        "origin_matches_converter": bool(origin_ok),
        "nonfinite_count": 0,
        "dt_min_ms": dt_min,
        "dt_max_ms": dt_max,
    }


def _compute_exposure_and_exclusions(
    sh: dict[str, Any],
    boundary_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Quantify deduplicated timeline exposure, warmup loss, artifact spans, and break counts by task/class."""
    srate = int(np.asarray(sh["srate_hz"]).item())
    offs = np.asarray(sh["trial_offsets"], dtype=np.int64)
    st = np.asarray(sh["state_id"], dtype=np.int8)
    tasks = np.asarray(sh["tasknumber"], dtype=np.int64)
    targets = np.asarray(sh["targetnumber"], dtype=np.int64)
    artifacts = np.asarray(sh["artifact"], dtype=bool)
    resind_100 = np.asarray(sh["resultind_100hz"], dtype=np.int64)
    n_trials = len(offs) - 1
    nominal_overlap = round(1.0 * srate)

    joinable_prev = [False] * n_trials
    for k, brow in enumerate(boundary_rows):
        if brow["chronology_status"] in (
            "valid_within_run_dedup_join",
            "continuous_dedup_with_in_timeline_artifact_mask",
        ):
            joinable_prev[k + 1] = True

    # Partition trials into continuous segments separated by hard breaks
    segments: list[list[int]] = []
    for k in range(n_trials):
        if k == 0 or not joinable_prev[k]:
            segments.append([k])
        else:
            segments[-1].append(k)

    by_task: dict[str, dict[str, Any]] = {}
    for t_name in ("UD", "LR", "2D", "other"):
        by_task[t_name] = {
            "n_segments": 0,
            "n_trials_total": 0,
            "n_trials_artifact": 0,
            "artifact_trials_by_target": {},
            "early_ended_before_3999ms_non_artifact_by_target": {},
            "dedup_total_s": 0.0,
            "warmup_lost_s": 0.0,
            "warmup_lost_by_state_s": {sname: 0.0 for sname in STATE_NAMES.values()},
            "warmup_overlapped_feedback_episodes_by_target": {},
            "post_warmup_usable_by_state_s": {sname: 0.0 for sname in STATE_NAMES.values()},
        }

    for seg in segments:
        first_task = TASK_NAMES.get(int(tasks[seg[0]]), "other")
        by_task[first_task]["n_segments"] += 1

        # Build deduplicated state & trial-owner arrays for this segment
        seg_states: list[np.ndarray] = []
        seg_trial_owners: list[np.ndarray] = []
        for idx_in_seg, tr in enumerate(seg):
            s, e = int(offs[tr]), int(offs[tr + 1])
            start_local = 0 if idx_in_seg == 0 else nominal_overlap
            st_slice = st[s + start_local : e]
            seg_states.append(st_slice)
            seg_trial_owners.append(np.full(len(st_slice), tr, dtype=np.int64))

            t_name = TASK_NAMES.get(int(tasks[tr]), "other")
            tgt_key = f"target_{int(targets[tr])}_{TARGET_NAMES.get(int(targets[tr]), 'other')}"
            by_task[t_name]["n_trials_total"] += 1
            if bool(artifacts[tr]):
                by_task[t_name]["n_trials_artifact"] += 1
                d_art = by_task[t_name]["artifact_trials_by_target"]
                d_art[tgt_key] = d_art.get(tgt_key, 0) + 1
            else:
                # Neutral early-end count (< +3999 ms corresponds to resultind_100hz < 599 on -1991 ms grid)
                if int(resind_100[tr]) < 599:
                    d_early = by_task[t_name]["early_ended_before_3999ms_non_artifact_by_target"]
                    d_early[tgt_key] = d_early.get(tgt_key, 0) + 1

        cat_st = np.concatenate(seg_states, axis=0)
        cat_tr = np.concatenate(seg_trial_owners, axis=0)
        w_n = min(WARMUP_SAMPLES_100HZ, len(cat_st))

        by_task[first_task]["dedup_total_s"] += len(cat_st) / float(srate)
        by_task[first_task]["warmup_lost_s"] += w_n / float(srate)

        warm_st = cat_st[:w_n]
        warm_tr = cat_tr[:w_n]
        post_st = cat_st[w_n:]

        for scode, sname in STATE_NAMES.items():
            by_task[first_task]["warmup_lost_by_state_s"][sname] += int(np.sum(warm_st == scode)) / float(srate)
            by_task[first_task]["post_warmup_usable_by_state_s"][sname] += int(np.sum(post_st == scode)) / float(srate)

        fb_in_warm_Mask = np.isin(warm_st, [STATE_FEEDBACK_ACTIVE_MI, STATE_FEEDBACK_DELIBERATE_RELAX])
        if np.any(fb_in_warm_Mask):
            for hit_tr in np.unique(warm_tr[fb_in_warm_Mask]).tolist():
                tgt_k = f"target_{int(targets[hit_tr])}_{TARGET_NAMES.get(int(targets[hit_tr]), 'other')}"
                dw = by_task[first_task]["warmup_overlapped_feedback_episodes_by_target"]
                dw[tgt_k] = dw.get(tgt_k, 0) + 1

    # Round float seconds cleanly for JSON serialization
    for t_name, rec in by_task.items():
        rec["dedup_total_s"] = round(rec["dedup_total_s"], 3)
        rec["warmup_lost_s"] = round(rec["warmup_lost_s"], 3)
        rec["warmup_lost_by_state_s"] = {k: round(v, 3) for k, v in rec["warmup_lost_by_state_s"].items()}
        rec["post_warmup_usable_by_state_s"] = {k: round(v, 3) for k, v in rec["post_warmup_usable_by_state_s"].items()}

    return {
        "warmup_rule_s": WARMUP_SAMPLES_100HZ / float(srate),
        "n_continuous_segments_total": len(segments),
        "by_task": by_task,
    }


def audit_shard_boundaries_and_labels(
    sh: dict[str, Any],
    session_key: str,
    shard_sha256: str,
    raw_mat_available: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Execute Work Package A per-boundary chronology, per-channel join, filter, and label audit."""
    validate_shard_schema(sh, session_key)

    srate = int(np.asarray(sh["srate_hz"]).item())
    expected_dt_ms = 1000.0 / float(srate)
    nominal_overlap = round(1.0 * srate)

    channels = [str(c) for c in np.asarray(sh["channels"]).tolist()]
    eeg_uv = np.asarray(sh["eeg"], dtype=np.float64) * 1e6
    tms = np.asarray(sh["times_ms"], dtype=np.float64)
    st = np.asarray(sh["state_id"], dtype=np.int8)
    offs = np.asarray(sh["trial_offsets"], dtype=np.int64)
    tasks = np.asarray(sh["tasknumber"], dtype=np.int64)
    targets = np.asarray(sh["targetnumber"], dtype=np.int64)
    runs = np.asarray(sh["runnumber"], dtype=np.int64)
    trialnums = np.asarray(sh["trialnumber"], dtype=np.int64)
    resind_100 = np.asarray(sh["resultind_100hz"], dtype=np.int64)
    artifacts = np.asarray(sh["artifact"], dtype=bool)

    n_trials = len(offs) - 1
    subj_id = int(np.asarray(sh["subject_id"]).item())
    sess_id = int(np.asarray(sh["session_id"]).item())

    # Raw 1000 Hz status: presence of a file NEVER implies inspection or validated causation
    raw_present = bool(raw_mat_available)
    raw_inspected = False
    raw_validated = False
    cause_status = "available_not_validated" if raw_present else "unresolved_without_raw_1000hz_mat"
    raw_phase_status = "unresolved_shard_spacing_does_not_prove_raw_1000hz_phase"

    # Work Package A.5: State-label & task verification across all trials
    state_by_task: dict[str, dict[str, int]] = {
        t_key: {name: 0 for name in STATE_NAMES.values()} for t_key in ("LR", "UD", "2D", "other")
    }
    targets_by_task: dict[str, dict[str, int]] = {"LR": {}, "UD": {}, "2D": {}, "other": {}}
    post_outcome_leak_to_idle_trials = 0
    artifact_leak_to_non_artifact_state_trials = 0
    unexpected_task_target_trials = 0

    for tr in range(n_trials):
        s, e = int(offs[tr]), int(offs[tr + 1])
        t_name = TASK_NAMES.get(int(tasks[tr]), "other")
        tgt = int(targets[tr])
        art = bool(artifacts[tr])
        res_i = int(resind_100[tr])
        tr_st = st[s:e]

        targets_by_task[t_name][str(tgt)] = targets_by_task[t_name].get(str(tgt), 0) + 1
        if not art:
            if t_name == "LR" and tgt not in (1, 2):
                unexpected_task_target_trials += 1
            elif t_name == "UD" and tgt not in (3, 4):
                unexpected_task_target_trials += 1
            elif t_name == "2D" and tgt not in (1, 2, 3, 4):
                unexpected_task_target_trials += 1

        for sid_code, sname in STATE_NAMES.items():
            state_by_task[t_name][sname] += int(np.sum(tr_st == sid_code))

        if art:
            if np.any(tr_st != STATE_UNLABELED_OR_ARTIFACT):
                artifact_leak_to_non_artifact_state_trials += 1
        elif 0 <= res_i < (e - s) - 1:
            post_slice = tr_st[res_i + 1 :]
            if np.any(post_slice != STATE_POST_TRIAL_OUTCOME):
                post_outcome_leak_to_idle_trials += 1

    boundary_rows: list[dict[str, Any]] = []
    status_counts: dict[str, int] = {}
    agg_overlap_label_pairs: dict[str, int] = {}

    for k in range(n_trials - 1):
        s0, e0 = int(offs[k]), int(offs[k + 1])
        s1, e1 = int(offs[k + 1]), int(offs[k + 2])
        n0 = e0 - s0
        n1 = e1 - s1

        tr0_t = tms[s0:e0]
        tr1_t = tms[s1:e1]
        tr0_st = st[s0:e0]
        tr1_st = st[s1:e1]
        tr0_eeg = eeg_uv[:, s0:e0]
        tr1_eeg = eeg_uv[:, s1:e1]

        g0 = _check_trial_grid_and_origin(tr0_t, expected_dt_ms)
        g1 = _check_trial_grid_and_origin(tr1_t, expected_dt_ms)
        nf_eeg0 = int(np.sum(~np.isfinite(tr0_eeg)))
        nf_eeg1 = int(np.sum(~np.isfinite(tr1_eeg)))

        tnum0, tnum1 = int(trialnums[k]), int(trialnums[k + 1])
        tnum_step = tnum1 - tnum0
        run0, run1 = int(runs[k]), int(runs[k + 1])
        same_run = run0 == run1
        task0, task1 = int(tasks[k]), int(tasks[k + 1])
        same_task = task0 == task1
        mixed_task_same_run = bool(same_run and not same_task)
        art0, art1 = bool(artifacts[k]), bool(artifacts[k + 1])
        any_art = art0 or art1

        res0 = int(resind_100[k])
        post0_samples = (n0 - 1 - res0) if res0 >= 0 else -1
        precue1_samples = int(np.sum(tr1_t < 0.0)) if g1["nonfinite_count"] == 0 else -1

        # Per-channel robust within-channel step reference on settled interior of trial k
        int_start = min(20, max(0, n0 - 2))
        ref_const_chs: list[str] = []
        within_ch_med_uv: np.ndarray | None = None
        within_pooled_med_uv: float | None = None
        if n0 >= 3 and nf_eeg0 == 0 and (n0 - int_start) >= 2:
            ch_diffs = np.abs(np.diff(tr0_eeg[:, int_start:], axis=1))
            within_ch_med_uv = np.median(ch_diffs, axis=1)
            within_pooled_med_uv = float(np.median(ch_diffs))
            for c_idx, ch_name in enumerate(channels):
                if float(within_ch_med_uv[c_idx]) <= CONST_STEP_REF_TOL_UV:
                    ref_const_chs.append(ch_name)

        naive_jump_max_uv_raw: float | None = None
        if n0 >= 1 and n1 >= 1 and nf_eeg0 == 0 and nf_eeg1 == 0:
            naive_jump_max_uv_raw = float(np.max(np.abs(tr1_eeg[:, 0] - tr0_eeg[:, -1])))

        can_eval_overlap = (
            same_run
            and tnum_step == 1
            and g0["uniform_10ms"]
            and g1["uniform_10ms"]
            and g0["origin_matches_converter"]
            and g1["origin_matches_converter"]
            and nf_eeg0 == 0
            and nf_eeg1 == 0
            and n0 >= nominal_overlap
            and n1 > nominal_overlap
        )

        ov_len = nominal_overlap if can_eval_overlap else 0
        ov_ms = ov_len * expected_dt_ms if can_eval_overlap else 0.0

        # Full-precision unrounded decision variables
        raw_ov_full_max: float | None = None
        raw_ov_full_rms: float | None = None
        raw_ov_full_dm_max: float | None = None
        raw_ov_full_dc_max: float | None = None
        raw_ov_early_max: float | None = None
        raw_ov_settled_max: float | None = None
        raw_ov_settled_dm_max: float | None = None
        ov_corr_info: dict[str, Any] = {
            "status": "not_applicable",
            "constant_channel_count": 0,
            "constant_channels": "",
            "min": None,
            "median": None,
            "max": None,
        }
        raw_ov_settled_corr_min: float | None = None
        ov_lbl_disagree: int | None = None
        ov_lbl_pairs_str = ""

        join_last_idx: int | None = None
        join_first_new_idx: int | None = None
        raw_join_last_t: float | None = None
        raw_join_first_new_t: float | None = None
        raw_join_dt_ms: float | None = None
        raw_join_max_uv: float | None = None
        raw_join_med_uv: float | None = None
        raw_join_med_ratio: float | None = None
        raw_join_max_ch_ratio: float | None = None
        join_max_ch_name = ""
        join_ch_ratios_str = ""
        filter_obs = "not_applicable_non_contiguous_boundary"

        if can_eval_overlap:
            tail = tr0_eeg[:, -ov_len:]
            head = tr1_eeg[:, :ov_len]
            diff_raw = tail - head
            raw_ov_full_max = float(np.max(np.abs(diff_raw)))
            raw_ov_full_rms = float(np.sqrt(np.mean(np.square(diff_raw))))

            dc_vec = np.mean(tail, axis=1, keepdims=True) - np.mean(head, axis=1, keepdims=True)
            raw_ov_full_dc_max = float(np.max(np.abs(dc_vec)))
            diff_dm = (tail - np.mean(tail, axis=1, keepdims=True)) - (head - np.mean(head, axis=1, keepdims=True))
            raw_ov_full_dm_max = float(np.max(np.abs(diff_dm)))

            early_n = min(20, ov_len)
            raw_ov_early_max = float(np.max(np.abs(diff_raw[:, :early_n])))

            set_start = min(50, ov_len - 2)
            tail_set = tail[:, set_start:]
            head_set = head[:, set_start:]
            diff_set = tail_set - head_set
            raw_ov_settled_max = float(np.max(np.abs(diff_set)))
            diff_set_dm = (tail_set - np.mean(tail_set, axis=1, keepdims=True)) - (
                head_set - np.mean(head_set, axis=1, keepdims=True)
            )
            raw_ov_settled_dm_max = float(np.max(np.abs(diff_set_dm)))

            ov_corr_info = _channel_correlations(tail, head, channels)
            set_corr_info = _channel_correlations(tail_set, head_set, channels)
            raw_ov_settled_corr_min = set_corr_info["min"]

            tail_lbl = tr0_st[-ov_len:]
            head_lbl = tr1_st[:ov_len]
            ov_lbl_disagree = int(np.sum(tail_lbl != head_lbl))
            pair_counts: dict[str, int] = {}
            for a_l, b_l in zip(tail_lbl.tolist(), head_lbl.tolist()):
                pkey = f"{STATE_NAMES.get(int(a_l), str(a_l))}->{STATE_NAMES.get(int(b_l), str(b_l))}"
                pair_counts[pkey] = pair_counts.get(pkey, 0) + 1
                agg_overlap_label_pairs[pkey] = agg_overlap_label_pairs.get(pkey, 0) + 1
            ov_lbl_pairs_str = ";".join(f"{pk}:{cnt}" for pk, cnt in sorted(pair_counts.items()))

            join_last_idx = e0 - 1
            join_first_new_idx = s1 + ov_len
            raw_join_last_t = float(tms[join_last_idx])
            raw_join_first_new_t = float(tms[join_first_new_idx])
            raw_join_dt_ms = float(tms[join_first_new_idx] - tms[join_first_new_idx - 1])

            join_vec = np.abs(eeg_uv[:, join_first_new_idx] - eeg_uv[:, join_last_idx])
            raw_join_max_uv = float(np.max(join_vec))
            raw_join_med_uv = float(np.median(join_vec))
            if within_pooled_med_uv is not None and within_pooled_med_uv > CONST_STEP_REF_TOL_UV:
                raw_join_med_ratio = float(raw_join_med_uv / within_pooled_med_uv)

            if within_ch_med_uv is not None and not ref_const_chs:
                ch_ratios = join_vec / within_ch_med_uv
                worst_c = int(np.argmax(ch_ratios))
                raw_join_max_ch_ratio = float(ch_ratios[worst_c])
                join_max_ch_name = channels[worst_c]
                join_ch_ratios_str = ";".join(
                    f"{channels[c]}:{ch_ratios[c]:.3f}" for c in range(len(channels))
                )

            if raw_ov_settled_max <= SETTLED_OVERLAP_TOL_UV:
                if raw_ov_early_max > SETTLED_OVERLAP_TOL_UV:
                    filter_obs = "early_200ms_discrepancy_below_tol_by_500ms"
                else:
                    filter_obs = "below_tol_across_full_overlap"
            else:
                filter_obs = "persistent_discrepancy_above_tol_in_500_to_1000ms_suffix"

        # Full-precision pass/fail classification (never using rounded values!)
        if not (g0["uniform_10ms"] and g1["uniform_10ms"]) or nf_eeg0 > 0 or nf_eeg1 > 0:
            chron_status = "invalid_timestamp_or_nonfinite_break"
        elif not (g0["origin_matches_converter"] and g1["origin_matches_converter"]):
            chron_status = "timestamp_origin_mismatch_break"
        elif not same_run:
            chron_status = "inter_run_break_unknown_gap"
        elif tnum_step != 1:
            chron_status = "missing_trial_gap_break"
        elif n0 < nominal_overlap or n1 <= nominal_overlap:
            chron_status = "short_trial_insufficient_overlap_break"
        elif mixed_task_same_run:
            chron_status = "mixed_task_within_run_break"
        elif ov_corr_info["status"] != "ok" or bool(ref_const_chs):
            anom_tag = ov_corr_info["status"] if ov_corr_info["status"] != "ok" else "constant_step_reference"
            chron_status = f"channel_signal_anomaly_{anom_tag}_break"
        elif raw_ov_settled_max is None or raw_ov_settled_max > SETTLED_OVERLAP_TOL_UV:
            chron_status = "same_run_unconverged_overlap_or_phase_mismatch_break"
        elif raw_join_dt_ms is None or abs(raw_join_dt_ms - expected_dt_ms) > GRID_ATOL_MS:
            chron_status = "join_grid_step_mismatch_break"
        elif raw_join_max_ch_ratio is None or raw_join_max_ch_ratio > JOIN_MAX_CHANNEL_STEP_RATIO_TOL:
            chron_status = "first_new_sample_channel_jump_break"
        elif any_art:
            chron_status = "continuous_dedup_with_in_timeline_artifact_mask"
        else:
            chron_status = "valid_within_run_dedup_join"

        status_counts[chron_status] = status_counts.get(chron_status, 0) + 1

        boundary_rows.append({
            "session_key": session_key,
            "subject_id": subj_id,
            "session_id": sess_id,
            "boundary_idx": k,
            "trial_idx_left": k,
            "trial_idx_right": k + 1,
            "trialnumber_left": tnum0,
            "trialnumber_right": tnum1,
            "trialnumber_step": tnum_step,
            "missing_trial_ids_between": bool(same_run and tnum_step != 1),
            "run_left": run0,
            "run_right": run1,
            "same_run": same_run,
            "task_left": task0,
            "task_name_left": TASK_NAMES.get(task0, "other"),
            "task_right": task1,
            "task_name_right": TASK_NAMES.get(task1, "other"),
            "same_task": same_task,
            "mixed_task_within_run": mixed_task_same_run,
            "target_left": int(targets[k]),
            "target_right": int(targets[k + 1]),
            "artifact_left": art0,
            "artifact_right": art1,
            "any_artifact": any_art,
            "offset_start_left": s0,
            "offset_end_left": e0,
            "n_samples_left": n0,
            "offset_start_right": s1,
            "offset_end_right": e1,
            "n_samples_right": n1,
            "contiguous_in_shard_array": (e0 == s1),
            "left_start_ms": _clean_float(float(tr0_t[0]), 3) if len(tr0_t) and g0["nonfinite_count"] == 0 else None,
            "left_end_ms": _clean_float(float(tr0_t[-1]), 3) if len(tr0_t) and g0["nonfinite_count"] == 0 else None,
            "right_start_ms": _clean_float(float(tr1_t[0]), 3) if len(tr1_t) and g1["nonfinite_count"] == 0 else None,
            "right_end_ms": _clean_float(float(tr1_t[-1]), 3) if len(tr1_t) and g1["nonfinite_count"] == 0 else None,
            "left_grid_uniform_10ms": g0["uniform_10ms"],
            "right_grid_uniform_10ms": g1["uniform_10ms"],
            "left_origin_matches_m1991ms": g0["origin_matches_converter"],
            "right_origin_matches_m1991ms": g1["origin_matches_converter"],
            "left_nonfinite_timestamps": g0["nonfinite_count"],
            "right_nonfinite_timestamps": g1["nonfinite_count"],
            "left_nonfinite_eeg": nf_eeg0,
            "right_nonfinite_eeg": nf_eeg1,
            "left_dt_min_ms": _clean_float(g0["dt_min_ms"], 4),
            "left_dt_max_ms": _clean_float(g0["dt_max_ms"], 4),
            "right_dt_min_ms": _clean_float(g1["dt_min_ms"], 4),
            "right_dt_max_ms": _clean_float(g1["dt_max_ms"], 4),
            "left_resultind_100hz": res0,
            "left_post_outcome_samples": post0_samples,
            "right_pre_cue_samples": precue1_samples,
            "evaluated_overlap_samples": ov_len,
            "evaluated_overlap_ms": _clean_float(ov_ms, 3),
            "ov_full_raw_max_abs_uv": _clean_float(raw_ov_full_max, 6),
            "ov_full_raw_rms_uv": _clean_float(raw_ov_full_rms, 6),
            "ov_full_demean_max_abs_uv": _clean_float(raw_ov_full_dm_max, 6),
            "ov_full_max_dc_shift_uv": _clean_float(raw_ov_full_dc_max, 6),
            "ov_early200ms_raw_max_abs_uv": _clean_float(raw_ov_early_max, 6),
            "ov_settled500ms_raw_max_abs_uv": _clean_float(raw_ov_settled_max, 6),
            "ov_settled500ms_within_1e3_tol": (
                bool(raw_ov_settled_max <= SETTLED_OVERLAP_TOL_UV) if raw_ov_settled_max is not None else None
            ),
            "ov_settled500ms_demean_max_abs_uv": _clean_float(raw_ov_settled_dm_max, 6),
            "ov_corr_status": ov_corr_info["status"],
            "ov_constant_channel_count": ov_corr_info["constant_channel_count"],
            "ov_constant_channels": ov_corr_info["constant_channels"],
            "ov_ch_corr_min": _clean_float(ov_corr_info["min"], 6),
            "ov_ch_corr_median": _clean_float(ov_corr_info["median"], 6),
            "ov_ch_corr_max": _clean_float(ov_corr_info["max"], 6),
            "ov_settled_ch_corr_min": _clean_float(raw_ov_settled_corr_min, 6),
            "ov_label_disagreement_samples": ov_lbl_disagree,
            "ov_label_pair_summary": ov_lbl_pairs_str,
            "naive_concat_jump_max_uv": _clean_float(naive_jump_max_uv_raw, 6),
            "join_last_retained_idx": join_last_idx,
            "join_first_new_idx": join_first_new_idx,
            "join_last_retained_time_ms": _clean_float(raw_join_last_t, 3),
            "join_first_new_time_ms": _clean_float(raw_join_first_new_t, 3),
            "join_step_dt_ms": _clean_float(raw_join_dt_ms, 4),
            "join_step_max_abs_uv": _clean_float(raw_join_max_uv, 6),
            "join_step_median_abs_uv": _clean_float(raw_join_med_uv, 6),
            "within_trial_step_median_uv": _clean_float(within_pooled_med_uv, 6),
            "join_ref_constant_channel_count": len(ref_const_chs),
            "join_ref_constant_channels": ";".join(ref_const_chs),
            "join_step_to_within_median_ratio": _clean_float(raw_join_med_ratio, 4),
            "join_max_channel_step_ratio": _clean_float(raw_join_max_ch_ratio, 4),
            "join_max_channel_name": join_max_ch_name,
            "join_per_channel_step_ratios": join_ch_ratios_str,
            "raw_1000hz_file_present": raw_present,
            "raw_1000hz_inspected": raw_inspected,
            "raw_1000hz_validated": raw_validated,
            "raw_sampling_phase_status": raw_phase_status,
            "filter_transient_observation": filter_obs,
            "cause_attribution_status": cause_status,
            "chronology_status": chron_status,
        })

    unexpected_same_run_breaks = sum(
        cnt
        for st_key, cnt in status_counts.items()
        if st_key
        not in (
            "valid_within_run_dedup_join",
            "continuous_dedup_with_in_timeline_artifact_mask",
            "inter_run_break_unknown_gap",
        )
    )
    label_integrity_ok = (
        post_outcome_leak_to_idle_trials == 0
        and artifact_leak_to_non_artifact_state_trials == 0
        and unexpected_task_target_trials == 0
    )

    if n_trials < 2:
        verdict = "insufficient_evidence"
        verdict_reason = "Fewer than 2 trials in shard."
    elif unexpected_same_run_breaks > 0 or not label_integrity_ok:
        verdict = "requires_reconstruction"
        verdict_reason = (
            f"Detected {unexpected_same_run_breaks} within-run chronology/channel break(s) or label integrity "
            f"violation (post_outcome_leak={post_outcome_leak_to_idle_trials}, "
            f"artifact_leak={artifact_leak_to_non_artifact_state_trials}, "
            f"unexpected_targets={unexpected_task_target_trials}); preserve invalid boundaries as hard breaks "
            f"or reconstruct from raw 1000 Hz MAT."
        )
    else:
        verdict = "feasible_under_documented_assumptions"
        verdict_reason = (
            "Within-run deduplicated segment replay is feasible on this session under explicit engineering assumptions: "
            "(1) never join across inter_run_break_unknown_gap boundaries, (2) join trial k end (e0-1) to "
            "trial k+1 first new sample (s1+100, -991 ms) where 500-1000 ms overlap is within <=1e-3 uV tolerance "
            "and per-channel step ratios stay <=20.0x, (3) retain post_trial_outcome (state 5) on the deduplicated "
            "1.0 s span rather than relabeling as REST, (4) keep artifact trials in-timeline as scoring-excluded "
            "spans without letting scoring annotations alter causal controller state, and (5) apply >=2.0 s startup "
            f"warmup per continuous segment. Raw 1000 Hz cause/phase status: {cause_status}."
        )

    same_run_valid = [
        r
        for r in boundary_rows
        if r["chronology_status"]
        in ("valid_within_run_dedup_join", "continuous_dedup_with_in_timeline_artifact_mask")
    ]
    valid_pair_totals: dict[str, int] = {}
    for r in same_run_valid:
        if r["ov_label_pair_summary"]:
            for item in str(r["ov_label_pair_summary"]).split(";"):
                pk, cnt_s = item.rsplit(":", 1)
                valid_pair_totals[pk] = valid_pair_totals.get(pk, 0) + int(cnt_s)

    exposure_summary = _compute_exposure_and_exclusions(sh, boundary_rows)

    session_summary = {
        "session_key": session_key,
        "subject_id": subj_id,
        "session_id": sess_id,
        "shard_sha256": shard_sha256,
        "srate_hz": srate,
        "channels": channels,
        "stored_units": "Volts (scaled by 1e6 to uV in audit metrics)",
        "engineering_diagnostic_thresholds": {
            "settled_overlap_max_abs_tol_uv": SETTLED_OVERLAP_TOL_UV,
            "join_max_channel_step_ratio_tol": JOIN_MAX_CHANNEL_STEP_RATIO_TOL,
            "grid_atol_ms": GRID_ATOL_MS,
            "note": "Engineering screening rules for shard splice continuity, not physiological proofs.",
        },
        "n_trials": n_trials,
        "n_boundaries": len(boundary_rows),
        "n_runs": int(len(np.unique(runs))),
        "n_artifact_trials": int(np.sum(artifacts)),
        "raw_1000hz_file_present": raw_present,
        "raw_1000hz_inspected": raw_inspected,
        "raw_1000hz_validated": raw_validated,
        "raw_sampling_phase_status": raw_phase_status,
        "cause_attribution_status": cause_status,
        "boundary_status_counts": status_counts,
        "evaluated_overlap_label_pair_sample_totals": agg_overlap_label_pairs,
        "same_run_valid_join_metrics": {
            "count": len(same_run_valid),
            "early200ms_max_abs_uv_median": _clean_float(
                float(np.median([r["ov_early200ms_raw_max_abs_uv"] for r in same_run_valid])), 6
            )
            if same_run_valid
            else None,
            "early200ms_max_abs_uv_max": _clean_float(
                float(np.max([r["ov_early200ms_raw_max_abs_uv"] for r in same_run_valid])), 6
            )
            if same_run_valid
            else None,
            "settled500ms_max_abs_uv_max": _clean_float(
                float(np.max([r["ov_settled500ms_raw_max_abs_uv"] for r in same_run_valid])), 6
            )
            if same_run_valid
            else None,
            "join_median_channel_ratio_median": _clean_float(
                float(
                    np.median(
                        [r["join_step_to_within_median_ratio"] for r in same_run_valid if r["join_step_to_within_median_ratio"] is not None]
                    )
                ),
                4,
            )
            if same_run_valid
            else None,
            "join_max_channel_ratio_median": _clean_float(
                float(
                    np.median(
                        [r["join_max_channel_step_ratio"] for r in same_run_valid if r["join_max_channel_step_ratio"] is not None]
                    )
                ),
                4,
            )
            if same_run_valid
            else None,
            "join_max_channel_ratio_max": _clean_float(
                float(
                    np.max(
                        [r["join_max_channel_step_ratio"] for r in same_run_valid if r["join_max_channel_step_ratio"] is not None]
                    )
                ),
                4,
            )
            if same_run_valid
            else None,
            "overlap_label_pair_sample_totals": valid_pair_totals,
        },
        "exposure_and_exclusions": exposure_summary,
        "label_and_task_verification": {
            "state_samples_by_task": state_by_task,
            "target_trial_counts_by_task": targets_by_task,
            "post_outcome_leak_to_idle_trials": post_outcome_leak_to_idle_trials,
            "artifact_leak_to_non_artifact_state_trials": artifact_leak_to_non_artifact_state_trials,
            "unexpected_task_target_trials": unexpected_task_target_trials,
            "post_outcome_distinct_from_rest": (post_outcome_leak_to_idle_trials == 0),
            "artifact_distinct_from_rest": (artifact_leak_to_non_artifact_state_trials == 0),
        },
        "session_verdict": verdict,
        "session_verdict_reason": verdict_reason,
    }
    return boundary_rows, session_summary


def compute_duration_diagnostics(sh: dict[str, Any], session_key: str) -> list[dict[str, Any]]:
    """Execute Work Package B retrospective signed trial-duration AUC diagnostics (no label flipping)."""
    subj_id = int(np.asarray(sh["subject_id"]).item())
    sess_id = int(np.asarray(sh["session_id"]).item())
    if "triallength_s" not in sh:
        return [{
            "session_key": session_key,
            "subject_id": subj_id,
            "session_id": sess_id,
            "contrast_name": "all",
            "tasknumber_filter": "all",
            "pos_targets": "",
            "neg_targets": "",
            "positive_class_definition": "",
            "negative_class_definition": "",
            "n_trials_in_task_scope": 0,
            "n_excluded_artifact": 0,
            "n_excluded_missing_duration": 0,
            "n_excluded_other_target": 0,
            "n_pos": 0,
            "n_neg": 0,
            "pos_duration_mean_s": None,
            "pos_duration_median_s": None,
            "neg_duration_mean_s": None,
            "neg_duration_median_s": None,
            "signed_roc_auc_triallength_s": None,
            "signed_roc_auc_shard_fb_s": None,
            "diagnostic_role": "retrospective_final_duration_not_causal",
            "unscorable_reason": "missing_duration_field",
        }]

    srate = int(np.asarray(sh["srate_hz"]).item())
    offs = np.asarray(sh["trial_offsets"], dtype=np.int64)
    tms = np.asarray(sh["times_ms"], dtype=np.float64)
    tasks = np.asarray(sh["tasknumber"], dtype=np.int64)
    targets = np.asarray(sh["targetnumber"], dtype=np.int64)
    artifacts = np.asarray(sh["artifact"], dtype=bool)
    tl_s = np.asarray(sh["triallength_s"], dtype=np.float64)
    res_100 = np.asarray(sh["resultind_100hz"], dtype=np.int64)

    n_trials = len(offs) - 1
    shard_fb_s = np.full(n_trials, np.nan, dtype=np.float64)
    for tr in range(n_trials):
        s, e = int(offs[tr]), int(offs[tr + 1])
        tr_t = tms[s:e]
        r_i = int(res_100[tr])
        fb_hits = np.where(tr_t >= 2000.0)[0]
        if len(fb_hits) > 0 and int(fb_hits[0]) <= r_i < (e - s):
            shard_fb_s[tr] = (r_i - int(fb_hits[0]) + 1) / float(srate)

    contrasts = (
        ("UD_up_mi_vs_deliberate_relax", 2, (3,), (4,), "target 3 (up_both_hands)", "target 4 (down_deliberate_relax)"),
        ("LR_right_vs_left", 1, (1,), (2,), "target 1 (right)", "target 2 (left)"),
        ("2D_up_mi_vs_deliberate_relax", 3, (3,), (4,), "target 3 (up_both_hands)", "target 4 (down_deliberate_relax)"),
        ("2D_right_vs_left", 3, (1,), (2,), "target 1 (right)", "target 2 (left)"),
        ("2D_any_active_mi_vs_deliberate_relax", 3, (1, 2, 3), (4,), "targets {1,2,3} (active MI)", "target 4 (down_deliberate_relax)"),
    )

    out_rows: list[dict[str, Any]] = []
    for cname, task_id, pos_set, neg_set, pos_desc, neg_desc in contrasts:
        in_task = tasks == task_id
        n_task = int(np.sum(in_task))
        in_targets = in_task & np.isin(targets, pos_set + neg_set)
        n_other_tgt = int(np.sum(in_task & ~np.isin(targets, pos_set + neg_set)))
        n_art = int(np.sum(in_targets & artifacts))
        non_art = in_targets & ~artifacts
        finite_tl = np.isfinite(tl_s)
        n_miss_dur = int(np.sum(non_art & ~finite_tl))
        elig = non_art & finite_tl

        y = np.isin(targets[elig], pos_set).astype(int)
        d_tl = tl_s[elig]
        d_sh = shard_fb_s[elig]
        n_pos = int(np.sum(y == 1))
        n_neg = int(np.sum(y == 0))

        unscorable_reason = None
        auc_tl = None
        auc_sh = None
        if n_pos == 0 and n_neg == 0:
            unscorable_reason = "missing_duration_field" if n_miss_dur > 0 else "no_eligible_trials"
        elif n_neg == 0:
            unscorable_reason = "single_class_only_pos"
        elif n_pos == 0:
            unscorable_reason = "single_class_only_neg"
        else:
            auc_tl = _clean_float(float(roc_auc_score(y, d_tl)), 4)
            if np.all(np.isfinite(d_sh)):
                auc_sh = _clean_float(float(roc_auc_score(y, d_sh)), 4)

        pos_d = d_tl[y == 1]
        neg_d = d_tl[y == 0]
        out_rows.append({
            "session_key": session_key,
            "subject_id": subj_id,
            "session_id": sess_id,
            "contrast_name": cname,
            "tasknumber_filter": str(task_id),
            "pos_targets": ";".join(str(x) for x in pos_set),
            "neg_targets": ";".join(str(x) for x in neg_set),
            "positive_class_definition": pos_desc,
            "negative_class_definition": neg_desc,
            "n_trials_in_task_scope": n_task,
            "n_excluded_artifact": n_art,
            "n_excluded_missing_duration": n_miss_dur,
            "n_excluded_other_target": n_other_tgt,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "pos_duration_mean_s": _clean_float(float(np.mean(pos_d)), 3) if len(pos_d) else None,
            "pos_duration_median_s": _clean_float(float(np.median(pos_d)), 3) if len(pos_d) else None,
            "neg_duration_mean_s": _clean_float(float(np.mean(neg_d)), 3) if len(neg_d) else None,
            "neg_duration_median_s": _clean_float(float(np.median(neg_d)), 3) if len(neg_d) else None,
            "signed_roc_auc_triallength_s": auc_tl,
            "signed_roc_auc_shard_fb_s": auc_sh,
            "diagnostic_role": "retrospective_final_duration_not_causal",
            "unscorable_reason": unscorable_reason,
        })
    return out_rows


def build_feature_availability_table() -> list[dict[str, str]]:
    """Build Work Package B feature-availability specification table."""
    return [
        {
            "feature_name": "final_trial_duration_and_current_outcome",
            "shard_fields": "triallength_s;resultind_100hz;result;forcedresult",
            "when_known": "Retrospective at/after current trial feedback termination (resultind)",
            "source": "BCI2000 closed-loop cursor termination or timeout",
            "available_to_real_async_controller": "no",
            "permitted_role": "retrospective_oracle_diagnostic_only (forbidden in controllers)",
            "leakage_and_confound_notes": "Associates with class when online BCI2000 termination rates differ by target; direction and magnitude vary across people and sessions.",
        },
        {
            "feature_name": "within_segment_elapsed_time",
            "shard_fields": "causal sample index / srate_hz from continuous run start",
            "when_known": "Causally at current sample timestamp t",
            "source": "Acquisition sample clock since continuous run start",
            "available_to_real_async_controller": "yes_clock_only",
            "permitted_role": "clock_only_and_structure_controls (exclude or match when testing EEG benefit)",
            "leakage_and_confound_notes": "Tests quasi-periodic cue spacing; stateful EEG models must be benchmarked against explicit clock controls.",
        },
        {
            "feature_name": "within_trial_relative_timestamp_and_boundaries",
            "shard_fields": "times_ms;trial_offsets;trialnumber",
            "when_known": "Known only to stimulus script at t=-2000 ms trial boundary",
            "source": "BCI2000 experimental trial scheduler",
            "available_to_real_async_controller": "no",
            "permitted_role": "privileged_structure_control_and_offline_scoring_only",
            "leakage_and_confound_notes": "Resetting filters or hidden state at trial start leaks the fixed 2.0 s pre-cue + 2.0 s cue schedule.",
        },
        {
            "feature_name": "cue_and_feedback_phase_markers",
            "shard_fields": "state_id (cue 0..2000 ms, feedback >=2000 ms);targetnumber",
            "when_known": "Known to stimulus display software at cue/feedback onset",
            "source": "Visual target presentation software",
            "available_to_real_async_controller": "no",
            "permitted_role": "offline_evaluation_scoring_and_privileged_oracle_reference_only",
            "leakage_and_confound_notes": "Must never feed ordinary EEG controllers or trigger re-arm/reset transitions.",
        },
        {
            "feature_name": "retrospective_artifact_flag",
            "shard_fields": "artifact;state_id==6 (unlabeled_or_artifact)",
            "when_known": "Dataset-level whole-trial annotation (not a causal online sensor trigger)",
            "source": "Dataset curation / TrialData.artifact",
            "available_to_real_async_controller": "no",
            "permitted_role": "scoring_exclusion_and_separately_labeled_oracle_reset_diagnostic_only",
            "leakage_and_confound_notes": "Primary causal controllers must not inspect artifact/state_id==6 to clear or disarm state.",
        },
        {
            "feature_name": "previous_completed_trial_duration_and_outcome",
            "shard_fields": "lagged triallength_s[k-1];result[k-1];forcedresult[k-1] after resind[k-1]",
            "when_known": "Causally after prior trial ends in cued BCI2000 runs; absent in self-paced robotics",
            "source": "Completed prior BCI2000 trial record",
            "available_to_real_async_controller": "no_experiment_artifact",
            "permitted_role": "privileged_causal_structure_baseline_only (forbidden in primary EEG controller)",
            "leakage_and_confound_notes": "Quantifies sequential block/adaptation/target-balance predictability from prior trial history without EEG.",
        },
        {
            "feature_name": "task_and_run_identity",
            "shard_fields": "tasknumber (LR/UD/2D);runnumber",
            "when_known": "Configured at experimental run start",
            "source": "Session block design",
            "available_to_real_async_controller": "block_mode_header_only",
            "permitted_role": "run_scope_selection_and_structure_control (constant within homogeneous UD runs)",
            "leakage_and_confound_notes": "Sessions interleave LR, UD, and 2D runs; never join across runnumber breaks or conflate LR/2D targets with UD.",
        },
        {
            "feature_name": "causal_9ch_sensorimotor_eeg",
            "shard_fields": "eeg[:, <= t] on C3,Cz,C4,C1,C2,FC1,FC2,CP1,CP2",
            "when_known": "Causally at sample timestamp t plus window/compute latency",
            "source": "9 central scalp electrodes (100 Hz causal CAR + 40 Hz LP shard)",
            "available_to_real_async_controller": "yes_primary_signal",
            "permitted_role": "primary_causal_eeg_controller_and_shuffled_eeg_controls",
            "leakage_and_confound_notes": "9-channel central montage lacks EOG/frontal channels and cannot by itself exclude ocular or EMG contamination.",
        },
    ]


def _format_label_pairs_compact(pair_totals: dict[str, int]) -> str:
    if not pair_totals:
        return "none"
    return "; ".join(f"`{k}` ({v} samples)" for k, v in sorted(pair_totals.items()))


def build_markdown_summary(report: dict[str, Any]) -> str:
    """Build a 100% data-derived Markdown report from `report` (zero hardcoded session/numeric prose)."""
    cov = report["coverage"]
    sessions = report["sessions"]
    d_rows = report["duration_diagnostics"]

    lines = [
        "# Task 004b: Stieger Development-Stream Validity & Task-Structure Audit",
        "",
        f"- **Schema:** `{report['schema_version']}` (`audit_mode={report['audit_mode']}`)",
        f"- **Git HEAD:** `{report['git_provenance'].get('head_commit')}` (`is_dirty={report['git_provenance'].get('is_dirty')}`)",
        f"- **Audited unique dev sessions:** `{cov['n_audited_unique_sessions']} / {cov['n_expected_dev_cohort_sessions']}` "
        f"(requested `{cov['n_requested_sessions']}`; missing from requested: `{cov['missing_from_requested']}`; "
        f"missing from full dev cohort: `{cov['n_missing_from_dev_cohort']}`)",
        f"- **Invocation reserved-data scope:** `reserved_subjects_accessed_in_this_run = {cov['reserved_subjects_accessed_in_this_run']}` "
        f"(`test_subjects = {cov['reserved_test_subjects']}`; describes only this audit invocation, not external processes)",
        f"- **Cohort verdict:** `{report['cohort_verdict']}`",
        "",
        "## 1. Per-Participant Development Coverage & UD Exposure Summary",
        "",
        "| Participant | Expected Dev Sess | Audited (`Feasible` / `Reconstruct`) | Missing Cohort Sess | Audited `UD` Trials (`Artifact` / `<+3999ms` Non-Art) | `UD` Dedup Total (`s`) | `UD` Segment Warmup Lost (`s`) | `UD` Post-Warmup Usable `MI` / `Relax` / `Idle` (`s`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p_cov in cov["per_participant_coverage"]:
        lines.append(
            f"| `S{p_cov['subject_id']}` | {p_cov['expected_dev_sessions']} | "
            f"{p_cov['audited_sessions']} (`{p_cov['feasible_sessions']}` / `{p_cov['requires_reconstruction_sessions']}`) | "
            f"{p_cov['missing_dev_sessions']} | "
            f"{p_cov['ud_trials_total']} (`{p_cov['ud_trials_artifact']}` / `{p_cov['ud_trials_ended_before_3999ms_non_artifact']}`) | "
            f"{p_cov['ud_dedup_total_s']:.1f} | {p_cov['ud_warmup_lost_s']:.1f} | "
            f"{p_cov['ud_usable_feedback_mi_s']:.1f} / {p_cov['ud_usable_feedback_relax_s']:.1f} / {p_cov['ud_usable_intertrial_idle_s']:.1f} |"
        )

    lines.extend([
        "",
        "## 2. Work Package A — Per-Session Chronology, Per-Channel Join & Label Audit",
        "",
    ])
    if not sessions:
        lines.append("*No development session shards were audited in this invocation (`sessions=[]`).*")
    else:
        lines.extend([
            "| Session | Trials (`Runs`, `Art`) | Valid Dedup Joins (`Clean` + `ArtMask`) | Inter-Run Breaks | Other Breaks | Early `0-200ms` Max (`uV`) | Settled `500-1000ms` Max (`uV`, tol `1e-3`) | Max-Ch Step Ratio (`med` / `max`, tol `20x`) | Overlap Label Pairs (`tail->head`) | Raw Cause Status | Verdict |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
        ])
        tot_boundaries = 0
        tot_clean_joins = 0
        tot_art_joins = 0
        tot_run_breaks = 0
        tot_other_breaks = 0
        all_early_maxes: list[float] = []
        all_settled_maxes: list[float] = []
        all_ch_ratio_maxes: list[float] = []
        pooled_label_pairs: dict[str, int] = {}
        cause_statuses: dict[str, int] = {}

        for s in sessions:
            sc = s["boundary_status_counts"]
            clean_j = sc.get("valid_within_run_dedup_join", 0)
            art_j = sc.get("continuous_dedup_with_in_timeline_artifact_mask", 0)
            valid_n = clean_j + art_j
            run_brk = sc.get("inter_run_break_unknown_gap", 0)
            other_brk = s["n_boundaries"] - valid_n - run_brk

            tot_boundaries += s["n_boundaries"]
            tot_clean_joins += clean_j
            tot_art_joins += art_j
            tot_run_breaks += run_brk
            tot_other_breaks += other_brk
            cause_statuses[s["cause_attribution_status"]] = cause_statuses.get(s["cause_attribution_status"], 0) + 1

            for pk, cnt in s["evaluated_overlap_label_pair_sample_totals"].items():
                pooled_label_pairs[pk] = pooled_label_pairs.get(pk, 0) + int(cnt)

            jm = s["same_run_valid_join_metrics"]
            if jm["early200ms_max_abs_uv_max"] is not None:
                all_early_maxes.append(float(jm["early200ms_max_abs_uv_max"]))
            if jm["settled500ms_max_abs_uv_max"] is not None:
                all_settled_maxes.append(float(jm["settled500ms_max_abs_uv_max"]))
            if jm["join_max_channel_ratio_max"] is not None:
                all_ch_ratio_maxes.append(float(jm["join_max_channel_ratio_max"]))

            e_max = f"{jm['early200ms_max_abs_uv_max']:.3f}" if jm["early200ms_max_abs_uv_max"] is not None else "n/a"
            s_max = f"{jm['settled500ms_max_abs_uv_max']:.6f}" if jm["settled500ms_max_abs_uv_max"] is not None else "n/a"
            c_rat = (
                f"{jm['join_max_channel_ratio_median']:.2f}x / {jm['join_max_channel_ratio_max']:.2f}x"
                if jm["join_max_channel_ratio_median"] is not None and jm["join_max_channel_ratio_max"] is not None
                else "n/a"
            )
            lbl_str = _format_label_pairs_compact(jm["overlap_label_pair_sample_totals"])
            lines.append(
                f"| `{s['session_key']}` | {s['n_trials']} (`{s['n_runs']}`, `{s['n_artifact_trials']}`) | "
                f"{valid_n} (`{clean_j}`+`{art_j}`) | {run_brk} | {other_brk} | {e_max} | {s_max} | "
                f"{c_rat} | {lbl_str} | `{s['cause_attribution_status']}` | `{s['session_verdict']}` |"
            )

        early_txt = f"up to `{max(all_early_maxes):.3f} uV`" if all_early_maxes else "`n/a`"
        settled_txt = (
            f"`<= {max(all_settled_maxes):.6f} uV` (tested at full float64 precision against `<= {SETTLED_OVERLAP_TOL_UV:.1e} uV`; "
            "displayed zeros reflect float32 shard rounding/tolerance, not continuous-time mathematical identity)"
            if all_settled_maxes
            else "`n/a`"
        )
        ratio_txt = (
            f"max per-channel step ratio `{max(all_ch_ratio_maxes):.2f}x` (engineering threshold `<= {JOIN_MAX_CHANNEL_STEP_RATIO_TOL:.1f}x`)"
            if all_ch_ratio_maxes
            else "`n/a`"
        )
        lines.extend([
            "",
            "### Data-Derived Chronology & Preprocessing Summary",
            f"- **Boundary totals across `{len(sessions)}` audited session(s) (`{tot_boundaries}` boundaries):** "
            f"`{tot_clean_joins}` clean within-run deduplicated joins, `{tot_art_joins}` within-run artifact-masked joins, "
            f"`{tot_run_breaks}` inter-run unknown-gap breaks, and `{tot_other_breaks}` failing/anomalous within-run breaks.",
            f"- **Overlap & per-channel splice behavior on valid within-run joins:** Early `0-200 ms` overlap discrepancy reached {early_txt}, "
            f"settled `500-1000 ms` discrepancy measured {settled_txt}, and actual `(e0-1) -> (s1+100)` first-new-sample joins showed {ratio_txt}.",
            f"- **Evaluated overlap state-pair totals (`tail->head`):** {_format_label_pairs_compact(pooled_label_pairs)}.",
            f"- **Raw 1000 Hz attribution & sampling-phase status:** `{cause_statuses}` (`raw_1000hz_validated=False` on all sessions; "
            "finding a `.mat` file yields at most `available_not_validated`, and uniform `10 ms` shard spacing does not establish raw 1000 Hz sampling phase).",
        ])

    lines.extend([
        "",
        "## 3. Work Package B — Retrospective Trial-Duration Diagnostics",
        "",
    ])
    if not d_rows:
        lines.append("*No trial-duration diagnostics computed (`duration_diagnostics=[]`).*")
    else:
        lines.extend([
            "*Signed ROC-AUC of retrospective `triallength_s` strictly oriented to the declared positive class (`< 0.5` indicates shorter positive-class duration; never label-flipped):*",
            "",
            "| Session | Contrast | `n_pos` / `n_neg` (`Art Excl`) | Mean Dur Pos / Neg (`s`) | Signed ROC-AUC (`triallength_s`) | Unscorable Reason |",
            "|---|---|---:|---:|---:|---|",
        ])
        scored_ud = [
            r for r in d_rows
            if r["contrast_name"] == "UD_up_mi_vs_deliberate_relax" and r["signed_roc_auc_triallength_s"] is not None
        ]
        scored_all = [r for r in d_rows if r["signed_roc_auc_triallength_s"] is not None]
        for d in d_rows:
            p_m = f"{d['pos_duration_mean_s']:.2f}" if d["pos_duration_mean_s"] is not None else "n/a"
            n_m = f"{d['neg_duration_mean_s']:.2f}" if d["neg_duration_mean_s"] is not None else "n/a"
            auc_s = f"{d['signed_roc_auc_triallength_s']:.4f}" if d["signed_roc_auc_triallength_s"] is not None else "n/a"
            lines.append(
                f"| `{d['session_key']}` | `{d['contrast_name']}` | {d['n_pos']} / {d['n_neg']} (`{d['n_excluded_artifact']}`) | "
                f"{p_m} / {n_m} | {auc_s} | `{d['unscorable_reason'] or 'none'}` |"
            )
        if scored_all:
            min_r = min(scored_all, key=lambda r: float(r["signed_roc_auc_triallength_s"]))
            max_r = max(scored_all, key=lambda r: float(r["signed_roc_auc_triallength_s"]))
            ud_span = (
                f"UD signed AUCs ranged from `{min(float(r['signed_roc_auc_triallength_s']) for r in scored_ud):.4f}` "
                f"to `{max(float(r['signed_roc_auc_triallength_s']) for r in scored_ud):.4f}` across `{len(scored_ud)}` scorable session(s)"
                if scored_ud
                else "no scorable UD contrasts"
            )
            lines.extend([
                "",
                f"- **Data-derived duration summary:** Across `{len(scored_all)}` scorable session-contrast rows, retrospective signed `triallength_s` "
                f"ROC-AUC spanned `{min_r['signed_roc_auc_triallength_s']:.4f}` (`{min_r['session_key']}` `{min_r['contrast_name']}`) to "
                f"`{max_r['signed_roc_auc_triallength_s']:.4f}` (`{max_r['session_key']}` `{max_r['contrast_name']}`); {ud_span}. "
                "Nine-channel central EEG without EOG cannot exclude ocular/EMG contribution.",
            ])

    lines.extend([
        "- **Draft measurement contract:** `docs/coordination/004_stream_measurement_contract.md` (`DRAFT`).",
        "",
    ])
    return "\n".join(lines)


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = fieldnames or (list(rows[0].keys()) if rows else [])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})


BOUNDARY_CSV_COLUMNS = [
    "session_key", "subject_id", "session_id", "boundary_idx",
    "trial_idx_left", "trial_idx_right", "trialnumber_left", "trialnumber_right",
    "trialnumber_step", "missing_trial_ids_between", "run_left", "run_right", "same_run",
    "task_left", "task_name_left", "task_right", "task_name_right", "same_task", "mixed_task_within_run",
    "target_left", "target_right", "artifact_left", "artifact_right", "any_artifact",
    "offset_start_left", "offset_end_left", "n_samples_left",
    "offset_start_right", "offset_end_right", "n_samples_right", "contiguous_in_shard_array",
    "left_start_ms", "left_end_ms", "right_start_ms", "right_end_ms",
    "left_grid_uniform_10ms", "right_grid_uniform_10ms",
    "left_origin_matches_m1991ms", "right_origin_matches_m1991ms",
    "left_nonfinite_timestamps", "right_nonfinite_timestamps",
    "left_nonfinite_eeg", "right_nonfinite_eeg",
    "left_dt_min_ms", "left_dt_max_ms", "right_dt_min_ms", "right_dt_max_ms",
    "left_resultind_100hz", "left_post_outcome_samples", "right_pre_cue_samples",
    "evaluated_overlap_samples", "evaluated_overlap_ms",
    "ov_full_raw_max_abs_uv", "ov_full_raw_rms_uv", "ov_full_demean_max_abs_uv", "ov_full_max_dc_shift_uv",
    "ov_early200ms_raw_max_abs_uv", "ov_settled500ms_raw_max_abs_uv", "ov_settled500ms_within_1e3_tol",
    "ov_settled500ms_demean_max_abs_uv",
    "ov_corr_status", "ov_constant_channel_count", "ov_constant_channels",
    "ov_ch_corr_min", "ov_ch_corr_median", "ov_ch_corr_max", "ov_settled_ch_corr_min",
    "ov_label_disagreement_samples", "ov_label_pair_summary",
    "naive_concat_jump_max_uv", "join_last_retained_idx", "join_first_new_idx",
    "join_last_retained_time_ms", "join_first_new_time_ms", "join_step_dt_ms",
    "join_step_max_abs_uv", "join_step_median_abs_uv", "within_trial_step_median_uv",
    "join_ref_constant_channel_count", "join_ref_constant_channels",
    "join_step_to_within_median_ratio", "join_max_channel_step_ratio",
    "join_max_channel_name", "join_per_channel_step_ratios",
    "raw_1000hz_file_present", "raw_1000hz_inspected", "raw_1000hz_validated",
    "raw_sampling_phase_status", "filter_transient_observation", "cause_attribution_status", "chronology_status",
]

DURATION_CSV_COLUMNS = [
    "session_key", "subject_id", "session_id", "contrast_name", "tasknumber_filter",
    "pos_targets", "neg_targets", "positive_class_definition", "negative_class_definition",
    "n_trials_in_task_scope", "n_excluded_artifact", "n_excluded_missing_duration",
    "n_excluded_other_target", "n_pos", "n_neg", "pos_duration_mean_s", "pos_duration_median_s",
    "neg_duration_mean_s", "neg_duration_median_s", "signed_roc_auc_triallength_s",
    "signed_roc_auc_shard_fb_s", "diagnostic_role", "unscorable_reason",
]


def _build_per_participant_coverage(
    dev_subjects: list[int],
    expected_dev_keys: list[str],
    requested_sessions: list[str],
    session_summaries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    exp_by_sub: dict[int, set[str]] = {sid: set() for sid in dev_subjects}
    for sk in expected_dev_keys:
        sid, _ = parse_session_key(sk)
        if sid in exp_by_sub:
            exp_by_sub[sid].add(sk)

    req_by_sub: dict[int, set[str]] = {sid: set() for sid in dev_subjects}
    for sk in requested_sessions:
        sid, _ = parse_session_key(sk)
        if sid in req_by_sub:
            req_by_sub[sid].add(sk)

    sum_by_sub: dict[int, list[dict[str, Any]]] = {sid: [] for sid in dev_subjects}
    for s in session_summaries:
        sum_by_sub[int(s["subject_id"])].append(s)

    rows: list[dict[str, Any]] = []
    for sid in dev_subjects:
        s_list = sum_by_sub[sid]
        aud_keys = {s["session_key"] for s in s_list}
        exp_set = exp_by_sub[sid]
        n_exp = len(exp_set)
        n_miss = len(exp_set - aud_keys) if exp_set else 0

        ud_tot = ud_art = ud_early = 0
        ud_dedup = ud_warm = ud_mi = ud_rx = ud_idle = 0.0
        for s in s_list:
            ud = s["exposure_and_exclusions"]["by_task"]["UD"]
            ud_tot += int(ud["n_trials_total"])
            ud_art += int(ud["n_trials_artifact"])
            ud_early += sum(int(v) for v in ud["early_ended_before_3999ms_non_artifact_by_target"].values())
            ud_dedup += float(ud["dedup_total_s"])
            ud_warm += float(ud["warmup_lost_s"])
            usable = ud["post_warmup_usable_by_state_s"]
            ud_mi += float(usable["feedback_active_mi"])
            ud_rx += float(usable["feedback_deliberate_relax"])
            ud_idle += float(usable["intertrial_idle"])

        rows.append({
            "subject_id": sid,
            "expected_dev_sessions": n_exp,
            "requested_sessions": len(req_by_sub[sid]),
            "audited_sessions": len(s_list),
            "missing_dev_sessions": n_miss,
            "feasible_sessions": sum(1 for s in s_list if s["session_verdict"] == "feasible_under_documented_assumptions"),
            "requires_reconstruction_sessions": sum(1 for s in s_list if s["session_verdict"] == "requires_reconstruction"),
            "ud_trials_total": ud_tot,
            "ud_trials_artifact": ud_art,
            "ud_trials_ended_before_3999ms_non_artifact": ud_early,
            "ud_dedup_total_s": round(ud_dedup, 3),
            "ud_warmup_lost_s": round(ud_warm, 3),
            "ud_usable_feedback_mi_s": round(ud_mi, 3),
            "ud_usable_feedback_relax_s": round(ud_rx, 3),
            "ud_usable_intertrial_idle_s": round(ud_idle, 3),
        })
    return rows


def run_stream_validity_audit(
    shard_dir: Path = DEFAULT_SHARD_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    split_config_path: Path = DEFAULT_SPLIT_CFG,
    manifest_path: Path | None = DEFAULT_MANIFEST,
    sessions: list[str] | None = None,
    allowlist_dev_sessions: list[str] | None = None,
    raw_dir: Path | None = DEFAULT_RAW_DIR,
    require_full_dev_cohort: bool = False,
    allow_synthetic_no_manifest: bool = False,
    fail_if_out_exists: bool = False,
) -> dict[str, Any]:
    """Run read-only Task 004b stream-validity and task-structure audit with fail-closed coverage."""
    if allow_synthetic_no_manifest and require_full_dev_cohort:
        raise ValueError("allow_synthetic_no_manifest cannot be combined with require_full_dev_cohort.")

    out_p = Path(out_dir)
    if fail_if_out_exists and out_p.exists() and any(out_p.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {out_p}")

    split_cfg = json.loads(Path(split_config_path).read_text(encoding="utf-8"))
    validate_split_config(split_cfg)
    dev_subjects = sorted(int(x) for x in split_cfg["dev_subjects"])
    test_subjects = sorted(int(x) for x in split_cfg["test_subjects"])
    dev_set = set(dev_subjects)
    test_set = set(test_subjects)

    manifest_by_key, expected_dev_keys, manifest_sha = load_and_verify_manifest_dev_set(
        manifest_path=manifest_path,
        split_cfg=split_cfg,
        allow_synthetic_no_manifest=allow_synthetic_no_manifest,
    )
    expected_dev_set = set(expected_dev_keys)

    if allowlist_dev_sessions is not None and len(allowlist_dev_sessions) != len(set(allowlist_dev_sessions)):
        raise ValueError("Duplicate session keys in allowlist_dev_sessions.")

    if require_full_dev_cohort:
        if sessions is None:
            requested_sessions = list(expected_dev_keys)
        else:
            if len(sessions) != len(set(sessions)):
                raise ValueError("Duplicate session keys in requested sessions.")
            if set(sessions) != expected_dev_set:
                diff_missing = sorted(expected_dev_set - set(sessions))
                diff_extra = sorted(set(sessions) - expected_dev_set)
                raise ValueError(
                    f"require_full_dev_cohort requires exact 84-session dev set; missing={diff_missing[:5]}, extra={diff_extra[:5]}."
                )
            requested_sessions = list(sessions)
        allowed_set = set(expected_dev_keys)
    else:
        requested_sessions = list(sessions) if sessions is not None else list(DEFAULT_SESSIONS)
        if len(requested_sessions) != len(set(requested_sessions)):
            raise ValueError(f"Duplicate session keys in requested sessions: {requested_sessions}")
        allowed_set = set(DEFAULT_SESSIONS) | set(allowlist_dev_sessions or [])

    # Validate all requested & allowlisted session keys BEFORE touching shard files
    for sk in sorted(allowed_set | set(requested_sessions)):
        subj_num, _ = parse_session_key(sk)
        if subj_num in test_set:
            raise PermissionError(f"Session {sk} belongs to reserved test_subjects!")
        if subj_num not in dev_set:
            raise PermissionError(f"Session {sk} is not in dev_subjects={dev_subjects}.")
        if manifest_by_key is not None and sk not in expected_dev_set:
            raise KeyError(f"Session {sk!r} is not a manifest-registered development session.")
    for sk in requested_sessions:
        if sk not in allowed_set:
            raise PermissionError(
                f"Session {sk} is outside DEFAULT_SESSIONS; pass it in allowlist_dev_sessions or use require_full_dev_cohort."
            )

    # Filename-only directory inventory (never opens non-requested or reserved files!)
    dir_unrecognized_npz: list[str] = []
    dir_reserved_filenames: list[str] = []
    if Path(shard_dir).is_dir():
        for p in sorted(Path(shard_dir).glob("*.npz")):
            m = SESSION_KEY_RE.match(p.stem)
            if not m:
                dir_unrecognized_npz.append(p.name)
                continue
            sid = int(m.group(1))
            if sid in test_set:
                dir_reserved_filenames.append(p.name)
            elif manifest_by_key is not None and p.stem not in manifest_by_key:
                dir_unrecognized_npz.append(p.name)

    if dir_reserved_filenames:
        raise PermissionError(
            f"Shard directory {shard_dir} contains reserved test participant filenames {dir_reserved_filenames}; aborting!"
        )

    out_p.mkdir(parents=True, exist_ok=True)
    progress_jsonl = out_p / "per_session_progress.jsonl"
    if progress_jsonl.exists():
        progress_jsonl.unlink()

    audited_sessions: list[str] = []
    missing_from_requested: list[str] = []
    session_load_errors: dict[str, str] = {}
    input_shard_hashes: dict[str, dict[str, Any]] = {}
    all_boundary_rows: list[dict[str, Any]] = []
    session_summaries: list[dict[str, Any]] = []
    all_duration_rows: list[dict[str, Any]] = []
    interrupted = False

    prev_sigint = signal.getsignal(signal.SIGINT)

    def _handle_sigint(signum: int, frame: Any) -> None:  # pragma: no cover - signal path
        nonlocal interrupted
        interrupted = True

    try:
        signal.signal(signal.SIGINT, _handle_sigint)
    except ValueError:
        prev_sigint = None  # non-main thread

    try:
        for sk in requested_sessions:
            if interrupted:
                break
            shard_path = Path(shard_dir) / f"{sk}.npz"
            if not shard_path.is_file():
                missing_from_requested.append(sk)
                continue

            sh = validate_and_load_dev_shard(
                shard_path=shard_path,
                expected_session_key=sk,
                split_cfg=split_cfg,
                allowed_dev_sessions=allowed_set,
                manifest_by_key=manifest_by_key,
                allow_synthetic_no_manifest=allow_synthetic_no_manifest,
            )
            s_sha = sha256_file(shard_path)
            raw_mat_present = bool(raw_dir is not None and (Path(raw_dir) / f"{sk}.mat").is_file())

            b_rows, s_sum = audit_shard_boundaries_and_labels(
                sh=sh,
                session_key=sk,
                shard_sha256=s_sha,
                raw_mat_available=raw_mat_present,
            )
            d_rows = compute_duration_diagnostics(sh=sh, session_key=sk)

            audited_sessions.append(sk)
            input_shard_hashes[sk] = {
                "path": str(shard_path),
                "bytes": shard_path.stat().st_size,
                "sha256": s_sha,
                "raw_1000hz_file_present": raw_mat_present,
                "raw_1000hz_inspected": False,
                "raw_1000hz_validated": False,
            }
            all_boundary_rows.extend(b_rows)
            session_summaries.append(s_sum)
            all_duration_rows.extend(d_rows)

            with progress_jsonl.open("a", encoding="utf-8") as pf:
                pf.write(
                    json.dumps(
                        {
                            "session_key": sk,
                            "shard_sha256": s_sha,
                            "session_verdict": s_sum["session_verdict"],
                            "boundary_status_counts": s_sum["boundary_status_counts"],
                        },
                        allow_nan=False,
                    )
                    + "\n"
                )
            del sh
            gc.collect()
    except KeyboardInterrupt:
        interrupted = True
    finally:
        if prev_sigint is not None:
            try:
                signal.signal(signal.SIGINT, prev_sigint)
            except ValueError:
                pass

    feature_rows = build_feature_availability_table()

    audited_unique = set(audited_sessions)
    n_expected_cohort = len(expected_dev_keys) if not allow_synthetic_no_manifest else int(split_cfg["counts"]["dev"]["n_sessions"])
    missing_from_cohort = sorted(expected_dev_set - audited_unique) if not allow_synthetic_no_manifest else []
    is_full_cohort_complete = (
        (not allow_synthetic_no_manifest)
        and (not interrupted)
        and (len(missing_from_requested) == 0)
        and (audited_unique == expected_dev_set)
        and (len(audited_sessions) == len(expected_dev_set))
    )

    any_session_unfeasible = any(s["session_verdict"] != "feasible_under_documented_assumptions" for s in session_summaries)
    audit_mode = "synthetic_fixture_no_manifest" if allow_synthetic_no_manifest else "production_manifest_verified"

    if interrupted:
        cohort_verdict = "interrupted_partial_not_cohort_pass"
    elif allow_synthetic_no_manifest:
        cohort_verdict = (
            "synthetic_fixture_requires_reconstruction_ineligible_for_cohort_pass"
            if any_session_unfeasible or not audited_sessions
            else "synthetic_fixture_ineligible_for_cohort_verdict"
        )
    elif require_full_dev_cohort and not is_full_cohort_complete:
        cohort_verdict = "incomplete_dev_cohort_coverage_fail"
    elif not audited_sessions:
        cohort_verdict = "insufficient_evidence_no_local_shards_audited"
    elif not is_full_cohort_complete:
        cohort_verdict = (
            f"local_subset_only_{len(audited_unique)}_of_{n_expected_cohort}_dev_sessions_audited_not_cohort_wide"
        )
    elif any_session_unfeasible:
        cohort_verdict = "full_dev_cohort_audited_requires_per_session_break_handling_or_reconstruction"
    else:
        cohort_verdict = "full_dev_cohort_feasible_under_documented_within_run_assumptions"

    per_part_cov = _build_per_participant_coverage(
        dev_subjects=dev_subjects,
        expected_dev_keys=expected_dev_keys,
        requested_sessions=requested_sessions,
        session_summaries=session_summaries,
    )

    code_paths = {
        "eeg_decoder/stieger.py": REPO_ROOT / "eeg_decoder" / "stieger.py",
        "analysis/audit_stieger_stream_validity.py": Path(__file__).resolve(),
    }
    config_paths = {
        "split_config": Path(split_config_path),
        "phase2_training_v1": DEFAULT_TRAIN_V1_CFG,
        "phase2_training_v2": DEFAULT_TRAIN_V2_CFG,
    }
    code_hashes = {
        k: {"sha256": sha256_file(p), "norm_lf_sha256": norm_lf_sha256(p)}
        for k, p in code_paths.items()
        if p.is_file()
    }
    config_hashes = {
        k: {"path": str(p), "sha256": sha256_file(p)}
        for k, p in config_paths.items()
        if p.is_file()
    }
    if manifest_sha is not None and manifest_path is not None:
        config_hashes["figshare_manifest"] = {"path": str(manifest_path), "sha256": manifest_sha}

    report = {
        "schema_version": SCHEMA_VERSION,
        "audit_mode": audit_mode,
        "require_full_dev_cohort": require_full_dev_cohort,
        "interrupted": interrupted,
        "git_provenance": collect_git_provenance(REPO_ROOT),
        "code_hashes": code_hashes,
        "config_hashes": config_hashes,
        "input_shards": input_shard_hashes,
        "coverage": {
            "requested_sessions": requested_sessions,
            "n_requested_sessions": len(requested_sessions),
            "allowlisted_sessions": sorted(allowed_set),
            "audited_sessions": audited_sessions,
            "n_audited_unique_sessions": len(audited_unique),
            "missing_from_requested": missing_from_requested,
            "n_expected_dev_cohort_sessions": n_expected_cohort,
            "missing_from_dev_cohort": missing_from_cohort,
            "n_missing_from_dev_cohort": len(missing_from_cohort),
            "is_full_dev_cohort_complete": is_full_cohort_complete,
            "unrecognized_npz_in_shard_dir": dir_unrecognized_npz,
            "session_load_errors": session_load_errors,
            "dev_subjects": dev_subjects,
            "reserved_test_subjects": test_subjects,
            "reserved_subjects_accessed_in_this_run": False,
            "reserved_isolation_scope_note": (
                "Applies to files and metadata opened by this audit invocation only; "
                "does not prove historical isolation across external processes."
            ),
            "per_participant_coverage": per_part_cov,
        },
        "cohort_verdict": cohort_verdict,
        "sessions": session_summaries,
        "duration_diagnostics": all_duration_rows,
        "feature_availability": feature_rows,
    }

    boundary_csv = out_p / "boundary_audit.csv"
    duration_csv = out_p / "duration_diagnostics.csv"
    feature_csv = out_p / "feature_availability.csv"
    summary_json = out_p / "audit_summary.json"
    summary_md = out_p / "summary.md"
    sums_json = out_p / "SHA256SUMS.json"

    _write_csv(boundary_csv, all_boundary_rows, fieldnames=BOUNDARY_CSV_COLUMNS)
    _write_csv(duration_csv, all_duration_rows, fieldnames=DURATION_CSV_COLUMNS)
    _write_csv(feature_csv, feature_rows)
    write_json(summary_json, report)
    summary_md.write_text(build_markdown_summary(report), encoding="utf-8")

    generated_files = [boundary_csv, duration_csv, feature_csv, summary_json, summary_md]
    if progress_jsonl.is_file():
        generated_files.append(progress_jsonl)

    manifest_payload = {
        "schema_version": SCHEMA_VERSION,
        "audit_mode": audit_mode,
        "cohort_verdict": cohort_verdict,
        "is_full_dev_cohort_complete": is_full_cohort_complete,
        "interrupted": interrupted,
        "git_head": report["git_provenance"].get("head_commit"),
        "git_is_dirty": report["git_provenance"].get("is_dirty"),
        "code_hashes": code_hashes,
        "config_hashes": config_hashes,
        "input_shards": input_shard_hashes,
        "generated_files": {p.name: sha256_file(p) for p in generated_files},
    }
    write_json(sums_json, manifest_payload)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-dir", type=Path, default=DEFAULT_SHARD_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--split-config", type=Path, default=DEFAULT_SPLIT_CFG)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--sessions", nargs="+", default=None)
    parser.add_argument(
        "--allowlist-dev-sessions",
        nargs="*",
        default=[],
        help="Explicit allowlist of additional development session keys beyond DEFAULT_SESSIONS.",
    )
    parser.add_argument(
        "--require-full-dev-cohort",
        action="store_true",
        help="Audit all 84 manifest-registered dev sessions; exit non-zero if any shard is missing or interrupted.",
    )
    parser.add_argument(
        "--synthetic-no-manifest",
        action="store_true",
        help="Explicit synthetic-fixture test mode without production Figshare manifest (ineligible for cohort pass).",
    )
    parser.add_argument(
        "--fail-if-out-exists",
        action="store_true",
        help="Fail closed if --out-dir already exists and is non-empty.",
    )
    args = parser.parse_args(argv)

    rep = run_stream_validity_audit(
        shard_dir=args.shard_dir,
        out_dir=args.out_dir,
        split_config_path=args.split_config,
        manifest_path=args.manifest,
        sessions=args.sessions,
        allowlist_dev_sessions=args.allowlist_dev_sessions,
        raw_dir=args.raw_dir,
        require_full_dev_cohort=args.require_full_dev_cohort,
        allow_synthetic_no_manifest=args.synthetic_no_manifest,
        fail_if_out_exists=args.fail_if_out_exists,
    )
    cov = rep["coverage"]
    print(
        f"Task 004b stream-validity audit: mode={rep['audit_mode']} "
        f"audited={cov['n_audited_unique_sessions']}/{cov['n_expected_dev_cohort_sessions']} "
        f"missing_req={cov['missing_from_requested']} cohort_verdict={rep['cohort_verdict']}"
    )
    if rep["interrupted"]:
        return 130
    if args.require_full_dev_cohort and not cov["is_full_dev_cohort_complete"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
