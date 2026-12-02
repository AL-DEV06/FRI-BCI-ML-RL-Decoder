"""Dedicated Phase 2 reserved-participant confirmation protocol verifier, streamer, and evaluator.

Preserves `eeg_decoder/phase2_train.py` and `eeg_decoder/phase2_eval_records.py` untouched
(including their unconditional refusal to touch `test_subjects` during development).

Subcommands:
  - `preflight-freeze`: Verify selection rules, split disjointness, 98-session reserved manifest
                        inventory (metadata-only, zero reserved signal reads), all 3 A_small_20k
                        checkpoints, code/config hashes, and emit an immutable freeze manifest.
  - `stage-reserved`:   Stream-download, verify, and convert the 98 reserved Figshare `.mat`
                        recordings into an isolated shard directory (requires `--confirm-unblind`
                        and verified `--freeze-manifest`).
  - `execute`:          Run locked confirmation evaluation (`A_small_20k_pretrained` vs primary
                        comparator `scratch_wide_32_64`, plus secondary `scratch_small_8_16` and
                        `classical_riemannian_lda`) with immutable per-participant resume
                        checkpoints, full-precision ROC-AUC hierarchy, and 20,000-replicate
                        paired participant bootstrap (`seed=20261130`).
  - `run-all`:          Single-command Task 008 execution (`stage-reserved` + `execute`).
"""
from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import sklearn
import torch

from .alignment import apply_alignment, fit_alignment
from .phase2_eval_records import (
    SCHEMA_CONTROLS,
    _adapt_and_eval_neural_detailed,
    _append_trial_rows,
    _calibration_unscorable_reason,
    _eval_classical_detailed,
    _fmt_auc,
    extract_v2_ud_trial_decisions_detailed,
    inspect_1s_precue_neural_compatibility,
    reaggregate_session_seed_metrics,
)
from .phase2_train import (
    REPO_ROOT,
    SUPPLIED_MD5_BY_FILE_ID,
    Phase2EEGNet,
    _cleanup_partial_files,
    _verify_ckpt_digest,
    copy_with_sha256_verify,
    detect_compute_profile,
    get_peak_host_ram_mb,
)
from .stieger import (
    download_figshare_file,
    inspect_and_convert_mat,
    load_stieger_shard,
    sha256_file,
    write_json,
)

DEFAULT_PROTOCOL_PATH = REPO_ROOT / "configs" / "phase2_007_confirmation_protocol.json"
DEFAULT_FREEZE_PATH = REPO_ROOT / "configs" / "phase2_007_freeze_manifest.json"
DEFAULT_NVME_ROOT = Path(r"C:\Users\mario\.gemini\antigravity\scratch\fri_006b_nvme\FRI_BCI")

SCHEMA_FREEZE = "phase2-007-confirmation-freeze-manifest-v1"
SCHEMA_RUN_SIG = "phase2-008-confirmation-run-signature-v1"
SCHEMA_DENOM = "phase2-008-confirmation-denominator-v1"
SCHEMA_INFERENCE = "phase2-008-confirmation-inference-v1"
SCHEMA_CONFIRM_MANIFEST = "phase2-008-confirmation-output-manifest-v1"

DEPENDENCY_REL_PATHS = (
    "configs/phase2_stieger_split.json",
    "configs/phase2_training_v2.json",
    "configs/phase2_006b_recipes/C_wide_20k.json",
    "results/phase2_stieger_audit_2026-11-19/stieger_figshare_manifest.json",
    "eeg_decoder/stieger.py",
    "eeg_decoder/alignment.py",
    "eeg_decoder/neural.py",
    "eeg_decoder/phase2_train.py",
    "eeg_decoder/phase2_eval_records.py",
    "eeg_decoder/phase2_confirm.py",
    "scripts/run_008_reserved_confirmation.py",
)


def norm_lf_sha256(path: str | Path) -> str:
    raw = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def canonical_json_sha256(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_deterministic_jsonl_gz(path: Path, rows: list[dict[str, Any]]) -> str:
    """Atomically write deterministic (`mtime=0`, `filename=''`) gzipped JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz:
            for row in rows:
                gz.write((json.dumps(row, allow_nan=False) + "\n").encode("utf-8"))
    tmp.replace(path)
    return sha256_file(path)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(path)
    return sha256_file(path)


def collect_runtime_versions() -> dict[str, Any]:
    import pyriemann

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "pyriemann": pyriemann.__version__,
    }


def select_confirmation_protocol_from_dev(
    candidates: list[dict[str, Any]],
    baseline_families: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministically apply Task 007 model and comparator selection rules."""
    if not candidates:
        raise ValueError("Candidate pretrained set cannot be empty.")
    if not baseline_families:
        raise ValueError("Baseline comparator family set cannot be empty.")

    ranked_candidates = sorted(
        candidates,
        key=lambda c: (
            -float(c["dev_mean_auc_full_precision"]),
            int(c["source_updates"]),
            int(c["trainable_parameters"]),
            int(c["n_source_participants"]),
            str(c["recipe_id"]),
        ),
    )

    collapsed_baselines: list[dict[str, Any]] = []
    for fam in baseline_families:
        repeats = [float(v) for v in fam["repeated_dev_mean_aucs"]]
        if not repeats:
            raise ValueError(f"Baseline family {fam.get('method_key')!r} has no development evaluations.")
        collapsed_mean = float(np.mean(repeats))
        collapsed_baselines.append({
            **fam,
            "collapsed_dev_mean_auc_recomputed": collapsed_mean,
        })

    ranked_baselines = sorted(
        collapsed_baselines,
        key=lambda b: (
            -float(b["collapsed_dev_mean_auc_recomputed"]),
            int(b.get("trainable_parameters") or 0),
            str(b["method_key"]),
        ),
    )

    return {
        "selected_candidate": ranked_candidates[0],
        "ranked_candidates": ranked_candidates,
        "primary_comparator": ranked_baselines[0],
        "secondary_comparators": ranked_baselines[1:],
        "ranked_baselines": ranked_baselines,
    }


def verify_protocol_self_consistency(protocol: dict[str, Any]) -> dict[str, Any]:
    if protocol.get("schema_version") != "phase2-007-confirmation-protocol-v1":
        raise ValueError(f"Unsupported confirmation protocol schema: {protocol.get('schema_version')!r}")

    sel = select_confirmation_protocol_from_dev(
        protocol["candidate_pretrained_set"],
        protocol["comparator_selection_rule"]["candidate_baseline_families"],
    )
    want_cand = protocol["pretrained_selection_rule"]["selected_recipe_id"]
    got_cand = sel["selected_candidate"]["recipe_id"]
    if got_cand != want_cand:
        raise ValueError(f"Protocol candidate mismatch: rule selected {got_cand!r}, protocol declares {want_cand!r}")

    want_comp = protocol["comparator_selection_rule"]["primary_comparator"]["method_key"]
    got_comp = sel["primary_comparator"]["method_key"]
    if got_comp != want_comp:
        raise ValueError(f"Protocol comparator mismatch: rule selected {got_comp!r}, protocol declares {want_comp!r}")

    prim = protocol["primary_inference_and_decision"]["primary_contrast"]
    if prim["candidate_method"] != protocol["pretrained_selection_rule"]["selected_method_key"]:
        raise ValueError("Primary contrast candidate_method does not match selected_method_key.")
    if prim["comparator_method"] != want_comp:
        raise ValueError("Primary contrast comparator_method does not match primary_comparator.method_key.")
    return sel


def verify_split_and_manifest_invariants(
    protocol: dict[str, Any],
    split_cfg: dict[str, Any],
    manifest: dict[str, Any],
    cohort_mode: str = "reserved_test",
) -> tuple[list[int], dict[int, list[dict[str, Any]]]]:
    """Verify train/dev/test disjointness and resolve exact expected sessions without reading signals."""
    dev_subs = {int(s) for s in split_cfg["dev_subjects"]}
    test_subs = {int(s) for s in split_cfg["test_subjects"]}
    src_subs: set[int] = set()
    for sc_list in split_cfg.get("source_scales", {}).values():
        src_subs |= {int(s) for s in sc_list}
    if "source_train_subjects_order" in split_cfg:
        src_subs |= {int(s) for s in split_cfg["source_train_subjects_order"]}

    if src_subs & dev_subs:
        raise PermissionError(f"Forbidden split overlap between source and dev: {sorted(src_subs & dev_subs)}")
    if src_subs & test_subs:
        raise PermissionError(f"Forbidden split overlap between source and reserved test: {sorted(src_subs & test_subs)}")
    if dev_subs & test_subs:
        raise PermissionError(f"Forbidden split overlap between dev and reserved test: {sorted(dev_subs & test_subs)}")

    if cohort_mode == "reserved_test":
        decl_test = [int(s) for s in protocol["reserved_cohort_and_manifests"]["reserved_test_subjects"]]
        if sorted(test_subs) != sorted(decl_test):
            raise ValueError(
                f"Split test_subjects {sorted(test_subs)} != protocol reserved_test_subjects {sorted(decl_test)}"
            )
        target_subjects = sorted(test_subs)
        expected_partition = "test"
    elif cohort_mode == "dev_dry_run":
        target_subjects = sorted(dev_subs)
        if set(target_subjects) & test_subs:
            raise PermissionError("dev_dry_run cannot touch reserved test_subjects.")
        expected_partition = "dev"
    elif cohort_mode == "fixture_test":
        target_subjects = sorted(test_subs)
        expected_partition = "test"
    else:
        raise ValueError(f"Unsupported cohort_mode: {cohort_mode!r}")

    sess_by_sub: dict[int, list[dict[str, Any]]] = {sid: [] for sid in target_subjects}
    seen_keys: set[str] = set()
    for row in manifest.get("sessions", []):
        sid = int(row["subject_id"])
        if sid not in sess_by_sub:
            continue
        key = str(row["session_key"])
        if key in seen_keys:
            raise ValueError(f"Duplicate session_key in Figshare manifest: {key}")
        seen_keys.add(key)
        if str(row.get("partition")) != expected_partition:
            raise ValueError(
                f"Manifest session {key} has partition={row.get('partition')!r}, expected {expected_partition!r}"
            )
        md5 = row.get("computed_md5") or SUPPLIED_MD5_BY_FILE_ID.get(row.get("file_id"))
        if not md5:
            raise ValueError(f"Manifest session {key} lacks a verified MD5 checksum.")
        sess_by_sub[sid].append(row)

    for sid in target_subjects:
        if not sess_by_sub[sid]:
            raise FileNotFoundError(f"No sessions found in manifest for target subject S{sid}.")
        sess_by_sub[sid].sort(key=lambda r: int(r["session_id"]))

    if cohort_mode == "reserved_test":
        total_sess = sum(len(v) for v in sess_by_sub.values())
        want_total = int(protocol["reserved_cohort_and_manifests"]["expected_reserved_sessions"])
        if total_sess != want_total:
            raise ValueError(f"Expected {want_total} reserved sessions in manifest, found {total_sess}.")
        want_by_sub = {
            int(k): int(v) for k, v in protocol["reserved_cohort_and_manifests"]["expected_sessions_by_subject"].items()
        }
        got_by_sub = {sid: len(rows) for sid, rows in sess_by_sub.items()}
        if got_by_sub != want_by_sub:
            raise ValueError(f"Per-subject reserved session count mismatch: {got_by_sub} != {want_by_sub}")

    return target_subjects, sess_by_sub


def verify_selected_checkpoints(
    protocol: dict[str, Any],
    repo_root: Path = REPO_ROOT,
    ckpt_override_map: dict[int, Path] | None = None,
) -> dict[int, dict[str, Any]]:
    """Verify SHA-256, step count, completion status, and architecture compatibility of all 3 seeds."""
    pre_rule = protocol["pretrained_selection_rule"]
    arch = pre_rule["selected_architecture"]
    seeds = [int(s) for s in protocol["endpoint_calibration_and_runtime_policy"]["calibration_and_scoring"]["seeds"]]
    window_samples = int(protocol["endpoint_calibration_and_runtime_policy"]["primary_endpoint"]["window_samples_at_100hz"])
    n_channels = len(protocol["endpoint_calibration_and_runtime_policy"]["preprocessing"]["channels"])

    verified: dict[int, dict[str, Any]] = {}
    for sd in seeds:
        entry = pre_rule["selected_checkpoints"][str(sd)]
        ckpt_path = ckpt_override_map[sd] if ckpt_override_map is not None else (repo_root / entry["path"])
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing selected confirmation checkpoint for seed {sd}: {ckpt_path}")

        actual_sha = _verify_ckpt_digest(ckpt_path, [ckpt_path.parent], ckpt_path.name)
        if ckpt_override_map is None and actual_sha != str(entry["sha256"]):
            raise ValueError(
                f"Selected checkpoint SHA-256 mismatch for seed {sd}: expected {entry['sha256']}, got {actual_sha}"
            )

        js_path = ckpt_path.parent / "job_state.json"
        if not js_path.is_file():
            raise FileNotFoundError(f"Missing job_state.json next to checkpoint: {js_path}")
        js = json.loads(js_path.read_text(encoding="utf-8"))
        req_step = int(entry["required_step"])
        if js.get("status") != "completed" or int(js.get("step", -1)) != req_step:
            raise ValueError(
                f"Checkpoint job_state for seed {sd} not completed at {req_step} steps: "
                f"status={js.get('status')!r}, step={js.get('step')!r}"
            )

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if int(ckpt.get("step", -1)) != req_step:
            raise ValueError(f"Checkpoint payload step mismatch for seed {sd}: {ckpt.get('step')} != {req_step}")
        if int(ckpt.get("seed", -1)) != sd:
            raise ValueError(f"Checkpoint payload seed mismatch: {ckpt.get('seed')} != {sd}")
        if str(ckpt.get("task_mode")) != "v2_binary_ud":
            raise ValueError(f"Checkpoint task_mode mismatch: {ckpt.get('task_mode')!r} != 'v2_binary_ud'")
        if int(ckpt.get("window_samples", -1)) != window_samples:
            raise ValueError(f"Checkpoint window_samples mismatch: {ckpt.get('window_samples')} != {window_samples}")

        w_shape = [int(d) for d in ckpt["model_state"]["backbone.classifier.weight"].shape]
        want_shape = [int(d) for d in arch["classifier_weight_shape"]]
        if w_shape != want_shape:
            raise ValueError(
                f"Checkpoint classifier weight shape {w_shape} != expected {want_shape} for {pre_rule['selected_recipe_id']}"
            )

        probe_model = Phase2EEGNet(
            channels=n_channels,
            samples=window_samples,
            f1=int(arch["f1"]),
            depth=int(arch["depth"]),
            f2=int(arch["f2"]),
            dropout=float(arch["dropout"]),
            n_classes=int(arch["n_classes"]),
        )
        probe_model.load_state_dict(ckpt["model_state"], strict=True)

        verified[sd] = {
            "seed": sd,
            "job_id": str(ckpt.get("job_id", entry["job_id"])),
            "path": str(ckpt_path),
            "sha256": actual_sha,
            "step": int(ckpt["step"]),
            "classifier_weight_shape": w_shape,
        }
    return verified


def collect_dependency_hashes(repo_root: Path = REPO_ROOT) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for rel in DEPENDENCY_REL_PATHS:
        p = repo_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing required confirmation dependency: {p}")
        out[rel] = {
            "sha256": sha256_file(p),
            "norm_lf_sha256": norm_lf_sha256(p),
        }
    return out


def build_freeze_manifest(
    protocol_path: Path,
    nvme_root: Path,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Construct and validate the pre-unblinding confirmation freeze manifest without reading signals."""
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    sel_check = verify_protocol_self_consistency(protocol)

    split_path = repo_root / protocol["reserved_cohort_and_manifests"]["split_config_path"]
    man_path = repo_root / protocol["reserved_cohort_and_manifests"]["figshare_manifest_path"]
    if sha256_file(split_path) != protocol["reserved_cohort_and_manifests"]["split_config_sha256"]:
        raise ValueError("split_config SHA-256 does not match protocol.")
    if norm_lf_sha256(man_path) != protocol["reserved_cohort_and_manifests"]["figshare_manifest_norm_lf_sha256"]:
        raise ValueError("figshare_manifest normalized SHA-256 does not match protocol.")

    split_cfg = json.loads(split_path.read_text(encoding="utf-8"))
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    target_subjects, sess_by_sub = verify_split_and_manifest_invariants(
        protocol, split_cfg, manifest, cohort_mode="reserved_test"
    )
    verified_ckpts = verify_selected_checkpoints(protocol, repo_root=repo_root)
    dep_hashes = collect_dependency_hashes(repo_root=repo_root)

    reserved_root = nvme_root / "phase2_reserved_confirmation_008"
    reserved_shard_dir = reserved_root / "shards_reserved_100hz_9ch"
    shared_dev_src_dir = nvme_root / "phase2_stieger_scaling" / "shards_100hz_9ch"

    # Metadata-only filename presence check (NEVER opens any reserved .npz or .mat file)
    all_rows = [r for sid in target_subjects for r in sess_by_sub[sid]]
    present_reserved = [
        r["session_key"]
        for r in all_rows
        if (reserved_shard_dir / f"{r['session_key']}.npz").is_file()
        or (shared_dev_src_dir / f"{r['session_key']}.npz").is_file()
    ]
    missing_rows = [r for r in all_rows if r["session_key"] not in set(present_reserved)]
    missing_raw_bytes = int(sum(int(r["size_bytes"]) for r in missing_rows))
    max_single_mat_bytes = int(max((int(r["size_bytes"]) for r in all_rows), default=0))

    disk_probe_dir = nvme_root if nvme_root.exists() else repo_root
    free_bytes = int(shutil.disk_usage(disk_probe_dir).free)
    est_npz_bytes = len(missing_rows) * 16_000_000  # conservative ~16 MB per 100 Hz 9-ch shard
    min_required_bytes = est_npz_bytes + max_single_mat_bytes + int(1.5 * (1024**3))
    if free_bytes < min_required_bytes:
        raise RuntimeError(
            f"Insufficient free disk ({free_bytes / (1024**3):.2f} GiB) for bounded streaming confirmation "
            f"(requires >= {min_required_bytes / (1024**3):.2f} GiB)."
        )

    exact_task008_command = (
        r".\.venv\Scripts\python.exe scripts/run_008_reserved_confirmation.py "
        r"--confirm-unblind "
        r"--freeze-manifest configs/phase2_007_freeze_manifest.json "
        f'--nvme-root "{nvme_root}" '
        r"--device cuda"
    )

    body: dict[str, Any] = {
        "schema_version": SCHEMA_FREEZE,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "chronology_statement": (
            "Generated during Task 007 after locking development results and BEFORE downloading, converting, "
            "or opening any reserved participant EEG signals."
        ),
        "reserved_signals_opened_during_freeze": False,
        "protocol_path": protocol_path.relative_to(repo_root).as_posix()
        if protocol_path.is_relative_to(repo_root)
        else str(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "protocol_norm_lf_sha256": norm_lf_sha256(protocol_path),
        "selection_verification": {
            "selected_recipe_id": sel_check["selected_candidate"]["recipe_id"],
            "selected_dev_mean_auc_full_precision": sel_check["selected_candidate"]["dev_mean_auc_full_precision"],
            "primary_comparator_method_key": sel_check["primary_comparator"]["method_key"],
            "primary_comparator_dev_mean_auc": sel_check["primary_comparator"]["collapsed_dev_mean_auc_recomputed"],
            "secondary_comparators": [c["method_key"] for c in sel_check["secondary_comparators"]],
        },
        "source_checkpoints": {str(k): v for k, v in sorted(verified_ckpts.items())},
        "dependency_hashes": dep_hashes,
        "reserved_inventory_metadata_only": {
            "reserved_subjects": target_subjects,
            "expected_sessions_total": len(all_rows),
            "present_cached_reserved_shards": len(present_reserved),
            "missing_reserved_sessions_to_stream": len(missing_rows),
            "missing_raw_mat_bytes_total": missing_raw_bytes,
            "missing_raw_mat_gib_total": round(missing_raw_bytes / (1024**3), 3),
            "max_single_mat_bytes": max_single_mat_bytes,
            "max_single_mat_gib": round(max_single_mat_bytes / (1024**3), 3),
            "estimated_final_98_shards_gib": round((len(all_rows) * 15_500_000) / (1024**3), 3),
            "available_disk_free_bytes": free_bytes,
            "available_disk_free_gib": round(free_bytes / (1024**3), 3),
            "disk_headroom_sufficient": True,
        },
        "runtime_environment": collect_runtime_versions(),
        "exact_task008_execution_command": exact_task008_command,
    }
    body_sha = canonical_json_sha256(body)
    return {**body, "freeze_manifest_body_sha256": body_sha}


def verify_freeze_manifest(
    freeze_path: Path,
    protocol_path: Path,
    repo_root: Path = REPO_ROOT,
    enforce_code_hashes: bool = True,
) -> dict[str, Any]:
    """Fail-closed verification of a frozen Task 007 manifest before staging or scoring."""
    if not freeze_path.is_file():
        raise FileNotFoundError(f"Missing freeze manifest: {freeze_path}")
    freeze_doc = json.loads(freeze_path.read_text(encoding="utf-8"))
    if freeze_doc.get("schema_version") != SCHEMA_FREEZE:
        raise ValueError(f"Invalid freeze manifest schema: {freeze_doc.get('schema_version')!r}")

    recorded_body_sha = freeze_doc.get("freeze_manifest_body_sha256")
    body_copy = {k: v for k, v in freeze_doc.items() if k != "freeze_manifest_body_sha256"}
    actual_body_sha = canonical_json_sha256(body_copy)
    if recorded_body_sha != actual_body_sha:
        raise ValueError(
            f"Freeze manifest integrity hash mismatch (tampered freeze file): "
            f"{recorded_body_sha} != {actual_body_sha}"
        )

    if norm_lf_sha256(protocol_path) != freeze_doc.get("protocol_norm_lf_sha256"):
        raise ValueError(
            f"Confirmation protocol {protocol_path} does not match freeze manifest hash "
            f"{freeze_doc.get('protocol_norm_lf_sha256')}."
        )

    if enforce_code_hashes:
        for rel, want in freeze_doc.get("dependency_hashes", {}).items():
            p = repo_root / rel
            if not p.is_file():
                raise FileNotFoundError(f"Missing frozen dependency file: {p}")
            got_norm = norm_lf_sha256(p)
            if got_norm != want["norm_lf_sha256"]:
                raise ValueError(
                    f"Frozen dependency hash mismatch on {rel}: expected {want['norm_lf_sha256']}, got {got_norm}"
                )
    return freeze_doc


def validate_and_hash_target_shards(
    sess_by_sub: dict[int, list[dict[str, Any]]],
    shard_dir: Path,
    expected_channels: list[str],
    allowed_subjects: set[int],
    forbidden_subjects: set[int],
) -> dict[str, dict[str, Any]]:
    """Verify every expected target `.npz` shard's existence, provenance, channels, and SHA-256."""
    shard_hashes: dict[str, dict[str, Any]] = {}
    for sid in sorted(sess_by_sub):
        for r in sess_by_sub[sid]:
            key = str(r["session_key"])
            sp = shard_dir / f"{key}.npz"
            if not sp.is_file():
                raise FileNotFoundError(f"Missing required target shard: {sp}")
            sh = load_stieger_shard(sp)
            actual_sid = int(sh["subject_id"])
            actual_sess = int(sh["session_id"])
            if actual_sid in forbidden_subjects or actual_sid not in allowed_subjects:
                raise PermissionError(
                    f"Shard {sp.name} contains forbidden subject_id={actual_sid} outside allowed target cohort."
                )
            if actual_sid != int(r["subject_id"]) or actual_sess != int(r["session_id"]):
                raise ValueError(
                    f"Shard {sp.name} metadata mismatch: expected (S{r['subject_id']}, sess {r['session_id']}), "
                    f"got (S{actual_sid}, sess {actual_sess})."
                )
            if int(sh["srate_hz"]) != 100:
                raise ValueError(f"Shard {sp.name} srate_hz={sh['srate_hz']} != 100.")
            raw_ch = sh["channels"] if "channels" in sh else sh.get("channel_names")
            if raw_ch is None:
                raise ValueError(f"Shard {sp.name} missing channels array.")
            ch_names = [str(c) for c in np.asarray(raw_ch).tolist()]
            if ch_names != list(expected_channels):
                raise ValueError(f"Shard {sp.name} channels {ch_names} != {expected_channels}")
            want_md5 = str(r.get("computed_md5") or SUPPLIED_MD5_BY_FILE_ID.get(r.get("file_id"))).lower()
            got_md5 = str(sh["source_md5"]).lower()
            if got_md5 != want_md5:
                raise ValueError(f"Shard {sp.name} source_md5 {got_md5} != manifest {want_md5}")

            shard_hashes[key] = {
                "filename": sp.name,
                "subject_id": actual_sid,
                "session_id": actual_sess,
                "bytes": int(sp.stat().st_size),
                "sha256": sha256_file(sp),
                "source_md5": got_md5,
            }
    return shard_hashes


def stage_reserved_sessions(
    protocol_path: Path,
    freeze_path: Path,
    shard_dir: Path,
    raw_dir: Path,
    confirm_unblind: bool,
    repo_root: Path = REPO_ROOT,
    max_sessions: int | None = None,
) -> dict[str, Any]:
    """Stream-download and convert the 98 reserved sessions with bounded scratch space and resume safety."""
    if not confirm_unblind:
        raise PermissionError(
            "Refusing to stage reserved test sessions without --confirm-unblind (Task 008 post-freeze only)."
        )
    verify_freeze_manifest(freeze_path, protocol_path, repo_root=repo_root, enforce_code_hashes=True)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    split_cfg = json.loads((repo_root / protocol["reserved_cohort_and_manifests"]["split_config_path"]).read_text(encoding="utf-8"))
    manifest = json.loads((repo_root / protocol["reserved_cohort_and_manifests"]["figshare_manifest_path"]).read_text(encoding="utf-8"))
    target_subjects, sess_by_sub = verify_split_and_manifest_invariants(
        protocol, split_cfg, manifest, cohort_mode="reserved_test"
    )
    expected_channels = list(protocol["endpoint_calibration_and_runtime_policy"]["preprocessing"]["channels"])

    shard_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    _cleanup_partial_files(shard_dir)
    _cleanup_partial_files(raw_dir)

    ledger_path = shard_dir / "shard_manifest.json"
    if ledger_path.is_file():
        s_manifest = json.loads(ledger_path.read_text(encoding="utf-8"))
    else:
        s_manifest = {"schema_version": "phase2-stieger-reserved-shards-v1", "shards": {}}
    ledger_shards = s_manifest.setdefault("shards", {})

    ordered_rows = [r for sid in target_subjects for r in sess_by_sub[sid]]
    if max_sessions is not None:
        ordered_rows = ordered_rows[: int(max_sessions)]

    reused_count, converted_count, quarantined_count = 0, 0, 0
    t0 = time.perf_counter()

    for idx, meta in enumerate(ordered_rows, start=1):
        key = str(meta["session_key"])
        source_md5 = str(meta.get("computed_md5") or SUPPLIED_MD5_BY_FILE_ID.get(meta.get("file_id"))).lower()
        local_shard = shard_dir / f"{key}.npz"
        rec = ledger_shards.get(key)

        if local_shard.is_file():
            cur_sha = sha256_file(local_shard)
            if rec is not None and rec.get("shard_sha256") == cur_sha:
                sh = load_stieger_shard(local_shard)
                raw_ch = sh["channels"] if "channels" in sh else sh.get("channel_names", [])
                if (
                    int(sh["subject_id"]) == int(meta["subject_id"])
                    and int(sh["session_id"]) == int(meta["session_id"])
                    and str(sh["source_md5"]).lower() == source_md5
                    and [str(c) for c in np.asarray(raw_ch).tolist()] == expected_channels
                ):
                    reused_count += 1
                    continue
            q_dir = shard_dir.parent / "quarantine_interrupted"
            q_dir.mkdir(parents=True, exist_ok=True)
            q_dst = q_dir / f"{int(time.time())}_{local_shard.name}"
            shutil.move(str(local_shard), str(q_dst))
            ledger_shards.pop(key, None)
            quarantined_count += 1
            print(f"[{idx}/{len(ordered_rows)}] Quarantined unverified shard {key} -> {q_dst}", flush=True)

        min_free_bytes = max(int(1.5 * (1024**3)), 2 * int(meta["size_bytes"]))
        free_bytes = shutil.disk_usage(raw_dir).free
        if free_bytes < min_free_bytes:
            raise RuntimeError(
                f"Low disk headroom ({free_bytes / (1024**3):.2f} GiB free) before {key}; stopping safely."
            )

        mat_path = raw_dir / str(meta["filename"])
        last_err: Exception | None = None
        dl: dict[str, Any] | None = None
        for attempt in range(1, 6):
            try:
                dl = download_figshare_file(
                    meta["download_url"],
                    mat_path,
                    expected_size=int(meta["size_bytes"]),
                    expected_md5=source_md5,
                )
                break
            except Exception as exc:
                last_err = exc
                mat_path.unlink(missing_ok=True)
                for p in raw_dir.glob("*.partial"):
                    p.unlink(missing_ok=True)
                print(f"Transient download error on {key} (attempt {attempt}/5): {exc}", flush=True)
                time.sleep(4 * attempt)
        if dl is None:
            assert last_err is not None
            raise last_err

        rep = inspect_and_convert_mat(
            mat_path,
            local_shard,
            int(meta["subject_id"]),
            int(meta["session_id"]),
            dl["md5"],
            dl["sha256"],
        )
        gc.collect()
        mat_path.unlink(missing_ok=True)

        actual_npz_sha = sha256_file(local_shard)
        if actual_npz_sha != rep["shard_sha256"]:
            local_shard.unlink(missing_ok=True)
            raise IOError(f"Shard write verification failed for {key}")

        ledger_shards[key] = {
            "session_key": key,
            "subject_id": int(meta["subject_id"]),
            "session_id": int(meta["session_id"]),
            "partition": str(meta["partition"]),
            "shard_bytes": int(local_shard.stat().st_size),
            "shard_sha256": actual_npz_sha,
            "source_md5": dl["md5"],
            "source_sha256": dl["sha256"],
        }
        atomic_write_json(ledger_path, s_manifest)
        converted_count += 1
        print(
            f"[{idx}/{len(ordered_rows)}] Staged reserved shard {key} "
            f"({local_shard.stat().st_size / 1e6:.2f} MB, elapsed={(time.perf_counter()-t0)/60.0:.1f}m)",
            flush=True,
        )

    atomic_write_json(ledger_path, s_manifest)
    return {
        "staged_total": len(ordered_rows),
        "reused_verified": reused_count,
        "downloaded_and_converted": converted_count,
        "quarantined": quarantined_count,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "shard_dir": str(shard_dir),
    }


def compute_paired_bootstrap_contrast(
    subject_ids: list[int],
    cand_by_sub: dict[int, float | None],
    comp_by_sub: dict[int, float | None],
    contrast_name: str,
    candidate_method: str,
    comparator_method: str,
    n_replicates: int = 20000,
    bootstrap_seed: int = 20261130,
    is_primary: bool = False,
) -> dict[str, Any]:
    """Compute paired participant differences and percentile bootstrap CI (nesting seeds & sessions inside person)."""
    paired_rows: list[dict[str, Any]] = []
    valid_diffs: list[float] = []
    valid_cands: list[float] = []
    valid_comps: list[float] = []

    for sid in subject_ids:
        c_val = cand_by_sub.get(sid)
        b_val = comp_by_sub.get(sid)
        if c_val is not None and b_val is not None and math.isfinite(c_val) and math.isfinite(b_val):
            diff = float(c_val) - float(b_val)
            valid_diffs.append(diff)
            valid_cands.append(float(c_val))
            valid_comps.append(float(b_val))
            paired_rows.append({
                "subject_id": int(sid),
                "status": "scored",
                "candidate_auc": float(c_val),
                "comparator_auc": float(b_val),
                "paired_diff": diff,
            })
        else:
            paired_rows.append({
                "subject_id": int(sid),
                "status": "unscorable",
                "candidate_auc": c_val,
                "comparator_auc": b_val,
                "paired_diff": None,
            })

    n_expected = len(subject_ids)
    n_valid = len(valid_diffs)
    is_full = n_valid == n_expected

    avail_stats: dict[str, Any] | None = None
    if n_valid >= 1:
        diffs_arr = np.asarray(valid_diffs, dtype=np.float64)
        rng = np.random.default_rng(int(bootstrap_seed))
        boot_idx = rng.integers(0, n_valid, size=(int(n_replicates), n_valid))
        boot_means = diffs_arr[boot_idx].mean(axis=1)
        ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
        avail_stats = {
            "n_participants_scored": n_valid,
            "candidate_mean_auc": float(np.mean(valid_cands)),
            "comparator_mean_auc": float(np.mean(valid_comps)),
            "mean_paired_diff": float(np.mean(diffs_arr)),
            "median_paired_diff": float(np.median(diffs_arr)),
            "sd_paired_diff": float(np.std(diffs_arr, ddof=1)) if n_valid >= 2 else 0.0,
            "ci_95_low": float(ci_low),
            "ci_95_high": float(ci_high),
            "n_positive": int(np.sum(diffs_arr > 0.0)),
            "n_negative": int(np.sum(diffs_arr < 0.0)),
            "n_zero": int(np.sum(diffs_arr == 0.0)),
            "bootstrap_replicates": int(n_replicates),
            "bootstrap_seed": int(bootstrap_seed),
        }

    if not is_full:
        verdict = "incomplete_cohort_confirmation" if is_primary else "descriptive_incomplete_cohort"
        full_cohort_summary = None
    else:
        assert avail_stats is not None
        full_cohort_summary = avail_stats
        if not is_primary:
            verdict = "descriptive_secondary_contrast"
        elif avail_stats["ci_95_low"] > 0.0:
            verdict = "supported_improvement_on_declared_endpoint"
        elif avail_stats["ci_95_high"] < 0.0:
            verdict = "negative_worse_than_primary_comparator"
        else:
            verdict = "inconclusive_interval_spans_zero"

    return {
        "contrast_name": contrast_name,
        "is_primary_decision_contrast": bool(is_primary),
        "candidate_method": candidate_method,
        "comparator_method": comparator_method,
        "n_participants_expected": n_expected,
        "n_participants_valid_paired": n_valid,
        "is_full_cohort_complete": is_full,
        "verdict": verdict,
        "full_cohort_inference": full_cohort_summary,
        "available_case_inference": avail_stats if not is_full else None,
        "per_participant_paired_differences": paired_rows,
    }


def _evaluate_one_participant(
    sid: int,
    ordered_paths: list[Path],
    protocol: dict[str, Any],
    verified_ckpts: dict[int, dict[str, Any]],
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run calibration, 4-method primary scoring, and matched controls for one target participant."""
    cal_cfg = protocol["endpoint_calibration_and_runtime_policy"]["calibration_and_scoring"]
    seeds = [int(s) for s in cal_cfg["seeds"]]
    adapt_u = int(cal_cfg["adapt_updates"])
    adapt_bs = int(cal_cfg["adapt_batch_size"])
    adapt_lr = float(cal_cfg["adapt_lr"])
    adapt_wd = float(cal_cfg["adapt_weight_decay"])

    arch_small = protocol["pretrained_selection_rule"]["selected_architecture"]
    arch_wide = protocol["comparator_selection_rule"]["primary_comparator"]["architecture"]
    cand_method = str(protocol["pretrained_selection_rule"]["selected_method_key"])
    cand_scale = str(protocol["pretrained_selection_rule"]["selected_source_scale"])
    wide_method = str(protocol["comparator_selection_rule"]["primary_comparator"]["method_key"])
    small_scr_method = "scratch_small_8_16"
    cls_method = "classical_riemannian_lda"

    extracted = [
        extract_v2_ud_trial_decisions_detailed(p, window_s=2.0, end_time_ms=3999.0, require_feedback=True)
        for p in ordered_paths
    ]

    skipped_earlier: list[dict[str, Any]] = []
    cal_idx: int | None = None
    for idx, ext in enumerate(extracted):
        reason = _calibration_unscorable_reason(ext["y"])
        if reason is None:
            cal_idx = idx
            break
        skipped_earlier.append({
            "session_key": ext["session_key"],
            "session_id": ext["session_id"],
            "reason": reason,
            "imagery_total": ext["imagery_total"],
            "relaxation_total": ext["relaxation_total"],
            "eligible_imagery": ext["eligible_imagery"],
            "eligible_relaxation": ext["eligible_relaxation"],
            "excluded_early_imagery": ext["excluded_early_imagery"],
            "excluded_early_relaxation": ext["excluded_early_relaxation"],
            "excluded_artifact_imagery": ext["excluded_artifact_imagery"],
            "excluded_artifact_relaxation": ext["excluded_artifact_relaxation"],
        })

    session_denominator_rows: list[dict[str, Any]] = []
    detailed_session_rows: list[dict[str, Any]] = []
    trial_rows: list[dict[str, Any]] = []

    for sk in skipped_earlier:
        sk_ext = next(e for e in extracted if e["session_key"] == sk["session_key"])
        session_denominator_rows.append({
            "subject_id": sid,
            "session_key": sk_ext["session_key"],
            "session_id": sk_ext["session_id"],
            "role": "skipped_pre_calibration",
            "scorable": False,
            "reason": sk["reason"],
            "imagery_total": sk_ext["imagery_total"],
            "relaxation_total": sk_ext["relaxation_total"],
            "eligible_imagery": sk_ext["eligible_imagery"],
            "eligible_relaxation": sk_ext["eligible_relaxation"],
            "excluded_early_imagery": sk_ext["excluded_early_imagery"],
            "excluded_early_relaxation": sk_ext["excluded_early_relaxation"],
            "excluded_artifact_imagery": sk_ext["excluded_artifact_imagery"],
            "excluded_artifact_relaxation": sk_ext["excluded_artifact_relaxation"],
        })
        _append_trial_rows(
            trial_rows, sid, "none", sk_ext["session_key"], "skipped_pre_calibration",
            "calibration_scan", None, None, "primary_3999ms_2s", "primary_cued",
            2.0, 3999.0, sk_ext["trial_audit"], None,
        )

    # Participant lacks any dual-class calibration session OR has no later sessions after calibration
    if cal_idx is None or cal_idx >= len(extracted) - 1:
        unscorable_p_reason = (
            "no_dual_class_calibration_session"
            if cal_idx is None
            else "no_evaluation_sessions_after_calibration"
        )
        cal_key_val = extracted[cal_idx]["session_key"] if cal_idx is not None else None
        if cal_idx is not None:
            cal_ext = extracted[cal_idx]
            session_denominator_rows.append({
                "subject_id": sid,
                "session_key": cal_ext["session_key"],
                "session_id": cal_ext["session_id"],
                "role": "calibration",
                "scorable": False,
                "reason": "calibration_only_no_later_sessions",
                "imagery_total": cal_ext["imagery_total"],
                "relaxation_total": cal_ext["relaxation_total"],
                "eligible_imagery": cal_ext["eligible_imagery"],
                "eligible_relaxation": cal_ext["eligible_relaxation"],
                "excluded_early_imagery": cal_ext["excluded_early_imagery"],
                "excluded_early_relaxation": cal_ext["excluded_early_relaxation"],
                "excluded_artifact_imagery": cal_ext["excluded_artifact_imagery"],
                "excluded_artifact_relaxation": cal_ext["excluded_artifact_relaxation"],
            })
            _append_trial_rows(
                trial_rows, sid, cal_ext["session_key"], None, "calibration",
                "calibration_cohort", None, None, "primary_3999ms_2s", "primary_cued",
                2.0, 3999.0, cal_ext["trial_audit"], None,
            )

        # Record placeholder unscorable rows for all 4 methods so participant stays in every reaggregated group
        placeholder_eval_key = cal_key_val or extracted[-1]["session_key"]
        for m_name, sc_val, sd_list in (
            (cls_method, None, [None]),
            (wide_method, None, seeds),
            (small_scr_method, None, seeds),
            (cand_method, cand_scale, seeds),
        ):
            for sd_val in sd_list:
                detailed_session_rows.append({
                    "subject_id": sid,
                    "calibration_session": cal_key_val,
                    "eval_session": placeholder_eval_key,
                    "method": m_name,
                    "source_scale": sc_val,
                    "seed": sd_val,
                    "endpoint": "primary_3999ms_2s",
                    "diagnostic_regime": "primary_cued",
                    "n_eligible_imagery": 0,
                    "n_eligible_relaxation": 0,
                    "auc_full_precision": None,
                    "auc_legacy_rounded": None,
                    "unscorable_reason": unscorable_p_reason,
                })

        return (
            {
                "subject_id": sid,
                "status": "unscorable",
                "unscorable_reason": unscorable_p_reason,
                "calibration_session": cal_key_val,
                "skipped_earlier_sessions": skipped_earlier,
                "n_sessions_manifest": len(ordered_paths),
                "n_eval_sessions_total": 0,
                "n_eval_sessions_scored": 0,
                "single_class_or_empty_eval_sessions": [],
                "session_denominator_rows": session_denominator_rows,
                "detailed_session_rows": detailed_session_rows,
                "common_1s_participant": None,
                "common_1s_sessions": [],
                "visible_cue_neural_status": None,
            },
            trial_rows,
        )

    cal_ext = extracted[cal_idx]
    cal_key = cal_ext["session_key"]
    later_exts = extracted[cal_idx + 1 :]

    session_denominator_rows.append({
        "subject_id": sid,
        "session_key": cal_key,
        "session_id": cal_ext["session_id"],
        "role": "calibration",
        "scorable": True,
        "reason": None,
        "imagery_total": cal_ext["imagery_total"],
        "relaxation_total": cal_ext["relaxation_total"],
        "eligible_imagery": cal_ext["eligible_imagery"],
        "eligible_relaxation": cal_ext["eligible_relaxation"],
        "excluded_early_imagery": cal_ext["excluded_early_imagery"],
        "excluded_early_relaxation": cal_ext["excluded_early_relaxation"],
        "excluded_artifact_imagery": cal_ext["excluded_artifact_imagery"],
        "excluded_artifact_relaxation": cal_ext["excluded_artifact_relaxation"],
    })
    _append_trial_rows(
        trial_rows, sid, cal_key, None, "calibration", "calibration_cohort", None, None,
        "primary_3999ms_2s", "primary_cued", 2.0, 3999.0, cal_ext["trial_audit"], None,
    )

    # Fit Euclidean Alignment strictly on calibration session once; apply unchanged to later sessions
    cal_mat = fit_alignment(cal_ext["X"])
    X_cal_ea = apply_alignment(cal_ext["X"], cal_mat)
    y_cal = cal_ext["y"]
    eval_ea_pairs = [(ext["session_key"], apply_alignment(ext["X"], cal_mat), ext["y"]) for ext in later_exts]

    # Assert identical trial_ids and labels across classical and aligned neural inputs
    for ext, (ekey, x_ea, y_ea) in zip(later_exts, eval_ea_pairs):
        if ext["session_key"] != ekey or len(ext["X"]) != len(x_ea) or not np.array_equal(ext["y"], y_ea):
            raise RuntimeError(f"Trial alignment/label mismatch on {ekey}")

    # 1. Classical Riemannian + Shrinkage LDA
    cls_details = _eval_classical_detailed(cal_ext["X"], y_cal, later_exts)
    single_class_sessions: list[dict[str, Any]] = []
    for ext, d in zip(later_exts, cls_details):
        is_scorable = d["auc_full_precision"] is not None
        if not is_scorable:
            single_class_sessions.append({
                "session_key": ext["session_key"],
                "reason": d["unscorable_reason"],
            })
        session_denominator_rows.append({
            "subject_id": sid,
            "session_key": ext["session_key"],
            "session_id": ext["session_id"],
            "role": "eval",
            "scorable": is_scorable,
            "reason": d["unscorable_reason"],
            "imagery_total": ext["imagery_total"],
            "relaxation_total": ext["relaxation_total"],
            "eligible_imagery": ext["eligible_imagery"],
            "eligible_relaxation": ext["eligible_relaxation"],
            "excluded_early_imagery": ext["excluded_early_imagery"],
            "excluded_early_relaxation": ext["excluded_early_relaxation"],
            "excluded_artifact_imagery": ext["excluded_artifact_imagery"],
            "excluded_artifact_relaxation": ext["excluded_artifact_relaxation"],
        })
        detailed_session_rows.append({
            "subject_id": sid,
            "calibration_session": cal_key,
            "eval_session": ext["session_key"],
            "method": cls_method,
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
        _append_trial_rows(
            trial_rows, sid, cal_key, ext["session_key"], "eval", cls_method,
            None, None, "primary_3999ms_2s", "primary_cued", 2.0, 3999.0, ext["trial_audit"], d["probs"],
        )

    # 2. Neural methods: Primary comparator (scratch_wide_32_64), Secondary (scratch_small_8_16), Selected (A_small_20k_pretrained)
    neural_specs = [
        (wide_method, None, arch_wide, {sd: None for sd in seeds}),
        (small_scr_method, None, arch_small, {sd: None for sd in seeds}),
        (cand_method, cand_scale, arch_small, {sd: Path(verified_ckpts[sd]["path"]) for sd in seeds}),
    ]
    for m_name, sc_val, arch_cfg, ckpt_by_seed in neural_specs:
        for sd in seeds:
            sd_det = _adapt_and_eval_neural_detailed(
                X_cal_ea,
                y_cal,
                eval_ea_pairs,
                200,
                sd,
                device,
                adapt_u,
                adapt_bs,
                adapt_lr,
                adapt_wd,
                arch_cfg,
                ckpt_by_seed[sd],
            )
            for ext, d in zip(later_exts, sd_det):
                if len(d["probs"]) != len(ext["trial_idx"]):
                    raise RuntimeError(f"Trial ID count mismatch for {m_name} seed {sd} on {ext['session_key']}")
                detailed_session_rows.append({
                    "subject_id": sid,
                    "calibration_session": cal_key,
                    "eval_session": ext["session_key"],
                    "method": m_name,
                    "source_scale": sc_val,
                    "seed": sd,
                    "endpoint": "primary_3999ms_2s",
                    "diagnostic_regime": "primary_cued",
                    "n_eligible_imagery": ext["eligible_imagery"],
                    "n_eligible_relaxation": ext["eligible_relaxation"],
                    "auc_full_precision": d["auc_full_precision"],
                    "auc_legacy_rounded": d["auc_legacy_rounded"],
                    "unscorable_reason": d["unscorable_reason"],
                })
                _append_trial_rows(
                    trial_rows, sid, cal_key, ext["session_key"], "eval", m_name,
                    sc_val, sd, "primary_3999ms_2s", "primary_cued", 2.0, 3999.0, ext["trial_audit"], d["probs"],
                )

    # Secondary matched controls & diagnostics (strictly separated from primary_cued)
    sec_cfg = protocol["endpoint_calibration_and_runtime_policy"]["secondary_diagnostics_and_controls"]
    eligible_id_sets = [set(ext["trial_idx"].tolist()) for ext in extracted]
    full_1s_exts: list[dict[str, Any]] | None = None
    vis_cue_exts: list[dict[str, Any]] | None = None
    ctrl_entry: dict[str, Any] = {"subject_id": sid}

    if sec_cfg.get("include_classical_controls_and_full_1s", True):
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
                ctrl_entry[cname] = float(np.mean(c_aucs)) if c_aucs else None

            regime_c = "classical_sensitivity" if cname == "sens_2999ms_1s" else "classical_control"
            _append_trial_rows(
                trial_rows, sid, cal_key, None, "calibration", "calibration_cohort", None, None,
                cname, regime_c, w_s, t_end_ms, c_cal["trial_audit"], None,
            )
            for c_ext, d in zip(c_later, c_det):
                detailed_session_rows.append({
                    "subject_id": sid,
                    "calibration_session": cal_key,
                    "eval_session": c_ext["session_key"],
                    "method": cls_method,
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
                _append_trial_rows(
                    trial_rows, sid, cal_key, c_ext["session_key"], "eval", cls_method,
                    None, None, cname, regime_c, w_s, t_end_ms, c_ext["trial_audit"], d["probs"],
                )

    common_1s_part: dict[str, Any] | None = None
    common_1s_sess_rows: list[dict[str, Any]] = []
    if sec_cfg.get("include_common_id_1s_vs_2s_classical", True) and full_1s_exts is not None:
        common_id_sets = [
            eligible_id_sets[idx] & set(full_1s_exts[idx]["trial_idx"].tolist())
            for idx in range(len(ordered_paths))
        ]
        cid_1s_exts = [
            extract_v2_ud_trial_decisions_detailed(
                p, window_s=1.0, end_time_ms=2999.0, require_feedback=True, allowed_trial_indices=common_id_sets[idx]
            )
            for idx, p in enumerate(ordered_paths)
        ]
        cid_2s_exts = [
            extract_v2_ud_trial_decisions_detailed(
                p, window_s=2.0, end_time_ms=3999.0, require_feedback=True, allowed_trial_indices=common_id_sets[idx]
            )
            for idx, p in enumerate(ordered_paths)
        ]
        cid_1s_cal, cid_2s_cal = cid_1s_exts[cal_idx], cid_2s_exts[cal_idx]
        cid_1s_later, cid_2s_later = cid_1s_exts[cal_idx + 1 :], cid_2s_exts[cal_idx + 1 :]
        cid_cal_reason = _calibration_unscorable_reason(cid_1s_cal["y"])
        if cid_cal_reason is None:
            cid_1s_det = _eval_classical_detailed(cid_1s_cal["X"], cid_1s_cal["y"], cid_1s_later)
            cid_2s_det = _eval_classical_detailed(cid_2s_cal["X"], cid_2s_cal["y"], cid_2s_later)
        else:
            cid_1s_det = [
                {"session_key": e["session_key"], "probs": None, "auc_full_precision": None, "auc_legacy_rounded": None, "unscorable_reason": cid_cal_reason}
                for e in cid_1s_later
            ]
            cid_2s_det = [
                {"session_key": e["session_key"], "probs": None, "auc_full_precision": None, "auc_legacy_rounded": None, "unscorable_reason": cid_cal_reason}
                for e in cid_2s_later
            ]

        matched_pairs = [
            (d1["auc_full_precision"], d2["auc_full_precision"])
            for d1, d2 in zip(cid_1s_det, cid_2s_det)
            if d1["auc_full_precision"] is not None and d2["auc_full_precision"] is not None
        ]
        c1_vals = [d["auc_full_precision"] for d in cid_1s_det if d["auc_full_precision"] is not None]
        c2_vals = [d["auc_full_precision"] for d in cid_2s_det if d["auc_full_precision"] is not None]
        common_1s_part = {
            "subject_id": sid,
            "status": "scored" if (c1_vals or c2_vals) else "unscorable",
            "unscorable_reason": cid_cal_reason,
            "common_id_1s_mean_auc": float(np.mean(c1_vals)) if c1_vals else None,
            "common_id_2s_mean_auc": float(np.mean(c2_vals)) if c2_vals else None,
            "full_eligible_1s_mean_auc": ctrl_entry.get("sens_2999ms_1s"),
            "n_matched_sessions": len(matched_pairs),
            "matched_1s_mean_auc": float(np.mean([p[0] for p in matched_pairs])) if matched_pairs else None,
            "matched_2s_mean_auc": float(np.mean([p[1] for p in matched_pairs])) if matched_pairs else None,
        }
        for ep_name, c_cal_obj, c_later_list, d_list, win_s, end_ms in (
            ("sens_2999ms_1s_common_id", cid_1s_cal, cid_1s_later, cid_1s_det, 1.0, 2999.0),
            ("common_id_3999ms_2s", cid_2s_cal, cid_2s_later, cid_2s_det, 2.0, 3999.0),
        ):
            _append_trial_rows(
                trial_rows, sid, cal_key, None, "calibration", "calibration_cohort",
                None, None, ep_name, "classical_sensitivity_common_id", win_s, end_ms, c_cal_obj["trial_audit"], None,
            )
            for c_ext, d_obj in zip(c_later_list, d_list):
                detailed_session_rows.append({
                    "subject_id": sid,
                    "calibration_session": cal_key,
                    "eval_session": c_ext["session_key"],
                    "method": cls_method,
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
                _append_trial_rows(
                    trial_rows, sid, cal_key, c_ext["session_key"], "eval", cls_method,
                    None, None, ep_name, "classical_sensitivity_common_id", win_s, end_ms, c_ext["trial_audit"], d_obj["probs"],
                )
        for c1_ext, d1, d2 in zip(cid_1s_later, cid_1s_det, cid_2s_det):
            common_1s_sess_rows.append({
                "subject_id": sid,
                "session_key": c1_ext["session_key"],
                "common_id_mi": c1_ext["eligible_imagery"],
                "common_id_relax": c1_ext["eligible_relaxation"],
                "common_id_1s_auc": d1["auc_full_precision"],
                "common_id_2s_auc": d2["auc_full_precision"],
            })

    vis_status: dict[str, Any] | None = None
    if sec_cfg.get("include_visible_cue_neural_separately_calibrated", True) and vis_cue_exts is not None:
        v_cal = vis_cue_exts[cal_idx]
        v_later = vis_cue_exts[cal_idx + 1 :]
        v_cal_reason = _calibration_unscorable_reason(v_cal["y"])
        vis_status = {
            "subject_id": sid,
            "calibration_session": cal_key,
            "status": "scored" if v_cal_reason is None else "unscorable",
            "unscorable_reason": v_cal_reason,
            "n_cal_mi": v_cal["eligible_imagery"],
            "n_cal_relax": v_cal["eligible_relaxation"],
        }
        _append_trial_rows(
            trial_rows, sid, cal_key, None, "calibration", "calibration_cohort", None, None,
            "visible_cue_p1999ms_2s", "separately_calibrated_neural_diagnostic", 2.0, 1999.0, v_cal["trial_audit"], None,
        )
        if v_cal_reason is None:
            v_mat = fit_alignment(v_cal["X"])
            X_v_cal_ea = apply_alignment(v_cal["X"], v_mat)
            y_v_cal = v_cal["y"]
            v_eval_ea = [(ext["session_key"], apply_alignment(ext["X"], v_mat), ext["y"]) for ext in v_later]
        else:
            X_v_cal_ea = y_v_cal = v_eval_ea = None

        for m_name, sc_val, arch_cfg, ckpt_by_seed in neural_specs:
            for sd in seeds:
                if v_cal_reason is None:
                    v_det = _adapt_and_eval_neural_detailed(
                        X_v_cal_ea, y_v_cal, v_eval_ea, 200, sd, device,
                        adapt_u, adapt_bs, adapt_lr, adapt_wd, arch_cfg, ckpt_by_seed[sd],
                    )
                else:
                    v_det = [
                        {"session_key": e["session_key"], "probs": None, "auc_full_precision": None, "auc_legacy_rounded": None, "unscorable_reason": v_cal_reason}
                        for e in v_later
                    ]
                for v_ext, d in zip(v_later, v_det):
                    detailed_session_rows.append({
                        "subject_id": sid,
                        "calibration_session": cal_key,
                        "eval_session": v_ext["session_key"],
                        "method": m_name,
                        "source_scale": sc_val,
                        "seed": sd,
                        "endpoint": "visible_cue_p1999ms_2s",
                        "diagnostic_regime": "separately_calibrated_neural_diagnostic",
                        "n_eligible_imagery": v_ext["eligible_imagery"],
                        "n_eligible_relaxation": v_ext["eligible_relaxation"],
                        "auc_full_precision": d["auc_full_precision"],
                        "auc_legacy_rounded": d["auc_legacy_rounded"],
                        "unscorable_reason": d["unscorable_reason"],
                    })
                    _append_trial_rows(
                        trial_rows, sid, cal_key, v_ext["session_key"], "eval", m_name, sc_val, sd,
                        "visible_cue_p1999ms_2s", "separately_calibrated_neural_diagnostic", 2.0, 1999.0,
                        v_ext["trial_audit"], d["probs"],
                    )

    n_scored_eval = sum(1 for d in cls_details if d["auc_full_precision"] is not None)
    p_status = "scored" if n_scored_eval > 0 else "unscorable"
    p_reason = None if n_scored_eval > 0 else "all_later_evaluation_sessions_unscorable"

    return (
        {
            "subject_id": sid,
            "status": p_status,
            "unscorable_reason": p_reason,
            "calibration_session": cal_key,
            "calibration_minutes_approx": cal_ext["session_unique_minutes_approx"],
            "calibration_eligible_imagery": cal_ext["eligible_imagery"],
            "calibration_eligible_relaxation": cal_ext["eligible_relaxation"],
            "calibration_early_excluded_imagery": cal_ext["excluded_early_imagery"],
            "calibration_early_excluded_relaxation": cal_ext["excluded_early_relaxation"],
            "calibration_artifact_excluded_imagery": cal_ext["excluded_artifact_imagery"],
            "calibration_artifact_excluded_relaxation": cal_ext["excluded_artifact_relaxation"],
            "skipped_earlier_sessions": skipped_earlier,
            "n_sessions_manifest": len(ordered_paths),
            "n_eval_sessions_total": len(later_exts),
            "n_eval_sessions_scored": n_scored_eval,
            "single_class_or_empty_eval_sessions": single_class_sessions,
            "classical_controls": ctrl_entry,
            "session_denominator_rows": session_denominator_rows,
            "detailed_session_rows": detailed_session_rows,
            "common_1s_participant": common_1s_part,
            "common_1s_sessions": common_1s_sess_rows,
            "visible_cue_neural_status": vis_status,
        },
        trial_rows,
    )


def _write_confirmation_summary_md(
    out_dir: Path,
    cohort_mode: str,
    target_subjects: list[int],
    part_records: list[dict[str, Any]],
    primary_aucs_by_method: dict[str, dict[int, float | None]],
    inference_payload: dict[str, Any],
    reagg: dict[str, Any],
) -> None:
    prim = inference_payload["primary_contrast"]
    fc = prim["full_cohort_inference"] or prim["available_case_inference"]
    lines = [
        f"# Phase 2 Confirmation Summary (`cohort_mode={cohort_mode}`)",
        "",
        f"- **Cohort completeness:** `{prim['n_participants_valid_paired']}/{prim['n_participants_expected']}` (`is_full_cohort_complete={prim['is_full_cohort_complete']}`)",
        f"- **Primary decision contrast (`{prim['candidate_method']} - {prim['comparator_method']}`):** verdict = **`{prim['verdict']}`**",
    ]
    if fc is not None:
        lines.append(
            f"- **Paired difference (`20,000` bootstrap replicates, seed `20261130`):** "
            f"mean `{fc['mean_paired_diff']:+.6f}`, 95% percentile CI `[ {fc['ci_95_low']:+.6f}, {fc['ci_95_high']:+.6f} ]` "
            f"(`{fc['n_positive']}/{fc['n_participants_scored']} > 0`)"
        )

    lines.extend([
        "",
        "## 1. Per-Participant Primary `+3999 ms (2.0 s)` Results (All Expected Participants)",
        "",
        "| Participant | Status | Calib Sess (`MI/Relax`, Skipped) | Scored Eval Sess | `A_small_20k` | `scratch_wide_32_64` | Primary Diff (`A - Wide`) | `scratch_small_8_16` | `classical_lda` |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    rec_by_sid = {int(r["subject_id"]): r for r in part_records}
    diff_by_sid = {
        int(r["subject_id"]): r["paired_diff"] for r in prim["per_participant_paired_differences"]
    }
    for sid in target_subjects:
        r = rec_by_sid[sid]
        cal_lbl = (
            f"`{r['calibration_session']}` ({r.get('calibration_eligible_imagery', 0)}/{r.get('calibration_eligible_relaxation', 0)}, skip={len(r['skipped_earlier_sessions'])})"
            if r.get("calibration_session")
            else f"`none` (skip={len(r['skipped_earlier_sessions'])})"
        )
        a_val = primary_aucs_by_method.get("A_small_20k_pretrained", {}).get(sid)
        w_val = primary_aucs_by_method.get("scratch_wide_32_64", {}).get(sid)
        s_val = primary_aucs_by_method.get("scratch_small_8_16", {}).get(sid)
        c_val = primary_aucs_by_method.get("classical_riemannian_lda", {}).get(sid)
        d_val = diff_by_sid.get(sid)
        d_str = "n/a" if d_val is None else f"{float(d_val):+.6f}"
        lines.append(
            f"| `S{sid}` | `{r['status']}` | {cal_lbl} | {r['n_eval_sessions_scored']}/{r['n_eval_sessions_total']} | "
            f"{_fmt_auc(a_val, 6)} | {_fmt_auc(w_val, 6)} | {d_str} | {_fmt_auc(s_val, 6)} | {_fmt_auc(c_val, 6)} |"
        )

    lines.extend([
        "",
        "## 2. Secondary Prespecified Descriptive Contrasts",
        "",
        "| Contrast | Valid Paired | Mean Diff | 95% Bootstrap CI | `# > 0` | Role |",
        "|---|---:|---:|---|---:|---|",
    ])
    for sc in inference_payload["secondary_descriptive_contrasts"]:
        st = sc["full_cohort_inference"] or sc["available_case_inference"]
        if st is not None:
            ci_s = f"`[{st['ci_95_low']:+.6f}, {st['ci_95_high']:+.6f}]`"
            m_s = f"`{st['mean_paired_diff']:+.6f}`"
            pos_s = f"{st['n_positive']}/{st['n_participants_scored']}"
        else:
            ci_s, m_s, pos_s = "n/a", "n/a", "0/0"
        lines.append(
            f"| `{sc['contrast_name']}` | {sc['n_participants_valid_paired']}/{sc['n_participants_expected']} | "
            f"{m_s} | {ci_s} | {pos_s} | `{sc['role']}` |"
        )

    lines.extend([
        "",
        "## 3. Reaggregated Endpoint & Control Means (Equal Participant Weights)",
        "",
        "| Endpoint | Regime | Method | Scored Subj | Full-Precision Mean AUC |",
        "|---|---|---|---:|---:|",
    ])
    for g in reagg["groups"]:
        lines.append(
            f"| `{g['endpoint']}` | `{g['diagnostic_regime']}` | `{g['method']}` | "
            f"{g['n_participants_scored']}/{g['n_participants_total']} | {_fmt_auc(g['cohort_mean_auc_full_precision'], 6)} |"
        )

    lines.extend(["", "## 4. Mandatory Scope Disclosures", ""])
    for note in inference_payload["mandatory_scope_disclosures"]:
        lines.append(f"- {note}")
    (out_dir / "confirmation_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def execute_confirmation(
    protocol_path: Path,
    freeze_path: Path | None,
    shard_dir: Path,
    out_dir: Path,
    cohort_mode: str = "reserved_test",
    confirm_unblind: bool = False,
    device_name: str = "auto",
    repo_root: Path = REPO_ROOT,
    split_override_path: Path | None = None,
    manifest_override_path: Path | None = None,
    ckpt_override_map: dict[int, Path] | None = None,
    subjects_subset: list[int] | None = None,
) -> dict[str, Any]:
    """Run confirmation evaluation with fail-closed provenance, immutable resume, and paired bootstrap."""
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    verify_protocol_self_consistency(protocol)

    if cohort_mode == "reserved_test":
        if not confirm_unblind:
            raise PermissionError(
                "Refusing to evaluate reserved_test cohort without --confirm-unblind (Task 008 post-freeze only)."
            )
        if freeze_path is None:
            raise ValueError("Production reserved_test confirmation requires --freeze-manifest.")
        freeze_doc = verify_freeze_manifest(freeze_path, protocol_path, repo_root=repo_root, enforce_code_hashes=True)
        freeze_sha = sha256_file(freeze_path)
    else:
        freeze_doc = (
            verify_freeze_manifest(freeze_path, protocol_path, repo_root=repo_root, enforce_code_hashes=False)
            if freeze_path is not None
            else None
        )
        freeze_sha = sha256_file(freeze_path) if freeze_path is not None else None

    split_path = split_override_path or (repo_root / protocol["reserved_cohort_and_manifests"]["split_config_path"])
    man_path = manifest_override_path or (repo_root / protocol["reserved_cohort_and_manifests"]["figshare_manifest_path"])
    split_cfg = json.loads(split_path.read_text(encoding="utf-8"))
    manifest = json.loads(man_path.read_text(encoding="utf-8"))

    target_subjects, sess_by_sub = verify_split_and_manifest_invariants(
        protocol, split_cfg, manifest, cohort_mode=cohort_mode
    )
    if subjects_subset is not None:
        if cohort_mode == "reserved_test":
            raise PermissionError("Cannot subset subjects in production reserved_test confirmation.")
        sub_set = {int(s) for s in subjects_subset}
        if not sub_set.issubset(set(target_subjects)):
            raise ValueError(f"Requested subset {sorted(sub_set)} outside allowed {target_subjects}")
        target_subjects = sorted(sub_set)
        sess_by_sub = {sid: sess_by_sub[sid] for sid in target_subjects}

    dev_subs = {int(s) for s in split_cfg["dev_subjects"]}
    test_subs = {int(s) for s in split_cfg["test_subjects"]}
    src_subs = {int(s) for sc in split_cfg.get("source_scales", {}).values() for s in sc}
    forbidden_subs = (src_subs | dev_subs) if cohort_mode in ("reserved_test", "fixture_test") else (src_subs | test_subs)

    verified_ckpts = verify_selected_checkpoints(
        protocol, repo_root=repo_root, ckpt_override_map=ckpt_override_map
    )
    expected_channels = list(protocol["endpoint_calibration_and_runtime_policy"]["preprocessing"]["channels"])
    shard_hashes = validate_and_hash_target_shards(
        sess_by_sub=sess_by_sub,
        shard_dir=shard_dir,
        expected_channels=expected_channels,
        allowed_subjects=set(target_subjects),
        forbidden_subjects=forbidden_subs,
    )

    base_cfg = json.loads((repo_root / protocol["pretrained_selection_rule"]["selected_config_path"]).read_text(encoding="utf-8"))
    profile = detect_compute_profile(device_name, None, base_cfg)
    device = profile["device"]

    out_dir.mkdir(parents=True, exist_ok=True)
    prog_dir = out_dir / "per_participant_progress"
    prog_dir.mkdir(parents=True, exist_ok=True)
    _cleanup_partial_files(out_dir)
    _cleanup_partial_files(prog_dir)

    cal_cfg = protocol["endpoint_calibration_and_runtime_policy"]["calibration_and_scoring"]
    prim_spec = protocol["primary_inference_and_decision"]["primary_contrast"]
    run_signature = {
        "schema_version": SCHEMA_RUN_SIG,
        "cohort_mode": cohort_mode,
        "protocol_norm_lf_sha256": norm_lf_sha256(protocol_path),
        "freeze_manifest_sha256": freeze_sha,
        "split_sha256": sha256_file(split_path),
        "manifest_norm_lf_sha256": norm_lf_sha256(man_path),
        "target_subjects": target_subjects,
        "checkpoints_sha256": {str(sd): verified_ckpts[sd]["sha256"] for sd in sorted(verified_ckpts)},
        "target_shards_sha256": {k: v["sha256"] for k, v in sorted(shard_hashes.items())},
        "device_type": device.type,
        "adaptation_policy": {
            "seeds": cal_cfg["seeds"],
            "adapt_updates": cal_cfg["adapt_updates"],
            "adapt_batch_size": cal_cfg["adapt_batch_size"],
            "adapt_lr": cal_cfg["adapt_lr"],
            "adapt_weight_decay": cal_cfg["adapt_weight_decay"],
            "precision": "float32_no_autocast",
        },
        "bootstrap_policy": {
            "replicates": int(prim_spec["bootstrap_replicates"]),
            "seed": int(prim_spec["bootstrap_seed"]),
        },
    }

    sig_path = out_dir / "confirmation_run_signature.json"
    if sig_path.is_file():
        existing_sig = json.loads(sig_path.read_text(encoding="utf-8"))
        if existing_sig != run_signature:
            raise ValueError(
                "Refusing to resume confirmation in existing out_dir due to immutable signature mismatch."
            )
    else:
        atomic_write_json(sig_path, run_signature)

    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    part_records: list[dict[str, Any]] = []
    all_trial_rows: list[dict[str, Any]] = []
    all_detailed_session_rows: list[dict[str, Any]] = []
    all_denominator_rows: list[dict[str, Any]] = []
    common_1s_participants: list[dict[str, Any]] = []
    common_1s_sessions: list[dict[str, Any]] = []
    vis_neural_statuses: list[dict[str, Any]] = []

    for idx_p, sid in enumerate(target_subjects, start=1):
        p_json = prog_dir / f"S{sid}.json"
        p_gz = prog_dir / f"S{sid}_trials.jsonl.gz"
        p_sha_file = prog_dir / f"S{sid}.sha256"

        loaded_cached = False
        if p_json.is_file() and p_gz.is_file() and p_sha_file.is_file():
            rec_shas = json.loads(p_sha_file.read_text(encoding="utf-8"))
            if sha256_file(p_json) == rec_shas.get("json_sha256") and sha256_file(p_gz) == rec_shas.get("trials_gz_sha256"):
                p_rec = json.loads(p_json.read_text(encoding="utf-8"))
                p_trials: list[dict[str, Any]] = []
                with gzip.open(p_gz, "rt", encoding="utf-8") as gz:
                    for line in gz:
                        if line.strip():
                            p_trials.append(json.loads(line))
                loaded_cached = True
                print(f"[{idx_p}/{len(target_subjects)}] Resumed verified participant S{sid}", flush=True)
            else:
                p_json.unlink(missing_ok=True)
                p_gz.unlink(missing_ok=True)
                p_sha_file.unlink(missing_ok=True)

        if not loaded_cached:
            ordered_paths = [shard_dir / f"{r['session_key']}.npz" for r in sess_by_sub[sid]]
            p_rec, p_trials = _evaluate_one_participant(
                sid=sid,
                ordered_paths=ordered_paths,
                protocol=protocol,
                verified_ckpts=verified_ckpts,
                device=device,
            )
            t_sha = write_deterministic_jsonl_gz(p_gz, p_trials)
            j_sha = atomic_write_json(p_json, p_rec)
            atomic_write_json(p_sha_file, {"json_sha256": j_sha, "trials_gz_sha256": t_sha})
            print(
                f"[{idx_p}/{len(target_subjects)}] Evaluated S{sid} ({p_rec['status']}, "
                f"scored={p_rec['n_eval_sessions_scored']}/{p_rec['n_eval_sessions_total']})",
                flush=True,
            )

        part_records.append(p_rec)
        all_trial_rows.extend(p_trials)
        all_detailed_session_rows.extend(p_rec["detailed_session_rows"])
        all_denominator_rows.extend(p_rec["session_denominator_rows"])
        if p_rec.get("common_1s_participant") is not None:
            common_1s_participants.append(p_rec["common_1s_participant"])
        common_1s_sessions.extend(p_rec.get("common_1s_sessions", []))
        if p_rec.get("visible_cue_neural_status") is not None:
            vis_neural_statuses.append(p_rec["visible_cue_neural_status"])

    expected_sess_total = sum(len(sess_by_sub[sid]) for sid in target_subjects)
    if len(all_denominator_rows) != expected_sess_total:
        raise RuntimeError(
            f"Session denominator row count {len(all_denominator_rows)} != expected {expected_sess_total}"
        )

    reagg = reaggregate_session_seed_metrics(all_detailed_session_rows)
    primary_aucs_by_method: dict[str, dict[int, float | None]] = {}
    for g in reagg["groups"]:
        if g["endpoint"] == "primary_3999ms_2s" and g["diagnostic_regime"] == "primary_cued":
            m_key = str(g["method"])
            primary_aucs_by_method[m_key] = {
                int(p["subject_id"]): p["mean_auc_full_precision"] for p in g["participants"]
            }

    n_rep = int(prim_spec["bootstrap_replicates"])
    b_seed = int(prim_spec["bootstrap_seed"])
    primary_contrast_res = compute_paired_bootstrap_contrast(
        subject_ids=target_subjects,
        cand_by_sub=primary_aucs_by_method.get(prim_spec["candidate_method"], {}),
        comp_by_sub=primary_aucs_by_method.get(prim_spec["comparator_method"], {}),
        contrast_name=str(prim_spec["name"]),
        candidate_method=str(prim_spec["candidate_method"]),
        comparator_method=str(prim_spec["comparator_method"]),
        n_replicates=n_rep,
        bootstrap_seed=b_seed,
        is_primary=True,
    )

    secondary_contrast_results: list[dict[str, Any]] = []
    for sc in protocol["primary_inference_and_decision"]["secondary_descriptive_contrasts"]:
        sc_res = compute_paired_bootstrap_contrast(
            subject_ids=target_subjects,
            cand_by_sub=primary_aucs_by_method.get(sc["candidate_method"], {}),
            comp_by_sub=primary_aucs_by_method.get(sc["comparator_method"], {}),
            contrast_name=str(sc["name"]),
            candidate_method=str(sc["candidate_method"]),
            comparator_method=str(sc["comparator_method"]),
            n_replicates=n_rep,
            bootstrap_seed=b_seed,
            is_primary=False,
        )
        sc_res["role"] = str(sc["role"])
        secondary_contrast_results.append(sc_res)

    ckpt_map_for_compat = {
        str(protocol["pretrained_selection_rule"]["selected_source_scale"]): {
            sd: Path(verified_ckpts[sd]["path"]) for sd in sorted(verified_ckpts)
        }
    }
    compat_1s = inspect_1s_precue_neural_compatibility(
        ckpt_map_for_compat,
        protocol["pretrained_selection_rule"]["selected_architecture"],
        srate_hz=100,
        target_window_s=1.0,
    )

    controls_payload = {
        "schema_version": SCHEMA_CONTROLS,
        "precue_1s_neural_compatibility": compat_1s,
        "visible_cue_neural_participant_status": vis_neural_statuses,
        "common_id_vs_full_1s_classical": {
            "participants": common_1s_participants,
            "sessions": common_1s_sessions,
        },
    }

    denom_payload = {
        "schema_version": SCHEMA_DENOM,
        "cohort_mode": cohort_mode,
        "expected_participants": len(target_subjects),
        "scored_participants": sum(1 for r in part_records if r["status"] == "scored"),
        "unscorable_participants": [
            {"subject_id": r["subject_id"], "reason": r["unscorable_reason"]}
            for r in part_records
            if r["status"] != "scored"
        ],
        "expected_sessions_total": expected_sess_total,
        "session_role_counts": {
            role: sum(1 for s in all_denominator_rows if s["role"] == role)
            for role in ("skipped_pre_calibration", "calibration", "eval")
        },
        "scorable_eval_sessions": sum(1 for s in all_denominator_rows if s["role"] == "eval" and s["scorable"]),
        "unscorable_eval_sessions": [
            {"subject_id": s["subject_id"], "session_key": s["session_key"], "reason": s["reason"]}
            for s in all_denominator_rows
            if s["role"] == "eval" and not s["scorable"]
        ],
        "participants": [
            {k: v for k, v in r.items() if k not in ("detailed_session_rows", "session_denominator_rows", "common_1s_sessions")}
            for r in part_records
        ],
        "sessions": all_denominator_rows,
    }

    elapsed_s = round(time.perf_counter() - t0, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0
    peak_ram_mb = get_peak_host_ram_mb()

    inference_payload = {
        "schema_version": SCHEMA_INFERENCE,
        "cohort_mode": cohort_mode,
        "primary_contrast": primary_contrast_res,
        "secondary_descriptive_contrasts": secondary_contrast_results,
        "method_cohort_means_full_precision": {
            m: (float(np.mean([v for v in sub_map.values() if v is not None])) if any(v is not None for v in sub_map.values()) else None)
            for m, sub_map in sorted(primary_aucs_by_method.items())
        },
        "runtime_compute": {
            "device_name": profile["device_name"],
            "device_type": device.type,
            "adaptation_and_eval_precision": "float32_no_autocast",
            "elapsed_sec": elapsed_s,
            "peak_vram_mb": peak_vram_mb,
            "peak_host_ram_mb": peak_ram_mb,
        },
        "mandatory_scope_disclosures": protocol["primary_inference_and_decision"]["mandatory_scope_disclosures"],
    }

    atomic_write_json(out_dir / "session_seed_metrics.json", {**reagg, "session_rows": all_detailed_session_rows})
    atomic_write_json(out_dir / "matched_controls_and_diagnostics.json", controls_payload)
    atomic_write_json(out_dir / "cohort_denominator_and_eligibility.json", denom_payload)
    atomic_write_json(out_dir / "confirmation_inference.json", inference_payload)
    _write_confirmation_summary_md(
        out_dir=out_dir,
        cohort_mode=cohort_mode,
        target_subjects=target_subjects,
        part_records=part_records,
        primary_aucs_by_method=primary_aucs_by_method,
        inference_payload=inference_payload,
        reagg=reagg,
    )

    gz_path = out_dir / "trial_records.jsonl.gz"
    write_deterministic_jsonl_gz(gz_path, all_trial_rows)

    core_outputs = (
        "confirmation_run_signature.json",
        "session_seed_metrics.json",
        "matched_controls_and_diagnostics.json",
        "cohort_denominator_and_eligibility.json",
        "confirmation_inference.json",
        "confirmation_summary.md",
        "trial_records.jsonl.gz",
    )
    output_hashes = {fname: sha256_file(out_dir / fname) for fname in core_outputs}

    out_manifest = {
        "schema_version": SCHEMA_CONFIRM_MANIFEST,
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cohort_mode": cohort_mode,
        "target_subjects": target_subjects,
        "n_trial_rows_exported": len(all_trial_rows),
        "input_hashes": {
            "protocol_sha256": sha256_file(protocol_path),
            "protocol_norm_lf_sha256": norm_lf_sha256(protocol_path),
            "freeze_manifest_sha256": freeze_sha,
            "split_config_sha256": sha256_file(split_path),
            "figshare_manifest_sha256": sha256_file(man_path),
            "figshare_manifest_norm_lf_sha256": norm_lf_sha256(man_path),
            "checkpoints_sha256": {str(sd): verified_ckpts[sd]["sha256"] for sd in sorted(verified_ckpts)},
            "target_shards_sha256": shard_hashes,
        },
        "runtime_environment": collect_runtime_versions(),
        "output_artifacts_sha256": output_hashes,
    }
    out_man_sha = atomic_write_json(out_dir / "confirmation_manifest.json", out_manifest)
    atomic_write_json(
        out_dir / "SHA256SUMS.json",
        {
            "schema_version": "phase2-008-confirmation-sha256-v1",
            "files": {**output_hashes, "confirmation_manifest.json": out_man_sha},
        },
    )
    return inference_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 2 Task 007/008 confirmation protocol verifier and runner.")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_frz = sub.add_parser("preflight-freeze", help="Validate protocol/checkpoints/inventory and write freeze manifest.")
    p_frz.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL_PATH)
    p_frz.add_argument("--nvme-root", type=Path, default=DEFAULT_NVME_ROOT)
    p_frz.add_argument("--freeze-out", type=Path, default=DEFAULT_FREEZE_PATH)

    p_stg = sub.add_parser("stage-reserved", help="Stream-download and convert the 98 reserved sessions (Task 008).")
    p_stg.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL_PATH)
    p_stg.add_argument("--freeze-manifest", type=Path, default=DEFAULT_FREEZE_PATH)
    p_stg.add_argument("--shard-dir", type=Path, required=True)
    p_stg.add_argument("--raw-dir", type=Path, required=True)
    p_stg.add_argument("--confirm-unblind", action="store_true")
    p_stg.add_argument("--max-sessions", type=int, default=None)

    p_exe = sub.add_parser("execute", help="Run confirmation evaluation (Task 008 or dev/fixture dry-run).")
    p_exe.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL_PATH)
    p_exe.add_argument("--freeze-manifest", type=Path, default=None)
    p_exe.add_argument("--shard-dir", type=Path, required=True)
    p_exe.add_argument("--out-dir", type=Path, required=True)
    p_exe.add_argument("--cohort-mode", choices=["reserved_test", "dev_dry_run", "fixture_test"], default="reserved_test")
    p_exe.add_argument("--confirm-unblind", action="store_true")
    p_exe.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p_exe.add_argument("--subjects-subset", nargs="+", type=int, default=None)

    p_all = sub.add_parser("run-all", help="Stage 98 reserved sessions and execute full confirmation (Task 008).")
    p_all.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL_PATH)
    p_all.add_argument("--freeze-manifest", type=Path, default=DEFAULT_FREEZE_PATH)
    p_all.add_argument("--nvme-root", type=Path, default=DEFAULT_NVME_ROOT)
    p_all.add_argument("--out-dir", type=Path, default=None)
    p_all.add_argument("--confirm-unblind", action="store_true")
    p_all.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.subcommand == "preflight-freeze":
        freeze_doc = build_freeze_manifest(
            protocol_path=args.protocol,
            nvme_root=args.nvme_root,
            repo_root=REPO_ROOT,
        )
        atomic_write_json(args.freeze_out, freeze_doc)
        print(
            f"Freeze manifest PASS -> {args.freeze_out} "
            f"(body_sha256={freeze_doc['freeze_manifest_body_sha256'][:16]}..., "
            f"reserved_signals_opened={freeze_doc['reserved_signals_opened_during_freeze']})",
            flush=True,
        )
        return 0

    if args.subcommand == "stage-reserved":
        rep = stage_reserved_sessions(
            protocol_path=args.protocol,
            freeze_path=args.freeze_manifest,
            shard_dir=args.shard_dir,
            raw_dir=args.raw_dir,
            confirm_unblind=bool(args.confirm_unblind),
            repo_root=REPO_ROOT,
            max_sessions=args.max_sessions,
        )
        print("Stage reserved complete:", json.dumps(rep, indent=2), flush=True)
        return 0

    if args.subcommand == "execute":
        inf = execute_confirmation(
            protocol_path=args.protocol,
            freeze_path=args.freeze_manifest,
            shard_dir=args.shard_dir,
            out_dir=args.out_dir,
            cohort_mode=args.cohort_mode,
            confirm_unblind=bool(args.confirm_unblind),
            device_name=args.device,
            repo_root=REPO_ROOT,
            subjects_subset=args.subjects_subset,
        )
        prim = inf["primary_contrast"]
        print(
            f"Confirmation execute complete: verdict={prim['verdict']} "
            f"valid_paired={prim['n_participants_valid_paired']}/{prim['n_participants_expected']}",
            flush=True,
        )
        return 0

    if args.subcommand == "run-all":
        res_root = Path(args.nvme_root) / "phase2_reserved_confirmation_008"
        shard_dir = res_root / "shards_reserved_100hz_9ch"
        raw_dir = res_root / "_raw_tmp"
        out_dir = Path(args.out_dir) if args.out_dir else (res_root / "evaluation_reserved10")
        stage_reserved_sessions(
            protocol_path=args.protocol,
            freeze_path=args.freeze_manifest,
            shard_dir=shard_dir,
            raw_dir=raw_dir,
            confirm_unblind=bool(args.confirm_unblind),
            repo_root=REPO_ROOT,
        )
        inf = execute_confirmation(
            protocol_path=args.protocol,
            freeze_path=args.freeze_manifest,
            shard_dir=shard_dir,
            out_dir=out_dir,
            cohort_mode="reserved_test",
            confirm_unblind=bool(args.confirm_unblind),
            device_name=args.device,
            repo_root=REPO_ROOT,
        )
        print("CONFIRMATION 008 COMPLETE:", json.dumps(inf["primary_contrast"], indent=2), flush=True)
        return 0

    raise ValueError(f"Unknown subcommand: {args.subcommand}")


if __name__ == "__main__":
    raise SystemExit(main())
