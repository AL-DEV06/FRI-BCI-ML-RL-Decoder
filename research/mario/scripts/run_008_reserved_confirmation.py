"""Single-command local NVMe + RTX 5060 launcher for Task 008 reserved confirmation.

Do NOT run with `--confirm-unblind` until Codex reviews Task 007 and freezes
`configs/phase2_007_freeze_manifest.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eeg_decoder.phase2_confirm import (  # noqa: E402
    DEFAULT_FREEZE_PATH,
    DEFAULT_NVME_ROOT,
    DEFAULT_PROTOCOL_PATH,
    atomic_write_json,
    execute_confirmation,
    stage_reserved_sessions,
    verify_freeze_manifest,
)
from eeg_decoder.phase2_train import copy_with_sha256_verify  # noqa: E402
from eeg_decoder.stieger import sha256_file  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Execute Task 008 10-subject reserved confirmation on local GPU.")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL_PATH)
    parser.add_argument("--freeze-manifest", type=Path, default=DEFAULT_FREEZE_PATH)
    parser.add_argument("--nvme-root", type=Path, default=DEFAULT_NVME_ROOT)
    parser.add_argument(
        "--repo-results-dir",
        type=Path,
        default=REPO / "results" / "phase2_008_reserved_confirmation",
        help="Compact repository destination for verified confirmation summaries and manifests.",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    parser.add_argument(
        "--confirm-unblind",
        action="store_true",
        help="Required explicit authorization flag after Codex reviews Task 007 freeze manifest.",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Verify freeze manifest and environment without downloading or opening reserved signals.",
    )
    args = parser.parse_args(argv)

    os.chdir(REPO)
    freeze_doc = verify_freeze_manifest(
        freeze_path=args.freeze_manifest,
        protocol_path=args.protocol,
        repo_root=REPO,
        enforce_code_hashes=True,
    )
    print(
        f"Verified freeze manifest {args.freeze_manifest} "
        f"(body_sha256={freeze_doc['freeze_manifest_body_sha256'][:16]}...)",
        flush=True,
    )
    if args.preflight_only:
        print("Preflight-only check PASS (0 reserved signals accessed).", flush=True)
        return 0

    if not args.confirm_unblind:
        raise PermissionError(
            "Refusing to run Task 008 without --confirm-unblind. "
            "Submit Task 007 + configs/phase2_007_freeze_manifest.json for Codex review first."
        )

    t0 = time.perf_counter()
    res_root = Path(args.nvme_root).resolve() / "phase2_reserved_confirmation_008"
    shard_dir = res_root / "shards_reserved_100hz_9ch"
    raw_dir = res_root / "_raw_tmp"
    eval_dir = res_root / "evaluation_reserved10"

    stage_rep = stage_reserved_sessions(
        protocol_path=args.protocol,
        freeze_path=args.freeze_manifest,
        shard_dir=shard_dir,
        raw_dir=raw_dir,
        confirm_unblind=True,
        repo_root=REPO,
    )
    print("Reserved staging complete:", json.dumps(stage_rep, indent=2), flush=True)

    inf = execute_confirmation(
        protocol_path=args.protocol,
        freeze_path=args.freeze_manifest,
        shard_dir=shard_dir,
        out_dir=eval_dir,
        cohort_mode="reserved_test",
        confirm_unblind=True,
        device_name=args.device,
        repo_root=REPO,
    )

    repo_out = Path(args.repo_results_dir)
    repo_out.mkdir(parents=True, exist_ok=True)
    compact_files = (
        "confirmation_run_signature.json",
        "session_seed_metrics.json",
        "matched_controls_and_diagnostics.json",
        "cohort_denominator_and_eligibility.json",
        "confirmation_inference.json",
        "confirmation_summary.md",
        "confirmation_manifest.json",
    )
    copied_hashes: dict[str, str] = {}
    for fname in compact_files:
        copied_hashes[fname] = copy_with_sha256_verify(eval_dir / fname, repo_out / fname)
    copied_hashes["freeze_manifest_used.json"] = copy_with_sha256_verify(
        args.freeze_manifest, repo_out / "freeze_manifest_used.json"
    )
    copied_hashes["protocol_used.json"] = copy_with_sha256_verify(
        args.protocol, repo_out / "protocol_used.json"
    )

    atomic_write_json(
        repo_out / "SHA256SUMS.json",
        {
            "schema_version": "phase2-008-repo-compact-sha256-v1",
            "nvme_evaluation_dir": str(eval_dir),
            "nvme_trial_records_gz_path": str(eval_dir / "trial_records.jsonl.gz"),
            "nvme_trial_records_gz_sha256": sha256_file(eval_dir / "trial_records.jsonl.gz"),
            "staging_report": stage_rep,
            "total_elapsed_sec": round(time.perf_counter() - t0, 2),
            "files": copied_hashes,
        },
    )
    print(f"TASK 008 RESERVED CONFIRMATION COMPLETE -> {repo_out}", flush=True)
    print(json.dumps(inf["primary_contrast"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
