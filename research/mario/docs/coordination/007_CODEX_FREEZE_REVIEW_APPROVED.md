# Task 007 freeze review — approved for Task 008

Reviewed November 30, 2026 by Codex. This records the independent review required by the existing owner-authorized finish plan. Antigravity may now execute Task 008 using the exact frozen command below, including ingestion and evaluation of the ten reserved participants. This review did not start Task 008.

## Exact approved artifacts

- Protocol file SHA-256: `5efdf39b9b2563634c6ad03cae04eaf8a7145f490bd6c2247e044c3389efbe1e`.
- Freeze manifest file SHA-256: `6ba4c5d26aa2bbd740b7012d87579cdace8cfba6430b4b8b6382c27ba36aa5c7`.
- Canonical freeze body SHA-256: `87a6273ada88eb13cb0cc454e0b9fedce9107020710824daea3b79b6e44158b1`.
- Runner/dependency hashes are those in this manifest, including `phase2_confirm.py` `b36599e928258df7142aa9f270fc2c9ec063dd95ff2aa7f1f0ddfd57241ce58a` and `run_008_reserved_confirmation.py` `fefc30788e8193876e6843ade57c72ea654ce8ef3a14a1c98405b5b5c760197a`.

## Independent checks performed

- Read protocol, freeze manifest, execution entry point and confirmation implementation. Reviewed split validation, source-checkpoint verification, data staging, calibration selection, method inputs, bootstrap inference, denominator handling and participant-level resume.
- Ran `python scripts/run_008_reserved_confirmation.py --preflight-only`: PASS, with frozen dependency hashes verified.
- Independently called `verify_selected_checkpoints`: all three selected final checkpoints passed digest, completed job state, step, seed, task/window and model-shape checks.
- Compared current Python, Torch/CUDA, GPU, numerical package versions and TF32 settings to the recorded environment: matched.
- Ran `python -m pytest tests/test_task007_confirmation_runner.py -q`: **8 passed in 35.44 seconds**, including the actual S22 development CUDA parity test and interrupted-resume fixtures.
- Independently recomputed the participant bootstrap on a synthetic ten-person paired example: matched the runner.
- Checked filenames only at the intended reserved output location: directory absent, zero reserved shards present there. Review inputs were source checkpoints, development records and synthetic fixtures. This check does not establish global absence from every other storage location.

## Scientific decision

Approved candidate: A_small_20k, 44 source people, f1/f2 8/16, fixed final 20,000-update checkpoints for seeds 0/1/2. Primary comparator: wide scratch 32/64, equal personal calibration, seeds 0/1/2. Small scratch and classical remain prespecified secondary comparisons.

The primary endpoint is cued binary UD classification at +3999 ms conditional on eligibility. Alignment and adaptation fit the earliest eligible calibration session only. Later sessions receive no refitting. Participant-level paired bootstrap uses 20,000 replicates, seed 20261130, and a percentile 95% interval. The protocol preserves denominators and explicitly labels incomplete-cohort estimates. Development selection chronology and cue/survival limitations are stated.

No blocking defect was found for the reviewed command and current runtime. Runtime verification and focused tests establish readiness; the reserved-cohort outcome remains unknown. Preserve this approval and the current freeze manifest before first reserved-data access. Code/protocol changes require a new recorded review rather than silently replacing the approved freeze. Resume the same run after ordinary interruptions.

## Execute once, resume as necessary

From the canonical repository root:

```powershell
.\.venv\Scripts\python.exe scripts/run_008_reserved_confirmation.py --confirm-unblind --freeze-manifest configs/phase2_007_freeze_manifest.json --nvme-root "C:\Users\mario\.gemini\antigravity\scratch\fri_006b_nvme\FRI_BCI" --device cuda
```

Antigravity owns execution, progress checks and recoverable transport failures. Check for an existing Task 008 process before starting to avoid simultaneous writers. Keep full logs, per-trial predictions, participant progress, hashes, denominators and original outputs. The approximately 57.52 GiB raw transfer makes end-to-end completion time uncertain despite modest GPU fitting work.

Return the compact receipt with `confirmation_inference.json`, `confirmation_summary.md`, denominator/eligibility report, artifact manifest and exact runtime. Preserve every participant and method regardless of outcome. Codex will independently reaggregate the confirmation result before headline interpretation. Manuscript assembly and reproduction packaging can proceed alongside execution.

This approval covers the confirmation experiment. The manuscript and final slides still require their own content/render review before release.
