# Task 002: reproducible evaluation records and matched controls

Implement one reviewable extension; preserve all existing uncommitted work.
Read AGENTS.md, docs/AGENT_WORKFLOW.md, the frozen v2 handoff/config, and
eeg_decoder/phase2_train.py (cmd_eval_v2 and _adapt_and_eval_neural).

## Purpose
The preserved pilot reports 0.7142 vs 0.6883 AUC, but neural evaluation discards
per-seed/session probabilities and runs cue controls only on classical LDA.
Prepare the evidence needed to interpret that gain before further scaling.

## Implementation
1. Add opt-in detailed evaluation exports without changing default primary
   training, calibration, rounding, seeds, or historical summary fields.
   Export subject, calibration/evaluation session, method, source scale, seed,
   endpoint/window, trial ID, label, probability, eligibility, and exclusion
   reason where available. Include checkpoint/config/split hashes, actual
   calibration counts, and a schema/version. Keep full precision predictions.
2. Export per-session and per-seed AUC with explicit unscorable reasons.
   Reaggregate using the existing session -> seed -> participant convention;
   preserve equal participant weighting and legacy reported rounding.
3. Add common-trial-ID classical +2999 ms / 1s sensitivity alongside the
   existing full-eligible sensitivity. Compute intersections independently
   within calibration and each evaluation session. Report both cohort sizes.
4. Add an opt-in 2s visible-cue neural diagnostic, adapting on calibration
   control windows only, for scratch and both pretrained scales and 3 seeds.
   Fit its EA only on its calibration windows. Label it a separately calibrated
   diagnostic, not the frozen primary model's performance on shifted windows.
5. Inspect checkpoint input/head compatibility for clean 1s pre-cue neural
   controls. If incompatible, report the exact mismatch and leave that control
   explicitly unexecuted. Do not silently pad, resize, reinitialize heads,
   change architecture, or use the contaminated legacy 2s pre-cue window as
   evidence of a clean negative control.

## Verification and deliverables
Add meaningful focused tests for exported row identity/probability alignment,
aggregation, matched-ID intersections, calibration-only fitting and reserved
test exclusion. Run relevant Phase 2 tests once; preserve existing tests.
Use synthetic fixtures for checks. Prepare one exact user-run Colab cell with
preflight hash/checkpoint checks, an explicit new output directory on Drive,
and detailed exports enabled. Do not execute the full experiment here.
Record which diagnostics are supported and estimated work from measured small
fixtures if available; do not invent GPU runtime estimates.

Allowed: evaluation code, focused tests, a new execution-guide/cell file, and a
compact receipt at outputs/agent_bridge/002_receipt.md (<=250 words).
Do not overwrite frozen results, configs, checkpoints, or notebook hash pins.
No source pretraining, 44-person campaign, downloads, installs, reserved-test
access, robot changes, commit or push. Stop after implementation/checks or an
exact blocker; do not continue to Task 003.
