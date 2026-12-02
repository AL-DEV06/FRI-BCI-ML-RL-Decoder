# Task 005: close detailed Phase 2 evidence review

Follow AGENTS.md, docs/AGENT_WORKFLOW.md and the finish roadmap. One bounded
task; preserve unrelated work. No new training, reserved data or robot runs.

## Objective

Locate existing Task 002/003 real-data detailed evaluation outputs and review
them. If absent, provide the pinned user-run Colab evaluation cell. Never rerun
the six completed source training jobs or confuse synthetic tests with real
evaluation. An absent local download does not prove the Drive run is absent.

## Authorized work

Read local/connected Drive artifacts where available, verify recovery hashes,
and write a compact review and execution guide under docs/coordination and
outputs/agent_bridge. If access is unavailable, record exactly which files the
user should export; do not ask for the entire dataset. Preserve frozen evidence.
No algorithm edits unless a concrete defect is identified and scoped separately.

Review full-precision trial_records.jsonl.gz, session_seed_metrics.json,
matched_controls_and_diagnostics.json, detailed_eval_manifest.json and legacy
eval_v2_results.json. Validate exact shard/checkpoint/code provenance, all eight
development participants, calibration isolation, session roles and reserved
exclusion. Reaggregate trial -> session -> seed -> participant -> equal-cohort
metrics; check primary parity, matching of both 1s/2s calibration and scoring
cohorts, visible-cue diagnostic status and explicit unscorable cases. Preserve
the unsupported 1s pre-cue neural control as unexecuted.

Save a PASS / FIX_REQUIRED / AWAITING_REAL_OUTPUTS checklist. Cue-control
performance affects interpretation; it is not a new post-hoc scaling hurdle.
Actual integrity/calibration defects must be resolved before Task 006 execution.

If real outputs are absent, prepare the existing evaluation cell with exact
reviewed source revision and hashes, a new output directory, and concise
instructions. The user runs Colab. Never invent a commit SHA or claim readiness
when required code is only local. If publication is needed, list exact paths;
publication is a separate explicitly authorized action.

## Interpretation corrections to carry into reports

The saved campaign ledger confirms A100 throughput around 152-163 updates/s
for the six pilot jobs. It does not measure the 44-person job. Its train_loss
is the last effective minibatch loss at each logging step, not a full-training
set average. Constant values near 0.53 do not prove lack of memorization or
diagnose insufficient model capacity. Earlier validation peaks alone do not
prove overfitting for every seed.

Pooled source-model development-window AUC (~0.57-0.61) and personalized
equal-participant later-session AUC (0.7142) are different evaluations. Do not
interpret them as one learning curve. Report actual examples_seen/train_windows
as approximate exposure passes, alongside the loop's epoch counter; overlapping
windows and repeated exposures are not independent new examples.

## Delivery

Save outputs/agent_bridge/005_receipt.md (<=250 words), the evidence checklist,
and either the verified real-data findings or ready-to-pin/run evaluation cell.
Stop at a reviewable diff. Task 006 code/cell preparation can proceed alongside
this review; actual 44-person training requires its integrity gate to pass.
