# Task 004b: correct audit reporting and causal contract before cohort expansion

Date: 2026-11-26. Follow docs/AGENT_WORKFLOW.md and AGENTS.md.
Scope: bounded review fixes to Task 004; no controller implementation or training.

## Review disposition and reproduced evidence

The local audit is useful, but is not yet accepted as the reusable cohort gate.
Codex independently counted 1,347 rows in boundary_audit.csv: 1,296 classified
within-run joins and 51 inter-run breaks. All generated-file hashes in the
saved manifest match. The pinned detailed evaluator normalized hash is unchanged:
`84143e10d7aef845af2df93bea4c962b19cda805d329d780b690526bebbe986c`.

Do not retract those local observations. Correct the following implementation
and interpretation problems before running across 84 development sessions.

Independent synthetic probe using the existing fixture on this date:

- Added 150 uV only to channel 0 starting at the first new sample of trial 1.
  Observed maximum splice jump 152.370772 uV, median 1.805077 uV; the current
  result was still `valid_within_run_dedup_join`.
- Passed `raw_mat_available=True` without reading raw data. The current result
  became `verified_from_raw_1000hz` solely from that boolean.

## Allowed changes

- analysis/audit_stieger_stream_validity.py
- tests/test_stream_validity_audit.py
- docs/coordination/004_stream_measurement_contract.md (keep DRAFT)
- New docs/coordination/004c_all_dev_stream_audit_cell.md
- New outputs/stream_validity_audit_004b/ and outputs/agent_bridge/004b_* files

Preserve original outputs/stream_validity_audit_004 and its hashes. Do not alter
frozen Phase 2 code, configs, checkpoints, results, or evaluator pins. No reserved
data access, raw downloads, new dependencies, GPU jobs, controller fitting,
robot rollouts, commit or push in this task.

## 1. Make every report claim data-derived

`build_markdown_summary` currently hard-codes the three-session counts, numeric
results, label patterns and raw absence (approximately lines 944-967). Replace
these with summaries derived from the actual rows/report, including empty,
partial, artifact-containing and failing inputs. Do not print the S1/S2 findings
for unrelated synthetic or expanded inputs.

The `100/100 post->idle` string must be backed by actual state-pair counts;
all labels disagreeing does not establish which states they were. Distinguish
raw availability, raw inspection and raw validation. Merely finding a .mat
file can yield `available_not_validated`, never verified causation. This task
need not implement raw-data validation. Report displayed zero at its precision
as below tolerance/rounding, not proof of mathematical identity.

Acceptance: synthetic and missing-input reports contain their own counts,
findings and uncertainties; an empty/dummy raw path never yields verified raw
attribution. CSV, JSON and Markdown agree on state pairs and status counts.

## 2. Check each channel and validate the assumed schema

The current splice decision uses a median across channels with a threshold of
15, so a large single-channel discontinuity can pass. Retain per-channel jump
diagnostics and compare each to a declared robust within-channel reference,
with explicit handling of constant/near-zero reference signals. A serious
single-channel anomaly must be flagged and cannot be silently passed as valid.
Document diagnostic thresholds as engineering rules, not physiological proof.

Keep full precision for pass/fail decisions; round only for output. In
particular, do not round settled-overlap discrepancy before its tolerance test.
Validate the schema the audit assumes: expected 100 Hz rate, canonical channel
identity/order or an explicitly validated mapping, monotone valid offsets,
array lengths and finite required metadata. Validate relative timestamp origin
against the converter convention or report it unresolved; uniform 10 ms spacing
alone does not validate cue/sample phase or cross-trial absolute chronology.
Do not claim raw phase has been established from shard spacing alone.

Acceptance: the one-channel jump probe is detected; clean fixtures still work;
tolerance-edge values and shifted timestamp origins cannot silently pass by
rounding or a uniform-grid-only test. Wrong schema fails with an explicit reason.

## 3. Make cohort coverage fail closed

Currently manifest membership is checked only if a requested key is present,
and cohort completion uses `len(audited_sessions)` rather than exact unique
manifest coverage. Require manifest membership and matching development role
for production audit inputs. A missing/malformed manifest must not silently
disable validation. If fixtures need a mode without a production manifest,
make it explicit, synthetic-only and ineligible for a cohort-complete verdict.

Reject duplicate requested session IDs. Derive expected development keys from
the pinned manifest/split, verify they agree, and compare exact sets. Report
missing/unexpected sessions and per-participant coverage. `missing=[]` for the
three requested sessions must not imply 84/84 completion. Keep filename AND
internal subject/session checks before reading EEG arrays. Phrase reserved-data
isolation as the scope of this invocation, not a proof about all historical
processes. In full-cohort mode, incomplete coverage must prevent a success exit
or pass verdict while still writing diagnostic evidence.

Acceptance: duplicates cannot inflate coverage; nonexistent manifest keys,
manifest omissions/mismatches and a missing expected shard are rejected or
marked incomplete; reserved metadata still fails before EEG loading.

## 4. Correct the DRAFT measurement contract

These are document corrections, not permission to implement the controller.

- **Artifact causality:** retrospective whole-trial `artifact`/state-6 labels
  are scoring annotations. They cannot automatically clear/disarm a primary
  controller or reveal when a clean interval resumes. Preserve timeline and
  log requests even during excluded scoring spans. An annotation-assisted reset
  may be a separately labeled oracle diagnostic. A future causal quality rule
  requires observable inputs, availability timestamps and a declared recovery
  rule. Specify a future invariant: changing scoring-only labels cannot change
  scores, controller state or emitted requests. Nonfinite/unavailable samples
  may trigger an explicit causal missing-data rule without consulting labels.
- **Visual confounds:** replace "identical visual cue/cursor presentation"
  with shared task/display paradigm but class-specific targets and potentially
  different feedback. Matched engagement does not remove visual confounds.
- **Shuffle control:** rotation does not guarantee exact finite-stream
  autocorrelation, accumulator behavior or independence from a periodic task.
  Specify admissible offsets, wrap boundaries, masks/warmup, aggregation and
  calibration handling before future use. Label it an alignment control rather
  than an exact statistical null. No shuffling across unknown gaps.
- **Latency:** assigning each missed event its own outcome-dependent duration
  can make short misses look fast. Keep coverage and detected-only delay
  separate. Draft a common-horizon failure-aware definition with explicit
  early-ended/censored episodes; leave its horizon unfrozen until the later
  development protocol is defined. Do not call every short trial a target hit
  without verifying outcome codes and the duration origin.
- **Scope/units:** remove the new remaining-time scheduler from this audit
  contract; defer it to a separately frozen robot experiment. `{1,6,...,396}`
  are 20 Hz robot step indices sampled every five steps (4 Hz), not 4 Hz step
  indices. Zero observed acquisition on those sampled starts is not a universal
  guarantee. Keep the existing robot policy and scheduler unchanged here.
- **Coverage and cohort sequencing:** report lost time/episodes by person and
  class whenever segmentation/exclusions remove usable exposure. Match the
  roadmap's default: reserved participants confirm the endpoint study; a
  continuous method designed after that unblinding needs new untouched data
  for confirmation or remains exploratory. Do not reopen an unresolved either/or.
- **Calibration:** earliest eligible session is not automatically Session 1.
  Any proposed out-of-fold score generation must fit EA/normalization/model
  only inside the training fold, purge shared samples/filter dependencies at
  split boundaries, and acknowledge the difference from the final refitted
  decoder. Specify this as future work, not completed leakage protection.

## 5. Verify locally and prepare the broader audit

Add targeted regressions for the failure modes above. Run the focused audit
suite once after fixes; do not rerun training or unrelated full suites. Rerun
the three-session audit into outputs/stream_validity_audit_004b with fresh
hashes/schema provenance, preserving original evidence and explaining changed
classifications, if any. Save the log and a <=250-word 004b_receipt.md.

Prepare, but do not execute, a self-contained user-run CPU Colab cell in
004c_all_dev_stream_audit_cell.md. It must:

1. Require a committed/pushed revision and verify code/config/manifest hashes;
   no floating branch checkout or placeholder pin treated as executable.
2. Locate the existing Drive shard root explicitly; verify exact expected
   84-session development set and internal metadata. Do not glob/load reserved
   shards or substitute only whichever files happen to be present.
3. Run CPU audit only, session by session, writing a new versioned Drive output
   directory. No automatic downloads, training, raw reconstruction or overwrites.
4. Log exact coverage, classifications, excluded time/episodes where measured,
   unresolved attribution and artifact hashes. Preserve usable partial evidence
   if interrupted; never label partial output a cohort pass.

Do not run the 84-session audit before these fixes are reviewed. Full-cohort
success establishes feasibility under the stated assumptions, not a validated
asynchronous EEG controller. Task 005 detailed endpoint evidence review and
preparation of its user-run cell may proceed independently; the endpoint
scaling roadmap is otherwise unchanged.

Stop at a reviewable diff and compact receipt. No GPU or reserved-cohort work.
