# Task 004: audit development-stream validity before continuous decoding

## Objective and scope

Determine whether existing Stieger development recordings support a causal,
continuous request-timing experiment, and identify task-structure confounds.
This task audits data and writes a proposed measurement contract. It does not
implement that experiment or amend the frozen Phase 2 endpoint protocol.

Read AGENTS.md, docs/AGENT_WORKFLOW.md, the literature summary, README.md,
the current split/config, converter, and relevant existing audit code. Verify
current paths and Git state; preserve all unrelated work. Earlier chat numbers
are hypotheses until reproduced from identified artifacts.

Inputs are read-only. Authorize new audit code, focused tests, and audit outputs
only. No GPU jobs, model fitting, dependency installation, raw-data downloads,
reserved-test access, checkpoint changes, frozen-results edits, commit or push.
Do not alter evaluator code or its pinned Colab hashes.

## Inputs and guardrails

Start with cached development shards S1_Session_1, S1_Session_7, and
S2_Session_1 under outputs/phase2_stieger_cache/shards, if present. Validate
filename AND shard subject/session metadata against the current split before
using samples. Never scan reserved-subject contents. Report missing inputs;
do not substitute participants silently. Three cached sessions establish a
local feasibility result, not cohort-wide validity. Other locally available
development shards may be audited with an explicit allowlist and coverage log.

Record input SHA-256, converter/audit code hashes, configuration/split hashes,
Git revision, dirty-code status, sampling rate, channel names and units.

## Work package A: chronology and preprocessing

1. Export one record per adjacent trial in ORIGINAL recording order, retaining
   run changes, mixed tasks, artifacts, missing intervals and exclusions.
   Never drop trials and then treat the remaining neighbors as contiguous.
2. Inspect timestamps, offsets, trial/run IDs, duplicated overlap, sample-grid
   alignment, filter initialization and decimation. Check all EEG channels.
   Report raw and demeaned overlap errors, per-channel correlations with
   constant-signal handling, overlap lengths and label disagreements. High
   correlation alone does not establish a valid continuous reconstruction.
3. Identify the actual last retained sample and first NEW sample at each
   proposed join; comparing two copies of an overlapping sample is not a
   splice check. Report gaps, duplicates and unknown chronology explicitly.
4. Assess per-trial filter startup transients using available provenance/raw
   data. Distinguish an observed discontinuity from a demonstrated cause.
   If raw data or precise sampling phase is unavailable, mark the assessment
   unresolved. Do not recover exact timing from rounded trial-length fields,
   interpolate gaps, refilter or rewrite production shards silently.
5. Map state labels to their actual definitions. Verify UD labels separately
   from LR/2D tasks. Post-outcome and artifact intervals must not become REST
   by default. Unknown intervals stay unknown, with an explicit clock/reset
   policy proposed for subsequent replay.

Export boundary-level evidence and a per-session verdict: feasible under
documented assumptions, requires reconstruction, or insufficient evidence.
Do not declare the full dataset continuous from three local sessions.

## Work package B: task-structure diagnostics

Reproduce descriptive trial-duration AUCs separately by session/task using
one row per original trial, documented class coding, exclusions and counts.
Use final duration as an explicitly retrospective diagnostic. Report signed
orientation as defined by the positive class; do not turn AUC below 0.5 into
predictive performance by flipping labels on evaluation data. Single-class
or missing fields produce explicit unscorable reasons. No fitted predictors
are needed for this diagnostic.

Create a feature-availability table for final duration, observed elapsed time,
trial boundaries, cue markers, previous completed outcome, task/run identity
and EEG. For each, specify when it becomes known, its source, and whether a
real asynchronous controller would receive it. Final duration/current outcome
are retrospective oracle features. Experimenter-only cues/boundaries belong
in separately labeled privileged controls, not the primary EEG controller.
Duration association is evidence of a possible shortcut, not proof that every
variable-length model leaks labels. Nine-channel EEG cannot by itself exclude
ocular contamination; document that limitation without claiming it occurred.

## Work package C: proposed measurement contract, no experiment yet

Write a compact draft specifying:

- Continuous elapsed-time replay, causal preprocessing/windows, score expiry,
  state carryover/reset rules, warmup, invalid-span handling, and no hidden
  reset at imagery onset. Do not join across unknown intervals.
- Separate calibration/development sessions; all thresholds and feature
  orientation fitted on calibration only. Reserved participants remain closed.
- Baselines: existing accumulator, shorter-window decoder and two-window
  accumulator; clock-only, causally available structure-only, no-EEG, and
  explicitly defined shuffled-EEG controls. Specify what each control preserves
  and destroys; preserve temporal dependence where appropriate. No sweep now.
- Detection coverage, delay with misses reported separately, false starts per
  eligible REST minute, transition errors, and busy-rejected requests. Match
  false-start operating points on calibration, then report realized development
  rates without retuning. Report denominators and participant-level aggregation.
- Keep fixed +3999 ms conditional endpoint results separate. They do not yet
  demonstrate improvement in asynchronous timing. Any new endpoint is a
  versioned protocol amendment, not a retroactive correction.
- A decision gate: advance only if chronology and causal input availability
  are defensible. Otherwise identify exact missing data/reconstruction work.
  No sequence model, robot experiment, conformal guarantee or scaling campaign
  is authorized by this task. Freeze any future confirmatory protocols before
  opening the reserved cohort; the audit does not choose or unblind that cohort.

## Deliverables and acceptance

Add analysis/audit_stieger_stream_validity.py and focused tests. Write generated
evidence under outputs/stream_validity_audit_004/: boundary CSV, duration table,
feature-availability table, summary, and hash manifest. Put the proposed
contract at docs/coordination/004_stream_measurement_contract.md, labeled DRAFT.

Test duplicate overlap vs. next-new-sample joins, gaps/run changes, artifact
and mixed-task adjacency, constant channels, missing timestamps, reserved
metadata rejection, and duration orientation/single-class cases. Run the
focused tests once after fixes; save full logs under outputs/. Do not run the
training campaign or repeatedly rerun unrelated suites.

Save outputs/agent_bridge/004_receipt.md in <=250 words: DONE/BLOCKED/NEEDS_REVIEW,
changed paths, exact command, audited coverage, evidence paths, limitations,
and one next action. Stop at a reviewable diff. An unresolved reconstruction
requirement is a useful audit outcome, not permission to redesign the study.
