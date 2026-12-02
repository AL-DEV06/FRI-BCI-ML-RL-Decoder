# Task 006: prepare the conditional 44-source campaign

Read AGENTS.md, docs/AGENT_WORKFLOW.md, Task 005 and the finish roadmap.
This authorizes local scheduler fixes, focused tests and a user-run Colab guide.
It does not authorize launching GPU training, downloading raw data locally,
opening reserved participants, changing architecture/budgets or publishing.

## Objective and confirmed bug

Prepare exactly scale_100pct (44 source people), seeds 0,1,2, fixed 20,000 updates
and effective batch 256 with frozen v2 labels/preprocessing/adaptation. Pilot
advancement rule was met; Task 005 integrity review is the execution prerequisite.
Task 004c stream audit is independent and need not delay endpoint training.

Confirmed in phase2_train.py: build_campaign_schedule loops only over
source_pretraining.scales (pilot scales), then cmd_next_job filters that list.
Explicit --scale scale_100pct therefore produces an empty schedule. Fix explicit
conditional-scale dispatch without silently adding conditional work to ordinary
pilot dispatch. Leave the frozen config byte-identical and preserve job IDs.

## Scheduler and resume acceptance

- Default scheduling retains pilot-only behavior.
- Explicit configured conditional scale generates exactly three expected jobs.
- Reject unsupported scales/config inconsistencies; distinguish no work remains
  from an invalid empty schedule.
- Resume incomplete valid jobs first; skip completed jobs only after the launch
  preflight verifies their final checkpoint/state hashes and metadata. A ledger
  completion flag alone does not establish a recoverable checkpoint.
- Reject mismatched config/split/manifest/shards/seed/shape/batch/optimizer
  metadata. Retain existing fail-closed restore behavior; no relaxed hashes.
- Tests cover default vs conditional dispatch, mixed partial/completed seeds,
  all-complete behavior and missing/corrupted artifacts without launching GPU.

Allowed code edits: eeg_decoder/phase2_train.py scheduling-related paths and
focused tests. Preserve evaluator code/pins and all historical evidence. Avoid
an unrelated trainer refactor. Refresh only guide hashes affected by the change
and document that the new execution revision differs from the pilot revision.

## Prepare docs/coordination/006_colab_44_subject_campaign_cell.md

Use separate preflight, ingestion and GPU execution stages. The user runs them.
Require exact published revision and normalized file hashes; no fake executable
placeholder pin or floating branch. Default to dry run. Log the Task 005 PASS
receipt/artifact identity in the execution manifest before enabling training.

1. Enumerate the expected 44-source session set and all 84 dev sessions from
   the frozen manifest; verify no reserved IDs. The reported 416 source sessions
   and 305 additions are manifest/cache checks, not assumptions. Inventory
   verified Drive/local cache first. Compute missing bytes from actual manifest
   sizes; label unknown sizes and projected conversions as estimates.
2. Reuse ingest and existing verified shards. Prepare resumable downloads,
   conversion and Drive mirroring for only missing source sessions, keeping
   bounded local storage. Never delete raw inputs until derived artifacts are
   verified/recoverable. Do not depend on fitting the entire raw collection on
   Colab disk. Record what is cached vs downloaded vs converted vs verified.
3. Check disk and host RAM before window materialization. Profile actual
   44-person load/throughput/memory. If resources are insufficient, stop with
   the measured requirement; do not drop subjects or silently change sampling.
4. Execute/resume only the three conditional jobs, with SHA-verified Drive
   persistence. Use the existing cold-restore contract. A bounded restart check
   may use an in-progress campaign job with the original total schedule, not
   alter its learning-rate schedule or count smoke updates as new evidence.
5. Verify three final checkpoints at step 20,000 and completed ledger state.
   Run the eight-person development comparison for 4/13/44 scales in a NEW
   output directory. All seeds retained, equal calibration and fixed final
   checkpoints; no pooled-validation best-checkpoint selection.
6. Persist full logs and artifact manifests; print compact completion/failure
   information and exact recovery command. Never overwrite pilot evaluation.

Provide operation counts and measured/provisional timings separately. The
projected ~350k windows, 6 GB RAM, 155 updates/s, 180 GiB download, 4.5 GiB
converted cache and ~6.5 minute total training are NOT observed 44-person
results. Total elapsed time includes ingestion, evaluation, checkpoint copies,
Drive/network overhead and interruptions. GPU memory telemetry is not total
device utilization. Avoid promised runtimes.

## Exit and later experiments

Run focused scheduling/resume tests and guide syntax/hash checks, then save
outputs/agent_bridge/006_receipt.md (<=250 words), changed paths and test log.
Stop with a reviewable diff and user-run cell; no automatic launch/commit/push.

Longer budgets and wider EEGNet are separate future hypotheses. Do not combine
both into one claimed causal comparison: hold width fixed for a budget test,
or use a predeclared budget x width matrix if both factors are studied. Preserve
the fixed-budget 4/13/44 comparison and reserved cohort before any extension.
