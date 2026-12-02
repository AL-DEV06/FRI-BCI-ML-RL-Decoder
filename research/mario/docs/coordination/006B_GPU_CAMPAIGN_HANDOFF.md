# Task 006B: one data, training-budget and capacity campaign

This replaces Task 006's preparation-only narrow scope in response to the owner
requesting a larger training campaign. Implement one runnable batch. Preserve
the original frozen experiment as an anchor; additional recipes are a new
development experiment, not retroactively part of its protocol.

## Deliverable

One resumable campaign launcher, frozen recipe manifest, focused tests, and a
ready-to-run Colab cell plus equivalent existing-Brev-environment CLI command.
Antigravity implements; the user starts the remote run. Do not require a new
planning conversation between each seed or recipe. No automatic cloud rental,
reserved-cohort access, robot experiment or redesign of the dataset.

Read AGENTS.md and docs/AGENT_WORKFLOW.md. Preserve unrelated changes and old
results. This task authorizes the necessary local code/config/tests/docs edits.
Use an explicitly versioned code delivery (published revision, or hashed source
bundle if not yet pushed); no placeholder revision presented as launch-ready.

## Fixed matrix: 44 source participants, eight development participants

All recipes use seeds 0,1,2, effective batch 256, depth multiplier 2, the same
two-second binary-UD data, optimizer family and personal calibration allowance.

| Recipe | EEGNet f1 / f2 | Source updates per seed | Purpose |
| --- | --- | --- | --- |
| A: frozen anchor | 8 / 16 | 20,000 | Complete existing 4/13/44-person comparison |
| B: longer training | 8 / 16 | 100,000 | Test additional optimization budget |
| C: wider network | 32 / 64 | 20,000 | Test capacity at original update budget |
| D: wider + longer | 32 / 64 | 100,000 | Test interaction of capacity and budget |

These are proposed engineering choices, not demonstrated optimal settings.
Twelve source runs maximum, 720,000 updates total if none already exist. Actual
examples_seen must be logged; nominal total is 184.32 million presentations,
including repeated/overlapping examples. Wider models cost more per update;
equal steps are NOT equal FLOPs or GPU time. Report measured compute separately.
This is still a compact EEG model campaign, not foundation-model pretraining.

## Required implementation behavior

1. Reconcile existing artifacts; skip only verified identical completed jobs.
   Fix explicit conditional-scale dispatch without changing the default pilot
   schedule. Original v2 config and original pilot evidence remain immutable.
2. Freeze separate derived configs for B/C/D with parent config hash and exact
   differences. Isolate each recipe's job root, ledger, Drive paths and outputs;
   existing job names alone omit architecture and budget and can collide.
3. Each budget has its own declared cosine schedule from initialization to its
   final update. Do not resume a completed 20k zero-learning-rate schedule as a
   100k experiment. Resume only within an identical recipe/seed/schedule.
   Pair initialization seeds across budgets where shapes permit. Do not widen
   a checkpoint by padding or silently transplant incompatible parameters.
4. Stage the exact allowed source/dev shards once, reuse verified cache, and
   recover missing source data using the established resumable ingest process.
   Compute missing transfer sizes from inventory/manifest rather than assuming
   305 missing files or 180 GiB. Keep disk usage bounded and verify Drive copies.
5. Preflight source/dev/test disjointness, actual metadata, signal shape, labels,
   input hashes, finite loss/gradient and a complete checkpoint restore. Measure
   data-loading host RAM and end-to-end throughput. A verified input/calibration
   defect blocks affected work; absence of a detailed narrative review does not.
6. Use the available single GPU first. Multiple GPUs may run independent jobs
   only with isolated ledgers and enough host RAM; do not change global batch
   size, duplicate seeds or introduce distributed training just for utilization.
   Write logs to durable storage and print compact progress/recovery commands.
7. Test explicit scale scheduling, cross-recipe collision prevention, wrong
   architecture/budget resume rejection, completed-job recovery and evaluator
   configuration. Run relevant tests once after repairs. Verify the launcher
   cannot select reserved participants or silently return an empty campaign.

## Evaluation and acceptance

For each recipe, adapt on each development participant's earliest eligible
calibration session using the existing 200-update allowance, then score later
sessions unchanged. Use all three neural seeds. Evaluate architecture-matched
scratch baselines for both widths; reuse identical baseline evidence when
verified. Classical results can be reused if inputs/protocol match exactly.
Do not try to load small-model checkpoints using a wider evaluation config.

Use fixed final checkpoints for primary comparisons, not per-seed best pooled
validation scores. Report participant-level AUC/differences, eligibility,
uncertainty, learning curves, calibration counts and measured compute. Task 005
record/provenance checks must be satisfied before treating results as accepted;
they may run alongside source training if no concrete integrity defect exists.

Keep pooled pre-adaptation window metrics separate from personalized
equal-participant metrics. Log minibatch loss as such; if claiming training-set
fit/underfitting, add a declared fixed training diagnostic subset with its own
clearly labeled evaluation. Flat minibatch loss alone does not diagnose capacity.

Output one comparison table answering:
- Did 44 sources improve on the frozen 4/13-source results? (A)
- Did more updates help at each width? (B-A and D-C)
- Did width help at each budget? (C-A and D-B)
- What did improvements cost in GPU time and memory?

No fifth rescue recipe after viewing outcomes. Any scale/model selection for
reserved endpoint confirmation is frozen separately after development, retaining
all seeds and failed recipes in the report. No claim of better request timing
or robot control follows solely from this campaign's endpoint AUC.

## What does not block this campaign

Task 004c continuous-stream audit, continuous-controller design, robot scheduling
and manuscript formatting are separate. Do not wait on them to train endpoint
models. The endpoint has known cue and survival-conditioning limitations; retain
those labels rather than treating them as unknown obstacles to all training.

## Completion receipt

Return <=250 words with changed paths, focused tests, exact code delivery/hash,
launcher location, input preparation status, one user-run launch instruction,
and any concrete blocker. No new handoff task is needed merely to run the next
seed. Do not claim remote training has started until it actually has.
