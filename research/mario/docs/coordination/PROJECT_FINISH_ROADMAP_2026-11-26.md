# Finish roadmap: EEG decoding, requests, and robot replay

Date: 2026-11-26. Owner: Mario. Implementation: Antigravity. Independent review:
Codex or another reviewer. GPU execution: user-run pinned Colab cells.

## 1. Direction and definition of done

Finish the research already supported by the project, then permit one bounded
request-timing extension if the recordings support it. Do not make completion
depend on a new architecture, a positive result, or a new robot policy.

The final project should answer three distinct questions:

1. **Established robot studies:** How do recorded-EEG command rules trade off
   instructed-imagery responses, unwanted starts/motion, and simulated lifts?
2. **Phase 2, finish now:** Does source pretraining improve cued, cross-day
   imagery-versus-deliberate-relaxation decoding after equal personal calibration?
3. **Conditional extension:** Does EEG history add useful request timing beyond
   task structure and simple controls? This requires valid stream chronology.

The final package must distinguish these questions. Trial AUC is not a proxy
for request timing, and replayed instructions are not measurements of live intent.

**Required finish line:** preserve the two completed studies; complete or
explicitly terminate the declared scaling comparison; report a frozen reserved
evaluation if its integrity conditions hold; deliver the stream-feasibility
audit; release a coherent report, presentation, reproducible tables, runnable
commands, and verified artifact recovery instructions. Negative results count.

## 2. Authoritative starting point

Checked locally on this date:

- Repository: `Mohnclizzy/FRI-BCI-ML-RL-Decoder-Personal`.
- Checkout: `C:/Users/mario/.gemini/antigravity/scratch/FRI-BCI-ML-RL-Decoder-Personal`.
- Branch: `codex/robot-learning-design`.
- Local HEAD: `22397704e71c98c4e97907fde30eaf5f1931530d`.
- There are existing uncommitted changes. Do not reset, clean, bulk-stage,
  overwrite evidence, or assume local HEAD proves remote synchronization.
- Read `AGENTS.md`, `docs/AGENT_WORKFLOW.md`, `README.md`, the latest dated
  portion of `STATUS.md`, and the frozen configs. Historical status paragraphs
  are not current blockers or instructions to repeat completed campaigns.

| Component | Evidence/state | Remaining work |
| --- | --- | --- |
| PhysioNet study | Packaged 15-participant, 270-rollout comparison; cue-clock confound documented | Preserve; cite limitations accurately |
| Berlin BCICIV-1 study | Packaged four-human request pilot and 240 harness runs | Preserve; later reuse is exploratory |
| Robot | Externally pretrained robomimic Lift PH BC-RNN plus project HOLD/latch harness | No policy training required |
| Stieger pilot | Four- and 13-source-person campaigns, three seeds each, recorded as complete | Verify detailed records; finish declared scaling |
| Pilot performance | Recorded dev mean AUC 0.7142 vs scratch 0.6883; 7/8 improved | Conditional cued endpoint, not timing evidence |
| Detailed evaluator | Tasks 002/003 implemented; synthetic verification recorded | Recover any real Colab output before rerunning; inspect it |
| Stream audit | Task 004 drafted | Execute on development inputs only |
| Ten reserved participants | Prior audit records isolation | Recheck actual provenance before any confirmation |

Do not infer a completed GPU evaluation from an open Colab tab, a passing
synthetic test, or a task receipt that only describes implementation.

## 3. Work order

### Review update after local Task 004 (2026-11-26)

The local audit produced 1,347 boundary rows (1,296 within-run joins and 51
run breaks), with matching generated-file hashes and unchanged evaluator pin.
These observations improve local reconstruction feasibility, not controller
validity. Review found hard-coded report conclusions, raw-file presence being
misreported as raw verification, a median-based splice test that misses a
single-channel jump, and gaps in cohort coverage validation. The DRAFT contract
also lets retrospective artifact labels reset controller state.

Execute `docs/coordination/004b_stream_audit_review_fixes.md` before broadening
the stream audit. Then run the prepared CPU audit over all expected 84 dev
sessions, preserving a separate evidence version. Do not freeze or implement
continuous controllers yet. Task 005 and the declared endpoint-scaling route
remain independent; this update does not justify retraining the pilot.

```text
Reconcile repository, receipts, and existing artifacts
               |
       +-------+-------------------+
       |                           |
005: detailed endpoint review    004 -> 004b fixes -> 84-session CPU audit
       |                           |
006: 44-source campaign          feasibility report + draft contract
       |                           |
007: endpoint protocol freeze     +--> optional separate timing extension
       |
008: reserved endpoint evaluation
       |
009: integrated report, slides, reproduction, release
```

The stream audit can run while the user runs Colab. One writer owns shared
code at a time. No GPU should wait for manuscript formatting, and no finished
job should run again merely because an agent lost conversational context.

### Task 005: reconcile and review detailed Phase 2 evidence

Before new computation, inspect existing receipts, checkpoint ledger and output
manifests. Recover completed detailed results if they exist. If absent, prepare
the existing Task 002/003 cell with a verified committed revision and hashes;
the user runs it. Reuse the six completed source checkpoints.

Acceptance:

- Reconstruct session/seed/participant summaries from full-precision trial
  records; verify legacy primary-result parity. Investigate discrepancies;
  specify numerical tolerance before accepting any platform differences.
- Verify shard metadata, hashes, calibration-only preprocessing/adaptation,
  session roles, missingness and reserved-subject exclusion.
- Review matched-ID 1s/2s comparisons on matched calibration and scored sessions.
  Keep full-eligible sensitivity separate from the matched comparison.
- Review separately calibrated visible-cue diagnostics. Keep incompatible
  clean 1s pre-cue neural controls explicitly unexecuted; do not reshape the
  frozen 2s classifier and call it the same control.
- Publish class-specific eligibility counts, calibration trial counts and
  endpoint interpretation. Final-duration AUC is an oracle diagnostic, not a
  causal predictor; new duration numbers require reproducible evidence.

Output: a compact review with PASS, FIX REQUIRED, or UNRESOLVED per check and
one authoritative artifact ledger. Strong cue discrimination changes the
interpretation; it is not itself proof of leakage or a new scaling veto.

### Task 004: establish stream feasibility, independently

Execute `docs/coordination/004_stream_validity_audit.md` as written. It authorizes
audit code and synthetic tests, not training or modification of source data.
Inspect chronology, overlap, filter startup, sample phase, labels, task changes,
artifacts and boundaries. Distinguish unknown intervals from deliberate REST.

Output: boundary evidence, duration diagnostics, feature-availability table,
provenance, and a draft measurement contract. Three local sessions establish
only local feasibility. If continuity cannot be recovered, report the exact
missing information and close that stream route for this release. Do not
manufacture continuous data by joining convenient trial fragments.

### Task 006: complete the declared 44-person source comparison

Proceed after Task 005 finds no unresolved integrity/calibration defect. The
recorded pilot already meets the frozen compute-allocation rule: >=0.02 mean
AUC gain over the stronger baseline and >=5/8 positive participant differences.
Do not add another performance hurdle after seeing the diagnostics.

Prepare a pinned, resumable user-run Colab cell for `scale_100pct`, seeds 0,1,2,
exactly 20,000 source updates each, effective batch 256, unchanged architecture,
labels and personal calibration budget. Confirm the scheduler actually selects
the conditional scale rather than dispatching pilot jobs again. Validate every
expected source and development shard from the manifest.

Preserve the frozen v2 config: its ordinary scale list contains only the pilot
scales, with `scale_100pct` separately conditional. Prefer supported CLI selection
of that conditional scale. If an execution config is necessary, version it
separately with the frozen parent hash and an explicit diff; do not modify the
original in place or relabel earlier checkpoints to evade resume checks.

Profile host RAM, loading throughput, GPU memory and update throughput before
the full job. If loading exceeds RAM, make a separately verified data-loader
change that preserves the specified samples/weights/budget; do not silently
discard participants. Use the current single GPU if adequate. Additional GPUs
are useful only if measured throughput justifies them and numerical/training
semantics remain documented. Do not optimize for utilization at the expense
of the experiment. Estimate runtime from measurements, not guesses.

Verify resume state and Drive recovery; continue valid jobs instead of
restarting. Retain all seeds, final checkpoints, adaptation evidence and logs.
Re-evaluate the eight development participants with the same primary protocol.
Report 4/13/44 source scales as a **fixed-update comparison**, not scaling to
convergence. No extra seeds, architectures, epochs or optimizer sweep.

Exit: three complete 44-source jobs and validated dev evidence, or an exact
artifact/runtime blocker. A disappointing 44-person result closes the scaling
question; it does not trigger a rescue campaign.

### Task 007: lock the final endpoint comparison and confirmation runner

Default cohort decision: use the ten reserved participants for the endpoint
study. The continuous audit does not hold this release hostage. Any continuous
method developed after viewing these participants' endpoint results must treat
them as already inspected, and use another untouched cohort for confirmation
or remain exploratory. Record this choice before unblinding.

Before scoring reserved outcomes, freeze a machine-readable protocol containing:

- One final pretrained source scale, chosen by mean participant dev AUC across
  all three seeds; exact ties prefer fewer source participants. This is a new
  documented selection rule, not a claim that it was historically preregistered.
- One primary comparator: the stronger classical/scratch method by dev cohort
  mean; exact ties prefer classical. Keep the other comparator secondary.
- All three neural seeds; fixed checkpoint/update and calibration budgets;
  unchanged primary +3999 ms endpoint and existing eligibility definitions.
- Exact session roles, preprocessing, metrics, aggregation, unscorable handling,
  and failure behavior. No per-person best-seed/model selection.
- Primary effect: equal-participant mean paired AUC difference against the
  frozen comparator. Show all participant differences and intervals obtained
  by resampling participants as paired units, preserving sessions and seeds
  inside each person. Freeze confidence level, replicate count and RNG seed.
  Treat other contrasts as secondary; do not select the best test contrast.
- Keep every reserved participant in the denominator table. If a primary pair
  is unscorable, mark the planned full-cohort analysis incomplete and report
  any available-case estimate separately. Do not silently remove that person.
- Code/config/checkpoint/split hashes and the complete test execution command.

Implement a separate confirmation entry point; do not relabel test people as
development or use `--allow-custom-subjects` to bypass development protections.
The detailed evaluator's unconditional test exclusion must remain intact.
Use explicit test manifests and authorization to ingest reserved data only
after the freeze. Test the runner on synthetic data and development fixtures,
including forbidden overlap, mutated artifacts and missing calibration.

Exit: reviewed frozen protocol and pinned user-run cell. No reserved signal
inspection is needed to implement or verify this runner.

### Task 008: evaluate reserved participants once

User runs the frozen confirmation cell after the freeze is reviewed. Verify
all required artifacts and roles before fitting; calibrate only on the allowed
earliest eligible session and evaluate later sessions without refitting.
Save immutable per-trial predictions and aggregation evidence, not just scores.

Report effect sizes, uncertainty, counts and every participant, including weak
results. Seeds and sessions do not increase the number of independent people.
A positive interval supports only the frozen cued cross-day endpoint claim;
an interval spanning zero is inconclusive, not proof of equivalence.

An interrupted job may resume under identical code/config/data. If a genuine
bug is discovered after unblinding, preserve the original outputs and disclosure,
fix it transparently and label the corrected analysis appropriately. Do not
pretend a rerun restores untouched-test status or tune methods on the failures.

Exit: final confirmation result, including a negative/inconclusive one, or a
documented inability to complete it. No new test-driven hyperparameter search.

### Task 009: integrate, reproduce, present and release

Create a new versioned report/release, preserving the existing frozen report
and evidence. Organize the narrative around the completed robot tradeoffs,
the cued transfer/scaling result, and the limits of request-timing measurement.
An audit-only stream result belongs in methods/limitations, not as a successful
continuous decoding experiment.

Required deliverables:

1. Report PDF and source, one-page findings summary, and concise limitations.
2. A presentation explaining data -> preprocessing -> EEG model -> request
   logic -> scheduler -> external robot policy -> evaluation. Mark trained
   weights, hand-written logic, source/target data roles and ownership clearly.
3. Figures from code: existing command/robot tradeoffs; source-scale AUC;
   participant paired effects; class-specific endpoint eligibility; matched
   controls. Do not create illustrative numbers that resemble measured results.
4. CPU route rebuilding tables from committed compact records; full EEG/GPU
   commands; separate native robot reproduction instructions with versions.
5. Checkpoint/data/log recovery manifest with hashes, locations and permissions;
   test an empty-directory restore. Large artifacts stay outside Git.
6. Updated README, START_HERE, STATUS, results index, attribution, dataset/model
   licensing notes and a ledger linking every headline number to its producer.
7. One representative existing video, identified by dataset/person/seed and
   original selection rule. Do not present the old video as Phase 2 control.

Run focused tests as code changes; run the relevant full suite at integration.
Verify a clean-checkout reproduction, manuscript/table consistency, PDF/slide
rendering, artifact hashes and remote revision after publication. Preserve
unrelated local files; stage explicit reviewed paths only. No submission to a
venue, public announcement, or live data collection is implied by release.

**Done means reproducible and honestly bounded, not statistically positive.**

## 4. Optional extension: one request-timing study, with its own stop rule

This is a separate follow-up, not necessary to finish Tasks 005-009. Retain
Task 004's draft as the starting point. Before execution, issue one explicit
task/config with input cohort, maximum candidate set and compute cap.

If stream feasibility passes, audit intended development sessions before
scoring, then compare the existing accumulator, one shorter-window decoder,
and one two-window accumulator. A shorter model needs a compatible separately
specified training recipe; the 2s checkpoint cannot silently become a 1s model.
Use equal calibration allowances and causal history. Include clock-only,
causally available structure-only, no-EEG and explicitly defined shuffle
controls. Experimental cues/outcomes unavailable to a controller are privileged
diagnostics, never hidden primary inputs. Stieger cued feedback remains cued
feedback even if its stream chronology proves reconstructible.

Before candidate scoring, freeze numerical false-start operating points,
minimum worthwhile coverage gain, allowable transition regression, comparison
metric and selection rule. These values are still unspecified and must not be
invented after seeing outcomes. Report achieved rates on later sessions rather
than retuning to match them. Count misses, onset delays, post-stop requests,
invalid time and busy rejections separately. Deliberate relaxation and intertrial
idle are distinct conditions, not interchangeable negatives.

Allow one development comparison and legitimate implementation repairs. If no
candidate improves the predeclared command metric over simple/structure controls,
publish that outcome and stop. A supervised sequence model is a later proposal,
not an automatic additional attempt. Do not promise that more data fixes a
failed mechanism, or that a negative pilot rules out every possible method.

Only a command-level improvement justifies additional robot replay. Freeze the
selected procedure before robot outcomes; retain policy/harness/physical criteria,
paired starts and schedules that control requested ENABLE time. Match at least
the selected method, baseline, always-HOLD, always-enable and a timing control.
Specify cohort x seeds x conditions before launch; reuse old runs only if all
inputs are identical. Report acquisition, continuous retention, unintended-state
motion, requested ENABLE, actual calls and latch overrides. Inference stays at
participant level. A lookup-table analysis is not a new coupled robot rollout.

No claim of live feedback benefit follows from this replay. Robot-policy
fine-tuning, new datasets, a foundation model, conformal safety, physical hardware
and live human experiments require separate questions and protocols.

## 5. Efficient execution contract

- Antigravity owns implementation and routine debugging. Model benchmark rank
  is not acceptance evidence; actual tests, data provenance and reviewed results
  decide whether work is correct. Codex reviews scientific decisions and compact
  evidence rather than supervising every terminal command.
- One bounded task at a time, each with allowed writes, inputs, exact acceptance
  tests, artifact paths and stop conditions. Prepare later tasks from this plan
  only after predecessor evidence resolves their inputs. Do not dispatch the
  entire roadmap as one unbounded autonomous job.
- Routine authorized local edits/checks do not need repeated permission. GPU
  runs, test-cohort access and publication must be explicit in the applicable
  task. The user runs Colab cells; no browser-control/token-heavy monitoring.
- Each GPU cell must preflight, use pinned code, resume completed work, save
  detailed logs to Drive, and print a compact status plus next command.
- Each receipt is <=250 words: status, paths, checks, evidence, deviations,
  blocker and next step. Update a small task ledger; do not paste full logs or
  the conversation into every model. Verify before describing a job as complete.
- Review gates: detailed evidence validity; final protocol before reserved
  access; final report/release. Repairs within an accepted task need no new
  research-plan debate. Escalate scope changes, not routine implementation.
- After a task passes, preserve its code and compact evidence in a reviewed
  commit when publication is authorized. Verify push; keep large artifacts in
  recoverable storage. No destructive repository synchronization.

## 6. Immediate Antigravity instruction

Read this roadmap and docs/AGENT_WORKFLOW.md. Reconcile existing receipts and
artifacts without rerunning completed jobs. Task 004's local run is complete;
execute Task 004b review fixes next and prepare its user-run 84-session CPU
audit cell. Prepare the bounded Task 005 evidence review and, only if real
detailed outputs are absent, the pinned user-run evaluation cell. Return the
compact receipt and reviewable diff. Do not launch 44-person training, access
reserved participants, modify frozen protocols, or publish changes in this task.
