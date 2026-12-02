# Confirmation and December 2 finish plan

Issued November 30, 2026 by Codex after independent campaign review. Target a complete manuscript and reproduction package on December 2; December 3 is contingency for actual execution or packaging failures. These are work targets, not guaranteed run durations.

## Current evidence

Codex verified all 93 packaged hashes in `results/phase2_capacity_budget_006B_v2_2026-11-30/`, checked completed state and prescribed step count for all 12 jobs, verified the full evaluation files against each output manifest, and independently recomputed primary AUC from the saved trial records for all four recipes. Reaggregation was session -> seed -> participant -> equal-participant cohort. All eight dev people were represented, with no reserved people in the exported records. Review output is `outputs/agent_bridge/007_codex_campaign_review_2026-11-30.json`.

| Recipe | Pretrained AUC | Architecture-matched scratch AUC |
| --- | ---: | ---: |
| A small 20k | 0.736394 | 0.688298 |
| B small 100k | 0.734398 | 0.688305 |
| C wide 20k | 0.699272 | 0.703911 |
| D wide 100k | 0.696988 | 0.703916 |

A beats matched scratch in 8/8 development people, mean paired gain 0.048097. Earlier 4/13-source means were 0.689587/0.714168. Longer training gave no mean improvement in this tested comparison. This does not establish convergence or saturation. Wider transfer performed worse under the fixed personal-calibration procedure; the mechanism is unresolved. Report the change from pilot A100 to RTX 5060 and measured precision/environment differences in the scaling comparison.

Training and development evaluation are complete. Use the working local RTX 5060 environment for confirmation. Colab/SSH setup is outside the critical path.

## Task 007: implementation deliverable before reserved-data access

Antigravity owns the confirmation runner, focused regression checks, artifact recovery and packaging. Codex owns the scientific selection and independent review. Read AGENTS.md and preserve unrelated changes. This task authorizes local implementation and synthetic/development verification. Return the protocol, exact execution command and compact receipt for review before downloading or inspecting reserved EEG signals.

Write a machine-readable confirmation protocol implementing the decisions below. This is a selection protocol defined after development results and before reserved evaluation; record that chronology explicitly.

### Fixed model and comparator decisions

- Candidate set is the completed 4-source and 13-source pilot plus all A/B/C/D recipes. Select highest full-precision equal-participant development AUC averaged over all three seeds. Exact ties prefer fewer source updates, then fewer parameters, fewer source participants, then stable recipe name. This selects **A_small_20k**, 44 sources, f1=8/f2=16, seeds 0/1/2, final 20,000-update checkpoints. Embed all three checkpoint SHA-256 values from the independent review.
- Primary comparator is the stronger development baseline family across classical, small scratch and wide scratch. Collapse repeated evaluations of identical scratch recipes as repeats, not distinct candidate methods. This selects **wide scratch EEGNet f1=32/f2=64**, approximately 0.7039 development AUC.
- Report architecture-matched **small scratch** as a prespecified secondary comparison to isolate the benefit of pretraining at fixed architecture. Classical is another secondary comparison. All neural methods use seeds 0/1/2. The primary wider-scratch contrast measures performance against the stronger baseline and is not a pure pretraining ablation.
- No source-model training is required. Fresh personal adaptation and scratch fitting are required for each reserved person.

### Fixed data, calibration and scoring

- Reserved people are exactly `[5,6,15,18,20,27,28,34,50,54]`; resolve the 98 expected sessions from the existing split and Figshare manifest. Verify actual identifiers, manifest coverage and provenance before fitting. Validate existing local inventory without opening reserved signals during Task 007.
- Reuse the v2 binary UD endpoint: tasknumber=2, target 3 positive versus target 4 negative, one trailing 2.0-second decision ending +3999 ms, both ends in feedback, unchanged artifact/eligibility rules. Preserve the 9-channel causal preprocessing.
- Calibration is the chronologically earliest session with both eligible classes under the existing rule. Record every skipped earlier session and reason. Use only that session for alignment, classical fitting and neural adaptation. Score all later sessions without refitting. All methods receive identical eligible trial IDs and labels.
- Neural adaptation stays at 200 updates, batch 32, LR 0.0005, weight decay 0.0001. Reuse the existing implementation and document its optimizer/precision behavior. Use the same local runtime and precision policy across confirmation methods.
- Calculate full-precision ROC-AUC within each eligible later session and seed. Average sessions within seed, seeds within person, and people equally. Preserve all predictions and session-level values. Do not compute the primary endpoint by pooling trial rows across people.
- Record class-specific calibration/evaluation eligibility, early-ended trials, artifact exclusions and single-class sessions. Unscorable sessions remain in the denominator table. Average AUC over scorable sessions under the existing rule, reporting their coverage. If any person lacks a valid primary paired estimate, mark full-cohort confirmation incomplete and report available-case results separately. Never silently replace a person or choose a favorable seed.

### Primary inference and decision

- Primary effect is the equal-person mean of A-small-pretrained minus wide-scratch AUC. Resample the ten paired participant differences with replacement, 20,000 bootstrap replicates, NumPy default_rng seed 20261130. Report the percentile 95% interval, mean difference and all ten paired differences. Sessions and training seeds stay inside their participant.
- Interpret a lower interval bound above zero as support for improvement on this declared endpoint and cohort, with the small cohort limitation stated. An interval spanning zero is inconclusive. Report secondary contrasts descriptively; do not substitute the most favorable test comparison for the primary contrast.
- Compute no new test-driven model searches. Report every completed development recipe. Successful delivery is a reproducible result, including negative or inconclusive outcomes.

### Runner and acceptance

- Use a separate confirmation entry point and explicit test manifest. Preserve the development evaluator's reserved-subject refusal.
- Test forbidden cohort overlap, wrong model/config/checkpoint hash, missing calibration, single-class session, paired participant aggregation, immutable resume signatures and interrupted output recovery using fixtures/dev data.
- Produce a freeze manifest containing protocol hash, source split/raw manifest hashes, code hashes for preprocessing/training/confirmation dependencies, three checkpoint hashes, environment versions, exact command and timestamp. A hashed source snapshot is acceptable if code publication is pending.
- Before unblinding, Codex reviews this concrete implementation and freeze manifest. Then Task 008 executes the reviewed command, permitting resumptions with identical inputs/code. Save raw per-trial predictions and outputs before interpretation. Disclose any genuine post-unblinding bug and preserve original outputs.
- Verify available disk and actual missing download sizes. The claimed approximately 15-minute evaluation time is unmeasured for the full 98-session recovery plus fitting workflow. Stream conversion with bounded scratch space, and use verified durable backups before cleanup. Do not estimate ingestion time from GPU adaptation speed.

## Work schedule and ownership

### November 30: lock and prepare

Antigravity implements Task 007 and returns a reviewable runner, protocol and focused tests. Codex reviews them and finalizes the freeze. Antigravity also verifies off-machine recovery of completed source checkpoints and compact evidence. Manuscript methods and completed results can be assembled concurrently without reserved results.

### December 1: confirmation and full manuscript draft

After freeze review, Antigravity runs Task 008 on local GPU, saves immutable evidence and produces participant tables/figures. Codex independently checks aggregation and writes interpretation, abstract and limitations. Aim for a complete draft by end of day. Failure to recover a test session is a specific execution blocker to diagnose, not permission to shrink the cohort.

### December 2: reproduction and delivery

Antigravity rebuilds tables/figures from compact records in a clean checkout, checks environment/recovery instructions, renders report and slides, and prepares explicit reviewed commits. Codex checks claims, references, figures and evidence links. Deliver PDF/source, slides, one-page findings, reproducible compact evidence, source checkpoint recovery manifest, updated README/STATUS and verified remote commit. Preserve large full records and logs with verified recovery locations.

December 3 is contingency for technical fixes and final review. If confirmation remains concretely blocked, deliver the completed development-and-robot report with that limitation and the exact blocker. Avoid filling missing confirmation results with estimates.

## Paper scope and corrections

The paper reports two completed recorded-EEG robot studies and a new cued cross-day transfer/scaling study. New Stieger models have not been tested for robot request timing. Describe the externally pretrained robomimic policy and project-built command/scheduler/latch logic accurately.

Use five evidence groups: existing robot tradeoffs; 4/13/44-source development AUC; width/budget contrasts and compute; reserved paired effects; eligibility and matched controls. A stronger scientific headline depends on confirmation. Keep visual-target and feedback confounds, endpoint survival conditioning, small participant counts and selection chronology explicit.

The completed 84-session stream audit is a methods/limitations result. Antigravity reports 13 problematic joins in eight sessions, requiring reconstruction or explicit breaks before continuous decoding. Preserve those findings without extending this deadline into a new continuous-controller experiment. No new source-training recipes, datasets or robot-policy training are needed for this finish pass.

## Immediate message to Antigravity

Implement Task 007 from this file now. The campaign review passed the file-integrity and independently reaggregated primary-metric checks. Select A_small_20k, use wide scratch as primary comparator and small scratch as secondary. Return the confirmation protocol, pinned runner, exact local command, focused-test evidence and a receipt under 250 words. Reserved signals are opened only after the freeze review. Start manuscript packaging in parallel with existing evidence.
