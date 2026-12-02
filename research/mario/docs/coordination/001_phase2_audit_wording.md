# Task 001: correct the preserved pilot audit's interpretation

Status: READY FOR SEPARATE IMPLEMENTATION DISPATCH. Do not execute in Task 000.
Coordinate first if another agent is editing the same files.

## Inputs

- `analysis/audit_phase2_v2_bundle.py`
- `results/phase2_v2_cued_ud_2026-11-21/audit_summary.md`
- Companion protocol audit and hash manifest in that results directory
- `docs/PHASE2_EEG_SCALING_HANDOFF.md` for frozen endpoint definitions

Pilot: 13-person AUC 0.7142, scratch 0.6883, gain +0.0258, positive differences
in 7/8 development people. Preserve metrics and original Colab evidence. Passing
the compute-allocation rule does not establish improved request timing.

## Corrections

1. Pre-cue classical AUC 0.5016 does not prove zero leakage. State that this
   control shows no clear mean above-chance discrimination for that classical
   model. Neural controls remain open.
2. Early exclusions mean feedback ended before the endpoint, often on cursor
   target hits. Do not equate these with brief intentions. Primary performance
   is conditional on endpoint eligibility. Preserve class-specific counts.
3. Berlin is irregularly cued continuous imagery, not self-paced or uncued.
   Already-inspected Berlin outcomes are exploratory for new method development.
4. The 1s sensitivity changes both window timing/length and eligible population.
   It does not isolate a window-length effect. Recommend a common-trial-ID
   comparison alongside full-eligible analysis in a later task.
5. Label calibration duration as full-session span. Preserve actual calibration
   trial counts and do not invent a shorter duration.

## Acceptance and boundary

Edit the generator and derived explanatory audits consistently. Refresh hashes
for changed generated files using the existing manifest convention. Do not change
preserved source evidence, checkpoints, configs, EEG code, or notebooks. Preserve
the existing uncommitted preservation package and unrelated work.
Run the relevant existing bundle/hash check. Return diff summary, evidence paths,
and remaining interpretation issues in at most 250 words.
Stop at a reviewable diff: no commit/push, training, download, new model, or
reserved-test access in this task.
