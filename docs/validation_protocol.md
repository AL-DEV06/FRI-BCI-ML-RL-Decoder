# Development validation and later confirmation

Status: the CSP setting search is deferred in favor of the fixed
[offline artifact-cleaning experiment](offline_cleaning.md). This document
records the earlier procedure. Mario subsequently evaluated participants 6-10
in his frozen-model experiment, recorded in `decoder_comparison_2026-11-01.md`.
They are now inspected. Cleaner fitting uses runs 4/8; run 12 remains exploratory.

## Current development experiment

Participants 1-5 are the development group. Run 12 has already been inspected
and remains the fixed exploratory comparison for every development experiment.
Model selection uses runs 4 and 8 only, with two complete-run folds:

1. Fit CSP and shrinkage LDA on run 4; score run 8.
2. Fit fresh CSP and shrinkage LDA on run 8; score run 4.

The candidate grid in `configs/validation_plan.json` contains CSP components
2, 4, 6 crossed with regularization 0.1 and 0.3. Select the largest mean
balanced accuracy across participants and the two folds. Exact ties use the
listed order, starting with the existing 4-component/0.1 baseline. False
activations are reported separately and are not a hidden selection criterion.

Run selection separately for the pooled model and each individual model.
Reference, 8-30 Hz causal filter, channels, epoch timing, and LDA stay fixed.
All windows are retained. Prepared arrays can be reused because the searched
settings affect only the model; preprocessing has no fitted cross-run state.
Any future preprocessing search must prepare matching arrays for every setting.

The selection function rejects run 12 and unexpected participants. The runner
finishes and writes all selections to `selection.json` before fitting on both
development runs and scoring run 12. Each final model has a separate output
folder, configuration, metrics, predictions, and model file. The original
baseline outputs remain available for comparison.

From the project root, after preparing the baseline:

```powershell
.\.venv\Scripts\python.exe -m eeg_decoder.validation
```

Read `outputs/training_validation/report.md`. The full candidate/fold scores
and training/validation trial IDs are in `selection.json`. Selection scores
are optimistic because they choose the best of six settings. Two folds give
limited evidence about variability between recordings.

## Reserved confirmation experiment

Participants 6-10 were prospectively reserved in the historical plan
(`reserved_confirmation_subjects` in `configs/validation_plan.json`). This
development runner uses participants 1-5 only. Mario's separate confirmation
runner has since evaluated 6-10. The historical plan records the original
reservation. A future confirmation must identify a new uninspected cohort.

Before accessing those recordings, save a dated, reviewed protocol fixing the
algorithm, settings, channels, preprocessing, exclusions, metrics, success
criterion, and how all eligible participants will be reported. Do not select
participants after seeing their quality or scores. Prespecify handling of
unreadable files without replacing participants based on performance.

Two later questions require different protocols:

- For participant-specific decoding on new people, freeze one setting or the
  complete run-4/run-8 selection procedure using development evidence first.
  Calibration on the new person's runs 4/8 is permitted by that protocol;
  evaluate their run 12 once. This tests a calibrated workflow on new people.
- For decoding without calibration, train exclusively on development people
  and evaluate a frozen model on reserved people. Their runs 4/8 cannot be used
  for calibration or selection in that experiment.

Mario's `eeg_decoder.validate_decoder` records the completed confirmation
procedure. The historical development runner here provides development
evidence. Future artifact rules and success criteria need a frozen protocol
before accessing a new uninspected cohort.
