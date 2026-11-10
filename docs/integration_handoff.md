# Combined EEG and simulation handoff

Updated 2026-11-10. The review branch `codex/integrate-eeg-experiments` combines
Angel's EEG work with Mario's `codex/isaaclab-project-scaffold` at `376927c` and
`codex/rl-grasp-hold-prototype` at `bf089b4`. The original contributor commits
are retained in the merge history.

## Baseline and cleaner

The fixed reference is `configs/baseline.json`, with nine central channels,
causal 8-30 Hz filtering, four CSP features and shrinkage LDA. Fit runs 4/8 and
evaluate the already inspected run 12. Subjects 1-5 scored 49.3% pooled BA and
70.7% mean BA across individual decoders.

The separate experimental cleaner uses 64 channels, 1-40 Hz filtering for ICA
fitting, provisional frontal-proxy ICA exclusions, then 8-30 Hz filtering and
AutoReject repair/rejection before selecting the nine decoder channels.
`configs/offline_cleaning_150uv.json` fixes both screening thresholds at 150
microvolts peak-to-peak, expands consensus to 0.6 and permits repair candidates
up to 19 of 64 channels. Ledoit-Wolf is used for CSP covariance.

That experiment retained 149/150 test windows. Pooled accepted BA was 52.3%
and mean individual accepted BA was 70.0%. Counting rejected windows as
unsuccessful gives 52.0% pooled and 69.3% mean individual. Six retained windows
still had unrepaired flags. See `offline_cleaning.md` for interpretation and
paired evaluation of future decoders.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-offline.txt
.\.venv\Scripts\python.exe -m eeg_decoder run --config configs/baseline.json
.\.venv\Scripts\python.exe -m scripts.compare_individual_baselines
.\.venv\Scripts\python.exe -m eeg_decoder.offline_cleaning --config configs/offline_cleaning_150uv.json
```

Generated output folders contain predictions, models, figures and rejection
audits. They stay local and are reproduced with the commands above. The deferred
CSP validation search is retained as historical experiment code.

## Mario's interfaces

- `eeg_decoder.compare_subjects` exports pooled and per-person decoder artifacts
  compatible with the causal replay adapter. See `decoder_comparison_2026-11-01.md`.
- `simulation/src/fri_bci_sim/streaming.py` replays recorded EEG with causal
  filter state and produces timestamped estimates. Ground-truth annotations
  are reserved for evaluation.
- `eeg_decoder.evaluate_replay` evaluates saved command traces against EEGBCI
  annotations. See `bounded_replay_evaluation.md` and `simulation/README.md`.
- `simulation/` contains the Isaac Lab Franka/cube scaffold and GPU run records.
  `rl_policy/` contains the earlier CPU PyBullet proxy.

Use the causal baseline or `compare_subjects` export for the current replay
adapter. Offline cleaner outputs use future samples and a separate artifact
format. Connecting a cleaned decoder to streaming requires a distinct causal
implementation and compatible export. Physical EEG-command-to-policy execution
and measured outcomes remain the integration task described in Mario's handoffs.

## Cohort chronology

Subjects 1-5/run12 are repeatedly inspected development evidence. Mario also
evaluated subjects 6-10 after freezing model-family selection, reporting 59.3%
individual and 57.3% pooled CSP BA after subject-specific calibration. That
cohort is now inspected. Historical configs referring to it as reserved record
the earlier plan. Freeze a new cohort and protocol before future confirmation.

## Working together

Use feature branches and pull requests. `CONTRIBUTING.md` documents setup,
optional dependencies and checks. `AGENTS.md` records shared repository rules.
Mario's original handoffs remain as chronological records. Consult this file
for the combined baseline and cleaning decisions.

## Integration verification

The combined local check passed 45 tests and 8 subtests. The optional CPU RL
test module skipped because its environment dependencies are absent. The
15 tracked EDF checksums matched the manifest, and `pip check` found no broken
requirements in the decoder environment. GPU execution and optional CPU RL
training require their separate runtimes.
