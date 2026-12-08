# Combined EEG and simulation handoff

Updated 2026-12-02. RUKA-v2 MuJoCo development is on
`codex/mujoco-ruka-v2`. The branch `codex/ofner-decoder-experiments-20261130`
extends `codex/integrate-eeg-experiments`, which combines Angel's EEG work
with Mario's `codex/isaaclab-project-scaffold` at `376927c` and
`codex/rl-grasp-hold-prototype` at `bf089b4`. The original contributor commits
are retained in the merge history.

## Current hand simulation

The primary simulation path is now `mujoco_hand/`. It converts the pinned
official RUKA-v2 URDF and meshes to a 21-joint MuJoCo model and trains an
18-action finger pose controller for OPEN/CLOSE/HOLD. The first task uses
an anchored base, independent position servos and disabled self-collision.
Wrist/base actuator targets stay neutral. The setup and training commands
are in `mujoco_hand/README.md`.

The active decoder/simulation vocabulary is REST/HOLD, OPEN and CLOSE.
Forearm rotation is deferred because the current simulation has no forearm
rotation degree of freedom.

An opt-in dual EEG environment is now in `mujoco_hand/dual_bci_env.py`:
80 observations, 20 actions (18 finger joint servos + base_pitch/wrist_yaw),
with the separate base_yaw neutral. It resamples complete frozen Ofner and
PerezBlanco trial outcomes via `dual_eeg_sampler.py`; this is a hybrid MI/ME
emulator from independent cohorts. It preserves within-module gate/child
dependence, not measured temporal or cross-module brain correlations. See
`mujoco_dual_bci.md` for the contract and verified checks. Two 16-step PPO
rollouts passed without saving a model. The separate CPU benchmark now adds
neutral/EMA baselines, ten-frame native and synergy PPO, matched normalization
checkpoints, and paired simulation evaluation. See `mujoco_dual_bci_rl.md` for
the protocol and the local dated output report for measured results.

The separate `codex/mujoco-eeg-monitor` work adds a companion EEG display,
sample-clock-synchronized replay of saved Ofner decisions, and reproducible
randomized surrogates from development runs. Synthetic episode exports default
to HOLD; the continuous demo uses explicitly labeled scheduled commands, a
1.5-second initial HOLD and 0.75x playback. Neither synthetic path performs
decoder inference. See `eeg_hand_monitor.md` for setup and scope.

The adapter consumes the saved early MRCP few-shot decoder's emitted
`output` field. Each test trial becomes a separate simulation episode,
and its ground-truth label is reserved for evaluation. The 100,096-step
PPO pilot reached 40% OPEN and 40% CLOSE pose success on ten clean-command
episodes per class, and 100% HOLD success. A scripted pose reference
passed all three commands in its initial smoke check. These are initial
pose-control results. Object interaction and tendon transmission require
further implementation.

## Current Ofner decoder work

The finalized hand-grasp module for this phase is
`configs/hand_grasp_reference9_car_v1.json`, selected variant `reference9_car`.
It uses nine-channel CAR, a causal REST-aligned 8–30 Hz parent at 0.65, and
the causal 0.3–3 Hz early MRCP source/local child blend with equal probability
weights. Six run-1 REST trials supply target alignment; runs 2–4 supply 18
OPEN and 18 CLOSE calibration trials. Further tuning is deferred; future
changes require separate experiments/versions and explicit promotion.
`frozen_hand_grasp.md` records the contract, preserved results, and checksummed
five-fold model bundles under `outputs/hand_grasp_reference9_car_v1/`.
The common primer in `configs/ofner_new_participant.json` retains its earlier
beta-child reference for historical experiments. `configs/ofner_primary.json`
remains the historical cleaned same-participant candidate.

The current experiments cover Ofner people 1–5, independently numbered from
the PhysioNet sample. Every one of these Ofner participants has now informed
development. Reported held-person results are exploratory. The detailed
protocols and results are recorded in these guides.

- `ofner2017.md` describes the three-class imagery data, downloads, units,
  timing and paired cleaner experiment.
- `ofner_hierarchy.md` and `ofner_band_search.md` describe the parent/child
  comparison and training-run selection of child bands and thresholds.
- `ofner_loso.md` and `ofner_calibration.md` cover held-person evaluation,
  donor-cleaner transfer, REST alignment and calibration of the parent gate.
- `ofner_child_sweep.md` compares independent child bands and windows with
  imagery-only, executed-movement and combined training. Child-only BA was
  53.0% for the fixed reference and 52.8% for the combined sweep.
- `ofner_temporal.md` covers continuous causal replay, overlapping windows,
  child confidence margins, K-of-N confirmation, EMA and hysteresis. In the
  matched overlap comparison, EMA with 2-of-3 confirmation reduced REST
  false activation from 17.1% to 13.0% and increased movement holds from
  65.7% to 80.3%.
- `ofner_child_pivots.md` covers causal MRCP features and few-shot child
  calibration. An early MRCP source/local blend using 18 OPEN and 18 CLOSE
  calibration trials reached 56.4% child-only BA on later runs, versus 50.3%
  for its paired zero-shot MRCP model. Wrong subtype per true movement fell
  from 19.2% to 13.9%. This passed the recorded follow-up screen.
- `ofner_montage.md` compares the locked early MRCP blend across 9-, 8-,
  15- and 22-channel sensorimotor montages, CAR/native reference, and two
  conditional 15-channel parent / 22-channel child combinations. All exact
  labels were present in the 50 recordings. The 9-channel baseline reproduced
  at 56.4% child BA and 44.4% system BA; none of seven alternatives passed
  the requested screening rule. Keep the nine-channel reference. Results
  and independent audits are in `outputs/ofner2017_montage_20261201/`;
  simulation remains disconnected from this comparison.
- `perezblanco_wrist.md` records the isolated four-direction EEG-only motor
  execution benchmark, with continuous visual feedback (not imagery). Five
  metadata-verified right-handed people supply 1,000 held-person movement
  trials plus 1,000 matched REST windows. The native MRCP blend led eight
  variants at 48.0% child BA / 35.3% system BA; CAR primary scored 47.6% /
  34.8%. Axis accuracy was 60.3%, with 79.6% polarity conditional on the correct
  axis. Native movement HOLD was 58.6%, REST false activation 7.9%, and 49.0%
  of forwarded movements chose a wrong direction. Results and wrapper profile
  are in `outputs/perezblanco2026_wrist_20261201/`. The Ofner hand freeze is
  unchanged and no wrist model is connected to simulation.

The training and evaluation entry points are the matching modules under
`eeg_decoder/`. The Ofner GDF recordings, model artifacts, replay traces and
generated outputs are local assets. A collaborator can download the imagery
subset with `python -m eeg_decoder.ofner_download` and the execution pilot
with `python -m eeg_decoder.ofner_execution_subset`. The project uses the
publisher checksums and records local hashes. The documented output folders
and artifact paths are created by running each experiment in order.

The current decoder check on 2026-11-30 passed 66 tests and 8 subtests.
The optional CPU RL group was skipped because its dependencies were absent.
`pip check` passed and all 15 shared PhysioNet EDF checksums matched.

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
