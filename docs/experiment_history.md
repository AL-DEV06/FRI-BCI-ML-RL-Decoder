# Earlier experiments and detailed decoder workflow

Historical development notes retained from the former root README. For the current frozen pipeline and reviewer entry points, start with the [project overview](../README.md). Earlier candidates below are not replacements for the frozen hand module.

# FRI-BCI-ML-RL-Decoder

Public EEG motor-imagery decoding research for simulated robotic-hand control using machine learning and reinforcement learning.

Mario's [completed studies and presentation materials](../research/mario/README.md) include the matched pickup experiments, irregular request replay and cross-day EEG confirmation.

See the [combined project handoff](integration_handoff.md) for the current
baseline, cleaning experiments and simulation interfaces. The
[contribution guide](../CONTRIBUTING.md) describes the repository layout and checks.

## RUKA-v2 hand in MuJoCo

The primary simulation development now uses the official RUKA-v2 hand
assets converted to MuJoCo. The [hand setup and training guide](../mujoco_hand/README.md)
covers the isolated environment, model download, OPEN/CLOSE/HOLD task,
PPO training and replay of the calibrated Ofner decoder predictions.
The first milestone is finger-pose control with an anchored base,
independent joint servos and disabled self-collision.

The active control vocabulary is REST/HOLD, OPEN and CLOSE. Forearm rotation
is deferred because the current simulation has no forearm rotation degree
of freedom.

The finalized hand-grasp research reference is **`hand_grasp_reference9_car_v1`**:
the `reference9_car` causal 8–30 Hz REST-aligned parent at 0.65 and an equal
source/local 0.3–3 Hz early MRCP child blend, calibrated with 18 trials/class.
See the [frozen module contract](frozen_hand_grasp.md) and
[versioned registry](../configs/hand_grasp_reference9_car_v1.json). Further decoder
changes belong to separate experiments; the v1 configuration and evidence stay fixed.

The separate [PerezBlanco wrist benchmark](perezblanco_wrist.md) evaluates
four-direction motor execution EEG with eight channels and isolated wrist
labels. It preserves the frozen Ofner hand module and keeps simulation disconnected.

The opt-in [dual EEG observation wrapper](mujoco_dual_bci.md) pairs these
offline MI/ME results through a joint-trial sampler and a separate 80-observation,
20-action RUKA environment. Wrapper checks and a 32-step PPO smoke run are
complete. The separate [CPU controller benchmark](mujoco_dual_bci_rl.md)
adds observation-only neutral/EMA baselines, native-control and synergy PPO,
matched normalization checkpoints and paired held-out simulation evaluation.
The 2026-12-02 pilot completed 300,000 steps per PPO variant. Classical EMA + PD
had the highest mean return; neither trained PPO variant beat the baselines.

The optional [parallel EEG monitor](eeg_hand_monitor.md) shows original
Ofner waveforms and frequency power beside the hand, with synchronized saved
decoder decisions. It also supports reproducible randomized signals derived
from early Ofner runs, with explicitly labeled optional demo commands.

## Earlier Isaac Lab simulation

The [Isaac Lab project scaffold](../simulation/README.md) provides an external
Franka lift task, training/playback launch plans, EEG command contracts and
evaluation interfaces. The external task and short PPO training now run on a
Brev L4, but the initial pilots did not learn a useful lift policy. See the
[first GPU run record](../simulation/cloud/brev_2026-11-01.md) and
[Brev/TACC runbook](../simulation/cloud/README.md).

## Robot-learning prototype

The CPU-runnable [grasp/hold policy prototype](../rl_policy/README.md) trains a PPO
controller for a small PyBullet gripper. It can evaluate the existing decoder's
saved predictions one trial at a time. This is an early task and interface
benchmark. The `simulation/` package supplies the current Isaac Lab scaffold
and causal EEG replay tools.

## EEG intent decoder

First milestone: load real public EEG, train a rest-versus-hand-imagery decoder,
and explain its errors on a recording it has not seen. Everything runs on CPU.

## Start on Windows

Run these commands in this project folder. The explicit executable path avoids
PowerShell activation-policy problems.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m eeg_decoder run
```

The 15 baseline EDF recordings (subjects 1-5, runs 4, 8, 12) are included under
`data/physionet/`. The loader reuses these recordings and downloads missing ones
with up to three downloads at a time. Installing dependencies or fetching missing
recordings requires internet access; processing the included subset does not.
See the [shared dataset guide](../data/physionet/README.md) for source attribution,
checksums, recording labels, and an example of opening the EEG waveforms.
The tested environment is Python 3.14.3 on Windows; `requirements-lock.txt`
records its exact package versions. Install that file instead of `requirements.txt`
to reproduce this environment. Point VS Code's Python interpreter at
`.venv/Scripts/python.exe` for editing and debugging.

For a guided setup and the included run/debug shortcuts, see the
[VS Code setup guide](vscode_setup.md).

You can also separate the stages:

```powershell
.\.venv\Scripts\python.exe -m eeg_decoder prepare
.\.venv\Scripts\python.exe -m eeg_decoder train
.\.venv\Scripts\python.exe -m pytest -q
```

## What the model sees

For these runs, the experiment instructs a person to rest, imagine opening and
closing their left fist, or imagine opening and closing their right fist.

| EDF annotation | Participant instruction | Our class |
|---|---|---|
| T0 | Rest within the task recording | REST (0) |
| T1 | Imagine opening/closing the left fist | HAND_IMAGERY (1) |
| T2 | Imagine opening/closing the right fist | HAND_IMAGERY (1) |

The label is the experiment instruction, not proof of a person's exact thought.
We preserve original left/right annotations for later analysis. We do not label
these trials as wrist flexion, twist, or an isolated grasp: this dataset does not
provide those labels. Runs 6, 10, 14 include foot imagery and are excluded here.
Rest comes from the same task recordings, not separate eyes-closed recordings,
which could introduce an easy but misleading difference between conditions.

Each training example is `[9 channels, 320 samples]`: 2 seconds at 160 Hz.
One window starts 1 second after each annotation onset. A window is skipped if
it would cross a state boundary or run end. This reduces cue-onset contamination,
but task cues can still influence results; it is a cue-based first benchmark.

## Processing and training

1. MNE reads EDF samples in volts and standardizes electrode names.
2. Select the fixed central channels in `configs/baseline.json`.
3. Subtract the mean of those selected channels at each sample.
4. Apply a causal, fourth-order Butterworth 8-30 Hz bandpass to each full run.
5. Extract labeled windows without crossing annotations.
6. Fit four CSP spatial features and shrinkage LDA on runs 4 and 8 only.
7. Evaluate once on held-out run 12, then compare with a majority-class model.

CSP learns combinations of electrodes whose signal variance helps distinguish
the two classes. LDA uses those features to predict a class and probabilities.
There is no normalization fitted to the complete dataset, no random split of
overlapping windows, and no model fitting on the held-out run.

This first experiment uses a pooled model and the SAME five people across train
and test, but different recordings. It does not test unseen-person performance.
For an additional subject holdout, copy the config to a new experiment config,
set `test_subjects` to `[5]`, choose a different `output_dir`, and run with
`--config path/to/your/config.json`. All runs from person 5 will be held out.
Keep each test partition fixed and tune only with validation inside training data.

## Read your results

Generated artifacts in `outputs/baseline/`:

- `results.md`: summary and per-person scores.
- `diagnostics.png`: confusion matrix and C3 spectra by class.
- `metrics.json`: complete metrics, actual package versions, and split trial IDs.
- `data_audit.json`: class counts, source files, and skipped windows.
- `metadata.json`: trace each example back to its subject/run/annotation.
- `test_predictions.json`: model output for each held-out window.
- `model.joblib`: trained CSP/LDA and its preprocessing configuration.
- `windows.npz`: prepared arrays `X` and `y`.

Balanced accuracy averages recall of rest and imagery; 0.50 is the binary
majority baseline when both classes are present. Macro-F1 considers missed
and incorrect predictions for both classes. In the confusion matrix, rows are
true classes and columns are predicted classes. `REST -> HAND_IMAGERY` is a
false activation: it matters when a robot could move during instructed rest.
This window fraction is not yet false commands per minute in continuous replay.

The spectral plot describes class-average EEG. Inspect the experimental cleaner
separately from this fixed baseline when evaluating artifact handling.

## Interface with your partner

The initial vocabulary is REST and HAND_IMAGERY. Agree on a simulator behavior
mapping with your partner separately. For example, hand imagery might *select*
a grasp primitive; that would be a mapped command, not decoded grasp imagery.

For later replay, a prediction message will contain the source subject/run,
window start/end times, intent, and probability per class. The current
`test_predictions.json` provides this structure for held-out windows, but it is
an offline export, not a real-time stream or accepted robot command. Probabilities
are uncalibrated; choosing a confidence cutoff needs validation.

Replay must use the exact channel order, selected-channel reference, and filter.
Carry SOS filter state across chunks; reset at each new recording, not each window.
The timestamp when a prediction becomes available is at least its window end,
plus computation delay. Never give the model annotation labels as input.

## Fixed baseline and preprocessing experiments

The original causal CSP–LDA pipeline in `configs/baseline.json` is the fixed
reference for future decoders. On exploratory run 12 it scored 49.3% pooled
balanced accuracy and 70.7% mean balanced accuracy across the five separately
trained participant models. The offline cleaner is a separate experimental arm.
For each new decoder, compare its performance with and without the cleaner
using the same evaluation split. See the
[paired evaluation protocol](offline_cleaning.md#paired-evaluation-for-new-decoders).

To reproduce the original offline cleaning experiment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-offline.txt
.\.venv\Scripts\python.exe -m eeg_decoder.offline_cleaning
```

It combines zero-phase filtering, provisional ICA exclusions, AutoReject with
spherical-spline interpolation, and Ledoit-Wolf CSP covariance. Outputs include
window retention and fixed-arm comparisons. See the [offline cleaning guide](offline_cleaning.md)
for the exact steps, ICA review requirements, and why this cannot serve as live
replay preprocessing. The original causal decoder remains the reference above.

For the separate fixed 150 microvolt peak-to-peak experiment (consensus through
0.6; repair candidates up to 19/64 channels), use:

```powershell
.\.venv\Scripts\python.exe -m eeg_decoder.offline_cleaning --config configs/offline_cleaning_150uv.json
```

Results go to `outputs/offline_cleaning_150uv`. ICA already used a 1 Hz high-pass;
the new config makes this explicit. See the guide for repair limits and retained
windows that still contain flagged channels.

The previous training-only CSP search is deferred; its code remains available:

```powershell
.\.venv\Scripts\python.exe -m eeg_decoder.validation
```

Run the baseline first to prepare its windows. Validation swaps whole runs 4
and 8, selects from six CSP settings, then refits on both runs for the fixed
exploratory run-12 comparison. Results go to `outputs/training_validation/`.
Participants 6-10 were already evaluated in Mario's frozen-model experiment and
are now an inspected cohort. This command uses only participants 1-5.
See the [validation protocol](validation_protocol.md)
for selection rules, limits, and the distinction between calibrated and
uncalibrated evaluation on new participants.

To inspect extreme raw-amplitude flags with surrounding annotations and compare
the pooled model with one model per participant, run the baseline first, then:

```powershell
.\.venv\Scripts\python.exe -m scripts.compare_individual_baselines
```

The report, 17 selected flag plots (for the current subset), comparison chart,
and separate model artifacts go to `outputs/individual_comparison/`. The script
verifies that reprocessed EDF windows match the prepared arrays and that the
individual models use the same test trials as the pooled model. All models
retain the existing settings and all windows. This is an exploratory comparison:
individual training uses fewer examples, and the test recordings have already
been inspected. It does not isolate pooling from training-set size.

To reproduce Mario's development/confirmation experiment, install the optional
covariance baseline and choose a new output directory:

```powershell
python -m pip install -r requirements-riemannian.txt
python -m eeg_decoder.validate_decoder --output outputs/decoder_validation_001
```

The recorded experiment selected a model family on subjects 1–5 (fit run 4,
validate run 8), then evaluated subjects 6–10 after individual calibration on
runs 4/8. Those results have been inspected. Reproduction is a repeat of that
experiment. A future confirmation needs a new, documented uninspected cohort.
The current result is recorded in [decoder findings](decoder_comparison_2026-11-01.md).

The [tangent-space experiment](riemannian_experiment.md) compares the fixed
CSP–LDA reference with tangent-space LDA using causal preprocessing and the
150 µV offline cleaner. It also documents a local causal replay smoke test.

The separate [Ofner2017 experiment](ofner2017.md) extends these model
families to three imagery classes, REST, HAND_OPEN and HAND_CLOSE, using a
fixed run split and an optional adapted cleaner comparison.

The [Ofner hierarchy experiment](ofner_hierarchy.md) uses an 8–30 Hz
REST/MOVEMENT parent and a confidence-gated 20–30 Hz OPEN/CLOSE child, compared
with an 8–30 Hz child on the same parent decisions.

The [band and gate search](ofner_band_search.md) selects two combinations
from five child bands and five movement thresholds using training-run
validation, then compares those finalists with and without the frozen cleaner.

The primary Ofner candidate for the original same-participant comparison is recorded in
[`configs/ofner_primary.json`](../configs/ofner_primary.json): cleaned 8–30 Hz
REST/MOVEMENT parent, 0.65 movement gate, and 15–25 Hz OPEN/CLOSE child.
This choice prefers fewer false activations during rest among the two
finalists. The registry pins the existing pooled and individual artifacts;
it does not change experiment commands or connect the model to live replay.

The [Ofner leave-one-subject-out experiment](ofner_loso.md) evaluates this
hierarchy across participants with causal preprocessing and a cleaner transferred
from the training group. Each fold scores a different held-out participant.

The [Ofner calibration comparison](ofner_calibration.md) uses a single
calibration run from each held-out person to compare rest alignment, a tangent
LDA intercept shift, and a subject-specific movement threshold.

For a **new participant**, the [primary primer](../configs/ofner_new_participant.json)
uses causal filtering and Riemannian rest alignment. Six labeled REST windows
from the first run define separate covariance references for the parent and
child. The [child feature experiment](ofner_child_sweep.md) keeps this
parent fixed and tests independent movement features and executed-movement training.

The [Ofner temporal replay](ofner_temporal.md) compares the fixed raw gate
with confidence margins, K-of-N confirmation, and EMA with hysteresis on
overlapping windows from continuous recordings.

The [Ofner child architecture comparisons](ofner_child_pivots.md) test
causal MRCP features and few-shot OPEN/CLOSE adaptation with that same
macro decoder, plus a separate left/right fist imagery control.

The [sensorimotor montage comparison](ofner_montage.md) keeps the causal
early MRCP blend and 0.65 gate settings fixed while comparing 9-, 8-, 15- and
22-channel montages, selected-channel CAR versus native reference, and the
conditional 15-channel parent / 22-channel child. Simulation stays disconnected.

Compare pooled CSP/LDA with a separately calibrated model for each person using
the same held-out run and unchanged preprocessing:

```powershell
python -m eeg_decoder prepare --config configs/baseline.json
python -m eeg_decoder.compare_subjects --config configs/baseline.json --output outputs/subject_comparison
```

The output directory must be new. This exports per-person models compatible
with the replay adapter and metrics for both approaches on identical windows.
Use each model only with its calibration subject. This is an exploratory
diagnostic on the previously inspected test run, not independent confirmation
or proof of improvement. It does not select hyperparameters using test scores.

Read `results.md` and identify which errors dominate. Inspect a few original
windows and annotations using their metadata. Then compare the same fixed
protocol with a Riemannian baseline, followed by a separate subject-holdout
experiment. Only after those checks add continuous replay and command filtering.
Synthetic tests verify software behavior; they do not establish EEG performance.

## References

The [literature reference summary](literature_reference_summary.md) covers
all 18 sources cited in the literature review, with citation mappings, methods,
findings, limitations, verified links, and project relevance.

- [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/)
- [MNE CSP motor-imagery example](https://mne.tools/stable/auto_examples/decoding/decoding_csp_eeg.html)
- [MNE EEGBCI loader](https://mne.tools/stable/generated/mne.datasets.eegbci.load_data.html)
- [SciPy causal SOS filtering](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfilt.html)
