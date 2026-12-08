# EEG and hand replay in separate windows

The optional EEG monitor opens alongside MuJoCo. Both windows follow the
simulation's sample clock. The EEG plot runs in a separate process and may
drop display updates to keep plotting from blocking physics. Closing either
window ends the combined session. This is visual replay of independent
episodes, not a live acquisition system or a new decoder accuracy experiment.

## Run the prepared local examples

From the project root, install the optional display dependencies in the
MuJoCo interpreter. The EEG environment remains separate.

```powershell
.\.venv-mujoco\Scripts\python.exe -m pip install -r requirements-mujoco-eeg.txt
.\.venv-mujoco\Scripts\python.exe -m mujoco_hand.view --eeg-replay outputs/eeg_hand_monitor/recorded_s001.npz
```

The recorded example was prepared locally from S001's 108 held-out MRCP
decisions. It shows their matching original Ofner EEG. Add
`--policy outputs/ruka_v2/ppo_pose_100k_seed0/policy.zip` to use the existing
PPO pilot instead of scripted finger targets. Assets and a policy must be
prepared as described in [the hand guide](../mujoco_hand/README.md).

For a randomized signal demonstration with scheduled OPEN/CLOSE/HOLD commands:

```powershell
.\.venv-mujoco\Scripts\python.exe -m mujoco_hand.view --eeg-replay outputs/eeg_hand_monitor/synthetic_s001_seed97_demo.npz
```

These bundles are generated files and stay outside Git. To reproduce them on
another computer, use the export commands below after downloading Ofner data
and reproducing the [few-shot decoder experiment](ofner_child_pivots.md).

## Recorded participant collection

The local collection contains `recorded_s001.npz` through
`recorded_s005.npz` in `outputs/eeg_hand_monitor/`: 108 episodes per
participant, 540 total. Each episode retains nine channels at 512 Hz for
nine seconds, as float32 raw, unit-corrected samples in volts. The source
trials are from runs 5-10, matched to the saved
`mrcp_early_blend_18` predictions for that participant.

To switch participants, change the filename after `--eeg-replay`. For
example, open participant 2 in both windows with:

```powershell
.\.venv-mujoco\Scripts\python.exe -m mujoco_hand.view --eeg-replay outputs/eeg_hand_monitor/recorded_s002.npz
```

`outputs/eeg_hand_monitor/recorded_manifest.json` records the collection's
hashes, source provenance and full original fold splits, including the
alignment, calibration and test trial IDs. It checks that the replay IDs
match the saved test IDs and exclude target calibration and alignment IDs.
Each fold uses target run 1 for REST alignment, runs 2-4 for the 18-per-class
child calibration, and runs 5-10 for scored replay. The other four
participants' runs 1-8 supplied source training.

These bundles are for replay and assessment of an already inspected
development cohort. For model fitting, use the original training and
calibration recordings with the declared fold splits; keep these target
test excerpts out of fitting and tuning. Splits are fold-specific: one
participant's test runs can supply source training in another fold. Do not
randomly pool excerpts into a new train/test split or treat the collection
as independent confirmation data. Participants S006-S015 have no local
recordings or matched predictions and remain unexamined.

To recreate missing bundle files from existing local recordings and saved
predictions, run this loop from the project root. It preserves existing
files; the exporter also refuses to overwrite an output. This loop recreates
the bundles only, not the collection audit manifest.

```powershell
foreach ($subject in 1..5) {
    $participantId = '{0:D3}' -f $subject
    $replayPath = "outputs/eeg_hand_monitor/recorded_s$participantId.npz"
    if (Test-Path -LiteralPath $replayPath) {
        Write-Host "Keeping existing $replayPath"
        continue
    }
    $predictionPath = "outputs/ofner2017_child_pivots/02_few_shot/held_$participantId/mrcp_early_blend_18.json"
    .\.venv\Scripts\python.exe -m eeg_decoder.export_hand_replay --predictions $predictionPath --output $replayPath
    if ($LASTEXITCODE -ne 0) {
        throw "Replay export failed for participant $participantId"
    }
}
```

## Prolonged continuous synthetic loop

The prepared `outputs/eeg_hand_monitor/synthetic_loop_10min_seed97_hold1p5.npz`
contains ten minutes of generated signals and repeats until either window
is closed. Start it from the project root:

```powershell
.\.venv-mujoco\Scripts\python.exe -m mujoco_hand.view --eeg-replay outputs/eeg_hand_monitor/synthetic_loop_10min_seed97_hold1p5.npz --speed 0.75
```

REST/HOLD, OPEN and CLOSE alternate randomly with 6-12 second dwell times.
The hand holds its existing targets for the first 1.5 simulated seconds of each
condition, then follows its scheduled DEMO command. Physics and hand pose
continue across the loop boundary without resetting. Signal joins and the
wrap use 0.25-second fades. The EEG history clock wraps every ten minutes;
the same seeded signal and schedule then repeat, rather than regenerating
new data indefinitely.

Interactive playback defaults to 0.75x speed for both recorded and synthetic
replays. One simulated second takes about 1.33 real seconds, so the initial
1.5-second HOLD lasts about two real seconds and a ten-minute loop takes
about 13 minutes 20 seconds. Change `--speed` to choose another playback rate
(for example, `--speed 1` for real time). Physics timesteps, EEG sampling and
PSD frequency units keep their original simulation-time values; only wall-time
pacing changes. Headless checks remain unthrottled. Older saved bundles keep
their original command timing; select the new `hold1p5` bundle for the shorter HOLD.

Each interval draws a participant and condition from original Ofner subjects
1-5, runs 1-4 only. Templates use their cue-to-cue+3-second task samples.
Each snippet is mean-centered per channel to avoid turning electrode baseline
differences into artificial movement features. Per-participant, per-condition
templates preserve empirical waveform structure after this centering.
Shared-phase randomized residuals retain residual cross-spectral structure
before gain/noise augmentation and fades. The source trial, publisher
checksum, segment, tile and gain provenance are stored in the bundle.
These patterns can include recording artifacts and cue effects; they are
not established biomarkers of intention. The generator does not fit or
change the frozen hand-grasp decoder.

The monitor labels both the scheduled condition and source participant.
Movements follow the generated condition schedule, not inferred EEG intent.
This is a simulation/display demo, excluded from accuracy evaluation or
claims of new physiological data. No forearm rotation is scheduled.

To create another duration (15-3600 seconds), participant subset or seed:

```powershell
.\.venv\Scripts\python.exe -m eeg_decoder.export_continuous_replay --subjects 1 2 3 4 5 --seconds 1200 --hold-seconds 1.5 --seed 98 --output outputs/eeg_hand_monitor/synthetic_continuous_seed98_demo.npz
```

Choose a fresh filename; existing bundles are preserved. `--seconds` on
the exporter controls saved loop length. `--seconds` on the viewer instead
limits the total simulation session, including repeats.

## What the EEG window shows

- C3, Cz and C4 waveforms, centered on the mean of the visible history,
  with an amplitude scale in microvolts. The bundle retains all nine
  configured decoder channels; the plot shows these three for readability.
- A trailing Welch power spectrum, plotted from 0–40 Hz, and absolute
  band power for 0.3–3, 8–13, 15–25 and 8–30 Hz. These bands overlap.
- Trial ID, replay time, the current emitted hand command, saved parent
  movement probability once available, and normalized hand-pose error.

The PSD uses only arrived samples, with up to four seconds of history;
startup needs at least one second. Four seconds gives approximately
0.25 Hz bin spacing. Shorter startup histories have poorer resolution,
particularly around the 0.3 Hz edge. Display power averages the three shown
channels. It is not the Riemannian covariance feature, the MRCP temporal
feature, or proof of the participant's intended movement.

Signals are original, unit-corrected recording samples without display
bandpass filtering or artifact removal. Visible offsets are removed using
the available history only. The PSD detrends each available segment.
The decoder's causal preprocessing and previous experimental scores are
unchanged. [SciPy documents the Welch estimator and its density units](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html).

## Prepare recorded replay

```powershell
.\.venv\Scripts\python.exe -m eeg_decoder.export_hand_replay --predictions outputs/ofner2017_child_pivots/02_few_shot/held_001/mrcp_early_blend_18.json --output outputs/eeg_hand_monitor/recorded_s001.npz
```

The exporter verifies publisher checksums, original trial IDs and annotation
labels, and saves float32 samples in volts with source provenance. It does
not download data, refit the decoder, select settings, or use annotation
labels to issue commands. The emitted `output` field controls the hand.
Saved decisions are replayed, rather than recomputed from the plot.
Use a new output filename when repeating an export.

Each episode contains nine seconds from one continuous source recording:

| Episode time | Display / controller behavior |
|---|---|
| 0–4 s | Original pre-cue context; hand HOLD |
| 4 s | Original task cue |
| 4–6 s | Early MRCP child interval, cue +0 to +2 s |
| 5–7 s | Parent interval, cue +1 to +3 s; hand still HOLD |
| 7–9 s | Saved gated decision released; hand follows OPEN/CLOSE/HOLD |

The hand and signal clock reset together at episode boundaries. Original
gaps between selected trials are not presented as a continuous acquisition.
No signal sample or movement probability is displayed before its release
time. The final two seconds provide an actuation preview, not the previous
four-second pose-success evaluation. Use the established evaluator for
comparable success metrics.

## Generate randomized Ofner-derived signals

```powershell
.\.venv\Scripts\python.exe -m eeg_decoder.export_hand_replay --mode synthetic --subject 1 --runs 1 2 3 4 --trials 12 --seed 97 --output outputs/eeg_hand_monitor/synthetic_s001_seed97_hold.npz
.\.venv-mujoco\Scripts\python.exe -m mujoco_hand.view --eeg-replay outputs/eeg_hand_monitor/synthetic_s001_seed97_hold.npz
```

The generator uses class-average templates from the declared source pool
and resamples a same-condition residual. Random Fourier phases are shared
across channels to retain the residual's cross-spectral structure before
augmentation. It adds random amplitude scaling (0.8–1.2) and Gaussian noise
at 5% of each channel's residual standard deviation. The seed makes the
result reproducible. The class sequence is shuffled and approximately
balanced. No model is fitted to test data by this generator.

Sources are restricted to already inspected Ofner subjects 1–5, runs 1–4.
Later held-out runs and unexamined participants are excluded. Metadata
records every template contributor, selected residual trial, source checksum,
seed and gain. The signals can retain real artifacts from their source pool.
They are augmented surrogates, not validated synthetic physiology or new
independent EEG observations. Source condition names do not guarantee
classifiable OPEN/CLOSE content.

The default synthetic session keeps the hand at HOLD: the current saved
predictions were computed from different, original samples. To test the
display and hand together with clearly identified scheduled commands:

```powershell
.\.venv\Scripts\python.exe -m eeg_decoder.export_hand_replay --mode synthetic --subject 1 --runs 1 2 3 4 --trials 12 --seed 97 --demo-commands --output outputs/eeg_hand_monitor/synthetic_s001_seed97_demo.npz
```

`--demo-commands` schedules the source-condition command after the same
three-second collection delay. This is explicitly labeled DEMO in the window;
there is no synthetic-signal decoder inference or accuracy claim. Never attach
recorded predictions to altered EEG. Actual synthetic decoding will require
exporting the fitted parent and blended child models plus their calibration
references and replaying their preprocessing on the generated samples.

Dataset attribution: Ofner et al., [Upper limb movements can be decoded from
the time-domain of low-frequency EEG](https://doi.org/10.1371/journal.pone.0182578),
2017; [dataset DOI](https://doi.org/10.5281/zenodo.834976), CC-BY-4.0.

## Checks without opening windows

```powershell
.\.venv-mujoco\Scripts\python.exe -m unittest discover -s mujoco_hand/tests -v
.\.venv\Scripts\python.exe -m pytest tests/test_hand_signal_export.py -q
.\.venv-mujoco\Scripts\python.exe -m mujoco_hand.view --eeg-replay outputs/eeg_hand_monitor/synthetic_s001_seed97_demo.npz --headless --seconds 108
.\.venv-mujoco\Scripts\python.exe -m mujoco_hand.eeg_monitor --eeg-replay outputs/eeg_hand_monitor/recorded_s001.npz --snapshot outputs/eeg_hand_monitor/recorded_snapshot.png
```

`--seconds` also limits a normal two-window session. The hand runner preserves
the same command release times in headless and interactive operation.

Local checks on 2026-12-01 exported 108 recorded and 12 synthetic episodes,
verified the first recorded episode sample-for-sample against its original
GDF (after float32 conversion), and completed a 20-second two-window smoke
run with the OPEN transition at episode time 7 seconds. Headless replay
also ran all 12 synthetic episodes and the existing PPO checkpoint on three
recorded episodes. These checks establish software behavior, not decoding
performance on generated signals.

## Export a scripted presentation clip

The optional renderer creates an MJPEG AVI containing scripted OPEN/CLOSE and wrist poses beside an Ofner-derived synthetic signal display. Motion is scheduled independently of the displayed EEG and is labeled as scripted in every frame. It is a presentation aid, not a decoder evaluation or PPO demonstration.

First export a synthetic replay using the commands above, then pass its path explicitly:

```powershell
.\.venv-mujoco\Scripts\python.exe -m mujoco_hand.render_demo_video --eeg-replay outputs/eeg_hand_monitor/synthetic_s001_seed97_hold.npz --output outputs/presentation/demo.avi --fps 10
```

The renderer needs Pillow, MuJoCo assets, and the frozen hand/wrist artifacts required by `DualBCIEnv`. It refuses to overwrite an existing video. The bundled presentation renderer uses Windows Arial fonts. The generated AVI stays outside Git.
