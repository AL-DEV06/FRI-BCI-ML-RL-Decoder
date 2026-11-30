# Ofner2017 initial imagery experiment

The initial Ofner experiment uses REST, HAND_OPEN and HAND_CLOSE from the
motor-imagination session. It retrains the existing four-feature CSP/shrinkage
LDA and OAS covariance/Riemannian tangent-space/shrinkage LDA model families.

## Fixed initial protocol

Participants 1-5 form the initial development cohort. Runs 1-8 train both
families and runs 9-10 test them, with the same people on both sides of this
recording split. The other Ofner participants are unexamined in this experiment.
This numbering belongs to Ofner, independently of the previously inspected
PhysioNet participants. The choices were written to `configs/ofner2017.json`
before test scoring. After inspecting the initial results, these test runs
become exploratory for subsequent development.

Each selected class has six trials per run. This gives 144 training windows
and 36 test windows per participant, with 48 and 12 examples per class,
respectively. Pooled evaluation has 720 training and 180 test windows. The
three-class balanced-accuracy chance reference is 33.3%.

Both models use the original nine central channels and average reference,
with a causal fourth-order 8-30 Hz Butterworth filter on each full recording.
Native 512 Hz sampling gives 1,024 samples per two-second window. Windows
start one second after the class cue and end at the three-second trial-end
marker. GDF annotation durations are event impulses, so the reader uses the
explicit trial-end marker rather than treating each annotation as a state.

The published codebook assigns 1540 to close, 1541 to open and 1542 to rest.
All seven movement/rest cue types must appear six times in each run, although
only the three selected classes enter this experiment. Class order in every
confusion matrix is REST, HAND_OPEN, HAND_CLOSE.

## Sources, download and voltage units

Original imagery GDF files are read using MNE, following the published Ofner
format and MOABB's reader conventions. The project reads GDF directly with
existing dependencies. The initial subset is 50 files totaling 4.68 GB.
The downloader uses NEMAR's versioned mirror of the original GDF files and
checks every file against Zenodo's published MD5 before recording a SHA-256.
Downloads and manifests stay under the ignored `data/ofner2017/` directory.

The original files encode the EEG/EOG physical unit as zero (unspecified).
MNE therefore returns the numeric values without converting microvolts to
volts. The loader applies the same 1e-6 correction as MOABB's Ofner reader,
only for unspecified units. It records the unit codes and conversion factors
and rejects unexpected layouts, rates or nonfinite EEG/EOG. Miscellaneous
kinematic/dummy channels are excluded from both model families.

Some GDF files pad the final data record with synchronized NaNs after all
trials. The loader trims only a contiguous trailing invalid region of at most
one second, entirely after the last trial-end marker, and logs its length.
Invalid samples within the recording stop processing for inspection.

- [Original paper](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0182578)
- [Original dataset and checksums, CC BY 4.0](https://zenodo.org/records/834976)
- [MOABB dataset description](https://moabb.neurotechx.com/docs/generated/moabb.datasets.Ofner2017.html)
- [MOABB Ofner reader and event mapping](https://github.com/NeuroTechX/moabb/blob/develop/moabb/datasets/upper_limb.py)
- [NEMAR versioned mirror](https://www.nemar.org/dataset/nm000173?v=v1.0.2)

## Separate cleaner comparison

The optional cleaner fits per participant using runs 1-8 only. It retains
the 150 microvolt peak-to-peak threshold at both pre-ICA and post-ICA screening
stages. Consensus candidates range from 0.1 to 0.6. Spherical-spline repair
candidates are 1, 2, 4, 8, 12, 16 and 18 electrodes. The ceiling is now
floor(0.30 * 61) = 18 EEG channels.

ICA uses 20 Picard components fitted after 1-40 Hz filtering, full-cap average
reference and pre-ICA rejection. Ofner has dedicated EOG channels, so the
provisional exclusion rule uses maximum absolute correlation with those three
channels, with threshold 0.9 and up to two exclusions. This replaces the
frontal EEG proxy used on PhysioNet. Component maps require visual review.
Fixed ICA is applied to each run, followed by 8-30 Hz filtering and a second
training-only AutoReject fit. Both decoder families receive the same retained
windows and nine re-referenced channels. Their covariance settings stay fixed
in both processing arms. A retained window can have unrepaired flagged channels
under the standard AutoReject consensus rule.

The Ofner paper analyzes slow potentials using a different method. Our 8-30 Hz
experiment tests the existing model families on the new labels. This compares
the combined preprocessing package, with future samples available in the
offline arm. The current binary PhysioNet replay adapter expects REST and
HAND_IMAGERY. Ofner artifacts carry their three-class labels and dataset name.

## Run and inspect

Install the existing `requirements-riemannian.txt` and `requirements-offline.txt`
in the project environment, then run from the repository root.

```powershell
.\.venv\Scripts\python.exe -m eeg_decoder.ofner_download
.\.venv\Scripts\python.exe -m eeg_decoder.ofner2017 --output outputs/ofner2017_initial --cleaner
```

Omit `--cleaner` in a new output directory for causal models alone. Use
`--prepare-only` to prepare data before scoring. Preparation can resume completed
participant checkpoints under the exact same protocol and verifies hashes.
`comparison.json` prevents accidental repeat scoring into a completed result
folder. Use a new output directory for repeats.

The results folder contains `report.md`, `comparison.json`, pooled confusion
matrices, per-participant audits, rejection logs, ICA review maps, and the
model artifacts with train/test trial IDs and predictions. Review the report's
pooled and mean individual scores, per-class recall, rest false movement,
coverage, scores counting rejections as unsuccessful and scores on the same
retained test windows. These metrics measure task-cued EEG classification.

## Initial results

The completed run contains 900 selected windows, split into 720 training and
180 test windows. All test windows survived the cleaner.

| Model family | Processing | Pooled BA | Mean individual BA | Mean individual rest false movement |
|---|---|---:|---:|---:|
| CSP–LDA | Causal | 43.9% | 49.4% | 43.3% |
| Tangent-space LDA | Causal | 45.0% | 51.7% | 41.7% |
| CSP–LDA | Cleaner | 46.7% | 48.9% | 38.3% |
| Tangent-space LDA | Cleaner | 44.4% | 52.2% | 41.7% |

The fixed EOG-correlation threshold excluded zero ICA components for all five
participants. Post-ICA AutoReject repaired three test windows, all from
participant 5, with no remaining flagged channels in retained test windows.
The other changes in the cleaner arm include the full-cap prefilter/reference
and zero-phase filtering. These combined-arm differences provide limited
evidence about artifact removal itself.

Open and close are frequently confused in the pooled models. For example,
causal tangent-space LDA correctly identifies 26/60 open trials and 27/60
close trials, while predicting a movement in 32/60 rest trials. The first
results above the 33.3% chance reference warrant further development, with
the current test runs now marked as inspected exploratory evidence.

Software verification passed 50 tests and 8 subtests, with one optional CPU RL
module skipped. The five new tests cover labels, timing, training-only cleaning,
three-class fitting, voltage conversion and padding handling.
