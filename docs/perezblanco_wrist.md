# PerezBlanco2026 EEG-only wrist benchmark

This is a separate wrist experiment. The frozen Ofner hand-grasp registry,
calibrated models and results are preserved. No wrist result is connected to
MuJoCo, and no new hand or wrist controller is trained by this benchmark.

## Source and paradigm

PerezBlanco2026 records **overt motor execution with continuous visual
feedback**, not pure motor imagery. The task is four-direction pointing with
a transparent wrist exoskeleton. The MOABB class uses an imagery-compatible
software interface, which must not be mistaken for an imagery experiment.

References:

- [Original paper](https://doi.org/10.1038/s41597-026-07287-z).
- [Original publisher data](https://doi.org/10.6084/m9.figshare.29666735).
- [Official MOABB reader](https://github.com/NeuroTechX/moabb/blob/develop/moabb/datasets/perezblanco2026.py).
- [NEMAR mirror](https://nemar.org/dataset/nm000304).

MOABB is not installed in the existing EEG environment. To preserve that
environment, this implementation directly reads the same original Figshare
EDFs used by the official MOABB reader. The EEG-only loader is explicitly
called with `return_all_modalities=False`; passing True raises an error.
No package upgrade or MOABB resampling is performed.

The NEMAR participant table leaves individual handedness unavailable. The
original Figshare table supplies it: the first five numerically ordered
right-handed participants are **sub-01 through sub-05**. Only their archives
are downloaded, and only their first eight sorted task EDFs are extracted for
the benchmark. Other participants' signal files remain untouched. Additional
recorded runs and physical filename gaps are logged in the download manifest;
the experiment uses logical runs 1–8, not silently renumbered assumptions about
literal filenames. All selected files must contain 40 balanced movement trials.

Original downloads are checked against Figshare's published MD5 and sizes.
Extracted EDFs receive SHA-256 hashes. The archive and metadata provenance
remain under ignored `data/perezblanco2026/`. Figshare states CC-BY-4.0; the
original BIDS dataset description reports PD, an inconsistency already noted
in the official MOABB reader. Cite the original authors when using the data.

## EEG-only contract

The original EDF labels `Ch1`–`Ch16` map to the eight EEG and eight EMG
electrodes in the fixed order documented by MOABB and the original sidecar.
The eight returned EEG channels are exactly:

`C3, C1, Cz, C2, C4, CP3, CPz, CP4` at **512 Hz**.

All `M1L, M1R, M2L, M2R, M3L, M3R, M4L, M4R` EMG channels are excluded.
The raw state channels and X/Y coordinates never enter model features or CAR.
The state channels supply timing and trial labels only. Native preserves the
recorded right-ear reference; CAR averages only these eight EEG channels,
at each sample, before causal filtering. No EMG, kinematics, rest-wide average
across time, or whole-dataset normalization enters the feature stream.

## Timing and REST definition

Nominal 10-second trials contain:

| Trial-relative time | Instruction |
|---|---|
| 0–3 s | Fixation; blinking and body movement permitted |
| 3–5 s | All targets shown; remain relaxed and motionless |
| 5–7.5 s | One target; execute forward wrist movement |
| 7.5–10 s | Return to center |

Movement onset is the rising edge of `TrialInitMovStamp`; direction comes
from `CurrentTarget`: 1 FLEXION, 2 EXTENSION, 3 RADIAL, 4 ULNAR. Preview,
fixation and return edges are also checked. The sidecar's nominal timestamp
grid is not substituted for the measured markers.

REST uses the trailing **up to two seconds of the motionless all-targets
preview**, ending before movement onset. It excludes the earlier fixation
period, every movement/return phase and preceding-trial tail. This means
protocol-defined non-movement, not proof that every raw EEG interval is free
of artifact. No artifact rejection or offline cleaning is introduced.

The parent and beta child use **+0.5 to +2.5 s** from movement onset. This
fixed parent adaptation was approved by the user on 2026-12-02 because the
Ofner +1 to +3 s parent would enter return-to-center. The early MRCP child
uses **+0 to +2 s**. Recorded phase edges vary by a few samples: window ends
are clipped to those edges rather than crossing phases, padding, interpolating
or resampling. Bounds and durations in samples and seconds are logged per
epoch. These small edge clips are not a timing optimization sweep.

Filtering is fourth-order causal Butterworth, applied continuously within each
run, with state reset at run boundaries. Epochs do not overlap in raw samples.
IIR filter history and physiological carryover from earlier movement can remain
in a later REST window; this experiment does not claim otherwise.

## Locked hierarchy and splits

`configs/perezblanco_wrist.json` specifies:

- Five LOSO folds, source training on four donors' logical runs 1–8.
- Six chronological REST windows from target run 1 for target alignment.
- First 18 chronological movement trials per class from target runs 2–3 for
  local child fitting: 72 total. The two remaining trials/class are unused
  for target scoring; no calibration budget is selected using EEG quality.
- Target runs 4–8 supply 50 trials/direction plus 200 matched REST trials per
  person. Pooled evaluation has **1,000 movements and 1,000 REST windows**.

Parent: 8–30 Hz, **Ledoit–Wolf** covariance, per-subject Riemannian REST
alignment to identity, tangent-space shrinkage LDA with equal class priors,
fixed **0.65** threshold. This benchmark follows the requested Ledoit–Wolf
estimator; the unchanged frozen Ofner parent uses OAS.

Four child variants are evaluated under both CAR and native reference:

1. Primary: early 0.3–3 Hz MRCP source/local equal-probability blend.
2. Control A: source-only early MRCP. It still receives target REST alignment.
3. Control B: 18-trial/class target-local early MRCP.
4. Control C: 15–25 Hz beta tangent-space source/local equal blend.

MRCP uses 20 temporal means per EEG channel, REST-bin centering, separate
training-only source/local standardization and shrinkage LDA. Beta uses its
own REST-aligned covariance features. All children in a reference condition
share identical parent scores and gate decisions. Donor REST centering uses
donor runs 1–8; target centering uses only its six run-1 REST windows.

Labels are `HOLD`, `WRIST_FLEXION`, `WRIST_EXTENSION`, `WRIST_RADIAL`,
`WRIST_ULNAR`, with task marker `wrist_four_direction_execution`. The wrist
and hand-only prediction adapters reject each other's tasks, including the
dangerous numeric overlap between wrist code 1 and hand OPEN code 1.

## Reproduce and inspect

From the repository root, use the existing EEG interpreter:

```powershell
.\.venv\Scripts\python.exe -m eeg_decoder.perezblanco_wrist --download
```

Subsequent processing of already verified local data omits `--download`.
The requested output directory is `outputs/perezblanco2026_wrist_20261201/`,
even though execution is on December 2. A nonempty output directory is refused;
use a separately named config/output for a new repetition.

The output includes protocol/code hashes, participant/download provenance,
raw channel audit, every epoch's exact bounds, numerical feature arrays,
per-fold split IDs and predictions, pooled metrics, confusion matrices,
class precision/recall, and `report.md`. `operating_profile.json` contains the
top descriptive candidate's empirical REST false activation, movement HOLD
and child confusion matrix for future wrapper work. It is not connected to
simulation and does not describe continuous command rates or imagery transfer.

Child BA chance is 25%; five-state system BA chance is 20%. The system has
more REST examples than any single movement class; BA weights classes equally.
The report also groups flexion/extension as pitch and radial/ulnar deviation
as yaw for the requested functional axis diagnostic. Polarity accuracy is
conditional on selecting the correct axis and must be read alongside all
axis-crossing errors and the unconditional four-way child BA.

```powershell
.\.venv\Scripts\python.exe -m eeg_decoder.perezblanco_wrist_audit outputs/perezblanco2026_wrist_20261201
.\.venv\Scripts\python.exe -m pytest -q
.\.venv-mujoco\Scripts\python.exe -m unittest discover -s mujoco_hand/tests -v
```

The independent audit recomputes metrics and axis outcomes directly from saved
predictions, checks all feature files are finite, verifies non-overlapping
phase bounds and split IDs, checks common gates, verifies source hashes, and
rechecks the frozen hand registry and every pinned hand artifact.

## Observed results: 2026-12-02

| Variant | Child BA | Five-state BA | REST false | Movement HOLD | Wrong/all movement | Wrong/forwarded movement |
|---|---:|---:|---:|---:|---:|---:|
| CAR MRCP blend (primary) | 47.6% | 34.8% | 8.7% | 56.0% | 23.3% | 53.0% |
| CAR MRCP source-only | 41.1% | 32.4% | 8.7% | 56.0% | 26.3% | 59.8% |
| CAR MRCP local-only | 46.9% | 35.1% | 8.7% | 56.0% | 23.0% | 52.3% |
| CAR beta blend | 28.4% | 28.3% | 8.7% | 56.0% | 31.4% | 71.4% |
| Native MRCP blend | **48.0%** | **35.3%** | **7.9%** | 58.6% | **20.3%** | **49.0%** |
| Native MRCP source-only | 43.5% | 32.7% | 7.9% | 58.6% | 23.6% | 57.0% |
| Native MRCP local-only | 45.0% | 34.1% | 7.9% | 58.6% | 21.8% | 52.7% |
| Native beta blend | 27.4% | 28.3% | 7.9% | 58.6% | 29.0% | 70.0% |

The native MRCP blend is the descriptive leader. Its per-person child BA is
62.0%, 48.5%, 42.5%, 51.5%, 35.5% for S01–S05. The CAR primary gives
58.5%, 47.5%, 44.0%, 55.5%, 32.5%. Native's pooled child advantage over CAR
is only 0.4 percentage points and is not consistent across all participants.
This does not establish a robust referencing advantage.

For the native MRCP blend, the 4×4 child matrix (FLEXION, EXTENSION, RADIAL,
ULNAR) is `[[141,11,51,47],[24,139,38,49],[66,32,109,43],[56,58,45,91]]`.
Axis accuracy is **60.3%**. Polarity accuracy conditional on the correct axis
is **79.6%**, or 88.9% within pitch and 69.4% within yaw. Of 1,000 movements,
480 child directions are correct, 123 are opposite-polarity errors on the same
axis, and 397 cross axes. Conditional polarity excludes those 397 mistakes.

The native parent holds 586 of 1,000 movements; among the 414 forwarded
movements, 211 directions are correct and 203 wrong. It falsely activates on
79 of 1,000 true REST windows. These measured gate/child errors are correlated;
the summary profile's marginal rates and child matrix must not be assumed to
form an independent stochastic control model. Saved per-trial predictions
preserve the joint outcomes for future wrapper development.

Across all source/target epochs, REST windows contain 1,015–1,024 samples;
51 of 1,600 are shorter than nominal. Active parent/beta windows contain
1,013–1,024 samples; 231 of 1,600 are clipped before return onset. Every
movement MRCP window contains exactly 1,024 samples. These boundary clips
are protocol-driven and were not chosen using classifier results.

Verification passed: 79 main tests and eight subtests, with one optional
group skipped and two existing pyRiemann deprecation warnings; 13 MuJoCo
tests; dependency check; and the independent artifact audit. Frozen Ofner
artifacts remain unchanged. A metadata serialization error occurred after the
first feature preparation and before scoring; that incomplete attempt was
preserved separately and the corrected run produced the reported results.
No model settings were changed in response to scores.
