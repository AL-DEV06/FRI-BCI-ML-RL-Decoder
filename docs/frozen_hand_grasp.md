# Frozen hand-grasp research module: v1

On 2026-12-01 the project finalized `reference9_car` as the hand-grasp module
for the current phase. Its registry is
[`configs/hand_grasp_reference9_car_v1.json`](../configs/hand_grasp_reference9_car_v1.json).
The module version is `hand_grasp_reference9_car_v1`.

This freezes the configuration, calibration protocol, evaluated fold estimators
and evidence. Further classifier tuning is deferred. New methods, datasets,
channel selections or thresholds belong in separately named experiments or
versions, with explicit promotion before replacing this reference. This is a
project scope decision, not a claim that no other method could improve EEG
decoding.

## Fixed input and output contract

- Ofner2017 imagery at 512 Hz, in volts.
- Channel order: **C3, Cz, C4, C1, C2, FC1, FC2, CP1, CP2**.
- Common average reference computed only over those nine channels before
  fourth-order causal Butterworth filtering. Preserve filter state within a
  run; reset at recording boundaries.
- Parent: **8–30 Hz**, cue **+1 to +3 s**, OAS covariance, per-person
  Riemannian REST alignment to identity, tangent-space automatic-shrinkage
  LDA, balanced priors, fixed movement threshold **0.65**.
- Child: **0.3–3 Hz**, cue **+0 to +2 s**, 20 mean time bins/channel,
  per-person REST-bin centering, independently fitted source/local
  standardization and shrinkage LDA. Average source and local OPEN/CLOSE
  probabilities with **0.5 / 0.5 weights**.
- Target calibration: **six labeled REST trials** from run 1 and **18 labeled
  OPEN plus 18 CLOSE trials** from runs 2–4.
- Gate below 0.65 emits **HOLD (0)**; otherwise emit the child argmax,
  **OPEN (1)** or **CLOSE (2)**. There is no additional child confidence
  threshold or temporal smoothing in this frozen version.
- No offline cleaner or synthetic training. Simulation connection settings
  are unchanged by the freeze.

The parent finishes collecting its features at cue +3 s. Replay must not
release a command earlier merely because the child uses the earlier interval.
Labels remain evaluation/calibration information, not model inputs at inference.

## Frozen evaluation

Five LOSO folds use participants 1–5. Source fitting uses four donors' runs
1–8. Target evaluation uses runs 5–10: 540 total trials and 360 movements.
The calibration and evaluation IDs are disjoint. The same people have already
informed development, so these are exploratory findings.

| Measure | Frozen result |
|---|---:|
| Child-only BA | 56.4% |
| Three-state system BA | 44.4% |
| REST false activation | 16.1% |
| Movement HOLD | 61.4% |
| Wrong direction / all true movements | 13.9% |
| Wrong direction / forwarded true movements | 36.0% |

Per-person child BA, S01–S05: 61.1%, 52.8%, 52.8%, 63.9%, 51.4%.
Pooled child confusion matrix, rows true and columns predicted OPEN/CLOSE:
`[[112, 68], [89, 91]]`. The [montage comparison](ofner_montage.md) reproduced
this reference and found that none of seven alternatives passed the screen.

## Artifacts and integrity

Local frozen artifacts are under `outputs/hand_grasp_reference9_car_v1/`.
The registry pins the SHA-256 of its manifest, which pins 22 files, including
the evaluated metrics, provenance/audits and five calibrated fold bundles.
Original experiment outputs are preserved. Generated model files remain outside
Git, while the registry and exporter are project source files.

Each `held_00*/feature_estimators.joblib` contains the source parent, source
child and participant-local child estimators; target REST covariance whitener;
target REST temporal-bin mean; channel order, blend weight and threshold.
Bundles are specific to their calibration participant. They are not a single
universal uncalibrated model. These are feature-level estimators and alignment
references; a complete raw-signal streaming adapter is not included.

The earlier `configs/ofner_primary.json` remains the historical cleaned,
same-participant beta experiment. `configs/ofner_new_participant.json` retains
the common primer used by existing experiments. Neither supersedes this new
active hand-grasp registry, and their original settings are preserved for
reproduction.

Run from the project root in the EEG environment:

```powershell
.\.venv\Scripts\python.exe -m scripts.freeze_hand_grasp --verify
```

To reproduce the freeze on another machine, first reproduce the montage
experiment and its historical MRCP reference, then run:

```powershell
.\.venv\Scripts\python.exe -m scripts.freeze_hand_grasp
```

The exporter rejects an existing frozen registry/output directory. On another
machine the existing tracked registry should be verified against regenerated
artifacts; a fresh export can be made in an isolated checkout before restoring
the tracked registry. Serialized-model checksums may depend on package versions;
the pinned manifest describes this local freeze. Do not overwrite v1 to accept
different artifacts. Record a separately identified reproduction if the byte
hashes differ, and compare predictions before treating it as equivalent.
