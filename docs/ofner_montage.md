# Causal Ofner OPEN/CLOSE montage ablations

This experiment tests whether targeted sensorimotor electrodes improve the
existing early-MRCP child decoder before adding another dataset. It does not
change the active hand model or connect the evaluated variants to simulation.
Forearm rotation remains outside the current project scope.

## Locked protocol

`configs/ofner_montage.json` records the fixed settings. Ofner2017 imagery
subjects 1–5 form five LOSO folds. Each fold fits four source people's runs
1–8. Target run 1 contributes exactly six labeled REST trials for alignment.
Target runs 2–4 contribute 18 labeled OPEN and 18 CLOSE trials to the local
child. Evaluation uses runs 5–10: 108 trials/person, 540 total, including 360
true movement trials. All variants use identical trial IDs.

The parent uses causal fourth-order 8–30 Hz filtering, cue +1 to +3 s, OAS
covariance, per-person Riemannian REST alignment to identity, tangent features,
automatic-shrinkage LDA with balanced parent priors, and a fixed 0.65 gate.
It is refitted within each donor fold and montage. Parent settings are fixed;
parent scores can change when electrode count or reference changes.

The child uses causal 0.3–3 Hz filtering, cue +0 to +2 s, and 20 temporal bins
per channel. Source training REST-bin means center donor features; target
run-1 REST-bin means center the target features. Separate source and local
standardization/LDA fit only their movement training samples. OPEN/CLOSE
probabilities are blended equally. There is no child confidence rejection,
offline cleaner, synthetic data, temporal smoothing, or simulation.

## Montages and referencing

| Variant | Channels | Reference |
|---|---|---|
| Reference | Current C3, Cz, C4, C1, C2, FC1, FC2, CP1, CP2 (9) | Selected-montage CAR |
| Tier 0 | C3, C1, Cz, C2, C4, CP3, CPz, CP4 (8) | Selected-montage CAR |
| Tier 1 | FC3, FC1, FCz, FC2, FC4, C3, C1, Cz, C2, C4, CP3, CP1, CPz, CP2, CP4 (15) | CAR and native |
| Tier 2 | Tier 1 + FCC3h, FCC1h, CCP3h, CCP1h, CPP3h, P3, P1 (22) | CAR and native |

The raw GDF header audit enumerates the 61 EEG electrodes in each of the
50 original imagery files, checks 512 Hz sampling and absence of an already
applied digital reference, and verifies publisher checksums. Every requested
label is checked literally. Missing labels are logged before stopping; no
alias substitution or nearest-neighbor replacement is allowed.

Selection excludes prefrontal/anterior frontal, F5–F8, temporal and
occipital/parieto-occipital electrodes. The explicit requested montage lists
are the only EEG inputs to each variant; EOG and other auxiliary channels
never enter its features or CAR. The audit also lists excluded-region labels.

CAR subtracts the mean of only the selected EEG channels at each sample,
before causal filtering. It uses no future samples. Native means no digital
rereferencing: the recorded reference is retained. The
[original Ofner paper](https://doi.org/10.1371/journal.pone.0182578) identifies
the acquisition reference as the right mastoid. Neither mode computes an
average across all 61 channels. Filters run over each complete recording
with state reset at run boundaries before window extraction.

Within CAR and native separately, if Tier 2 has higher pooled REST false
activation **or** movement HOLD than Tier 1, the conditional comparison
combines the matching Tier 1 parent's scores with the Tier 2 child's
probabilities. It reuses the separately trained stages on identical folds;
it does not refit or retune them. A recorded trigger log explains inclusion
or omission. The trigger is outcome-dependent exploratory follow-up; it does
not demonstrate that covariance dimensionality caused a difference.

## Screening and metrics

All comparisons are against the reproduced `reference9_car` variant. A GO
screen requires:

- Child-only BA improvement of at least **+3.0 percentage points**, **or**
  forwarded-direction accuracy improvement of at least **+3.0 points**.
- REST false activation increase no greater than **+2.0 points**.
- Three-state system BA no worse than the reference.

The +3-point forwarded-accuracy margin is the declared numerical interpretation
of the requested meaningful improvement. Forwarded accuracy can improve
when more movements are held; both errors and coverage must be inspected.
GO means follow-up candidate, not reliable actuation or independent validation.
These five people have already informed project development.

Child-only BA evaluates every true OPEN/CLOSE trial, regardless of the parent
gate (50% chance reference). System BA evaluates REST/OPEN/CLOSE (33.3%
chance reference). Wrong-direction rates are reported separately using all
true movements and only forwarded true movements. REST false activation is
over true REST trials. A GO candidate is ranked by child BA, then system BA;
if none pass, the report names the descriptive leader. The report includes
all variants' fold BAs and the leader's pooled OPEN/CLOSE confusion matrix.

## Run and verify

Use the existing EEG environment with the Riemannian dependencies. Run from
the project root and choose a new output directory:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_ofner_montage.py -q
.\.venv\Scripts\python.exe -m eeg_decoder.ofner_montage --output outputs/ofner2017_montage_20261201
.\.venv\Scripts\python.exe -m eeg_decoder.ofner_montage_audit outputs/ofner2017_montage_20261201
```

`--audit-only` performs the checksum/channel audit in a fresh output directory
without preparing features or scoring models. A complete run audits all
recordings first, prepares the six fixed variants, then checks the reference
before scoring expanded variants. The reference must reproduce historical
trial IDs, labels, child/system predictions and parent probabilities from
`outputs/ofner2017_child_pivots/02_few_shot/held_*/mrcp_early_blend_18.json`.
The historical files and previous baseline directories are never overwritten.

Outputs include:

- `protocol.json`: settings, montage channel order, package versions and code hashes.
- `channel_audit.json` and `baseline_reproduction.json`: source and reproduction checks.
- `metrics.json`, `screening.json`, `decoupling_triggers.json`, `top_candidate.json`, and `report.md`.
- Per-variant numerical prepared features, predictions, confusion matrices,
  class precision/recall, fold metrics and donor/calibration/test split IDs.
- `independent_audit.json`: independently recomputed metrics and screening,
  finite-feature/positive-covariance checks, REST-bin centering, disjoint split
  IDs, common evaluation IDs, baseline matching and conditional stage composition.

The independent audit uses sklearn metrics directly and does not reuse the
experiment's summary function. Unit tests verify literal montage lists,
missing-label reporting, excluded electrodes, causal filtering, CAR equivalence
to the existing baseline, split counts, screening boundaries and distinct error
denominators. The normal existing EEG/simulation and MuJoCo test suites are
also run. Numerical features and generated results remain in ignored outputs.

## Observed results: 2026-12-01

All requested labels were present in all 50 checksum-verified recordings.
There were no substitutions. The 9-channel reference reproduced all historical
test identities, labels, child predictions, gated outputs and parent probabilities
within the declared 1e-8 probability tolerance.

| Variant | Child BA | System BA | REST false | Movement HOLD | Wrong/all movements | Wrong/forwarded movements |
|---|---:|---:|---:|---:|---:|---:|
| Reference 9, CAR | **56.4%** | 44.4% | 16.1% | 61.4% | **13.9%** | **36.0%** |
| Tier 0, 8, CAR | 55.0% | 43.9% | 20.0% | 54.7% | 19.4% | 42.9% |
| Tier 1, 15, CAR | 53.6% | 43.7% | 19.4% | 54.4% | 20.3% | 44.5% |
| Tier 2, 22, CAR | 53.3% | 40.2% | 17.2% | 62.2% | 18.9% | 50.0% |
| Tier 1, 15, native | 53.1% | **45.2%** | 18.3% | 55.3% | 17.8% | 39.8% |
| Tier 2, 22, native | 51.4% | 42.4% | **15.0%** | 61.9% | 16.9% | 44.5% |
| Tier 1 parent / Tier 2 child, CAR | 53.3% | 42.2% | 19.4% | 54.4% | 22.5% | 49.4% |
| Tier 1 parent / Tier 2 child, native | 51.4% | 44.3% | 18.3% | 55.3% | 19.2% | 42.9% |

**No alternative passed the requested GO screen.** None improved child-only BA
or forwarded-direction accuracy over the reference. Tier 1 native increased
system BA by 0.7 percentage points but reduced child BA by 3.3 points and
increased REST false activation by 2.2 points. This exceeds the +2-point
REST allowance and does not meet the required directional improvement.

Both conditional tests were triggered by Tier 2's higher movement HOLD:
+7.8 points for CAR and +6.7 for native, relative to the matching Tier 1.
Tier 2's REST false activation was lower in each comparison. Combining the
Tier 1 gate with the Tier 2 child did not recover directional performance.

The reference's per-person child BA was 61.1%, 52.8%, 52.8%, 63.9%, 51.4%
for S01–S05. Its pooled child confusion matrix (rows true; columns predicted;
OPEN, CLOSE) was `[[112, 68], [89, 91]]`. The full output report gives every
variant's per-fold BA and class metrics. Retain the 9-channel reference for
further work; these exploratory tests provide no support for promoting an
expanded montage under this locked pipeline.

Verification passed: independent metric/screening recomputation, 30 finite
feature files, positive covariance checks, code hashes, disjoint split IDs,
common evaluation IDs and conditional stage composition. The main suite passed
73 tests and eight subtests, with one optional group skipped and two existing
pyRiemann deprecation warnings. All eight isolated MuJoCo tests and the EEG
dependency check passed. The completed artifacts are under
`outputs/ofner2017_montage_20261201/`; earlier baselines are preserved.
