# Riemannian tangent-space decoding experiment

The decoder estimates an OAS covariance matrix for each two-second EEG window,
maps it to a 45-feature tangent-space vector for the nine selected channels,
and applies shrinkage LDA. Each model fits its own Riemannian reference using
training windows. `tsupdate=False` keeps that reference fixed at inference.
See the [pyRiemann 0.12 documentation](https://pyriemann.readthedocs.io/en/v0.12/generated/pyriemann.tangentspace.TangentSpace.html).

## Reproduce locally

Prepare the original baseline windows and run the fixed 150 µV cleaner once
if their cached inputs are absent. The comparison verifies identical trial
metadata and causal windows, the cleaner's training IDs, and its rejection
mask. Both decoder families train on runs 4/8 of participants 1–5 and score
the previously examined run 12. No model or threshold selection uses this run.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-riemannian.txt -r requirements-offline.txt
.\.venv\Scripts\python.exe -m eeg_decoder prepare --config configs/baseline.json
.\.venv\Scripts\python.exe -m eeg_decoder.offline_cleaning --config configs/offline_cleaning_150uv.json
$env:PYTHONPATH = 'simulation/src'
.\.venv\Scripts\python.exe -m eeg_decoder.riemannian_experiment --output outputs/riemannian_tangent_space --replay
```

Choose a new output directory for a repeat. `comparison.json` records BA,
macro F1, false activations, and coverage by class for each scope and arm.
Per-model metrics record train/test trial IDs and predictions. `protocol.json`
records the input hashes and package versions. Omit `--replay` for the window
comparison alone. The causal artifacts can also be loaded by `decode-replay`.
The offline cleaner produces a standalone estimator without causal replay
metadata.

## Run 12 results

| Decoder | Pooled BA | Mean individual BA | Test windows kept | Pooled / individual coverage-adjusted score |
|---|---:|---:|---:|---:|
| Causal CSP–LDA reference | 49.3% | 70.7% | 150/150 | 49.3% / 70.7% |
| Causal tangent-space LDA | 70.0% | 72.7% | 150/150 | 70.0% / 72.7% |
| Tangent-space LDA with 150 µV cleaner | 69.1% | 69.7% | 149/150 | 68.7% / 69.3% |

On the 149 windows shared with the cleaner, the causal tangent-space model
scored 70.4% pooled BA and 72.6% mean individual BA. The cleaned model scored
69.1% and 69.7%, respectively. Coverage adjustment counts a rejected window
as unsuccessful. The cleaner comparison includes the combined effects of
offline filtering, referencing, ICA, repair and rejection. The causal scores
reproduce the earlier [decoder comparison](decoder_comparison_2026-11-01.md)
on the same exploratory cohort.

## Causal replay smoke test

Both causal decoder families ran pooled and S001-specific models on S001R12,
the first recording in the test cohort. Each produced 493 estimates with a
two-second window, a 0.25 s hop and 16-sample chunks. The evaluator read the
annotations after decoding. With the existing 0.7 score threshold and 0.5 s
persistence setting, the pooled tangent-space model produced these results:

| Gate | Time active during labeled rest | Imagery bouts with an active command | State switches |
|---|---:|---:|---:|
| Raw argmax | 20.8% | 14/15 | 52 |
| Confidence only | 7.1% | 10/15 | 40 |
| Temporal | 2.5% | 6/15 | 14 |

`replay_summary.json` contains results for both model families and scopes. A
bout counts as detected if any active command overlaps it. This smoke test
measures recorded command traces on one already inspected recording. Replay
probabilities are uncalibrated, and these operating points are illustrative.
