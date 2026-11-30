# Confidence-gated Ofner movement hierarchy

This experiment tests REST versus MOVEMENT as a binary parent decision,
followed by OPEN versus CLOSE as movement subclasses. Each stage uses OAS
covariance, Riemannian tangent-space mapping and shrinkage LDA. Parent and
child tangent reference matrices are fitted separately on their training data.

```mermaid
flowchart TD
  A[Recorded EEG window] --> B[8–30 Hz covariance and binary parent]
  B --> C{Movement score at least 0.70?}
  C -->|No| D[REST / HOLD]
  C -->|Yes| E[20–30 Hz covariance and OPEN/CLOSE child]
  E --> F[HAND_OPEN]
  E --> G[HAND_CLOSE]
```

## Fixed comparison

The parent uses equal priors for REST and MOVEMENT. This addresses the two
movement subclasses contributing twice as many training windows as rest.
The fixed 0.70 movement-score threshold is an initial operating point. These
scores are uncalibrated. A window below the threshold produces a REST/HOLD
decision. Parent movement scores between 0.50 and 0.70 are logged separately
as `movement_below_gate`. Such holds count as errors on true movement windows.

The two child models share the same parent within each scope and preprocessing
arm. The control child uses 8–30 Hz, and the requested child uses 20–30 Hz.
Children train on the labeled OPEN and CLOSE examples. At inference, child
covariance and prediction are computed only for windows passing the parent
gate and the child's quality check. The child also receives falsely routed
rest windows, which count as false movement decisions in evaluation.

Both causal bands are filtered independently from the beginning of each
full recording. The child uses the same two-second time window as the parent.
The narrower band has its own OAS covariance estimates and fitted tangent
reference. The code passes EEG samples from the appropriate band into each
stage. Frequency filtering precedes covariance estimation.

The settings are recorded in `configs/ofner_hierarchy.json` before scoring.
The 20–30 Hz interval is the fixed user-specified hypothesis for this comparison.
There is no search over bands or movement thresholds on the test recordings.

## Splits and cleaner arm

The causal validation fits runs 1–6 and scores runs 7–8 of Ofner participants
1–5. Final models fit runs 1–8 and score the already inspected runs 9–10.
Both child-band variants are reported at both stages without selecting a
winner from test scores. Models are evaluated pooled and per participant.

The final cleaner arm reuses the original training-fitted ICA and AutoReject
settings from runs 1–8. Full recordings receive the original 1–40 Hz prefilter,
full-cap reference and fixed ICA, then 20–30 Hz filtering and frozen post-ICA
AutoReject before selecting and re-referencing the nine channels. The parent
and control child reuse the original cleaned 8–30 Hz windows. A rejected
narrow-band window reaching the parent gate produces `child_artifact_hold`.

The existing cleaner fit includes runs 7–8, so cleaned scores on those runs
would share preprocessing fitting data. Inner validation therefore uses the
causal arm only. The final cleaned run-9/10 results use training-only fitted
cleaning parameters. This fixed cleaner transfer does not optimize repair
settings for the narrower band. The paired cleaner comparison includes band
dependent repair as well as the covariance change.

## Metrics

`report.md` compares full three-class balanced accuracy, binary macro gate BA,
rest false movement fraction, fraction of true movement windows forwarded,
and child-only OPEN/CLOSE balanced accuracy. The last diagnostic evaluates
children on known movement windows solely to separate subtype decoding from
parent routing errors. It has a 50% binary chance reference. The full
three-class score has a 33.3% chance reference.

`comparison.json` retains per-person scores, per-class recalls, confusion
matrices, gate reasons, coverage, and the conditional child's sample count.
The report also includes the original flat tangent-space model results.
The subtype frequency change cannot alter the shared parent's movement score.

## Recorded comparison

The first completed comparison is saved locally in
`outputs/ofner2017_hierarchy_20_30/report.md`, with individual scores and
confusion matrices in `comparison.json`. Final exploratory scores use Ofner
participants 1–5, fitting runs 1–8 and scoring runs 9–10. There are 180 test
windows: 60 REST, 60 OPEN and 60 CLOSE. Each individual model scores 36 windows.

| Processing | Model | Pooled three-class BA | Mean individual three-class BA |
|---|---|---:|---:|
| Causal | Original flat tangent-space reference | 45.0% | 51.7% |
| Causal | Hierarchy, 8–30 Hz child | 46.7% | 52.2% |
| Causal | Hierarchy, 20–30 Hz child | 47.2% | 51.1% |
| Cleaner | Original flat tangent-space reference | 44.4% | 52.2% |
| Cleaner | Hierarchy, 8–30 Hz child | 48.9% | 53.9% |
| Cleaner | Hierarchy, 20–30 Hz child | 45.0% | 51.1% |

The 20–30 Hz child does not show a consistent advantage. Its causal pooled
increase is one additional correct test window out of 180; average individual
BA decreases. In the cleaner arm, both pooled and mean individual BA decrease.
Causal validation is also mixed: pooled BA changes from 45.6% to 43.9%, while
mean individual BA changes from 52.2% to 52.8%. These observations do not select
a band or establish a confirmed improvement on new recordings or participants.

The gate creates a substantial rest-versus-movement tradeoff. In the causal
pooled model, rest false movement falls from 53.3% for the original flat
reference to 8.3% (5/60 rest windows), but only 50.0% (60/120) of actual
movement windows reach the child. For individual causal models, the averages
are 23.3% rest false movement and 71.7% actual movement forwarded. In the
cleaner pooled model, 11.7% (7/60) of rest windows are falsely forwarded and
53.3% (64/120) of movement windows reach the child. Both child bands have the
same gate decisions in this run; no narrow-band artifact holds occur.

The comparison with the flat reference changes the model structure, parent
priors and decision threshold together, so it does not isolate the cause of
the reduced rest false movement. The paired broad-versus-narrow child
comparison keeps the parent fixed. Neither gate score nor the fixed 0.70
threshold has been calibrated as a probability of a correct command.

## Reproduce

Use the existing pinned offline and Riemannian environment and the prepared
Ofner files. This command writes to a new experiment directory.

```powershell
.\.venv\Scripts\python.exe -m eeg_decoder.ofner_hierarchy --output outputs/ofner2017_hierarchy_20_30
```

Interrupted preparation can resume its verified band caches when code,
dependencies and settings match. Completed comparisons require a new output
directory. Every model saves its training trial IDs and both children's
predictions, including parent scores and routing reasons. This is a local
recorded EEG experiment using three-class Ofner artifacts.

- [OAS covariance estimation](https://pyriemann.readthedocs.io/en/v0.12/generated/pyriemann.estimation.Covariances.html)
- [Tangent-space mapping](https://pyriemann.readthedocs.io/en/v0.12/generated/pyriemann.tangentspace.TangentSpace.html)
