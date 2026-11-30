# Ofner leave-one-subject-out evaluation

The five folds use Ofner participants 1–5. Each fit uses runs 1–8 from four
participants and scores all ten runs from the fifth. A second view scores the
same fold predictions on runs 9–10 for comparison with the earlier same-person
split. The parent uses 8–30 Hz with a 0.65 gate and the OPEN/CLOSE child uses
15–25 Hz, as recorded in `configs/ofner_primary.json`. Each fold refits the
classifier and its tangent references on the source participants.

The causal arm uses the existing filters and cached windows. For the cleaned
arm, each source participant retains their own cleaner fitted on runs 1–8.
The held-out recordings receive fixed ICA and repair settings from the
lowest-numbered source participant, chosen by ID before scoring. This tests
one way of transferring the cleaner. It also creates a difference between
how the training and held-out recordings are cleaned. The test participant's
own fitted cleaner is excluded from each fold.

Three-class balanced accuracy includes gate misses. The score counts parent
artifact rejections as errors. The report distinguishes movement windows below
the parent threshold from all movement windows held, which also includes
artifact holds. Child-only balanced accuracy scores OPEN versus CLOSE on
usable movement windows independently of the gate. Rest false activation is
the fraction of all true rest windows that produced OPEN or CLOSE.

The model settings were previously selected on this five-person cohort. The
folds hold out individuals from fitting, and the results remain exploratory
because the cohort informed the settings.

The completed run used 576 training windows and 180 held-out windows per
fold. Across all ten held-out runs, mean BA was 38.0% with causal processing
and 39.3% with cleaner transfer. Mean child-only BA was 51.2% and 51.5%,
respectively. The cleaner-transfer folds activated movement on 31.3% of rest
windows and held 50.2% of movement windows. All folds retained every window.

On runs 9–10, cleaner-transfer BA was 40.6%, compared with 47.2% for the
earlier cleaned pooled model trained on runs 1–8 from all five people. The
comparison changes both access to the held-out person's training data and
how their recordings are cleaned. See `outputs/ofner2017_loso/report.md`
for both processing arms and the participant-level gate metrics.

Run from the project root after the original Ofner preparation and band search.
Use the existing offline and Riemannian dependencies and a fresh output path.

```powershell
.\.venv\Scripts\python.exe -m eeg_decoder.ofner_loso --output outputs/ofner2017_loso
```

The output includes a readable report, fold metrics and training trial IDs,
and predictions for all held-out trials. The fold results include coverage,
macro-F1, per-class recall, and confusion matrices.
