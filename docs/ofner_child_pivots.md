# Ofner child architecture comparisons

Both Ofner tests use the established five leave-one-subject-out folds. The
macro model fits four source people and aligns the held-out person with the
six labeled REST trials in run 1. The fixed parent uses 8–30 Hz, the +1 to
+3 s interval and a 0.65 gate. Reproduction checks compare its scores and
the 15–25 Hz reference child with the saved trial-level predictions.
Each child predicts on every evaluated trial. The same macro gate turns
its prediction into OPEN, CLOSE or HOLD.

## 1. Causal 0.3–3 Hz MRCP

The test compares the beta reference with three fixed variants. The first
uses MRCP time bins from +1 to +3 s after the cue. The second uses the
earlier +0 to +2 s interval. The hybrid concatenates the reference beta
tangent features and the matched +1 to +3 s time bins. Each time-domain
feature averages samples in one of 20 approximately 100 ms bins per
channel. Causal Butterworth filtering runs before window extraction.
Per-person, per-bin centering uses mean REST features from source
training runs 1–8 or target run 1. Standardization and shrinkage LDA fit
source movement samples only. Evaluation uses target runs 2–10.

Ofner et al. motivate the band with a low-frequency time-domain
experiment using zero-phase filtering and movement-onset alignment.
The present cue-locked causal comparison uses a different protocol.
[Ofner et al., 2017](https://doi.org/10.1371/journal.pone.0182578)

## 2. Few-shot child adaptation

An early labeled subset provides 12 or 18 OPEN trials and the same number
of CLOSE trials from runs 2–3 or 2–4. For each of the four feature sets,
a local shrinkage LDA fits those trials. A second variant averages the
local and source class scores with equal weight. The zero-shot, local,
and blended children all score target runs 5–10. Run 1 supplies REST
alignment. The adaptive child never supplies labels or scores to the
parent. Each fold exports calibration and test IDs for checking separation.

Child-only BA scores every labeled OPEN/CLOSE trial. System BA includes
REST and movement held by the parent. Wrong subtypes use both all true
movements and only forwarded true movements as denominators. The
provisional follow-up rule requires a child BA gain of at least five
percentage points, no higher wrong-subtype rate per true movement and
no lower system BA relative to the paired zero-shot model.

## 3. Left versus right fist imagery control

The separate PhysioNet EEGMMIDB sample provides left and right fist imagery
on runs 4, 8 and 12. Four source participants' runs 4 and 8 fit the
15–25 Hz covariance child. Target run 4 supplies REST for alignment,
and target run 12 supplies left/right test trials. The control scores the
two imagery labels directly. Its screening rule requires 60% pooled BA
and above-chance BA in at least four of five folds. The task, visual cues,
subjects and recording setup differ from Ofner. The result is a comparison
for this distinct-hand task with its own uncertainties.
[PhysioNet EEGMMIDB protocol](https://physionet.org/content/eegmmidb/1.0.0/)

All three experiments use the locally available recordings. Run from the
project root with the existing environment and a fresh output folder.

```powershell
.\.venv\Scripts\python.exe -m eeg_decoder.ofner_child_pivots --output outputs/ofner2017_child_pivots
```

The output contains the frozen protocol, three reports, and metrics and
split details for each experiment. The five Ofner participants are part
of the prior development cohort.

## Observed results

1. **Zero-shot MRCP. No-go.** On 540 true movement windows, the beta
   reference reached 53.0% child BA. The matched, early and hybrid MRCP
   arms reached 47.4%, 50.0% and 48.9% respectively. Each also increased
   wrong subtypes per true movement.
2. **Few-shot child adaptation. Go for follow-up on early MRCP.** On the
   shared 360-movement test set, averaging the source and 18-per-class
   target models raised early MRCP child BA from 50.3% to 56.4% and
   increased child BA in all five folds. Wrong subtype per true movement
   fell from 19.2% to 13.9%. The rate among forwarded true movements
   fell from 49.6% to 36.0%. Overall BA rose from 40.9% to 44.4%.
   The paired zero-shot beta child had 50.8% child BA and 41.1%
   overall BA on these same windows.
3. **Left/right control. No-go.** The five PhysioNet folds yielded 47.9%
   pooled BA over 75 movement trials, with two of five folds above chance.

The fold audit verified common trial IDs and identical parent scores and
gate decisions across variants within each Ofner experiment. Calibration
and scored trials were disjoint. The recorded pilot is in
`outputs/ofner2017_child_pivots/`.
