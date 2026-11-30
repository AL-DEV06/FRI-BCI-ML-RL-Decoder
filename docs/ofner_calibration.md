# Calibration on a held-out Ofner participant

The five folds train on runs 1–8 from four people. The target's first recording
provides six labeled REST windows and twelve labeled movement windows, each two
seconds long. All variants score runs 2–10 from the target. Causal filtering and
the previous fold-specific cleaner transfer are evaluated on matching splits.
The three adaptation methods are tested separately against the fixed 0.65 gate.

1. **Riemannian rest alignment.** Estimate a Riemannian mean OAS covariance
   from each source person's training REST windows and the target's first-run
   REST windows. Apply the congruence transform using the inverse square root
   of that mean, separately for parent and child frequency bands. Identity then
   represents the person's average calibration REST covariance. Map aligned
   features into the tangent space at identity and fit both LDAs on aligned
   source data. Use the 0.65 parent gate. This is a rest-anchored version of
   [Riemannian covariance recentering](https://pubmed.ncbi.nlm.nih.gov/28841546/).
2. **Fast tangent LDA intercept shift.** Move the parent's logit intercept by
   the difference between the pooled source REST median and the target's
   calibration REST median. Preserve the classifier weights and use the 0.65
   gate on shifted scores. For fixed weights this is equivalent to moving the
   threshold on the original scores. The child receives the original features.
3. **Adaptive threshold.** Keep the unaligned model and choose a gate from
   0.00 to 1.00 in 0.05 steps using the target's labeled calibration windows.
   Minimize twice the false activation rate on REST plus twice the wrong
   OPEN/CLOSE rate on actual movement plus the movement hold rate. Ties favor
   fewer wrong actions, then proximity to 0.65, then the higher threshold.
   Freeze that threshold for runs 2–10. This experiment adapts once per person.

The cost weights are an experimental interpretation of the preference for holds
over wrong actions. Lower cost is better under these weights. An always-HOLD
reference has cost 1 and BA 33.3%. The subtype error rate uses all true movement
windows, so it falls with extra holds even if the child itself stays unchanged.
Child-only BA measures subtype discrimination before gating. Parent-rejected
windows count as errors in the reported three-class BA. The cohort informed
the fixed bands and gate, so these are exploratory comparisons.

After preparing the existing Ofner and band-search data, run from the project
root using a fresh output path.

```powershell
.\.venv\Scripts\python.exe -m eeg_decoder.ofner_calibration --output outputs/ofner2017_calibration
```

The output contains per-fold split IDs, adapted thresholds, test predictions,
metrics, and a readable report.

## Observed results

All methods scored the same 162 windows per participant at full coverage.
Predictions from the fixed gate match the previous LOSO run on the overlapping
trials. Causal rest alignment had the highest mean three-class BA (42.3%) and
child BA (53.0%). Relative to the causal fixed gate, false rest activations
fell from 32.2% to 14.1%, wrong OPEN/CLOSE per true movement fell from 25.9%
to 17.6%, and holds increased from 50.9% to 61.9%.

With cleaner transfer, rest alignment had the highest mean BA (40.9%) among
the cleaned variants. The adaptive gate had the lowest preference cost in
both processing arms, largely because it held 88.0% of movements in the
causal arm and 89.8% with cleaner transfer. Each measured cost exceeded the
always-HOLD reference under the experimental weights. The cleaned adaptive
thresholds in subject order were 1.00, 1.00, 0.15, 0.95 and 0.95.
The full comparison is saved in `outputs/ofner2017_calibration/report.md`.
