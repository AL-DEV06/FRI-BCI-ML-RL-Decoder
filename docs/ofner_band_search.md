# Ofner child-band and movement-gate search

This extends the [fixed hierarchy experiment](ofner_hierarchy.md) with five
child bands: 15–25, 15–30, 20–25, 20–30 and 25–30 Hz. Each is evaluated at
parent movement-score thresholds 0.60, 0.65, 0.70, 0.75 and 0.80. The parent
remains 8–30 Hz with equal REST/MOVEMENT priors. Covariance is OAS; tangent
mapping and shrinkage LDA are fitted separately for each stage. Samples are
filtered from recording starts, before the existing two-second windows.

Selection uses causal data only: fit runs 1–6 and validate on runs 7–8 of
participants 1–5. The 25 combinations are ordered by pooled three-class BA,
then pooled child-only BA, then mean individual BA, then lower pooled
movement-threshold misses. Remaining exact ties use ascending band endpoints
and threshold. The two best combinations are locked in `selection.json`
before their final scores are computed. They may share a band if two
thresholds for that band rank highest. No thresholds are tuned per person.

Finalists are refitted on runs 1–8, then scored on the previously inspected
runs 9–10, using causal processing and the frozen cleaner as separate arms.
The existing cleaner fitted runs 1–8, so it cannot independently validate on
runs 7–8. Cleaner results do not enter selection. Its post-ICA repair settings
are transferred from the original 8–30 Hz fit; they are not retuned per band.
The 20–30 Hz cache is verified and reused. Other bands get separate verified
caches. ICA, references, source trial IDs, and recording checksums follow the
fixed experiment. Original outputs are preserved.

Pooled and individual three-class BA include movement windows held as REST.
The missed-movement fraction counts actual movement windows whose parent
score is strictly below the gate. Narrow-band artifact holds are counted
separately. Child-only BA scores OPEN/CLOSE on usable true movement windows
without parent routing errors. Coverage is retained alongside every metric.
Child-only BA is independent of threshold; parent threshold misses are
independent of child band when comparing identical parent inputs.

Pooled models fit and score different runs from the same people. High pooled
BA here supports that setting; it does not measure unseen-person
generalization. A later experiment should lock the pipeline before applying
it to held-out Ofner participants. The run-9/10 comparison remains exploratory.

## Completed comparison

The local run is saved in `outputs/ofner2017_band_gate_search/`. Its two
selected combinations both use 15–25 Hz, with gates of 0.60 and 0.65.
Their pooled validation BAs are 48.3% and 46.1%, respectively. Selection was
saved before final scoring. The following scores are the subsequent run-9/10
exploratory comparison, not the validation scores used to rank candidates.
Paired columns show pooled / mean individual values.

| Child band | Gate | Cleaner | Pooled BA | Mean individual BA | Child-only BA (pooled / individual) | Movement below gate (pooled / individual) |
|---|---|---|---:|---:|---:|---:|
| 15–25 Hz | 0.60 | Without | 44.4% | 51.1% | 52.5% / 55.0% | 37.5% / 23.3% |
| 15–25 Hz | 0.60 | With | 47.2% | 52.2% | 55.8% / 56.7% | 35.8% / 22.5% |
| 15–25 Hz | 0.65 | Without | 43.9% | 50.6% | 52.5% / 55.0% | 44.2% / 25.0% |
| 15–25 Hz | 0.65 | With | 47.2% | 52.8% | 55.8% / 56.7% | 40.0% / 23.3% |

All final windows are retained, and no child artifact holds occur. Pooled
rest false movement is 28.3% without / 23.3% with the cleaner at the 0.60
gate, and 21.7% / 18.3% at 0.65. Lowering the gate therefore reduces missed
movement while allowing more rest windows through. The cleaner results are
a transfer comparison for the selected causal settings, not winners from a
separate cleaner search. These settings do not establish an improvement over
the previously inspected models or generalization to unseen people.

## Primary candidate decision — 2026-11-18

The user prefers missed movement to false movement activation. Among the two
finalists, the cleaned 15–25 Hz child with a 0.65 parent movement gate is now
the primary Ofner research candidate. Both cleaned finalists have pooled BA
47.2%; raising the gate from 0.60 to 0.65 lowers pooled rest false movement
from 23.3% to 18.3% while increasing movement-threshold misses from 35.8% to
40.0%. Mean individual BA is 52.8% at the chosen setting.

`configs/ofner_primary.json` records the decision and hashes of the existing
pooled and five participant artifacts. This is a preference decision after
inspection of exploratory results, not a new validation-selected optimum or
the lowest false-activation model across all prior experiments. The previous
fixed CSP baseline and experiment results remain comparison references.

The parent gate controls whether movement is attempted. It does not enforce
confidence in the child's OPEN/CLOSE choice: pooled child-only BA remains
55.8%, so movement-subclass mistakes remain. Future selection should express
separate costs for false rest activation, wrong movement and missed movement
using development data before confirmation. The selected cleaner uses offline
non-causal filtering; this registry does not enable live robot control.

## Reproduce

Use a fresh output directory:

```powershell
.\.venv\Scripts\python.exe -m eeg_decoder.ofner_band_search --output outputs/ofner2017_band_gate_search
```

The protocol records the code, package versions and grid before scoring.
Preparation can resume with unchanged code and settings. Once selection is
locked, rerunning requires a fresh output directory. `report.md` shows only
the two finalists, `validation.json` retains the full search for audit, and
`finalists.json` holds compact final metrics. Models, training IDs and scores
are saved for pooled and individual fits. This is an offline experiment.
