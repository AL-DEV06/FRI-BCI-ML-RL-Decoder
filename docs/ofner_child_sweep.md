# Rest alignment for new participants and independent child features

The new-participant primer uses nine central channels, causal 8–30 Hz filtering,
and the +1 to +3 s window after the cue for its REST/MOVEMENT decision.
The parent has equal class priors and a fixed 0.65 gate. Its reference child
uses 15–25 Hz and the same window. Each band and window uses OAS covariance
and a separate Riemannian mean of REST covariances. For a new person, six
labeled REST trials from run 1 supply these means. Whitening moves each mean
to identity. The classifiers receive tangent features at identity.

The OPEN/CLOSE classifier already trained on movement labels alone. This
experiment varies its frequency band, time interval and training session.
REST enters child feature alignment. Only labeled OPEN and CLOSE windows enter
child LDA fitting. Each recording is referenced and filtered before extracting
windows. Each trial contributes one prediction for a given configuration.

The configuration tests seven bands (13–30, 13–20, 15–25, 20–30, 30–40,
30–35 and 35–40 Hz), the +1 to +3 s reference interval, and five 1.5 s
intervals starting at +0.50, +0.75, +1.00, +1.25 or +1.50 s after the cue.
These times are measured from the instruction, which may precede physical or
imagined movement onset.

The three child training conditions use imagery runs 1–8, execution runs
1–2, or both. Four source participants contribute 384, 96 or 480 OPEN/CLOSE
windows respectively per outer fold. Each source participant and session
gets its own training REST reference. EEG is the only feature input. The
source dataset distinguishes executed movements and kinesthetic imagery.
[Ofner et al.](https://doi.org/10.1371/journal.pone.0182578)

For each outer fold, the four source people rotate through inner validation.
Each inner fit excludes the validation person's imagery and execution data.
Validation uses imagery runs 2–8 after run-1 REST calibration. Rank the 42
candidates by mean child-only BA, then mean worst-class recall, then grid
order. Refit the selected child on the four sources, then score the fifth
person's imagery runs 2–10. Only that person's six calibration rest trials
contribute to alignment. A fourth comparison adds execution examples at
exactly the imagery-selected features to isolate the effect of extra data.
Each outer fold can select a different configuration.

Child metrics classify every true movement window, including all trials the
parent holds. System metrics score the gated REST/OPEN/CLOSE decision.
The wrong-subtype rate divides accepted OPEN↔CLOSE mistakes by all true
movement trials. The companion conditional rate divides the same mistakes
by forwarded true movements. The test cohort previously informed the primer,
so the results are exploratory.

The execution pilot downloads ten public recordings to the local data
directory and checks them against the Zenodo manifest. S01's numbered EEG
channels follow the [MOABB Ofner mapping](https://github.com/NeuroTechX/moabb/blob/develop/moabb/datasets/upper_limb.py).
Run the experiment from the project root in the existing environment.

```powershell
.\.venv\Scripts\python.exe -m eeg_decoder.ofner_execution_subset
.\.venv\Scripts\python.exe -m eeg_decoder.ofner_child_sweep --output outputs/ofner2017_child_sweep
```

Use a fresh output directory for repeats. The output contains the search
protocol, inner scores, fold selections, held-person predictions, confusion
counts, a report, and a source-trained reference primer. For a new participant
the artifact expects individually rest-aligned tangent features; the stored
classifier weights use all five development participants.

## Observed transfer to imagery

Across the 540 true movement trials, the reference child correctly classified
286 and the independently tuned combined child correctly classified 285.
OPEN recall rose from 34.4% to 44.8%, while CLOSE recall fell from 71.5% to
60.7%. The imagery-only and combined searches each selected a band within
30–40 Hz in three of five folds, with different time intervals across folds.
The fixed 15–25 Hz reference remains the child in the saved primer.

| Training variant | Ungated child BA | Wrong subtype / all true movements | Wrong subtype / forwarded true movements |
|---|---:|---:|---:|
| Fixed imagery reference | 53.0% | 17.6% | 46.1% |
| Imagery sweep | 52.4% | 17.0% | 44.7% |
| Execution sweep | 47.6% | 20.6% | 53.9% |
| Combined sweep | 52.8% | 17.0% | 44.7% |
| Add execution at imagery-selected settings | 51.1% | 17.2% | 45.1% |

The identical parent gate held 334 of 540 true movements. The parent also
forwarded 38 of 270 REST windows. This pilot adds 96 execution examples per
fold and scores cue-locked imagery in the same five development participants.
Its transfer results depend on that execution sample size and timing.
