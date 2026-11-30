# Fixed offline artifact-cleaning experiment

The CSP setting search is deferred. The active experiment uses four fixed CSP
components and evaluates predefined preprocessing arms on development subjects
1-5. Previously inspected run 12 stays exploratory. Mario's recorded experiment
also evaluated participants 6-10, so that cohort is now inspected. See
`decoder_comparison_2026-11-01.md`. Historical validation remains available.

## Install and run

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-offline.txt
.\.venv\Scripts\python.exe -m eeg_decoder.offline_cleaning
```

Only the existing 15 EDF files are used. Outputs go to `outputs/offline_cleaning`.
The optional requirements file adds autoreject and its dependencies to the
original exact environment. Base decoder installation does not require them.

### Fixed 150 microvolt experiment

```powershell
.\.venv\Scripts\python.exe -m eeg_decoder.offline_cleaning --config configs/offline_cleaning_150uv.json
```

This writes a separate experiment to `outputs/offline_cleaning_150uv`. All 64
channels use a fixed 150 microvolt **peak-to-peak** threshold at both screening
stages, on the filtered/referenced data at that stage. This is not a threshold
on raw EDF voltage or an absolute +/-150 microvolt limit. The original
pipeline already high-passed ICA fitting data at 1 Hz (1-40 Hz bandpass); this
setting is now explicit in `ica_fit_bandpass_hz`.

Consensus candidates are 0.1 through 0.6. Repair candidates are 1, 2, 4, 8, 12,
16, 19 channels: floor(0.30 * 64) = 19 (29.7%). These are training-only grid
candidates, not a requirement to repair 19 channels or select consensus 0.6.
Both stages choose their own parameters for each participant. Standard
AutoReject can retain windows with more flagged channels than the selected
repair count, leaving some flags unrepaired. The report explicitly counts these.

The pinned autoreject 0.5.1 public fit ignores its constructor `thresh_func`.
`FixedVoltageAutoReject` therefore uses that release's internal native CV routine
with a fixed threshold callable, then delegates logs and interpolation to the
public AutoReject transform. A version guard and synthetic repair/rejection and
serialization test protect this adapter. Thresholds are fixed **before** CV,
rather than changed after learning repair/consensus settings.

The first run retained 149/150 exploratory test windows versus 136/150 for the
learned-threshold experiment. Pooled accepted BA was 52.3% versus 53.9%;
coverage-adjusted balanced correct fraction was 52.0% versus 48.7%. Six retained
test windows had unrepaired flags. This is an exploratory combined settings
comparison, not an isolated test of each change or confirmation of improvement.
The provisional ICA exclusions changed (S005 component 0, none for S003), so
component maps require review again. This cleaning run accessed participants
1-5 only. Participants 6-10 were separately evaluated in Mario's experiment.

## Cleaning workflow

1. Read all 64 EEG channels and attach MNE's `colin27_1005` template positions.
   These are approximate standard positions, not participant-specific digitization.
2. Apply a fourth-order Butterworth 1-40 Hz forward/backward filter separately
   to each complete recording. Apply a full-cap average reference.
3. Use the original two-second, one-second-offset annotation windows. Fit an
   initial AutoReject on runs 4/8 only; omit its rejected training epochs from
   ICA fitting. Do not feed its interpolated signals into the ICA fit.
4. Fit a reproducible 20-component Picard ICA on those training epochs. Remaining
   PCA components are retained during reconstruction by MNE's default apply.
   Failure to converge or fewer than 20 usable training epochs stops the run.
   Picard was chosen after FastICA failed to converge on participant 3's
   training data; this solver decision did not use classification scores.
5. Identify provisional ocular candidates by absolute correlation with Fp1/Fp2
   after MNE's 1-10 Hz EOG scoring filter. Exclude at most two components with
   correlation >= 0.9. This is a fixed heuristic: frontal EEG proxies can contain
   neural signal, and these recordings have no dedicated EOG. Inspect
   `ica_review.json` and `ica_candidates.png` before accepting the exclusions.
   A participant can have zero exclusions. This does not address every muscle,
   cardiac, movement, or electrode artifact.
6. Apply that ICA to each recording, then full-recording forward/backward 8-30 Hz
   filtering. Fit a second AutoReject on the resulting runs 4/8 only and apply
   it without refitting to all windows. Its internal cross-validation estimates
   unsupervised amplitude/repair parameters; there is no CSP hyperparameter search.
   The small grid allows 1, 2, or 4 interpolated electrodes and consensus
   fractions 0.1, 0.2, 0.3 with three folds. It uses random-search threshold
   estimation, one worker, and a fixed seed. Rejected test windows are abstentions.
7. AutoReject reconstructs flagged EEG channels using MNE spherical-spline
   interpolation from the other scalp electrodes. It cannot recover the original
   missing measurements. Per-window repaired and rejected channels are logged.
8. Select the nine central decoder channels and subtract their mean again.
   Fit four-component CSP with `reg='ledoit_wolf'`, then shrinkage LDA, on
   retained runs 4/8. Apply it to retained run-12 windows.

Zero-phase filtering uses future samples and squares the one-pass filter's
magnitude response. It may spread transients backward and forward across cues;
it does not reliably contain isolated spikes. These results cannot be used to
claim live replay performance or immediate command availability. Filtration is
always recording-local, so run-12 samples cannot enter training recordings.

Ledoit-Wolf shrinks covariance toward a scaled identity matrix. It stabilizes
covariance conditioning and is not robust amplitude clipping or a guarantee
against outliers. Here it replaces the CSP class-covariance estimator; LDA's
existing `shrinkage='auto'` remains. Interpolation and ICA can lower effective
rank; selected-channel average referencing leaves at most eight dimensions.

## Evaluation and audit

Four fixed arms are reported for the pooled model and each individual model:
causal original baseline; zero-phase nine-channel baseline; the latter with
Ledoit-Wolf CSP; full cleaning with Ledoit-Wolf CSP. The full arm combines
reference, broad prefilter, ICA, repair and rejection changes, so a gain cannot
be attributed to any one of those changes alone. AutoReject suitability and
ICA exclusions remain provisional, not proven optimal for this dataset.

`report.md` includes accepted-window balanced accuracy, test coverage, all arms
scored on the same cleaned test IDs, and a coverage-adjusted balanced correct
fraction that counts abstentions as unsuccessful trials. Shared test IDs help
compare methods but their training sets may differ. `comparison.json` adds
false activations and full metrics. Each arm saves model/prediction/trial IDs.
Per-person logs record all cleaner fitting IDs (runs 4/8), original annotation
metadata, learned thresholds, interpolated channels, rejections, and exclusions.

`cleaning_example.png` shows the largest pre-cleaning amplitude window per
participant, chosen without looking at class or prediction success. Example
plots and ICA component maps should be checked alongside retention by class.
Freeze future rules before accessing a newly documented uninspected cohort.

## Paired evaluation for new decoders

Keep the original causal CSP–LDA configuration as the project reference. For
each new decoder, train and evaluate two versions: one with the decoder's
standard preprocessing and one with the offline cleaner from
`configs/offline_cleaning_150uv.json`. Fit each version from scratch on its own
training inputs. Use the same decoder architecture, channel inputs, training
settings, labels, candidate trial IDs, and train/test split in both versions.
Fit each participant's ICA and select the AutoReject repair and consensus
settings using their training recordings only. Report the chosen settings.

Compare each new decoder with the fixed CSP–LDA reference to measure the
change in overall performance. Compare the two versions of the same decoder to
measure the effect of adding the full preprocessing pipeline. To isolate
ICA and AutoReject specifically, match the filters and referencing across both
versions and vary the artifact cleaning steps. Treat Ledoit–Wolf as a separate
decoder setting when the model uses covariance features.

Report pooled and individual model results separately. Include balanced
accuracy on the windows both versions retained, coverage by class, and the
class-balanced correct fraction over all planned test windows, counting
rejections as unsuccessful. Record rest false activations with their
denominator and report rest abstentions separately. This shows whether a
change in accuracy coincides with a change in which windows received predictions.

Run 12 remains exploratory. Freeze the comparison protocol before evaluating
a newly documented uninspected cohort. The current cleaner uses zero-phase filtering over
full recordings. A streaming deployment needs its own causal preprocessing
and evaluation.

## Sources

- [AutoReject's ICA workflow](https://autoreject.github.io/stable/auto_examples/plot_autoreject_workflow.html)
- [AutoReject API and learned parameters](https://autoreject.github.io/stable/generated/autoreject.AutoReject.html)
- [MNE ICA and EOG correlation scoring](https://mne.tools/stable/generated/mne.preprocessing.ICA.html)
- [MNE ICA solver discussion](https://mne.tools/stable/auto_tutorials/preprocessing/40_artifact_correction_ica.html)
- [MNE spherical-spline interpolation](https://mne.tools/stable/auto_tutorials/preprocessing/15_handling_bad_channels.html)
- [MNE CSP covariance options](https://mne.tools/stable/generated/mne.decoding.CSP.html)
- [SciPy forward/backward SOS filtering](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html)
- [Ledoit-Wolf estimator and shrinkage formula](https://scikit-learn.org/stable/modules/generated/sklearn.covariance.LedoitWolf.html)
