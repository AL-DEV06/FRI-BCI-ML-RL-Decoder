# DRAFT — Stieger Continuous Request-Timing Measurement Contract (Task 004b)

> **Status:** `DRAFT` (revised per Task 004b review; no continuous controller, out-of-fold calibration pipeline, threshold sweep, robot rollout, or Phase 2 endpoint amendment is implemented or authorized by this document).

## 1. Scope, Phase 2 Separation & Cohort Sequencing
- **Phase 2 preservation:** The frozen `+3999 ms` conditional `UD` endpoint protocol (`configs/phase2_training_v2.json`) remains unchanged and separate. Endpoint ROC-AUC on surviving `+3999 ms` trials does not establish asynchronous request-timing performance. Any future continuous-timing experiment requires its own versioned protocol, config, and output directory—never a retroactive edit to Phase 2 artifacts.
- **Cohort sequencing (matching `PROJECT_FINISH_ROADMAP_2026-11-26.md` §3 Task 007):** Under the project's default cohort plan, Stieger `test_subjects = [5, 6, 15, 18, 20, 27, 28, 34, 50, 54]` confirm the frozen cued `+3999 ms` endpoint study. Any continuous request-timing method designed or selected after viewing those participants' endpoint results **must treat those 10 participants as already inspected**, using either a separate untouched dataset for confirmatory continuous claims or reporting Stieger continuous results as explicitly exploratory.

## 2. Continuous Segment Construction, Causality & Scoring-Annotation Invariance
1. **Within-run continuous segments (`UD` primary scope):**
   - Primary binary request-timing streams evaluate homogeneous `UD` (`tasknumber == 2`) runs (`targetnumber == 3` Both-Hands MI vs. `targetnumber == 4` Deliberate Relaxation). `LR` (`tasknumber == 1`) and `2D` (`tasknumber == 3`) runs are never merged into `UD` streams.
   - Adjacent trials `(k, k+1)` in original recording order may be joined into a continuous elapsed-time segment **only** when the Task 004b boundary audit classifies the join as `valid_within_run_dedup_join` or `continuous_dedup_with_in_timeline_artifact_mask` (`same_run == True`, `trialnumber_step == 1`, uniform `10.0 ms` spacing with converter-consistent `-1991 ms / -991 ms / +9 ms` relative origin, full-precision `500–1000 ms` overlap discrepancy `<= 1e-3 uV`, and per-channel step ratios `<= 20.0x` engineering screen).
   - **Deduplication rule:** Retain trial `k` through `e0 - 1` (preserving `state_id == 5`, `post_trial_outcome`, on `[resultind_100hz + 1, e0 - 1]`) and resume at trial `k+1`'s **first new sample** `s1 + 100` (`times_ms = -991.0 ms`).
   - **Hard breaks (never joined):** Every `runnumber` change (`inter_run_break_unknown_gap`), missing `trialnumber` gap, timestamp/origin mismatch, channel step anomaly, mixed-task boundary, or unconverged overlap discrepancy remains a **hard segment break**.
2. **Causal preprocessing, warmup, score expiry & state carryover:**
   - Apply `9`-channel causal `8–30 Hz` Butterworth `sosfilt` initialized via step-matched `sosfilt_zi` on sample `0` of each continuous segment and carry filter state strictly forward across valid within-run joins.
   - **Segment warmup:** Suppress request emission during the initial `max(W_max, 2.0 s)` (`200` samples at `100 Hz`) after each hard segment break so shard/bandpass startup transients settle and trailing windows fill completely.
   - **Score cadence & expiry:** Evaluate trailing causal windows at fixed cadence (`4 Hz` / `250 ms` default) with `available_at_s >= window_end_s` and `max_age_s = 1.0 s`. Stale or gapped scores clear pending accumulation without fabricating requests.
   - **Zero hidden resets:** Filter state, accumulator state, re-arm dwell timers, and refractory timers carry continuously across valid within-run joins and across `20 s` robot-slot boundaries. Never reset or re-arm at `cue` onset, `feedback` onset, `resultind`, or valid trial joins.
3. **Strict artifact causality & scoring-annotation invariance:**
   - Whole-trial `artifact` (`TrialData.artifact`) and `state_id == 6` (`unlabeled_or_artifact`) are **retrospective scoring annotations**, not causal sensor inputs. **Never delete `artifact == True` trials and stitch `k-1` to `k+1`.**
   - Primary causal controllers **must not** consult `artifact` or `state_id == 6` to clear, disarm, freeze, or schedule post-artifact warmups. Keep annotated artifact spans in-timeline, step the causal filter/decoder/controller uninterrupted across all finite samples, and **log all emitted requests** even during scoring-excluded spans (reporting excluded-span emissions alongside scored metrics).
   - An annotation-assisted reset may be evaluated **only** as a separately labeled `privileged_oracle_diagnostic`. Any future causal signal-quality rule requires observable raw-EEG inputs, explicit availability timestamps, and a declared recovery rule without label access. Non-finite (`NaN`/`Inf`) or unavailable hardware samples in `eeg` may trigger an explicit causal missing-data reset without reading labels.
   - **Mandatory future test invariant:** Mutating scoring-only fields (`state_id`, `targetnumber`, `artifact`, `triallength_s`, `resultind`) while holding `eeg` and `srate_hz` fixed **must leave all causal scores, controller states, and emitted request timestamps byte-identical**.

## 3. Interval Definitions, Exposure Loss Accounting & Visual Confounds
- **Mutually exclusive scoring states (`UD` streams):**
  - **Active MI episodes (`targetnumber == 3`, non-artifact):** Retain all non-artifact `UD` MI trials, including early-ended feedback trials (`< +3999 ms`; do **not** label every short trial a target hit without verifying `result` / `forcedresult` / `targethitnumber` outcome codes and duration origin). Score `feedback_active_mi` (`[+2000 ms, resultind]`) separately from `cue_active_mi` (`[0, +2000) ms`).
  - **Distinct non-MI (`false-start`) regimes (never pooled as interchangeable):**
    1. `feedback_deliberate_relax` (`targetnumber == 4`, `[+2000 ms, resultind]`, with `cue_deliberate_relax` tracked separately): shares the **same task/display paradigm** as Active MI, **but presents class-specific visual target locations and potentially different closed-loop cursor feedback**. Matching general task engagement does **not** eliminate visual target or ocular/cursor confounds.
    2. `clean_intertrial_idle` (`state_id == 0`, `[-991, -1] ms` post-deduplication, outside warmup).
  - **Transition & excluded spans (never folded into `REST`):** `post_trial_outcome` (`state_id == 5`), `unlabeled_or_artifact` (`state_id == 6`), and segment-start warmups (`2.0 s`/segment) are tracked separately.
- **Lost time & episode exposure reporting:** Every evaluation must tabulate excluded/unusable time (`s` / `min`) and lost/excluded episode counts **by participant, task, and target class** arising from segment-start warmups, `artifact` exclusions, `post_trial_outcome` spans, and hard breaks.

## 4. Calibration Isolation, Candidate Progression & Controls
- **Earliest eligible calibration session (future leakage-safe specification):**
  - Calibrate per participant on their **earliest eligible session** (not assuming `Session_1` is present or eligible for every participant), and freeze all spatial alignment (`EA`), normalization, feature signs, decoder weights, and operating thresholds across all **later sessions** without retuning.
  - *Future implementation requirement (not yet implemented):* If out-of-fold calibration scores are used to set thresholds on the calibration session, `EA`, normalization, and model weights must be fitted **strictly inside each training fold**, shared overlapping samples and causal filter tails at fold boundaries must be purged, and the discrepancy between out-of-fold calibration scores and the final full-calibration-session refitted decoder must be documented.
- **Simple candidate progression (comparable calibration & tuning budgets; no sweep authorized here):**
  1. `Existing 2.0 s decoder + leaky accumulator`,
  2. `Shorter-window causal decoder + matched accumulator/threshold` (requires its own compatible training recipe; the frozen `2.0 s` checkpoint cannot be silently reshaped into a `1.0 s` model),
  3. `Two-window causal accumulator` (`short + 2.0 s`).
  *(A compact supervised causal sequence model is deferred until these simple baselines and controls are evaluated.)*
- **Mandatory non-EEG & alignment controls:**
  - `No-EEG null control`: Constant sub-threshold input; verifies zero spurious requests at segment/slot transitions.
  - `Unprivileged clock-only control`: Uses only causal elapsed time since continuous segment start (`t_elapsed_s`).
  - `Causally available structure-only control`: Separates unprivileged segment-clock features from separately labeled *privileged experimental-structure diagnostics* (lagged prior completed trial's `triallength_s[k-1]`, `result[k-1]`, or time since last trial boundary). Retrospective current-trial `triallength_s[k]` remains strictly forbidden in controllers.
  - `Alignment-disruption ("shuffle") control`: Circular rotation of a finite score stream does **not** preserve exact finite-stream autocorrelation at the wrap seam, stateful accumulator trajectories, or independence from quasi-periodic task structure. Treat it strictly as an **alignment control** (not an exact statistical null), forbid wrapping/shuffling across unknown inter-run gaps, and freeze exact admissible shift offsets, wrap-seam warmup masks, multi-shift aggregation, and calibration handling before use.

## 5. Metrics, Existing Robot Contract & Advancement Gate
- **Command-level metrics (`session -> seed -> participant -> equal-participant cohort mean`):**
  - Episode detection coverage (overall and stratified by early-ended `< +3999 ms` vs. `>= +3999 ms` trials),
  - Detected-only onset delay kept **strictly separate** from coverage, plus a **common-horizon failure-aware latency metric** assigning a fixed outcome-independent penalty horizon $H$ to misses with explicit censoring/early-end accounting (assigning each missed trial its own outcome-dependent `triallength_s` is rejected because short misses artificially lower mean delay; numerical $H$ remains unfrozen until the development protocol is issued),
  - Realized false starts per minute in `feedback_deliberate_relax` and in `clean_intertrial_idle` (matched on calibration only; realized later-session rates reported without retuning), plus duplicate, `cue`, `post_trial_outcome`, and excluded-span emissions,
  - Explicit montage disclosure: 9 central sensorimotor channels without EOG cannot exclude ocular/EMG contamination.
- **Unchanged robot scheduling contract (deferred until command-level improvement is proven):**
  - Retain the externally pretrained `robomimic` Lift `BC-RNN` (`3ee222ca...`), `robomimic-latch6-v2.0.0` physical retention criteria, and the **existing `20 s` slot scheduler** (`Accept when available / Reject while busy`) unchanged. Any modified remaining-time/readiness scheduler is out of scope here and deferred to a separately frozen future robot study.
  - Reuse `robomimic_240_summaries.json` **only** when every input matches its verified contract (`enable-window` starts at 1-based **`20 Hz` robot control step indices** `{1, 6, ..., 396}`—sampled every `5` robot steps / `4 Hz`—across robot seeds `0, 1, 2`; `0/3` observed acquisitions on `s_start >= 356` describes those `3` seeded `enable-window` runs, not a universal physical impossibility proof, and lookup reuse is an analytical join rather than a new coupled rollout).
- **Decision Gate:**
  - Run the reviewed Task 004b CPU audit (`004c_all_dev_stream_audit_cell.md`) across all **`84` expected development sessions** on Drive first. Proceed to freezing a Stage 1 continuous controller config **only** if full `84/84` development coverage and within-run boundary diagnostics support causal segment replay; otherwise report the exact missing/broken sessions and halt or reconstruct from raw `1000 Hz` data.
