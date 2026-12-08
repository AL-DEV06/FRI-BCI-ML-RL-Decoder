# Recorded results and interpretation

These are completed project experiments. Different datasets and validation settings answer different questions; percentages across tables are not interchangeable.

## Earlier PhysioNet baseline

Subjects 1–5 used runs 4 and 8 for fitting and the previously inspected run 12 for evaluation. The causal CSP plus shrinkage-LDA reference scored 49.3% pooled BA; separately calibrated participant models averaged 70.7% BA. The causal tangent-space LDA comparison scored 70.0% pooled and 72.7% mean individual BA. This is a comparison across recordings of the same people, not LOSO confirmation. See [the comparison protocol](riemannian_experiment.md) and [earlier workflow](experiment_history.md).

The zero-phase/ICA/AutoReject cleaner remains a separate offline experiment. It is excluded from the frozen causal hand module.

## Frozen hand module

Ofner2017 imagery, participants 1–5, five donor/target folds: donor runs 1–8; six target REST trials from run 1; 18 OPEN and 18 CLOSE calibration trials from runs 2–4; evaluation on target runs 5–10. The parent uses causal 8–30 Hz rest-aligned covariance features at threshold 0.65; the child equally blends source and local 0.3–3 Hz early MRCP probabilities.

| Metric | Result |
|---|---:|
| Child-only BA, 50% chance reference | 56.4% |
| Three-state system BA, 33.3% chance reference | 44.4% |
| REST false activation / true REST | 16.1% |
| HOLD / true movement | 61.4% |
| Wrong direction / all true movement | 13.9% |
| Wrong direction / forwarded true movement | 36.0% |

The pooled child confusion matrix is `[[112, 68], [89, 91]]`, with true rows and predicted columns ordered OPEN, CLOSE. Child BA by participant is 61.1%, 52.8%, 52.8%, 63.9%, 51.4%. A low wrong-direction rate across *all* movements partly reflects withholding many movements. Among forwarded movements, 36.0% still have the wrong subtype.

These participants informed development, and target labels are used for calibration. The result is exploratory calibrated evaluation, not zero-shot decoding or untouched participant confirmation. [Protocol](frozen_hand_grasp.md) · [Saved metrics](../research/angel/evidence/hand/metrics.json).

## Separate wrist module

PerezBlanco2026 uses overt motor execution with visual feedback. Five participants, eight EEG channels, six target REST calibration windows, and 18 active calibration trials per class support FLEXION, EXTENSION, RADIAL, and ULNAR decoding. Evaluation uses target runs 4–8, separate from calibration runs 1–3.

The descriptive native-reference MRCP winner among eight variants achieved 48.0% child BA (25% chance), 35.3% five-state system BA (20% chance), 7.9% REST false activation, 58.6% movement HOLD, and 49.0% wrong direction among forwarded movements. These are separate wrist findings, not additional Ofner imagery results. See [full wrist comparisons and assumptions](perezblanco_wrist.md).

## CPU control benchmark

Two PPO variants each trained for 300,000 aggregate timesteps, seed 0. Each controller/mode was evaluated on the same 100 simulation episodes; eight combinations produced 800 episodes total. Checkpoints were selected on separate validation seeds. Higher mean episode return is better.

| Independent-concurrency controller | Return mean ± SD | Hand MAE, rad | Wrist MAE, rad |
|---|---:|---:|---:|
| Neutral | −4.998 ± 0.914 | 0.2425 | 0.1215 |
| EMA + PD | **−4.711 ± 0.982** | 0.2436 | 0.1268 |
| Native PPO, validation-selected | −13.324 ± 1.823 | 0.4209 | 0.1850 |
| Synergy PPO, validation-selected | −10.447 ± 1.351 | 0.2939 | 0.2203 |

Neither PPO policy beat the simple baselines. Neutral had the lowest raw joint error; EMA + PD had the best return because the reward combines range-normalized squared errors and action-change penalties. Synergy PPO also imposes stronger pose/range constraints, so its gain over native PPO cannot be attributed solely to fewer actions.

The emulator samples complete saved trial outcomes independently at each tick. It preserves dependencies within each prediction row but does not reproduce physiological time continuity or a simultaneous hand/wrist EEG recording. Evaluation separates simulation seeds while reusing the empirical participant profiles. One training seed supports a pilot result, not a general conclusion about PPO. See the [benchmark protocol](mujoco_dual_bci_rl.md) and [curated machine-readable evidence](../research/angel/README.md).

## Evidence boundaries

Software tests, byte-hash audits, finite-feature checks, disjoint trial IDs and independent metric recomputation support implementation integrity. They do not establish live BCI usability, hardware safety, clinical efficacy, or generalization to new people. The presentation figures and scripted movement demo are explanatory illustrations; synthetic waveforms are not additional independent observations.
