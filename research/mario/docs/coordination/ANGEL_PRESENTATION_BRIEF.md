# For Angel — where our EEG-to-hand experiments fit together

Angel — when you build the presentation, the part you may be missing from my repo is what happened **after the EEG decoder issued a command**. I measured whether a simulated robot started during instructed imagery, moved during REST, and kept the object lifted. Your Ofner and RUKA experiments add the action itself: can the EEG specify OPEN or CLOSE, and can the hand reach the requested pose? We can answer both questions in the same talk. The studies used separate datasets and controllers.

## Who built and tested what

| Area | Your branch | My branch | How I’d explain it in class |
|---|---|---|---|
| Shared starting point | You integrated the earlier EEG experiments, simulation scaffold, and gripper prototype into the team repo. | My early Isaac Lab scaffold and gripper prototype are already in that history. My later replay studies and confirmation are in the personal repo and closeout files. | Credit the early system jointly. The repository containing a file doesn’t tell us who contributed the original work. |
| EEG decoding | Five Ofner development participants. A first classifier detects movement, and a second chooses OPEN or CLOSE. Six REST trials calibrate the reference, then 18 OPEN and 18 CLOSE trials personalize the subtype classifier. | PhysioNet supplied binary imagery/REST requests. Stieger separately tested whether pretraining on 44 people helps distinguish both-hands imagery from deliberate relaxation across days. | Your target is **which hand action**. My Stieger result measures **whether a cued state can be recognized on a later day**. The Stieger weights were never used to drive RUKA or either lift simulation. |
| Command timing | On 242.4 minutes of Ofner replay, temporal smoothing reduced switches from **26.5 to 12.9/min**. Movement trials receiving zero commands rose from **39.6% to 61.3%**. This was a separate experiment from the frozen MRCP decoder. | I compared raw and gated requests on identical robot starts, then tested irregular cue timing on four real BCICIV-1 participants. | Fewer switches can mean an intended action disappears. You measured that directly in the command stream. My comparisons measured the consequences for a lift. |
| Robot control | RUKA-v2 uses a project-trained PPO policy for **18 finger actions**. Wrist/base targets stay neutral. The endpoint is reaching an OPEN, CLOSE, or HOLD pose. | Franka uses an externally pretrained robomimic lift policy with our HOLD and completion-latch code. Tesollo DG-5F uses a scripted 20-joint grasp. Both score contact and retained lift. | We can take credit for the RUKA policy training, EEG controllers, replay, and evaluation. Attribute the Franka policy weights to robomimic. Describe all demonstrations as recorded EEG and simulation. |

## The results I’d put beside yours

1. **Filtering changed what the robot did.** On 15 PhysioNet participants, raw → gated commands reduced mean Franka gripper travel during REST from **0.209 to 0.175 m**. Retained lifts fell from **45/45 to 42/45**. All three misses came from one participant across three simulator starts. With the same EEG commands on Tesollo, REST finger travel fell from **1.624 to 0.952 rad**, again with **45/45 → 42/45** retained lifts. The PhysioNet gate was selected on these development recordings.
2. **The cue schedule mattered.** For all 15 people, replaying the previous PhysioNet run’s cue schedule predicted the development run’s annotated timing. That motivated using irregularly timed BCICIV-1 recordings. There the calibrated periodic timer produced **123 imagery / 130 REST** retained lifts, the EEG accumulator **154 / 59**, and the exploratory learned supervisor **168 / 96**. These are counts by instructed state at request time, averaged over three robot seeds. Transition starts are recorded separately. The 4.1-second timer was a separate clock diagnostic. The learned supervisor reused the saved physics outcomes for each start time.
3. **We confirmed one specific ML result.** After first-session calibration on each of ten reserved Stieger participants, the compact pretrained EEGNet scored **0.738 AUC** on eligible later-session trials versus **0.706** for the prespecified wider model trained from scratch. Paired gain **+0.032**, 95% interval **+0.017 to +0.046**. All ten differences were positive, two very small. The comparison with classical LDA was inconclusive. AUC here measures cued decoding at roughly four seconds. Request timing was evaluated in the other studies.

**Your matched comparison deserves its own visual.** On the same 108 Ofner S001 trials and simulated starts, your PPO policy had **59.3% balanced pose success** with the correct command supplied and **37.0%** with the EEG-decoded command. Those figures average HOLD, OPEN, and CLOSE equally. This is a different comparison from the 60% clean-command pilot. For the EEG panel, use **50.3% → 56.4%** OPEN/CLOSE balanced accuracy after personal calibration, alongside **44.4%** for the complete three-state decoder. Label the five-person results exploratory.

## Files to use

Download the [team release](https://github.com/AL-DEV06/FRI-BCI-ML-RL-Decoder/releases/tag/mario-closeout-2026-12-01) for the figures, result summaries and video. Paths in this guide are relative to research/mario after extracting research_evidence.zip. The research branch was at `2239770` before this publication; this commit adds the local closeout. The video shows **PhysioNet S003, simulator seed 0, raw versus gated**. Use it as an example and put the cohort numbers beside it. The supervisor and cross-day confirmation figures report separate experiments.

Your Ofner experiments reached the team’s main branch through [PR 5](https://github.com/AL-DEV06/FRI-BCI-ML-RL-Decoder/pull/5). The [RUKA evaluation](https://github.com/AL-DEV06/FRI-BCI-ML-RL-Decoder/blob/7407c4094dd81ea918f4d3686440f6b34da1b5a3/mujoco_hand/README.md), [frozen Ofner results](https://github.com/AL-DEV06/FRI-BCI-ML-RL-Decoder/blob/7407c4094dd81ea918f4d3686440f6b34da1b5a3/docs/frozen_hand_grasp.md), and [temporal replay comparison](https://github.com/AL-DEV06/FRI-BCI-ML-RL-Decoder/blob/7407c4094dd81ea918f4d3686440f6b34da1b5a3/docs/ofner_temporal.md) are pinned here to the reviewed commit. If you show the EEG monitor, use recorded Ofner replay for the decoder demonstration. The randomized demo uses scheduled commands.

## Repository integration and evidence map

The comparison below is against Angel's reviewed branch at 7407c40. His main was a7eceb4. The original team scaffold and prototype are shared history. Later work should be attributed by experiment and source files.

| Work | Relation to Angel's reviewed checkout | Evidence in this research branch |
|---|---|---|
| Earlier Isaac Lab scaffold and gripper prototype | Already integrated into Angel's history through 376927c and bf089b4 | simulation/, original experiment logs and proposal |
| PhysioNet bounded command comparison | Later experiment with 15 participants, three decoder families, six gates and 270 matched Franka rollouts | results/bounded_eeg_robot_2026-11-14/summary.md and command_tradeoff.png |
| PhysioNet cue-clock audit | Explains the move to irregular timing and the limited scope of R08 development claims | analysis/audit_cue_clock.py and report/final_dec2/final_report_dec2.tex |
| BCICIV-1 request pilot | Four human participants, 720 scored imagery episodes, 240 measured robot start-offset/seed cases used to evaluate request schedules | results/bciciv_ds1_request_pilot_2026-11-19/summary.md and robomimic_240_summaries.json |
| Tesollo DG-5F embodiment study | 270 command-schedule runs plus 240 request start-offset runs, scripted fingers and contact-based lift evaluation | results/tesollo_dg5f_embodiment_2026-11-30/tesollo_dg5f_metrics.json and the two MP4s |
| Stieger source-scale pilots and detailed audits | Four- and thirteen-source-person pretraining, detailed trial records and matched endpoint diagnostics | results/phase2_v2_cued_ud_2026-11-21/ and results/phase2_v2_detailed_eval_2026-11-23/ |
| Stieger capacity/budget campaign | 44 source people, 416 source sessions, eight dev people and 84 dev sessions; 12 source jobs across two model widths, two budgets and three seeds | results/phase2_capacity_budget_006B_v2_2026-11-30/comparison_summary.md, checkpoints and recipe configs |
| Reserved Stieger confirmation | Ten people, 98 sessions; first-session personal calibration followed by 88 later-session evaluations | results/phase2_008_reserved_confirmation/confirmation_summary.md, trial_records.jsonl.gz and independent_closeout_audit.json |
| Learned request supervisor | Exploratory supervised gradient boosting with engineered slot rules; EEG-only and clock-only ablations; reuses existing physics lookup outcomes | results/bciciv_ds1_learned_supervisor_2026-11-30/ and analysis/bciciv_ds1_learned_supervisor.py |
| Stream and publication audits | Timing/join checks, reserved-data protection, hash-verified recovery and report generation | analysis/audit_stieger_stream_validity.py, analysis/audit_confirmation_closeout.py and docs/coordination/ |
| Paper, slides and poster | Completed Mario-side presentation checkpoint; Angel's newer work still needs inclusion in the joint presentation | report/final_dec2/final_report_dec2.pdf and report/presentation_checkpoint_2026-11-30/ |

### Figure locations

- Timing tradeoff — results/bounded_eeg_robot_2026-11-14/command_tradeoff.png.
- Irregular requests — report/final_dec2/figures/bciciv_ds1_pilot_overview.png.
- Tesollo contact results — results/tesollo_dg5f_embodiment_2026-11-30/tesollo_dg5f_embodiment_overview.png.
- Training scale and capacity — report/final_dec2/figures/study3_stieger_scaling_and_factorial.png.
- Reserved confirmation — report/final_dec2/figures/closeout_confirmation.png.
- Learned supervisor tradeoff — report/final_dec2/figures/closeout_supervisor.png.

### Numbers that need their denominator on a slide

Balanced accuracy, AUC, robot success, and command coverage describe different outcomes. Report each with its dataset and participant count. Robot seeds describe repeated starts. The same EEG replayed on Franka and Tesollo remains the same human evidence.

Ofner's frozen MRCP evaluation and its temporal-smoothing experiment used distinct configurations. Six REST trials supply alignment, while the final OPEN/CLOSE child also uses 18 labeled trials per movement class. Stieger's endpoint includes trials surviving to about four seconds, and its confirmation supports the declared cued endpoint. The new supervisor's evaluation recordings had already informed earlier work.

For robot attribution, Franka uses public BC-RNN weights, Tesollo uses scripted grasp synergies, and RUKA uses project-trained PPO. The learned EEG request supervisor is a supervised classifier. A saved random-signal demo with scheduled commands should be labeled as a visualization.

The presentation checkpoint PDFs predate the combined Angel/Mario narrative. Use their evidence and figures while assembling the shared talk. Older editable files under reviewed/ are historical drafts.
