# Source file index

Companion to [Mario’s walkthrough](MARIOS_RESEARCH_WALKTHROUGH.md). Covers all 198 files in the published research source tree before this guide was added, using the current names. Click a filename to open the implementation. Tests describe the conditions they check; coordination notes record decisions at the time they were written.

## analysis

- [analyze_approach_table_trace.py](analysis/analyze_approach_table_trace.py) — Audit saved Approach playback traces without launching Isaac Lab.
- [analyze_fingertip_geometry.py](analysis/analyze_fingertip_geometry.py) — Compare bounded fingertip-pose diagnostics with saved progress and scripted traces.
- [analyze_near_table_arm_action_ablation.py](analysis/analyze_near_table_arm_action_ablation.py) — Validate and summarize the frozen two-action near-table arm ablation.
- [analyze_near_table_early_arm_filter.py](analysis/analyze_near_table_early_arm_filter.py) — Audit the one-episode early-arm filter against saved unmodified seed 8.
- [analyze_retention_diagnostic.py](analysis/analyze_retention_diagnostic.py) — Review seed-11 physics trace and compare exact-condition replay.
- [audit_bciciv_ds1_clock.py](analysis/audit_bciciv_ds1_clock.py) — Audit cue-schedule predictability and variable cue durations on BCI Competition IV Dataset 1.
- [audit_confirmation_closeout.py](analysis/audit_confirmation_closeout.py) — Independent confirmation audit from saved trial probabilities, without refitting.
- [audit_cue_clock.py](analysis/audit_cue_clock.py) — Audit the R04 elapsed-time control on saved R08 replay endpoints.
- [audit_phase2_detailed_eval_005.py](analysis/audit_phase2_detailed_eval_005.py) — Deterministic Task 005 integrity & full-precision reaggregation verifier.
- [audit_phase2_v2_bundle.py](analysis/audit_phase2_v2_bundle.py) — Preserve, verify, and audit the Phase 2 v2 Drive checkpoint & evaluation bundle.
- [audit_stieger_endpoints_v2.py](analysis/audit_stieger_endpoints_v2.py) — Work Package 1 / v2 CPU Endpoint Audit for Stieger Dev Shards.
- [audit_stieger_phase2.py](analysis/audit_stieger_phase2.py) — Work Package 1: Stieger Figshare manifest, pre-inspection deterministic split, and 3-session audit.
- [audit_stieger_stream_validity.py](analysis/audit_stieger_stream_validity.py) — Task 004b: Development-stream validity and task-structure confound audit for Stieger shards.
- [bciciv_ds1_learned_supervisor.py](analysis/bciciv_ds1_learned_supervisor.py) — Frozen, exploratory supervised request policy. Fit and score are separate commands.
- [bciciv_ds1_request_pilot.py](analysis/bciciv_ds1_request_pilot.py) — CPU request-level BCI pilot on BCI Competition IV Dataset 1 (ds1a, ds1b, ds1f, ds1g) joined with the 240 versioned robomimic-latch6-v2.0.0 one-request-starts-one-lift rollouts.
- [build_closeout_results.py](analysis/build_closeout_results.py) — Generate measured closeout tables, figures and TeX fragments; never estimates outcomes.
- [build_dec2_manuscript_artifacts.py](analysis/build_dec2_manuscript_artifacts.py) — Verify all completed Study 1, Study 2, and Study 3 (Stieger 005/006B/004c/007) manifests and generate reproducible figures and JSON tables for the December 2 manuscript package.
- [build_final_report_artifacts.py](analysis/build_final_report_artifacts.py) — Verify committed manifests and build figures and tables for the final report.
- [collect_antipush_evaluation.py](analysis/collect_antipush_evaluation.py) — Collect auditable physical outcomes and compact 30 Hz trace from five screens.
- [collect_corrected_eeg_hashes.py](analysis/collect_corrected_eeg_hashes.py) — Hash the corrected EEG batch, its input traces, and EDFs for provenance.
- [collect_finger_guard_diagnostic.py](analysis/collect_finger_guard_diagnostic.py) — Summarize two selected inference-only finger-target-clamp checks.
- [collect_halfarm_evaluation.py](analysis/collect_halfarm_evaluation.py) — Collect auditable physical outcomes and compact 120 Hz trace from five screens.
- [collect_unilateral_evaluation.py](analysis/collect_unilateral_evaluation.py) — Collect auditable physical outcomes and compact 120 Hz trace from five screens.
- [compact_halfarm_trace.py](analysis/compact_halfarm_trace.py) — Create 30 Hz compact output from selected-field 120 Hz evaluation data.
- [compact_unilateral_trace.py](analysis/compact_unilateral_trace.py) — Create a 30 Hz compact trace from the selected-field 120 Hz trace.
- [compare_antipush_events.py](analysis/compare_antipush_events.py) — Audit saved trace timing and reset matching; event definitions are descriptive.
- [inspect_near_table_contact.py](analysis/inspect_near_table_contact.py) — Extract early one-sided contact from two selected near-table playbacks.
- [plot_near_table_progress_screen.py](analysis/plot_near_table_progress_screen.py) — Collect and plot the fresh-process near-table progress physical screen.
- [plot_near_table_stage1.py](analysis/plot_near_table_stage1.py) — Publish the bounded near-table learning curve and physical screen.
- [plot_project_checkin.py](analysis/plot_project_checkin.py) — Collect existing evidence and plot descriptive EEG/robot check-in figures.
- [request_capacity.py](analysis/request_capacity.py) — Check the proposed one-request-per-slot budget against cached R08 annotations.

## configs

- [baseline.json](configs/baseline.json) — Settings for the original CSP/LDA EEG classifier, including timing and channel selection.
- [bciciv_ds1_supervisor_protocol.json](configs/bciciv_ds1_supervisor_protocol.json) — Freezes training, calibration, action rules and comparisons for the learned request supervisor.
- [gpu_campaign.json](configs/gpu_campaign.json) — Specifies the PhysioNet multi-seed training campaign and development comparisons.
- [gpu_research.json](configs/gpu_research.json) — Sets the source/target pools, run roles, model training and gate calibration for the staged PhysioNet pipeline.
- [phase2_007_confirmation_protocol.json](configs/phase2_007_confirmation_protocol.json) — Fixes the selected network, comparison, personal calibration and participant-level inference before the reserved evaluation.
- [phase2_007_freeze_manifest.json](configs/phase2_007_freeze_manifest.json) — Pins the source, configuration and evidence hashes used to authorize the reserved confirmation.
- [phase2_stieger_split.json](configs/phase2_stieger_split.json) — Lists the Stieger participant partitions and nested source-training groups.
- [phase2_training.json](configs/phase2_training.json) — Earlier Stieger training protocol retained to interpret the initial experiments.
- [phase2_training_v2.json](configs/phase2_training_v2.json) — Defines the binary Stieger imagery/relaxation task, fixed training budgets, eligible endpoint and evaluation.

## configs/phase2_006b_recipes

- [B_small_100k.json](configs/phase2_006b_recipes/B_small_100k.json) — Compact EEGNet, extended 100,000-update source budget.
- [C_wide_20k.json](configs/phase2_006b_recipes/C_wide_20k.json) — Wider EEGNet, original 20,000-update source budget.
- [D_wide_100k.json](configs/phase2_006b_recipes/D_wide_100k.json) — Wider EEGNet, extended 100,000-update source budget.
- [recipe_manifest.json](configs/phase2_006b_recipes/recipe_manifest.json) — Records how the four capacity/budget recipes differ from the frozen parent configuration.

## Project entry points

- [conftest.py](conftest.py) — Ensure tests always import this checkout's packages ahead of shared .venv .pth paths.
- [pytest.ini](pytest.ini) — Sets the package search path and test discovery rules.
- [README.md](README.md) — Guide — Mario's recorded EEG and simulated pickup studies.
- [requirements-gpu.txt](requirements-gpu.txt) — Additional training dependencies for GPU experiments.
- [requirements-lock.txt](requirements-lock.txt) — Pinned dependency versions for reproducing the baseline environment.
- [requirements-riemannian.txt](requirements-riemannian.txt) — Dependencies for covariance and tangent-space EEG comparisons.
- [requirements.txt](requirements.txt) — Core Python environment for the EEG baseline.

## docs/coordination

- [000_bridge_check.md](docs/coordination/000_bridge_check.md) — Workflow record — Task 000: read-only bridge check.
- [001_phase2_audit_wording.md](docs/coordination/001_phase2_audit_wording.md) — Workflow record — Task 001: correct the preserved pilot audit's interpretation.
- [002_colab_eval_records_cell.md](docs/coordination/002_colab_eval_records_cell.md) — Workflow record — User-Run Colab Cell: Reproducible Evaluation Records & Matched Controls (Task 002).
- [002_phase2_evaluation_records.md](docs/coordination/002_phase2_evaluation_records.md) — Workflow record — Task 002: reproducible evaluation records and matched controls.
- [003_eval_review_fixes.md](docs/coordination/003_eval_review_fixes.md) — Workflow record — Task 003: resolve Task 002 review findings before Colab execution.
- [004_stream_measurement_contract.md](docs/coordination/004_stream_measurement_contract.md) — Workflow record — DRAFT — Stieger Continuous Request-Timing Measurement Contract (Task 004b).
- [004_stream_validity_audit.md](docs/coordination/004_stream_validity_audit.md) — Workflow record — Task 004: audit development-stream validity before continuous decoding.
- [004b_stream_audit_review_fixes.md](docs/coordination/004b_stream_audit_review_fixes.md) — Workflow record — Task 004b: correct audit reporting and causal contract before cohort expansion.
- [004c_all_dev_stream_audit_cell.md](docs/coordination/004c_all_dev_stream_audit_cell.md) — Workflow record — User-Run CPU Colab Cell: 84-Session Development Stream-Validity Audit (Task 004c).
- [005_detailed_eval_evidence_review.md](docs/coordination/005_detailed_eval_evidence_review.md) — Workflow record — Task 005: close detailed Phase 2 evidence review.
- [005_detailed_eval_review_report.md](docs/coordination/005_detailed_eval_review_report.md) — Workflow record — Task 005: Detailed Phase 2 Evidence Review (`PASS`).
- [006_prepare_44_subject_campaign.md](docs/coordination/006_prepare_44_subject_campaign.md) — Workflow record — Task 006: prepare the conditional 44-source campaign.
- [006B_GPU_CAMPAIGN_HANDOFF.md](docs/coordination/006B_GPU_CAMPAIGN_HANDOFF.md) — Workflow record — Task 006B: one data, training-budget and capacity campaign.
- [006B_V2_SINGLE_COMMAND_LAUNCH.md](docs/coordination/006B_V2_SINGLE_COMMAND_LAUNCH.md) — Workflow record — Task 006B v2: Single-Command End-to-End Launch & Resume Guide.
- [006C_staging_repair_and_launch.md](docs/coordination/006C_staging_repair_and_launch.md) — Workflow record — Task 006C: Dataset Staging Repair, CPU Preparation & 12-Job GPU Launch.
- [007_CONFIRMATION_AND_DECEMBER_2_FINISH.md](docs/coordination/007_CONFIRMATION_AND_DECEMBER_2_FINISH.md) — Workflow record — Confirmation and December 2 finish plan.
- [007_CONFIRMATION_FREEZE_REVIEW.md](docs/coordination/007_CONFIRMATION_FREEZE_REVIEW.md) — Workflow record — Task 007 freeze review — approved for Task 008.
- [010_COLAB_CONNECTION_AND_CAMPAIGN_HANDOFF_2026-11-28.md](docs/coordination/010_COLAB_CONNECTION_AND_CAMPAIGN_HANDOFF_2026-11-28.md) — Workflow record — Colab connection and campaign handoff.
- [011_FINAL_PUSH_AND_HARD_FINISH_PLAN_2026-11-30.md](docs/coordination/011_FINAL_PUSH_AND_HARD_FINISH_PLAN_2026-11-30.md) — Workflow record — 011 — Final Push & Hard Finish Plan (Nov 30 → Dec 2, 2026).
- [012_CLOSEOUT_RECEIPT_2026-12-01.md](docs/coordination/012_CLOSEOUT_RECEIPT_2026-12-01.md) — Workflow record — Task 012 â€” closeout receipt.
- [012_COMPLETE_HANDOFF_2026-11-30_NIGHT.md](docs/coordination/012_COMPLETE_HANDOFF_2026-11-30_NIGHT.md) — Workflow record — 012 — Complete Project State & Final-Mile Handoff (2026-11-30, 21:55 CST).
- [ANGEL_PRESENTATION_BRIEF.md](docs/coordination/ANGEL_PRESENTATION_BRIEF.md) — Workflow record — For Angel — where our EEG-to-hand experiments fit together.
- [PROJECT_FINISH_ROADMAP_2026-11-26.md](docs/coordination/PROJECT_FINISH_ROADMAP_2026-11-26.md) — Workflow record — Finish roadmap: EEG decoding, requests, and robot replay.
- [RESEARCH_DIRECTION_2026-11-23.md](docs/coordination/RESEARCH_DIRECTION_2026-11-23.md) — Workflow record — Research direction after the Phase 2 pilot.

## docs

- [literature_reference_summary.md](docs/literature_reference_summary.md) — Guide — Literature Reference Summary for EEG Intent Decoding and Shared Robotic-Hand Control.

## eeg_decoder

- [__init__.py](eeg_decoder/__init__.py) — Public EEG data preparation and a first intent-decoding baseline.
- [__main__.py](eeg_decoder/__main__.py) — Dispatch the EEG decoder package command line to the baseline pipeline.
- [alignment.py](eeg_decoder/alignment.py) — Training-only Euclidean alignment; no fitting on evaluation recordings.
- [baseline.py](eeg_decoder/baseline.py) — Prepare labeled EEG windows, fit and score the original CSP/LDA baseline, and draw the comparison plots.
- [bounded_study.py](eeg_decoder/bounded_study.py) — Frozen R04->R08 command comparison; never opens target R12 or retrains EEGNet.
- [command_study_metrics.py](eeg_decoder/command_study_metrics.py) — Reusable development metrics extracted unchanged from the November 11 study.
- [compare_subjects.py](eeg_decoder/compare_subjects.py) — Compare pooled and individual CSP/LDA on identical held-out recordings.
- [dense_window_ablation.py](eeg_decoder/dense_window_ablation.py) — Dense-window EEGNet8 ablation with the cue campaign's number of draws per epoch.
- [evaluate_replay.py](eeg_decoder/evaluate_replay.py) — Evaluate saved decisions against EEGBCI run 4/8/12 annotation intervals.
- [evaluate_robot_replay.py](eeg_decoder/evaluate_robot_replay.py) — Score saved robot telemetry, then optionally join separate EEG annotations.
- [gpu_campaign.py](eeg_decoder/gpu_campaign.py) — Resumable multi-seed EEG campaign. Target R12 is never loaded here.
- [gpu_pipeline.py](eeg_decoder/gpu_pipeline.py) — EA-EEGNet research stages. Run `python -m eeg_decoder.gpu_pipeline --help`.
- [neural.py](eeg_decoder/neural.py) — Compact EEGNet-style network with true depthwise/separable convolutions.
- [phase2_confirm.py](eeg_decoder/phase2_confirm.py) — Dedicated Phase 2 reserved-participant confirmation protocol verifier, streamer, and evaluator.
- [phase2_eval_records.py](eeg_decoder/phase2_eval_records.py) — Opt-in reproducible Phase 2 evaluation exports, matched controls, and compatibility audits.
- [phase2_train.py](eeg_decoder/phase2_train.py) — Resumable Phase 2 EEG pretraining, strict Drive checkpoint verification, and v2 cross-day evaluation CLI.
- [risk_gate.py](eeg_decoder/risk_gate.py) — Causal hysteresis and CRC-adjusted rest-episode score calibration.
- [run_next_research_diagnostic.py](eeg_decoder/run_next_research_diagnostic.py) — Reproduce the frozen stream-interior/transition diagnostic for the 2026 follow-up.
- [stieger.py](eeg_decoder/stieger.py) — Stieger et al. (2021) Figshare manifest, deterministic split, MATLAB audit, and causal adapter.
- [summarize_dense_ablation.py](eeg_decoder/summarize_dense_ablation.py) — Aggregate dense-window ablation results with seeds nested within subjects.
- [validate_decoder.py](eeg_decoder/validate_decoder.py) — Select on development recordings, then evaluate a frozen fresh-person cohort.

## notebooks

- [FRI_BCI_Colab_Master.ipynb](notebooks/FRI_BCI_Colab_Master.ipynb) — Interactive entry point for the staged PhysioNet decoder pipeline.
- [FRI_BCI_GPU_Campaign.ipynb](notebooks/FRI_BCI_GPU_Campaign.ipynb) — Runs and resumes the PhysioNet campaign in a GPU notebook.
- [FRI_BCI_Phase2_EEG_Scaling.ipynb](notebooks/FRI_BCI_Phase2_EEG_Scaling.ipynb) — Stages Stieger sessions, verifies checkpoint recovery and launches the source-scale pilot.

## scripts

- [git_push_api.py](scripts/git_push_api.py) — Historical GitHub API publication helper for project files.
- [prefetch_008_verified_raw.py](scripts/prefetch_008_verified_raw.py) — Bounded transport-only prefetch for the approved, unchanged Task008 runner.
- [run_006b_local_rtx5060.py](scripts/run_006b_local_rtx5060.py) — Local NVMe + RTX 5060 end-to-end runner for Task 006B v2 (single-copy shard storage).
- [run_008_reserved_confirmation.py](scripts/run_008_reserved_confirmation.py) — Single-command local NVMe + RTX 5060 launcher for Task 008 reserved confirmation.
- [run_antigravity_task.ps1](scripts/run_antigravity_task.ps1) — Starts the local agent workflow for a named task file.

## simulation/candidates/nvidia_franka_cube

- [harness.py](simulation/candidates/nvidia_franka_cube/harness.py) — Finite, dependency-injected candidate playback recorder; no simulator import at module load.
- [prepare.py](simulation/candidates/nvidia_franka_cube/prepare.py) — Acquire the fixed NVIDIA artifact and patch a NEW candidate-only working copy.
- [README.md](simulation/candidates/nvidia_franka_cube/README.md) — Guide — NVIDIA pretrained Franka Cube candidate.
- [run.py](simulation/candidates/nvidia_franka_cube/run.py) — Finite pretrained-only playback in the candidate's own scene; no training API.
- [scoring.py](simulation/candidates/nvidia_franka_cube/scoring.py) — Timestamp-based scoring, independent of simulation and training reward.
- [test_candidate.py](simulation/candidates/nvidia_franka_cube/test_candidate.py) — Checks incomplete lift is observed but not a valid pass, and high forces flag review without changing lift threshold.
- [verify_saved.py](simulation/candidates/nvidia_franka_cube/verify_saved.py) — Independently rescore serialized telemetry, without simulator dependencies.

## simulation/cloud

- [brev_2026-11-01.md](simulation/cloud/brev_2026-11-01.md) — Guide — First Brev GPU run — 2026-11-01.
- [controlled_lift_2026-11-02.md](simulation/cloud/controlled_lift_2026-11-02.md) — Guide — Fixed-cube physical lift diagnostic — 2026-11-02.
- [deploy_eeg_matched_batch.sh](simulation/cloud/deploy_eeg_matched_batch.sh) — Stages the matched EEG-to-robot replay batch on a remote Linux machine.
- [pregrasp_pilot_2026-11-02.md](simulation/cloud/pregrasp_pilot_2026-11-02.md) — Guide — Pre-grasp RL pilot — 2026-11-02.
- [README.md](simulation/cloud/README.md) — Guide — Brev and later TACC bring-up.
- [run_eeg_matched_batch.sh](simulation/cloud/run_eeg_matched_batch.sh) — Launches the matched EEG replay conditions in the cloud simulation environment.
- [smoke_ppo_approach.sh](simulation/cloud/smoke_ppo_approach.sh) — Runs a short launch check for the approach-stage PPO training setup.
- [train.slurm](simulation/cloud/train.slurm) — Batch scheduler submission script for a simulator training job.

## simulation

- [pyproject.toml](simulation/pyproject.toml) — Python package metadata and installation configuration for the simulation code.
- [README.md](simulation/README.md) — Guide — Isaac Lab project scaffold.

## simulation/scripts

- [aggregate_frozen_robot_jobs.py](simulation/scripts/aggregate_frozen_robot_jobs.py) — Aggregate and exposure-join a completed frozen robot replay batch.
- [audit_fixed_open_playbacks.py](simulation/scripts/audit_fixed_open_playbacks.py) — Audit fixed-open physics traces and compare aligned baseline windows.
- [collect_corrected_matched_results.py](simulation/scripts/collect_corrected_matched_results.py) — Collect one corrected 120 s EEG matched batch and its three controls.
- [controlled_lift.py](simulation/scripts/controlled_lift.py) — Bounded scripted Franka grasp/lift diagnostic on the fixed table-cube scene.
- [inspect_finger_guard.py](simulation/scripts/inspect_finger_guard.py) — Verify the opt-in finger target guard on one policy step.
- [inspect_near_table_reset.py](simulation/scripts/inspect_near_table_reset.py) — Inspect one near-table reset and its first policy step without training.
- [plot_matched_results.py](simulation/scripts/plot_matched_results.py) — Plot the precomputed S006-S010 command and Franka comparison.
- [run_antipush_evaluation.py](simulation/scripts/run_antipush_evaluation.py) — Five seeded physical screens of the frozen anti-push PPO diagnostic.
- [run_antipush_training.py](simulation/scripts/run_antipush_training.py) — Execute the frozen 50-update anti-push diagnostic in a fresh run directory.
- [run_fingertip_geometry_diagnostic.py](simulation/scripts/run_fingertip_geometry_diagnostic.py) — Run one bounded, opt-in fingertip-geometry PPO playback in a fresh directory.
- [run_fixed_open_playback.py](simulation/scripts/run_fixed_open_playback.py) — Run one fresh-process fixed-open playback with physics-step telemetry.
- [run_frozen_robot_jobs.py](simulation/scripts/run_frozen_robot_jobs.py) — Execute an immutable bounded_study robot_jobs.json with fail-fast resumability.
- [run_halfarm_evaluation.py](simulation/scripts/run_halfarm_evaluation.py) — Replay the half-arm intervention on five seeds to measure how halving arm increments affects contact and lift.
- [run_near_table_arm_action_ablation.py](simulation/scripts/run_near_table_arm_action_ablation.py) — Replay two saved near-table actions with selected arm components zeroed.
- [run_near_table_early_arm_filter.py](simulation/scripts/run_near_table_early_arm_filter.py) — One frozen 12-second progress-policy episode with an opt-in early arm filter.
- [run_near_table_zero_action_geometry.py](simulation/scripts/run_near_table_zero_action_geometry.py) — One-second zero-action control for near-table reset settling and contact.
- [run_one_request_window_grid.py](simulation/scripts/run_one_request_window_grid.py) — Measure one-request lift outcomes at 80 offsets on each of three simulated starts.
- [run_retention_diagnostic.py](simulation/scripts/run_retention_diagnostic.py) — One exact-condition seed-11 reproduction of the unilateral policy.
- [run_tesollo_dg5f_embodiment_study.py](simulation/scripts/run_tesollo_dg5f_embodiment_study.py) — Cross-Embodiment Validation on Official 20-DoF Tesollo DG-5F Dexterous Hand.
- [run_unilateral_evaluation.py](simulation/scripts/run_unilateral_evaluation.py) — Evaluate the unilateral-contact policy on five seeded starts and record the physical outcomes.
- [run_unilateral_training.py](simulation/scripts/run_unilateral_training.py) — Train the near-table PPO variant that penalizes one-sided contact.
- [verify_fixed_open_action.py](simulation/scripts/verify_fixed_open_action.py) — One-step GPU check for the fixed-open nine-action playback task.

## simulation/src/fri_bci_sim

- [__init__.py](simulation/src/fri_bci_sim/__init__.py) — Simulator-independent command interfaces. Isaac imports are restricted to tasks.
- [cli.py](simulation/src/fri_bci_sim/cli.py) — CPU-only replay/metrics plus opt-in launch of the pinned Isaac Lab runtime.
- [commands.py](simulation/src/fri_bci_sim/commands.py) — Timestamped, label-free policy input and conservative command acceptance.
- [comparison.py](simulation/src/fri_bci_sim/comparison.py) — Three command baselines on identical continuous estimates; no robot claims.
- [curriculum.py](simulation/src/fri_bci_sim/curriculum.py) — Plan or launch one explicit stage of the physical Franka lift curriculum.
- [executor.py](simulation/src/fri_bci_sim/executor.py) — Simulator-independent request state machine for robot skill execution.
- [launch.py](simulation/src/fri_bci_sim/launch.py) — Construct auditable upstream CLI invocations without launching compute by default.
- [metrics.py](simulation/src/fri_bci_sim/metrics.py) — Aggregate measured episode outcomes; never infer success from a command.
- [physical_evaluation.py](simulation/src/fri_bci_sim/physical_evaluation.py) — Offline measured-state scoring for a single recorded robot episode.
- [ppo_telemetry.py](simulation/src/fri_bci_sim/ppo_telemetry.py) — Physics-step telemetry for bounded RSL-RL policy playback.
- [replay.py](simulation/src/fri_bci_sim/replay.py) — Adapter for the existing offline EEG export. Each trial is a separate episode.
- [replay_evaluation.py](simulation/src/fri_bci_sim/replay_evaluation.py) — Bounded, label-separated evaluation of saved command decision traces.
- [robomimic_harness.py](simulation/src/fri_bci_sim/robomimic_harness.py) — Versioned native BC-RNN completion-latch harness and 20s horizon exposure joiner.
- [streaming.py](simulation/src/fri_bci_sim/streaming.py) — Causal full-recording replay for the existing nine-channel CSP/LDA artifact.

## simulation/src/fri_bci_sim/tasks

- [__init__.py](simulation/src/fri_bci_sim/tasks/__init__.py) — Discovered by Isaac Lab's external task entry-point mechanism.
- [approach.py](simulation/src/fri_bci_sim/tasks/approach.py) — Table-lift PPO variant with a stronger approach-and-contact learning signal.
- [finger_guard.py](simulation/src/fri_bci_sim/tasks/finger_guard.py) — Playback diagnostic that bounds finger targets for a fixed 5-cm cube.
- [fixed_open.py](simulation/src/fri_bci_sim/tasks/fixed_open.py) — Opt-in playback intervention that holds both Franka fingers open at 0.04 m.
- [lift.py](simulation/src/fri_bci_sim/tasks/lift.py) — Fixed table-cube lift task for a bounded physical-control pilot.
- [near_table.py](simulation/src/fri_bci_sim/tasks/near_table.py) — Opt-in table-supported near-grasp start for learning contact and lift.
- [near_table_antipush.py](simulation/src/fri_bci_sim/tasks/near_table_antipush.py) — Near-table PPO diagnostic penalizing lateral cube displacement.
- [near_table_halfarm.py](simulation/src/fri_bci_sim/tasks/near_table_halfarm.py) — Inference diagnostic: halve the arm's relative position increments.
- [near_table_progress.py](simulation/src/fri_bci_sim/tasks/near_table_progress.py) — Near-table lift experiment with progress favored over holding contact.
- [near_table_unilateral.py](simulation/src/fri_bci_sim/tasks/near_table_unilateral.py) — Near-table anti-push task with a unilateral-contact penalty.
- [pregrasp.py](simulation/src/fri_bci_sim/tasks/pregrasp.py) — Opt-in physical pre-grasp stage for learning to close and lift first.

## simulation/tests

- [test_arm_action_ablation.py](simulation/tests/test_arm_action_ablation.py) — Checks only selected arm components are zeroed, and rejects modified source trace.
- [test_contracts.py](simulation/tests/test_contracts.py) — Checks executor starts once holds and resumes without restart, and temporal gate needs new evidence.
- [test_curriculum.py](simulation/tests/test_curriculum.py) — Checks stage selection and checkpoint transfer, and invalid stage transitions.
- [test_executor.py](simulation/tests/test_executor.py) — Checks waits for future issue time then holds when stale, and unrounded simulator clock preserves boundary decision.
- [test_physical_evaluation.py](simulation/tests/test_physical_evaluation.py) — Checks drifting hold fails motion evidence despite stationary cube, and measured contact lift then drop requires duration and height.
- [test_ppo_telemetry.py](simulation/tests/test_ppo_telemetry.py) — Checks early arm filter changes only first two applied actions, and reset height is baseline and lift uses elapsed time.
- [test_replay_evaluation_metrics.py](simulation/tests/test_replay_evaluation_metrics.py) — Checks rest false activation delay switches and censored horizon, and validation rejects future labels as early decisions and out of order events.
- [test_streaming.py](simulation/tests/test_streaming.py) — Checks filter matches full run and windows ignore chunk boundaries, and warmup and chunk latency.

## tests/.ipynb_checkpoints

- [test_baseline-checkpoint.py](tests/.ipynb_checkpoints/test_baseline-checkpoint.py) — Historical notebook checkpoint copy of the baseline tests.

## tests

- [test_baseline.py](tests/test_baseline.py) — Checks mapping shape and state boundaries, and next annotation limits overlong duration.
- [test_bciciv_ds1_learned_supervisor.py](tests/test_bciciv_ds1_learned_supervisor.py) — Checks features are causal and time aligned, and blind design does not observe eeg.
- [test_bciciv_ds1_request_pilot.py](tests/test_bciciv_ds1_request_pilot.py) — Checks transition classification distinguishes start and stop cues, and short vs long episode accounting and slot rotation.
- [test_bounded_study.py](tests/test_bounded_study.py) — Checks causal trace matches native clock and stale hold, and rest carryover is counted.
- [test_campaign_006b_v2.py](tests/test_campaign_006b_v2.py) — Focused regression tests for Task 006B v2 unified launcher, auto-recovery, and phase2_train fixes.
- [test_decoder_comparison.py](tests/test_decoder_comparison.py) — Checks comparison keeps training and test recordings separate, and comparison predictions match saved calibration models.
- [test_dense_reporting.py](tests/test_dense_reporting.py) — Checks report for trainer layout uses observed metrics, and partial seed set cannot be published.
- [test_dense_window_ablation.py](tests/test_dense_window_ablation.py) — Checks dense source uses pooled cue count, and odd target batch spends full budget and balances classes.
- [test_evaluate_replay.py](tests/test_evaluate_replay.py) — Checks command alignment keeps unrounded decision boundary, and command alignment keeps unrounded decision boundary.
- [test_final_report_artifacts.py](tests/test_final_report_artifacts.py) — Tests verifying committed manifests and reproducible final-report figures/tables.
- [test_gpu_campaign.py](tests/test_gpu_campaign.py) — Checks campaign split resume and integrity, and epoch resume matches uninterrupted.
- [test_gpu_pipeline.py](tests/test_gpu_pipeline.py) — Unit tests for Euclidean alignment, EEGNet, HysteresisGate, and GPU pipeline split.
- [test_phase2_eval_records.py](tests/test_phase2_eval_records.py) — Focused tests for reproducible Phase 2 detailed evaluation records and matched controls.
- [test_phase2_stieger.py](tests/test_phase2_stieger.py) — Tests for Phase 2 Stieger manifest, strict causality adapter, resumable trainer, and notebook.
- [test_reproducibility_and_harness.py](tests/test_reproducibility_and_harness.py) — Tests for the 2026-11-11 reproducibility fixes and robomimic v2 control harness.
- [test_request_capacity.py](tests/test_request_capacity.py) — Checks half open slots and unobserved tail, and many slots cannot count one episode repeatedly.
- [test_stage_006b_cpu.py](tests/test_stage_006b_cpu.py) — Regression tests for the 006B CPU staging + add-only shard-ledger repair entry point.
- [test_stream_validity_audit.py](tests/test_stream_validity_audit.py) — Focused unit and regression tests for Task 004 / 004b Stieger stream-validity audit.
- [test_task005_detailed_eval_audit.py](tests/test_task005_detailed_eval_audit.py) — Regression test locking in Task 005 real-data detailed evaluation verification.
- [test_task007_confirmation_runner.py](tests/test_task007_confirmation_runner.py) — Focused regression suite for Task 007 confirmation protocol, freeze manifest, and runner.
