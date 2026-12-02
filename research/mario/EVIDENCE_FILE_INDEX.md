# Evidence file index

Every one of the 678 file entries in the released [research_evidence.zip](https://github.com/AL-DEV06/FRI-BCI-ML-RL-Decoder/releases/download/mario-closeout-2026-12-01/research_evidence.zip) appears under its archive directory. Nested bundles are listed as files. A participant or seed in a path identifies one run. The [walkthrough](MARIOS_RESEARCH_WALKTHROUGH.md) explains which comparisons support the paper.

## artifacts

- `lift_ph_low_dim_epoch_1000_succ_100.pth` — External pretrained robomimic Lift PH policy weights used for the Franka skill.

## artifacts/manifests

- `local-consolidation-2026-11-08.json` — Local consolidation 2026 11 08 record. Fields include date, release_tag, release_url, scope, excluded_directory_names.

## outputs/agent_bridge

- `006B_pinned_source.zip` — Frozen launch or recovery material for 006B pinned source.
- `006B_source_manifest.json` — 006b source manifest record. Fields include files, revision.
- `006B_v2_source_manifest.json` — 006b v2 source manifest record. Fields include base_revision, campaign_version, files, schema_version.
- `FRI_006B_COLAB_UPLOAD.zip` — Frozen launch or recovery material for FRI 006B COLAB UPLOAD.
- `FRI_006B_V2_COLAB_UPLOAD.zip` — Frozen launch or recovery material for FRI 006B V2 COLAB UPLOAD.
- `FRI_006B_V2_GPU_Campaign.ipynb` — Frozen launch or recovery material for FRI 006B V2 GPU Campaign.
- `RUN_004C_STREAM_AUDIT_CPU.py` — Frozen launch or recovery material for RUN 004C STREAM AUDIT CPU.
- `RUN_006B_COLAB.py` — Frozen launch or recovery material for RUN 006B COLAB.
- `RUN_006B_V2_COLAB.py` — Frozen launch or recovery material for RUN 006B V2 COLAB.
- `STAGE_006B_CPU.py` — Frozen launch or recovery material for STAGE 006B CPU.
- `START_006B.py` — Frozen launch or recovery material for START 006B.
- `START_006B_V2.py` — Frozen launch or recovery material for START 006B V2.

## report/final_dec2

- `closeout_facts.json` — Closeout facts record. Fields include supervisor, confirmation.
- `confirmation_abstract.tex` — Editable manuscript or slide source for confirmation abstract.
- `confirmation_results.tex` — Editable manuscript or slide source for confirmation results.
- `corlabbrvnat.bst` — Bibliography formatting rules.
- `final_report_dec2.blg` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `final_report_dec2.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `final_report_dec2.pdf` — Rendered document for final report dec2.
- `final_report_dec2.tex` — Editable manuscript or slide source for final report dec2.
- `fri_rl_2026.sty` — LaTeX layout and formatting used to compile the paper.
- `references.bib` — Citations used in the manuscript.
- `supervisor_results.tex` — Editable manuscript or slide source for supervisor results.

## report/final_dec2/figures

- `bciciv_ds1_pilot_overview.png` — Figure for bciciv ds1 pilot overview. Use its study summary for cohort and metric definitions.
- `closeout_confirmation.png` — One paired AUC gain per reserved person, with the participant-bootstrap interval for the cohort mean.
- `closeout_supervisor.png` — Compare intended and REST-associated retained lifts across the request procedures.
- `study3_stieger_scaling_and_factorial.png` — Figure for study3 stieger scaling and factorial. Use its study summary for cohort and metric definitions.
- `verified_dec2_3study_tables.json` — Verified dec2 3study tables record. Fields include schema_version, manifest_verification, study1_physionet, review_2026_11_18, study2_bciciv_ds1.
- `verified_report_tables.json` — Verified report tables record. Fields include manifest_verification, study1_physionet, review_2026_11_18, study2_bciciv_ds1.

## report/presentation_checkpoint_2026-11-30

- `PRESENTATION_PLAYBOOK.md` — Written experiment record — Final presentation playbook — December 1, 2026.
- `confirmation_handout.tex` — Editable manuscript or slide source for confirmation handout.
- `confirmation_poster.tex` — Editable manuscript or slide source for confirmation poster.
- `confirmation_slide.tex` — Editable manuscript or slide source for confirmation slide.
- `one_page_findings.pdf` — Rendered document for one page findings.
- `one_page_findings.tex` — Editable manuscript or slide source for one page findings.
- `poster_checkpoint.pdf` — Rendered document for poster checkpoint.
- `poster_checkpoint.tex` — Editable manuscript or slide source for poster checkpoint.
- `slides_checkpoint.pdf` — Rendered document for slides checkpoint.
- `slides_checkpoint.tex` — Editable manuscript or slide source for slides checkpoint.
- `supervisor_poster.tex` — Editable manuscript or slide source for supervisor poster.
- `supervisor_slide.tex` — Editable manuscript or slide source for supervisor slide.

## results

- `README.md` — Written experiment record — Results index.
- `artifact_inventory_2026-11-02.json` — Artifact inventory 2026 11 02 record. Fields include observed_at_utc, reviewed_remote_commit, scope, roots, runs.
- `fingertip_geometry_progress_2026-11-03.json` — Fingertip geometry progress 2026 11 03 record. Fields include collector_sha256, cube_half_extent_m, episodes, input_sha256, kind.
- `near_table_arm_action_ablation_2026-11-03.json` — Near table arm action ablation 2026 11 03 record. Fields include collector_sha256, full_control_max_abs_difference_from_saved, input_sha256, kind, limits.
- `near_table_contact_trace_2026-11-02.json` — Near table contact trace 2026 11 02 record. Fields include scope, contact_threshold_n, cases, interpretation.
- `near_table_early_arm_filter_seed8_2026-11-03.json` — Near table early arm filter seed8 2026 11 03 record. Fields include checkpoint_sha256, collector_sha256, filtered, input_sha256, intervention.
- `near_table_finger_guard_diagnostic_2026-11-02.json` — Near table finger guard diagnostic 2026 11 02 record. Fields include scope, checkpoint_sha256, baseline_task, guarded_task, training_under_guard.
- `near_table_progress_screen_2026-11-02.json` — Near table progress screen 2026 11 02 record. Fields include scope, task, training_checkpoint, evaluation_run_directory, checkpoint_sha256.
- `near_table_progress_training_status_2026-11-02.json` — Near table progress training status 2026 11 02 record. Fields include task, run_directory, seed, environments, rollout_steps_per_environment.
- `near_table_reset_screen_2026-11-02.json` — Near table reset screen 2026 11 02 record. Fields include task, seed, training, policy_checkpoint, error.
- `near_table_stage1_screen_2026-11-02.json` — Near table stage1 screen 2026 11 02 record. Fields include scope, task, training, physical_screen, seed8_diagnostic.
- `phase2_007_off_machine_recovery_manifest.json` — Phase2 007 off machine recovery manifest record. Fields include schema_version, verified_utc, google_drive_parent_folder, off_machine_archive, pilot_checkpoints_on_drive.
- `policy_candidate_manifest_2026-11-02.json` — Policy candidate manifest 2026 11 02 record. Fields include acquired_date, source_url, archive_sha256, candidate_executed, records.
- `ppo_approach_episode_results_2026-11-02.csv` — Measurement rows; columns include episode, status, termination, duration_s, physics_samples.
- `ppo_approach_handoff_2026-11-02.json` — Ppo approach handoff 2026 11 02 record. Fields include record_date, repository, branch, reviewed_base_commit, reviewed_base_tree.
- `ppo_approach_resolved_config_2026-11-02.json` — Ppo approach resolved config 2026 11 02 record. Fields include task, reset_curriculum, seed, num_envs, rollout_steps_per_environment.
- `ppo_approach_sha256_2026-11-02.json` — Ppo approach sha256 2026 11 02 record. Fields include algorithm, artifacts.
- `ppo_approach_trace_review_2026-11-03.json` — Ppo approach trace review 2026 11 03 record. Fields include contact_threshold_n, episodes, input_paths, input_sha256, interpretation_limits.
- `project_checkin_plot_data_2026-11-02.json` — Project checkin plot data 2026 11 02 record. Fields include scope, source_sha256, decoder, commands_24s, scripted_controls.
- `sync_audit_2026-11-08.json` — Sync audit 2026 11 08 record. Fields include review_date, commit, drive_folder_id, method, files.
- `trace_comparison_2026-11-03.json` — Saved sequence of 15 entries; row fields include condition, seed, episode, start_cube_pose.

## results/angel_review_2026-11-11

- `cleaning_comparison.json` — Saved sequence of 24 entries; row fields include scope, arm, scores, shared_accepted_scores.
- `cleaning_report.md` — Written experiment record — Fixed offline cleaning experiment.
- `cleaning_versions.json` — Cleaning versions record. Fields include mne, autoreject, python-picard, numpy, scipy.
- `review.md` — Written experiment record — Angel branch review and reproduction - 2026-11-11.
- `rl_evaluation.json` — Rl evaluation record. Fields include policy_decoded, policy_oracle, always_hold, always_grasp.
- `sha256.json` — Sha256 record. Fields include cleaning_comparison.json, cleaning_report.md, cleaning_versions.json, review.md, rl_evaluation.json.

## results/antipush_2026-11-03

- `metrics.json` — Metrics record. Fields include manifest, episodes, trace_note, trace_sha256.
- `trace_30hz.csv` — Measurement rows; columns include seed, time_s, cube_x, cube_y, cube_z.

## results/bciciv_ds1_learned_supervisor_2026-11-30

- `README.md` — Written experiment record — Exploratory learned request supervisor.
- `SHA256SUMS.json` — Expected byte checksums for verifying the corresponding files.
- `ds1a_models.joblib` — Serialized fitted estimator for this participant or model variant.
- `ds1a_run1_oof.npz` — Saved numerical arrays: times, learned_eeg_slot, matched_eeg_only, blind_slot_clock.
- `ds1b_models.joblib` — Serialized fitted estimator for this participant or model variant.
- `ds1b_run1_oof.npz` — Saved numerical arrays: times, learned_eeg_slot, matched_eeg_only, blind_slot_clock.
- `ds1f_models.joblib` — Serialized fitted estimator for this participant or model variant.
- `ds1f_run1_oof.npz` — Saved numerical arrays: times, learned_eeg_slot, matched_eeg_only, blind_slot_clock.
- `ds1g_models.joblib` — Serialized fitted estimator for this participant or model variant.
- `ds1g_run1_oof.npz` — Saved numerical arrays: times, learned_eeg_slot, matched_eeg_only, blind_slot_clock.
- `fit_freeze.json` — Records the fitted supervisor and settings frozen before the subsequent scoring pass.

## results/bciciv_ds1_learned_supervisor_2026-11-30/evaluation

- `SHA256SUMS.json` — Expected byte checksums for verifying the corresponding files.
- `ds1a_score_streams.npz` — Saved numerical arrays: run2_learned_eeg_slot, run2_matched_eeg_only, run2_blind_slot_clock, run2_times, run3_learned_eeg_slot.
- `ds1b_score_streams.npz` — Saved numerical arrays: run2_learned_eeg_slot, run2_matched_eeg_only, run2_blind_slot_clock, run2_times, run3_learned_eeg_slot.
- `ds1f_score_streams.npz` — Saved numerical arrays: run2_learned_eeg_slot, run2_matched_eeg_only, run2_blind_slot_clock, run2_times, run3_learned_eeg_slot.
- `ds1g_score_streams.npz` — Saved numerical arrays: run2_learned_eeg_slot, run2_matched_eeg_only, run2_blind_slot_clock, run2_times, run3_learned_eeg_slot.
- `metrics.json` — Metrics record. Fields include interpretation, participants, fit_freeze_sha256, aggregate.
- `request_events.json` — Per-event record for reconstructing request timing and state under the evaluated controllers.
- `summary.md` — Written experiment record — Exploratory learned request supervisor.

## results/bciciv_ds1_request_pilot_2026-11-19

- `SHA256SUMS.json` — Expected byte checksums for verifying the corresponding files.
- `exported_timestamped_requests_runs234.csv` — Accepted and emitted request timing records for the four human participants on later BCICIV-1 runs; use the header for event and state fields.
- `exported_timestamped_requests_runs234.json` — Exported timestamped requests runs234 record. Fields include ds1a, ds1b, ds1f, ds1g.
- `pilot_metrics.json` — Pilot metrics record. Fields include dataset, bciciv_1_mat_zip_sha256, true_labels_zip_sha256, harness_version, harness_sha256.
- `robomimic_240_rollouts_bundle.tar.gz` — Compressed collection of robomimic 240 rollouts bundle.
- `robomimic_240_summaries.json` — Measured Franka lift outcome for each of the 80 start offsets and three robot seeds used in request replay.
- `summary.md` — Written experiment record — BCI Competition IV Dataset 1 — Irregular-Timing Request Pilot & Robot Replay (2026-11-19).

## results/bounded_eeg_robot_2026-11-14

- `SHA256SUMS.json` — Expected byte checksums for verifying the corresponding files.
- `artifact_verification.json` — Saved sequence of 45 entries; row fields include path, sha256, identity, saved_balanced_accuracy.
- `command_traces.tar.gz` — Compressed collection of command traces.
- `command_tradeoff.png` — Side-by-side development comparison of command procedures and the costs in REST activation and imagery coverage.
- `groups.json` — Saved sequence of 18 entries; row fields include name, participants, pass_fraction, rest_command_fraction.
- `participants.json` — Saved sequence of 270 entries; row fields include name, subject, metrics.
- `protocol.json` — Protocol record. Fields include version, subjects, training_seeds, robot_seeds, model.
- `robot_jobs.json` — Robot jobs record. Fields include selection_sha256, jobs, representative_video.
- `robot_results_bundle.tar.gz` — Compressed collection of robot results bundle.
- `rows.json` — Saved sequence of 450 entries; row fields include name, subject, seed, metrics.
- `selection.json` — Selection record. Fields include selected, protocol_sha256, groups_sha256.
- `summary.md` — Written experiment record — Bounded EEG command comparison (R04 to R08).

## results/bounded_eeg_robot_2026-11-14/robot/robot_results/S001_seed0_selected

- `video.mp4` — Rendered replay of the participant, seed and command condition identified in the path.

## results/bounded_eeg_robot_2026-11-14/robot/robot_results

- `aggregate.json` — Aggregate record. Fields include n_rollouts, groups, paired_selected_minus_comparison, aggregation_note, joined_metrics_sha256.
- `joined_metrics.json` — Saved sequence of 270 entries; row fields include job, physical, joined.
- `robot_outcomes.png` — Figure for robot outcomes. Use its study summary for cohort and metric definitions.

## results/bounded_eeg_robot_2026-11-14/schedules

- `S001_contiguous.json` — S001 contiguous record. Fields include spans.
- `S001_shifted.json` — S001 shifted record. Fields include spans.
- `S002_contiguous.json` — S002 contiguous record. Fields include spans.
- `S002_shifted.json` — S002 shifted record. Fields include spans.
- `S003_contiguous.json` — S003 contiguous record. Fields include spans.
- `S003_shifted.json` — S003 shifted record. Fields include spans.
- `S004_contiguous.json` — S004 contiguous record. Fields include spans.
- `S004_shifted.json` — S004 shifted record. Fields include spans.
- `S005_contiguous.json` — S005 contiguous record. Fields include spans.
- `S005_shifted.json` — S005 shifted record. Fields include spans.
- `S006_contiguous.json` — S006 contiguous record. Fields include spans.
- `S006_shifted.json` — S006 shifted record. Fields include spans.
- `S007_contiguous.json` — S007 contiguous record. Fields include spans.
- `S007_shifted.json` — S007 shifted record. Fields include spans.
- `S008_contiguous.json` — S008 contiguous record. Fields include spans.
- `S008_shifted.json` — S008 shifted record. Fields include spans.
- `S009_contiguous.json` — S009 contiguous record. Fields include spans.
- `S009_shifted.json` — S009 shifted record. Fields include spans.
- `S010_contiguous.json` — S010 contiguous record. Fields include spans.
- `S010_shifted.json` — S010 shifted record. Fields include spans.
- `S011_contiguous.json` — S011 contiguous record. Fields include spans.
- `S011_shifted.json` — S011 shifted record. Fields include spans.
- `S012_contiguous.json` — S012 contiguous record. Fields include spans.
- `S012_shifted.json` — S012 shifted record. Fields include spans.
- `S013_contiguous.json` — S013 contiguous record. Fields include spans.
- `S013_shifted.json` — S013 shifted record. Fields include spans.
- `S014_contiguous.json` — S014 contiguous record. Fields include spans.
- `S014_shifted.json` — S014 shifted record. Fields include spans.
- `S015_contiguous.json` — S015 contiguous record. Fields include spans.
- `S015_shifted.json` — S015 shifted record. Fields include spans.

## results/bounded_eeg_robot_2026-11-14/scores

- `S001_annotations.json` — Saved sequence of 30 entries.
- `S002_annotations.json` — Saved sequence of 30 entries.
- `S003_annotations.json` — Saved sequence of 30 entries.
- `S004_annotations.json` — Saved sequence of 30 entries.
- `S005_annotations.json` — Saved sequence of 30 entries.
- `S006_annotations.json` — Saved sequence of 30 entries.
- `S007_annotations.json` — Saved sequence of 30 entries.
- `S008_annotations.json` — Saved sequence of 30 entries.
- `S009_annotations.json` — Saved sequence of 30 entries.
- `S010_annotations.json` — Saved sequence of 30 entries.
- `S011_annotations.json` — Saved sequence of 30 entries.
- `S012_annotations.json` — Saved sequence of 30 entries.
- `S013_annotations.json` — Saved sequence of 30 entries.
- `S014_annotations.json` — Saved sequence of 30 entries.
- `S015_annotations.json` — Saved sequence of 30 entries.
- `csp_seedNone_S001.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `csp_seedNone_S002.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `csp_seedNone_S003.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `csp_seedNone_S004.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `csp_seedNone_S005.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `csp_seedNone_S006.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `csp_seedNone_S007.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `csp_seedNone_S008.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `csp_seedNone_S009.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `csp_seedNone_S010.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `csp_seedNone_S011.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `csp_seedNone_S012.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `csp_seedNone_S013.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `csp_seedNone_S014.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `csp_seedNone_S015.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed123_S001.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed123_S002.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed123_S003.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed123_S004.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed123_S005.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed123_S006.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed123_S007.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed123_S008.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed123_S009.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed123_S010.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed123_S011.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed123_S012.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed123_S013.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed123_S014.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed123_S015.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed2026_S001.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed2026_S002.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed2026_S003.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed2026_S004.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed2026_S005.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed2026_S006.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed2026_S007.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed2026_S008.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed2026_S009.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed2026_S010.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed2026_S011.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed2026_S012.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed2026_S013.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed2026_S014.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed2026_S015.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed42_S001.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed42_S002.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed42_S003.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed42_S004.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed42_S005.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed42_S006.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed42_S007.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed42_S008.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed42_S009.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed42_S010.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed42_S011.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed42_S012.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed42_S013.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed42_S014.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `eegnet_seed42_S015.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `riemannian_seedNone_S001.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `riemannian_seedNone_S002.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `riemannian_seedNone_S003.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `riemannian_seedNone_S004.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `riemannian_seedNone_S005.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `riemannian_seedNone_S006.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `riemannian_seedNone_S007.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `riemannian_seedNone_S008.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `riemannian_seedNone_S009.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `riemannian_seedNone_S010.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `riemannian_seedNone_S011.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `riemannian_seedNone_S012.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `riemannian_seedNone_S013.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `riemannian_seedNone_S014.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.
- `riemannian_seedNone_S015.npz` — Saved numerical arrays: times, probabilities, cue_probabilities, cue_labels.

## results/connected_bottleneck_stage1_2026-11-05

- `eeg_side_bottleneck.md` — Written experiment record — Stage 1 — EEG-side bottleneck table (opened traces only; run 12).
- `manifest.json` — Manifest record. Fields include generated, stage, phase, note, hashes.
- `summary.md` — Written experiment record — Connected EEG→robot bottleneck — Stage 1 (Phase A + first causal read).

## results/connected_bottleneck_stage1_2026-11-05/replays/S001_alwayson_s0

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/corrected_eeg_2026-11-03-complete

- `collector_manifest.json` — Collector manifest record. Fields include protocol, run_dir, run_manifest_sha256, results_tsv_sha256, case_count.
- `matched_results.png` — Figure for matched results. Use its study summary for cohort and metric definitions.
- `provenance_sha256.json` — Provenance sha256 record. Fields include scope, run_directory, case_count_including_controls, all_exit_codes_zero, sha256.
- `summary.csv` — Measurement rows; columns include case, person, condition, case_kind, requested_duration_s.
- `summary.md` — Written experiment record — Corrected matched batch summary.

## results/corrected_eeg_2026-11-03-complete/metrics

- `S006R12-confidence.json` — S006r12 confidence record. Fields include protocol, time_alignment, condition, inputs, annotation_source.
- `S006R12-raw.json` — S006r12 raw record. Fields include protocol, time_alignment, condition, inputs, annotation_source.
- `S006R12-temporal.json` — S006r12 temporal record. Fields include protocol, time_alignment, condition, inputs, annotation_source.
- `S007R12-confidence.json` — S007r12 confidence record. Fields include protocol, time_alignment, condition, inputs, annotation_source.
- `S007R12-raw.json` — S007r12 raw record. Fields include protocol, time_alignment, condition, inputs, annotation_source.
- `S007R12-temporal.json` — S007r12 temporal record. Fields include protocol, time_alignment, condition, inputs, annotation_source.
- `S008R12-confidence.json` — S008r12 confidence record. Fields include protocol, time_alignment, condition, inputs, annotation_source.
- `S008R12-raw.json` — S008r12 raw record. Fields include protocol, time_alignment, condition, inputs, annotation_source.
- `S008R12-temporal.json` — S008r12 temporal record. Fields include protocol, time_alignment, condition, inputs, annotation_source.
- `S009R12-confidence.json` — S009r12 confidence record. Fields include protocol, time_alignment, condition, inputs, annotation_source.
- `S009R12-raw.json` — S009r12 raw record. Fields include protocol, time_alignment, condition, inputs, annotation_source.
- `S009R12-temporal.json` — S009r12 temporal record. Fields include protocol, time_alignment, condition, inputs, annotation_source.
- `S010R12-confidence.json` — S010r12 confidence record. Fields include protocol, time_alignment, condition, inputs, annotation_source.
- `S010R12-raw.json` — S010r12 raw record. Fields include protocol, time_alignment, condition, inputs, annotation_source.
- `S010R12-temporal.json` — S010r12 temporal record. Fields include protocol, time_alignment, condition, inputs, annotation_source.
- `always-hold.json` — Always hold record. Fields include protocol, time_alignment, condition, inputs, annotation_source.
- `scripted-pause.json` — Scripted pause record. Fields include protocol, time_alignment, condition, inputs, annotation_source.
- `scripted-positive.json` — Scripted positive record. Fields include protocol, time_alignment, condition, inputs, annotation_source.

## results/decoder_gate_study_2026-11-11

- `dev_decoder_gate_study.json` — Dev decoder gate study record. Fields include study, generated_date, development_subjects, target_fit_run, development_scoring_run.
- `dev_decoder_gate_study.png` — Figure for dev decoder gate study. Use its study summary for cohort and metric definitions.
- `run_dev_decoder_gate_study.py` — Archived run dev decoder gate study analysis script.
- `summary.md` — Written experiment record — Matched Development-Only Decoder, Transition & Gate Utility Study (`S001–S010`, `R04 -> R08`).

## results/dense_window_ablation_2026-11-14

- `aggregate.json` — Aggregate record. Fields include seeds, source_epochs_completed_before_patience_stop, target_epochs_per_participant_seed, n_participants, n_seed_subject_rows.
- `artifact_manifest.json` — Artifact manifest record. Fields include experiment, run_location, training_completed, seeds, participants.
- `dense_ablation_tradeoff.png` — Figure for dense ablation tradeoff. Use its study summary for cohort and metric definitions.
- `participant_metrics.csv` — Measurement rows; columns include subject, n_training_seeds, balanced_accuracy, balanced_accuracy_seed_sd, raw_rest_activation.
- `protocol.json` — Protocol record. Fields include experiment, status, role, hypothesis, model.
- `seed_123_target_summary.json` — Saved sequence of 15 entries; row fields include subject, seed, source_sha256, r04_sha256.
- `seed_2026_target_summary.json` — Saved sequence of 15 entries; row fields include subject, seed, source_sha256, r04_sha256.
- `seed_42_target_summary.json` — Saved sequence of 15 entries; row fields include subject, seed, source_sha256, r04_sha256.
- `summary.md` — Written experiment record — Dense causal-window ablation (R08 development).
- `training.log.gz` — Compressed collection of training.

## results/dense_window_ablation_2026-11-14/checkpoints

- `seed_artifacts.tar.gz` — Compressed collection of seed artifacts.

## results/eegnet_training_2026-11-11

- `aggregate_metrics.json` — Aggregate metrics record. Fields include transfer, scratch, paired_comparison.
- `antigravity_review.md` — Written experiment record — Antigravity CLI review (unverified advisory output).
- `artifact_hashes.json` — Artifact hashes record. Fields include scratch\S001\model.pt, scratch\S001\adaptation.json, scratch\S001\calibration.json, scratch\S002\model.pt, scratch\S002\adaptation.json.
- `backup_restore_verification.json` — Backup restore verification record. Fields include archive_path, archive_sha256, archive_bytes, included_files_count, manifest_hashes_verified_on_restore.
- `build_evaluation_report.py` — Archived build evaluation report analysis script.
- `build_report.py` — Archived build report analysis script.
- `config.json` — Config record. Fields include source_subjects, target_subjects, excluded_source_subjects_note, source_train_runs, source_validation_run.
- `evaluation.png` — Figure for evaluation. Use its study summary for cohort and metric definitions.
- `evaluation_summary.md` — Written experiment record — Frozen EEGNet experiment results - 2026-11-11.
- `gate_diagnosis.md` — Written experiment record — Development-only gate diagnosis - 2026-11-11.
- `pretrain_history.json` — Saved sequence of 19 entries; row fields include epoch, train_loss, source_validation_loss.
- `pretrain_manifest.json` — Pretrain manifest record. Fields include config, config_sha256, git_commit, git_dirty, python.
- `pretraining.png` — Figure for pretraining. Use its study summary for cohort and metric definitions.
- `r08_gate_diagnostic.json` — Saved sequence of 30 entries; row fields include subject, kind, run, threshold.
- `subject_metrics.json` — Subject metrics record. Fields include transfer, scratch.
- `summary.md` — Written experiment record — EEGNet training and calibration - 2026-11-11.

## results/figures

- `eeg_command_tradeoff_2026-11-02.png` — Figure for eeg command tradeoff 2026 11 02. Use its study summary for cohort and metric definitions.
- `eeg_decoder_confirmation_2026-11-02.png` — Figure for eeg decoder confirmation 2026 11 02. Use its study summary for cohort and metric definitions.
- `near_table_progress_screen_2026-11-02.png` — Figure for near table progress screen 2026 11 02. Use its study summary for cohort and metric definitions.
- `near_table_stage1_2026-11-02.png` — Figure for near table stage1 2026 11 02. Use its study summary for cohort and metric definitions.
- `robot_physical_screens_2026-11-02.png` — Figure for robot physical screens 2026 11 02. Use its study summary for cohort and metric definitions.

## results/fixed_open_playback_20261103

- `evidence.json` — Evidence record. Fields include scope, fixed_open, published_progress_trace_aligned_window, checks.

## results/gpu_campaign_2026-11-13

- `development_summary.json` — Development summary record. Fields include groups, claim.
- `summary.md` — Written experiment record — Completed GPU campaign: development readout.

## results/halfarm_2026-11-03

- `metrics.json` — Metrics record. Fields include manifest, episodes, trace_note, trace_sha256.
- `metrics_published.json` — Metrics published record. Fields include manifest, episodes, trace_note, trace_sha256.
- `source_provenance.json` — Source provenance record. Fields include files_sha256, isaaclab_commit, gpu, source_checkpoint_sha256.
- `trace_120hz.csv` — Measurement rows; columns include seed, time_s, cube_x, cube_y, cube_z.
- `trace_30hz.csv` — Measurement rows; columns include seed, time_s, cube_x, cube_y, cube_z.

## results/next_research_diagnostic_2026-11-14

- `diagnostic.json` — Diagnostic record. Fields include study, subjects, seed_rule, transition_definition, decoders.
- `diagnostic.md` — Written experiment record — Saved-stream diagnostic and follow-up decision.
- `novelty_matrix.md` — Written experiment record — Bounded novelty check: asynchronous motor imagery and robot requests.
- `participant_diagnostic.csv` — Measurement rows; columns include subject, decoder, category, metric, value.
- `transition_scores.png` — Figure for transition scores. Use its study summary for cohort and metric definitions.

## results/nvidia_candidate_2026-11-02

- `cpu_probe.json` — Cpu probe record. Fields include error, episodes_requested, episodes, probe_pass, training.
- `episodes.csv` — Measurement rows; columns include episode, physical_lift_pass, max_post_action_rise_m, best_sustain_s, max_left_force_n.
- `evaluation_manifest.json` — Evaluation manifest record. Fields include argv, seed, episodes, candidate_checkpoint_sha256, training.
- `evaluation_summary.json` — Evaluation summary record. Fields include error, episodes_requested, episodes, probe_pass, training.
- `guard_review.json` — Guard review record. Fields include base_commit, changes, tests, offline_rescore, root_reset_cause_resolved.
- `preparation.json` — Preparation record. Fields include source_url, archive_sha256, checkpoint_sha256, target_isaac_commit, patches.
- `reset_audit.json` — Reset audit record. Fields include serialized_rescore_matches, episodes, raw_successes, valid_episodes, valid_successes.
- `reset_diagnostic.json` — Reset diagnostic record. Fields include condition, archive_sha256, candidate_checkpoint_sha256, isaac_commit, successful_valid_lifts.
- `serialized_rescore.json` — Serialized rescore record. Fields include serialized_rescore_matches, episodes, successes.
- `sha256.json` — Sha256 record. Fields include raw_backup_archive, raw_run_files, integration_files.
- `startup_summary.json` — Startup summary record. Fields include error, episodes_requested, episodes, probe_pass, training.

## results/phase2_008_reserved_confirmation

- `CLOSEOUT_SHA256SUMS.json` — Expected byte checksums for verifying the corresponding files.
- `README.md` — Written experiment record — Reserved-participant confirmation — completed December 1, 2026.
- `SHA256SUMS.json` — Expected byte checksums for verifying the corresponding files.
- `cohort_denominator_and_eligibility.json` — Cohort denominator and eligibility record. Fields include schema_version, cohort_mode, expected_participants, scored_participants, unscorable_participants.
- `confirmation_inference.json` — Machine-readable paired participant estimates and bootstrap intervals for the prespecified and secondary comparisons.
- `confirmation_manifest.json` — Confirmation manifest record. Fields include schema_version, completed_utc, cohort_mode, target_subjects, n_trial_rows_exported.
- `confirmation_run_signature.json` — Confirmation run signature record. Fields include schema_version, cohort_mode, protocol_norm_lf_sha256, freeze_manifest_sha256, split_sha256.
- `confirmation_summary.md` — Primary ten-person result and participant-by-participant AUC differences after first-session calibration.
- `freeze_manifest_used.json` — Freeze manifest used record. Fields include schema_version, created_utc, chronology_statement, reserved_signals_opened_during_freeze, protocol_path.
- `independent_closeout_audit.json` — Independent recalculation from saved predictions used to check the reported result.
- `matched_controls_and_diagnostics.json` — Matched controls and diagnostics record. Fields include schema_version, precue_1s_neural_compatibility, visible_cue_neural_participant_status, common_id_vs_full_1s_classical.
- `protocol_used.json` — Protocol used record. Fields include schema_version, protocol_id, defined_date, chronology_disclosure, candidate_pretrained_set.
- `session_seed_metrics.json` — Session seed metrics record. Fields include schema_version, groups, session_rows.
- `trial_records.jsonl.gz` — Compressed per-trial records used to recompute evaluation metrics.

## results/phase2_capacity_budget_006B_v2_2026-11-30/A_small_20k/checkpoints

- `campaign_ledger.json` — Tracks job state across source-training recipes, seeds and checkpoints.

## results/phase2_capacity_budget_006B_v2_2026-11-30/A_small_20k/checkpoints/v2_scale_100pct_seed0_w2.0s

- `ckpt_final.pt` — Final source-training checkpoint for the recipe and seed in this path.
- `ckpt_final.pt.sha256` — Expected byte checksums for verifying the corresponding files.
- `job_state.json` — Job state record. Fields include job_id, status, task_mode, scale, seed.

## results/phase2_capacity_budget_006B_v2_2026-11-30/A_small_20k/checkpoints/v2_scale_100pct_seed1_w2.0s

- `ckpt_final.pt` — Final source-training checkpoint for the recipe and seed in this path.
- `ckpt_final.pt.sha256` — Expected byte checksums for verifying the corresponding files.
- `job_state.json` — Job state record. Fields include job_id, status, task_mode, scale, seed.

## results/phase2_capacity_budget_006B_v2_2026-11-30/A_small_20k/checkpoints/v2_scale_100pct_seed2_w2.0s

- `ckpt_final.pt` — Final source-training checkpoint for the recipe and seed in this path.
- `ckpt_final.pt.sha256` — Expected byte checksums for verifying the corresponding files.
- `job_state.json` — Job state record. Fields include job_id, status, task_mode, scale, seed.

## results/phase2_capacity_budget_006B_v2_2026-11-30/A_small_20k

- `config_frozen.json` — Config frozen record. Fields include aggregation_and_scale_rule, drive_subdir, endpoint_definitions, endpoint_name, figshare_manifest.
- `evaluation.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `evaluation_complete_pointer.json` — Evaluation complete pointer record. Fields include path.
- `training.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.

## results/phase2_capacity_budget_006B_v2_2026-11-30/A_small_20k/evaluation

- `LAUNCHER_COMPLETE.json` — Launcher complete record. Fields include outputs, signature.
- `detailed_eval_manifest.json` — Binds the detailed evaluation to the configuration, inputs and code used to score it.
- `detailed_eval_summary.md` — Written experiment record — Phase 2 v2 Detailed Evaluation Records & Matched Diagnostics.
- `eval_v2_results.json` — Eval v2 results record. Fields include schema_version, endpoint, scales_evaluated, participants, controls_and_sensitivity_classical.
- `eval_v2_summary.md` — Written experiment record — Phase 2 v2 Cued Cross-Day UD Evaluation.
- `matched_controls_and_diagnostics.json` — Matched controls and diagnostics record. Fields include schema_version, visible_cue_neural_diagnostic_note, visible_cue_neural_participant_status, precue_1s_neural_compatibility, common_id_vs_full_1s_classical.
- `session_seed_metrics.json` — Session seed metrics record. Fields include schema_version, groups, session_rows.

## results/phase2_capacity_budget_006B_v2_2026-11-30/B_small_100k/checkpoints

- `campaign_ledger.json` — Tracks job state across source-training recipes, seeds and checkpoints.

## results/phase2_capacity_budget_006B_v2_2026-11-30/B_small_100k/checkpoints/v2_scale_100pct_seed0_w2.0s

- `ckpt_final.pt` — Final source-training checkpoint for the recipe and seed in this path.
- `ckpt_final.pt.sha256` — Expected byte checksums for verifying the corresponding files.
- `job_state.json` — Job state record. Fields include job_id, status, task_mode, scale, seed.

## results/phase2_capacity_budget_006B_v2_2026-11-30/B_small_100k/checkpoints/v2_scale_100pct_seed1_w2.0s

- `ckpt_final.pt` — Final source-training checkpoint for the recipe and seed in this path.
- `ckpt_final.pt.sha256` — Expected byte checksums for verifying the corresponding files.
- `job_state.json` — Job state record. Fields include job_id, status, task_mode, scale, seed.

## results/phase2_capacity_budget_006B_v2_2026-11-30/B_small_100k/checkpoints/v2_scale_100pct_seed2_w2.0s

- `ckpt_final.pt` — Final source-training checkpoint for the recipe and seed in this path.
- `ckpt_final.pt.sha256` — Expected byte checksums for verifying the corresponding files.
- `job_state.json` — Job state record. Fields include job_id, status, task_mode, scale, seed.

## results/phase2_capacity_budget_006B_v2_2026-11-30/B_small_100k

- `config_frozen.json` — Config frozen record. Fields include aggregation_and_scale_rule, drive_subdir, endpoint_definitions, endpoint_name, figshare_manifest.
- `evaluation.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `evaluation_complete_pointer.json` — Evaluation complete pointer record. Fields include path.
- `training.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.

## results/phase2_capacity_budget_006B_v2_2026-11-30/B_small_100k/evaluation

- `LAUNCHER_COMPLETE.json` — Launcher complete record. Fields include outputs, signature.
- `detailed_eval_manifest.json` — Binds the detailed evaluation to the configuration, inputs and code used to score it.
- `detailed_eval_summary.md` — Written experiment record — Phase 2 v2 Detailed Evaluation Records & Matched Diagnostics.
- `eval_v2_results.json` — Eval v2 results record. Fields include schema_version, endpoint, scales_evaluated, participants, controls_and_sensitivity_classical.
- `eval_v2_summary.md` — Written experiment record — Phase 2 v2 Cued Cross-Day UD Evaluation.
- `matched_controls_and_diagnostics.json` — Matched controls and diagnostics record. Fields include schema_version, visible_cue_neural_diagnostic_note, visible_cue_neural_participant_status, precue_1s_neural_compatibility, common_id_vs_full_1s_classical.
- `session_seed_metrics.json` — Session seed metrics record. Fields include schema_version, groups, session_rows.

## results/phase2_capacity_budget_006B_v2_2026-11-30/C_wide_20k/checkpoints

- `campaign_ledger.json` — Tracks job state across source-training recipes, seeds and checkpoints.

## results/phase2_capacity_budget_006B_v2_2026-11-30/C_wide_20k/checkpoints/v2_scale_100pct_seed0_w2.0s

- `ckpt_final.pt` — Final source-training checkpoint for the recipe and seed in this path.
- `ckpt_final.pt.sha256` — Expected byte checksums for verifying the corresponding files.
- `job_state.json` — Job state record. Fields include job_id, status, task_mode, scale, seed.

## results/phase2_capacity_budget_006B_v2_2026-11-30/C_wide_20k/checkpoints/v2_scale_100pct_seed1_w2.0s

- `ckpt_final.pt` — Final source-training checkpoint for the recipe and seed in this path.
- `ckpt_final.pt.sha256` — Expected byte checksums for verifying the corresponding files.
- `job_state.json` — Job state record. Fields include job_id, status, task_mode, scale, seed.

## results/phase2_capacity_budget_006B_v2_2026-11-30/C_wide_20k/checkpoints/v2_scale_100pct_seed2_w2.0s

- `ckpt_final.pt` — Final source-training checkpoint for the recipe and seed in this path.
- `ckpt_final.pt.sha256` — Expected byte checksums for verifying the corresponding files.
- `job_state.json` — Job state record. Fields include job_id, status, task_mode, scale, seed.

## results/phase2_capacity_budget_006B_v2_2026-11-30/C_wide_20k

- `config_frozen.json` — Config frozen record. Fields include aggregation_and_scale_rule, drive_subdir, endpoint_definitions, endpoint_name, figshare_manifest.
- `evaluation.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `evaluation_complete_pointer.json` — Evaluation complete pointer record. Fields include path.
- `training.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.

## results/phase2_capacity_budget_006B_v2_2026-11-30/C_wide_20k/evaluation

- `LAUNCHER_COMPLETE.json` — Launcher complete record. Fields include outputs, signature.
- `detailed_eval_manifest.json` — Binds the detailed evaluation to the configuration, inputs and code used to score it.
- `detailed_eval_summary.md` — Written experiment record — Phase 2 v2 Detailed Evaluation Records & Matched Diagnostics.
- `eval_v2_results.json` — Eval v2 results record. Fields include schema_version, endpoint, scales_evaluated, participants, controls_and_sensitivity_classical.
- `eval_v2_summary.md` — Written experiment record — Phase 2 v2 Cued Cross-Day UD Evaluation.
- `matched_controls_and_diagnostics.json` — Matched controls and diagnostics record. Fields include schema_version, visible_cue_neural_diagnostic_note, visible_cue_neural_participant_status, precue_1s_neural_compatibility, common_id_vs_full_1s_classical.
- `session_seed_metrics.json` — Session seed metrics record. Fields include schema_version, groups, session_rows.

## results/phase2_capacity_budget_006B_v2_2026-11-30/D_wide_100k/checkpoints

- `campaign_ledger.json` — Tracks job state across source-training recipes, seeds and checkpoints.

## results/phase2_capacity_budget_006B_v2_2026-11-30/D_wide_100k/checkpoints/v2_scale_100pct_seed0_w2.0s

- `ckpt_final.pt` — Final source-training checkpoint for the recipe and seed in this path.
- `ckpt_final.pt.sha256` — Expected byte checksums for verifying the corresponding files.
- `job_state.json` — Job state record. Fields include job_id, status, task_mode, scale, seed.

## results/phase2_capacity_budget_006B_v2_2026-11-30/D_wide_100k/checkpoints/v2_scale_100pct_seed1_w2.0s

- `ckpt_final.pt` — Final source-training checkpoint for the recipe and seed in this path.
- `ckpt_final.pt.sha256` — Expected byte checksums for verifying the corresponding files.
- `job_state.json` — Job state record. Fields include job_id, status, task_mode, scale, seed.

## results/phase2_capacity_budget_006B_v2_2026-11-30/D_wide_100k/checkpoints/v2_scale_100pct_seed2_w2.0s

- `ckpt_final.pt` — Final source-training checkpoint for the recipe and seed in this path.
- `ckpt_final.pt.sha256` — Expected byte checksums for verifying the corresponding files.
- `job_state.json` — Job state record. Fields include job_id, status, task_mode, scale, seed.

## results/phase2_capacity_budget_006B_v2_2026-11-30/D_wide_100k

- `config_frozen.json` — Config frozen record. Fields include aggregation_and_scale_rule, drive_subdir, endpoint_definitions, endpoint_name, figshare_manifest.
- `evaluation.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `evaluation_complete_pointer.json` — Evaluation complete pointer record. Fields include path.
- `training.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.

## results/phase2_capacity_budget_006B_v2_2026-11-30/D_wide_100k/evaluation

- `LAUNCHER_COMPLETE.json` — Launcher complete record. Fields include outputs, signature.
- `detailed_eval_manifest.json` — Binds the detailed evaluation to the configuration, inputs and code used to score it.
- `detailed_eval_summary.md` — Written experiment record — Phase 2 v2 Detailed Evaluation Records & Matched Diagnostics.
- `eval_v2_results.json` — Eval v2 results record. Fields include schema_version, endpoint, scales_evaluated, participants, controls_and_sensitivity_classical.
- `eval_v2_summary.md` — Written experiment record — Phase 2 v2 Cued Cross-Day UD Evaluation.
- `matched_controls_and_diagnostics.json` — Matched controls and diagnostics record. Fields include schema_version, visible_cue_neural_diagnostic_note, visible_cue_neural_participant_status, precue_1s_neural_compatibility, common_id_vs_full_1s_classical.
- `session_seed_metrics.json` — Session seed metrics record. Fields include schema_version, groups, session_rows.

## results/phase2_capacity_budget_006B_v2_2026-11-30

- `SHA256SUMS.json` — Expected byte checksums for verifying the corresponding files.
- `campaign_progress.json` — Campaign progress record. Fields include A_small_20k, B_small_100k, C_wide_20k, D_wide_100k.
- `campaign_spec.json` — Campaign spec record. Fields include base_config_sha256, base_revision, campaign_version, dev_subjects, manifest_sha256.
- `comparison_summary.json` — Comparison summary record. Fields include campaign_version, frozen_pilot_references, planned_contrasts, recipes, schema_version.
- `comparison_summary.md` — Development comparison of the four Stieger width/budget recipes; use this to explain model selection.
- `gpu_preflight_receipt.json` — Gpu preflight receipt record. Fields include checks, gpu.
- `input_shards.json` — Input shards record. Fields include dev, train.
- `recipe_manifest.json` — Recipe manifest record. Fields include schema_version, scale, n_source_subjects, n_dev_subjects, n_reserved_test_subjects_excluded.

## results/phase2_capacity_budget_006B_v2_2026-11-30/ledger_repair

- `ledger_repair_20261130T072303Z_fdb871.json` — Ledger repair 20261130t072303z fdb871 record. Fields include backup_sha256, entries_added, entries_after, entries_before, pilot_checkpoints.
- `shard_manifest.before_20261130T072303Z_fdb871.json` — Shard manifest.before 20261130t072303z fdb871 record. Fields include schema_version, shards.

## results/phase2_stieger_audit_2026-11-19

- `SHA256SUMS.json` — Expected byte checksums for verifying the corresponding files.
- `audit_metrics.json` — Audit metrics record. Fields include schema_version, split_config_path, split_config_sha256, manifest_sha256, audited_session_keys.
- `cpu_smoke_test.json` — Cpu smoke test record. Fields include job_id, status, step, max_updates, examples_seen.
- `stieger_figshare_manifest.json` — Stieger figshare manifest record. Fields include article_id, doi, title, total_article_bytes, n_subjects.
- `summary.md` — Written experiment record — Phase 2 Stieger Corpus Audit & Protocol Definition (WP1 & WP2).

## results/phase2_stieger_audit_v2_2026-11-21

- `SHA256SUMS.json` — Expected byte checksums for verifying the corresponding files.
- `endpoint_audit_summary.json` — Endpoint audit summary record. Fields include schema_version, sessions, total_trials_audited.
- `per_trial_audit.csv` — Lists trial eligibility at the declared endpoints; use it to identify feedback trials that ended early.
- `summary.md` — Written experiment record — Phase 2 v2 Per-Trial Endpoint Audit (CPU Deliverable 1).

## results/phase2_v2_cued_ud_2026-11-21

- `SHA256SUMS.json` — Expected byte checksums for verifying the corresponding files.
- `audit_summary.md` — Written experiment record — Phase 2 v2 Drive Bundle Preservation & Protocol Audit (2026-11-23).
- `campaign_ledger.json` — Tracks job state across source-training recipes, seeds and checkpoints.
- `drive_inventory_and_hashes.json` — Drive inventory and hashes record. Fields include schema_version, bundle_dir, drive_folders, summary, drive_shards_summary.
- `eval_v2_results.json` — Eval v2 results record. Fields include schema_version, endpoint, scales_evaluated, participants, controls_and_sensitivity_classical.
- `eval_v2_summary.md` — Written experiment record — Phase 2 v2 Cued Cross-Day UD Evaluation.
- `phase2_stieger_split_snapshot.json` — Phase2 stieger split snapshot record. Fields include schema_version, dataset_doi, split_seed, frozen_before_signal_inspection, pinned_dev_subjects.
- `phase2_training_v2_snapshot.json` — Phase2 training v2 snapshot record. Fields include schema_version, split_config, figshare_manifest, output_dir, drive_subdir.
- `pilot_execution.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `protocol_and_control_audit.json` — Protocol and control audit record. Fields include schema_version, bundle_verification_summary, reserved_test_isolation, scale_decision_recomputed, method_means.
- `shard_manifest_snapshot.json` — Shard manifest snapshot record. Fields include schema_version, shards.

## results/phase2_v2_detailed_eval_2026-11-23

- `SHA256SUMS.json` — Expected byte checksums for verifying the corresponding files.
- `detailed_eval_manifest.json` — Binds the detailed evaluation to the configuration, inputs and code used to score it.
- `detailed_eval_summary.md` — Written experiment record — Phase 2 v2 Detailed Evaluation Records & Matched Diagnostics.
- `eval_v2_results.json` — Eval v2 results record. Fields include schema_version, endpoint, scales_evaluated, participants, controls_and_sensitivity_classical.
- `eval_v2_summary.md` — Written experiment record — Phase 2 v2 Cued Cross-Day UD Evaluation.
- `matched_controls_and_diagnostics.json` — Matched controls and diagnostics record. Fields include schema_version, visible_cue_neural_diagnostic_note, visible_cue_neural_participant_status, precue_1s_neural_compatibility, common_id_vs_full_1s_classical.
- `session_seed_metrics.json` — Session seed metrics record. Fields include schema_version, groups, session_rows.
- `task005_audit_verification.json` — Task005 audit verification record. Fields include overall_gate_status, checklist, n_trial_rows_verified, role_row_counts, max_session_auc_abs_diff.
- `trial_records.jsonl.gz` — Compressed per-trial records used to recompute evaluation metrics.

## results/project_audit_2026-11-11

- `build_horizon_telemetry_audit.py` — Archived build horizon telemetry audit analysis script.
- `horizon_aligned_telemetry_audit.json` — Horizon aligned telemetry audit record. Fields include harness_version, generated_date, horizon_steps, control_freq_hz, episode_duration_s.
- `horizon_aligned_telemetry_audit.md` — Written experiment record — 20-Second Horizon-Aligned Exposure, Annotation & Telemetry Audit (2026-11-11).
- `matched_control_schedules_20s.json` — Matched control schedules 20s record. Fields include harness_version, generated_date, horizon_steps, control_freq_hz, episode_duration_s.
- `r12_annotation_intervals.json` — R12 annotation intervals record. Fields include S001, S002, S003, S004, S005.
- `replay_horizon_audit.json` — Saved sequence of 12 entries; row fields include subject, gate, source, source_sha256.

## results/project_review_2026-11-18

- `cue_clock.json` — Cue clock record. Fields include task, scoring, elapsed_time_control, periodic_timer, same_schedule_participants.
- `r04_cue_schedules.json` — R04 cue schedules record. Fields include source, subjects, schedules.
- `request_capacity.json` — Request capacity record. Fields include run, slot_s, proposed_min_absolute_episode_detection, assumptions, denominators.
- `review.md` — Written experiment record — Engineering and research review, November 18.

## results/retention_diagnostic_2026-11-03

- `metrics.json` — Metrics record. Fields include baseline_trace_path, baseline_sha256, replay_trace_path, replay_sha256, checkpoint_sha256.
- `trace_30hz.csv` — Measurement rows; columns include time_s, cube_x, cube_y, cube_z, hand_x.

## results/robomimic_continuous_2026-11-04

- `analyze_batch.py` — Archived analyze batch analysis script.
- `analyze_followups.py` — Archived analyze followups analysis script.
- `continuous_rollout.py` — Archived continuous rollout analysis script.
- `followup_metrics.json` — Followup metrics record. Fields include run_count, audit_errors, groups.
- `metrics.json` — Metrics record. Fields include run_dir, run_count, audit_errors, groups, runs.
- `protocol.md` — Written experiment record — Continuous native BC-RNN HOLD/resume protocol (frozen before matched batch).
- `run_batch.sh` — Saved run batch artifact.
- `run_followups.sh` — Saved run followups artifact.
- `sha256_manifest.json` — Sha256 manifest record. Fields include phase4_full_raw_v3_20261104.tar.gz, phase4_carrying_60_seed0.mp4, lift_ph_low_dim_epoch_1000_succ_100.pth.
- `summary.md` — Written experiment record — Native BC-RNN continuous HOLD/resume bounded result — 2026-11-04.

## results/robomimic_controls_s001r12_2026-11-06

- `aggregate.py` — Archived aggregate analysis script.
- `always-enable_seed0.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `always-enable_seed1.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `always-enable_seed2.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `always-hold_seed0.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `always-hold_seed1.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `always-hold_seed2.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `batch_run.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `controls.tsv` — Measurement rows; columns include condition, seed, completion_state, terminal_retained, first_acquisition_step.
- `run_controls_batch.sh` — Saved run controls batch artifact.
- `summary.md` — Written experiment record — S001R12 matched controls — summary.

## results/robomimic_controls_s001r12_2026-11-06/always-enable_seed0

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_controls_s001r12_2026-11-06/always-enable_seed1

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_controls_s001r12_2026-11-06/always-enable_seed2

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_controls_s001r12_2026-11-06/always-hold_seed0

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_controls_s001r12_2026-11-06/always-hold_seed1

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_controls_s001r12_2026-11-06/always-hold_seed2

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s001r12_heldout_2026-11-05

- `S001R12-decisions.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.
- `confidence_seed0.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `confidence_seed1.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `confidence_seed2.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `protocol.md` — Written experiment record — S001R12 held-out EEG learned-policy replay — protocol.
- `raw_seed0.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `raw_seed1.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `raw_seed2.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `run_heldout_s001_batch.sh` — Saved run heldout s001 batch artifact.
- `summary.md` — Written experiment record — S001R12 held-out EEG learned-policy replay — summary.
- `temporal_seed0.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `temporal_seed1.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `temporal_seed2.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.

## results/robomimic_eeg_s001r12_heldout_2026-11-05/confidence_seed0

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s001r12_heldout_2026-11-05/confidence_seed1

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s001r12_heldout_2026-11-05/confidence_seed2

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s001r12_heldout_2026-11-05/raw_seed0

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s001r12_heldout_2026-11-05/raw_seed1

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s001r12_heldout_2026-11-05/raw_seed2

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s001r12_heldout_2026-11-05/temporal_seed0

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s001r12_heldout_2026-11-05/temporal_seed1

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s001r12_heldout_2026-11-05/temporal_seed2

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s002s003_2026-11-06/S002

- `S002R12_decisions.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.
- `S002R12_estimates.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.
- `S002R12_estimates.manifest.json` — S002r12 estimates.manifest record. Fields include recording, recording_sha256, artifact_sha256, source, config.

## results/robomimic_eeg_s002s003_2026-11-06

- `S002_confidence_seed0.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `S002_confidence_seed1.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `S002_confidence_seed2.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `S002_raw_seed0.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `S002_raw_seed1.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `S002_raw_seed2.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `S002_temporal_seed0.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `S002_temporal_seed1.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `S002_temporal_seed2.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `S003_confidence_seed0.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `S003_confidence_seed1.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `S003_confidence_seed2.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `S003_raw_seed0.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `S003_raw_seed1.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `S003_raw_seed2.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `S003_temporal_seed0.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `S003_temporal_seed1.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `S003_temporal_seed2.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `aggregate.py` — Archived aggregate analysis script.
- `calibration_summary.json` — Calibration summary record. Fields include S002, S003.
- `eeg_arm.tsv` — Measurement rows; columns include subject, gate, seed, completion_state, terminal_retained.
- `eeg_arm_agg.md` — Written experiment record — eeg arm agg.
- `eeg_batch_run.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `run_calibrate_s002s003.py` — Archived run calibrate s002s003 analysis script.
- `run_eeg_s002s003_batch.sh` — Saved run eeg s002s003 batch artifact.
- `summary.md` — Written experiment record — S002/S003 R12 held-out recorded-EEG learned-policy replay — summary.

## results/robomimic_eeg_s002s003_2026-11-06/S002_confidence_seed0

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s002s003_2026-11-06/S002_confidence_seed1

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s002s003_2026-11-06/S002_confidence_seed2

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s002s003_2026-11-06/S002_model

- `S002_model.joblib` — Serialized fitted estimator for this participant or model variant.
- `metrics.json` — Metrics record. Fields include evaluation, config, model_family, prepared_windows_sha256, versions.
- `test_predictions.json` — Saved sequence of 30 entries; row fields include trial_id, subject, run, source_annotation.

## results/robomimic_eeg_s002s003_2026-11-06/S002_prepared

- `data_audit.json` — Data audit record. Fields include dataset, sources, shape_trials_channels_samples, units, class_counts.
- `metadata.json` — Saved sequence of 90 entries; row fields include trial_id, subject, run, source_annotation.
- `prepared_config.json` — Prepared config record. Fields include subjects, runs, test_run, test_subjects, channels.
- `windows.npz` — Saved numerical arrays: X, y.

## results/robomimic_eeg_s002s003_2026-11-06/S002_raw_seed0

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s002s003_2026-11-06/S002_raw_seed1

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s002s003_2026-11-06/S002_raw_seed2

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s002s003_2026-11-06/S002_temporal_seed0

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s002s003_2026-11-06/S002_temporal_seed1

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s002s003_2026-11-06/S002_temporal_seed2

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s002s003_2026-11-06/S003

- `S003R12_decisions.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.
- `S003R12_estimates.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.
- `S003R12_estimates.manifest.json` — S003r12 estimates.manifest record. Fields include recording, recording_sha256, artifact_sha256, source, config.

## results/robomimic_eeg_s002s003_2026-11-06/S003_confidence_seed0

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s002s003_2026-11-06/S003_confidence_seed1

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s002s003_2026-11-06/S003_confidence_seed2

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s002s003_2026-11-06/S003_model

- `S003_model.joblib` — Serialized fitted estimator for this participant or model variant.
- `metrics.json` — Metrics record. Fields include evaluation, config, model_family, prepared_windows_sha256, versions.
- `test_predictions.json` — Saved sequence of 30 entries; row fields include trial_id, subject, run, source_annotation.

## results/robomimic_eeg_s002s003_2026-11-06/S003_prepared

- `data_audit.json` — Data audit record. Fields include dataset, sources, shape_trials_channels_samples, units, class_counts.
- `metadata.json` — Saved sequence of 90 entries; row fields include trial_id, subject, run, source_annotation.
- `prepared_config.json` — Prepared config record. Fields include subjects, runs, test_run, test_subjects, channels.
- `windows.npz` — Saved numerical arrays: X, y.

## results/robomimic_eeg_s002s003_2026-11-06/S003_raw_seed0

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s002s003_2026-11-06/S003_raw_seed1

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s002s003_2026-11-06/S003_raw_seed2

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s002s003_2026-11-06/S003_temporal_seed0

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s002s003_2026-11-06/S003_temporal_seed1

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s002s003_2026-11-06/S003_temporal_seed2

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s006r12_2026-11-04

- `confidence_seed0.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `confidence_seed1.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `confidence_seed2.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `protocol.md` — Written experiment record — S006R12 recorded-EEG learned-policy replay — protocol (authorizing scope).
- `raw_seed1.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `raw_seed2.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `run_eeg_batch.sh` — Saved run eeg batch artifact.
- `summary.md` — Written experiment record — S006R12 recorded-EEG learned-policy replay — result.
- `temporal_seed0.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `temporal_seed1.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.
- `temporal_seed2.log` — Execution or build transcript for the named run; use it to diagnose how the artifact was generated.

## results/robomimic_eeg_s006r12_2026-11-04/confidence_seed0

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s006r12_2026-11-04/confidence_seed1

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s006r12_2026-11-04/confidence_seed2

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s006r12_2026-11-04/raw_seed0

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s006r12_2026-11-04/raw_seed1

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s006r12_2026-11-04/raw_seed2

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s006r12_2026-11-04/temporal_seed0

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s006r12_2026-11-04/temporal_seed1

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_eeg_s006r12_2026-11-04/temporal_seed2

- `summary.json` — Summary record. Fields include seed, condition, gate, pause_start, pause_steps.
- `telemetry.jsonl` — Ordered event, decision or telemetry records for this run; one JSON object per line.

## results/robomimic_hold_2026-11-04

- `hold_rollout.py` — Archived hold rollout analysis script.
- `summary.md` — Written experiment record — Phase 3 native BC-RNN acquisition HOLD diagnostic — 2026-11-04.

## results/robomimic_latch6_zoffset_2026-11-04

- `analyze6_batch.py` — Archived analyze6 batch analysis script.
- `audit_saved_state_result.json` — Audit saved state result record. Fields include observed_at_utc, scope, runs, positive_retained, negative_acquired.
- `latch6_rollout.py` — Archived latch6 rollout analysis script.
- `metrics6.json` — Metrics6 record. Fields include protocol, intervention, runs, positive_acquired, positive_retained.
- `protocol6.md` — Written experiment record — Phase 6 protocol — completion-equilibrium goal intervention (+0.015 m world-z at acquisition).
- `run_batch6.sh` — Saved run batch6 artifact.
- `summary6.md` — Written experiment record — Phase 6 summary — +0.015 m world-z completion-equilibrium goal.

## results/robomimic_latch_2026-11-04

- `analyze_batch.py` — Archived analyze batch analysis script.
- `latch_rollout.py` — Archived latch rollout analysis script.
- `metrics.json` — Metrics record. Fields include protocol, runs, positive_acquired, positive_retained, negative_acquired.
- `protocol.md` — Written experiment record — Phase 5 frozen protocol — 2026-11-04 05:09 UTC.
- `run_batch.sh` — Saved run batch artifact.
- `summary.md` — Written experiment record — Phase 5 stable completion latch: bounded physical failure — 2026-11-04.

## results/robomimic_native_2026-11-04

- `analysis.json` — Saved sequence of 10 entries; row fields include run, seed, steps, initial_cube_xyz_m.
- `manifest.json` — Manifest record. Fields include robomimic_commit, robosuite_commit, checkpoint_url, checkpoint_sha256, mujoco_tar_sha256.
- `summary.md` — Written experiment record — Native robomimic Lift PH BC-RNN diagnostic — 2026-11-04.

## results/tesollo_dg5f_embodiment_2026-11-30

- `SHA256SUMS.json` — Expected byte checksums for verifying the corresponding files.
- `study1_270_tesollo_summaries.json` — Tesollo outcome per participant, start seed and schedule for the continuous-gating experiment.
- `study2_240_tesollo_summaries.json` — Tesollo counterpart to the Franka start-time grid for the irregular-cue request comparison.
- `tesollo_dg5f_4stage_strip.png` — Figure for tesollo dg5f 4stage strip. Use its study summary for cohort and metric definitions.
- `tesollo_dg5f_embodiment_overview.png` — Figure for tesollo dg5f embodiment overview. Use its study summary for cohort and metric definitions.
- `tesollo_dg5f_metrics.json` — Physical grasp retention, REST motion and matched controls for the 270 schedule runs and 240 start-time cases.
- `tesollo_dg5f_raw_vs_gated_S001_seed0.mp4` — Rendered replay of the participant, seed and command condition identified in the path.
- `tesollo_dg5f_raw_vs_gated_S003_seed0.mp4` — Rendered replay of the participant, seed and command condition identified in the path.
- `tesollo_dg5f_tabletop_scene.xml` — MuJoCo scene definition for the Tesollo tabletop experiment.

## results/unilateral_2026-11-03

- `metrics.json` — Metrics record. Fields include manifest, episodes, trace_note, trace_sha256.
- `metrics_published.json` — Metrics published record. Fields include manifest, episodes, trace_note, trace_sha256, full_120hz_selected_trace_sha256.
- `trace_120hz.csv` — Measurement rows; columns include seed, time_s, cube_x, cube_y, cube_z.
- `trace_30hz.csv` — Measurement rows; columns include seed, time_s, cube_x, cube_y, cube_z.
- `training_provenance.json` — Training provenance record. Fields include launch, exit, resolved_config_sha256, training_iterations_logged, additional_env_transitions.
