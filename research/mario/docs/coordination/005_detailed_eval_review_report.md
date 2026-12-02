# Task 005: Detailed Phase 2 Evidence Review (`PASS`)

- **Reviewed Drive bundle:** `MyDrive/FRI_BCI/phase2_v2_cued_ud/eval_v2_detailed_2026-11-23` (Drive ID `1YGjV23QRk_tKyVb_Gb0RyM3ccpJLjuq-`), synced read-only to `results/phase2_v2_detailed_eval_2026-11-23/` with `SHA256SUMS.json`.
- **Deterministic verifier:** `analysis/audit_phase2_detailed_eval_005.py` -> `results/phase2_v2_detailed_eval_2026-11-23/task005_audit_verification.json` (`tests/test_task005_detailed_eval_audit.py`).

## 1. Evidence & Integrity Gate Checklist (`OVERALL: PASS`)

| Check | Status | Verified Evidence |
|---|---|---|
| Artifact recovery hashes (`6/6`) | `PASS` | Exact SHA-256 match against `detailed_eval_manifest.json["output_artifacts_sha256"]`, including `trial_records.jsonl.gz` (`cdba2166...`, `294,600` rows). |
| Code, config, split & Figshare manifest provenance | `PASS` | `phase2_eval_records.py` LF SHA-256 `84143e10...` (`HEAD = 2239770`), `phase2_training_v2.json` `a649bf14...`, `phase2_stieger_split.json` `8b4012a3...`, `stieger_figshare_manifest.json` `21e93caf...`. |
| Development shard provenance (`84/84`) | `PASS` | All `84` development shards (`[1, 2, 10, 11, 17, 22, 46, 53]`) match `results/phase2_v2_cued_ud_2026-11-21/shard_manifest_snapshot.json`. |
| Source checkpoint provenance (`6/6`) | `PASS` | All `6` checkpoints (`scale_10pct` & `scale_30pct`, seeds `0,1,2`) match `ckpt_final_sha256` in `results/phase2_v2_cued_ud_2026-11-21/campaign_ledger.json`. |
| Reserved test cohort excluded | `PASS` | `0/294,600` trial rows touch `test_subjects = [5, 6, 15, 18, 20, 27, 28, 34, 50, 54]`. |
| Calibration isolation & session roles | `PASS` | Every `role="calibration"` row (`8` earliest sessions) has `eval_session=None, probability=None`; every `role="eval"` row (`76` later sessions) satisfies `eval_session != calibration_session`. |
| Full-precision `trial -> session -> seed -> participant -> cohort` reaggregation | `PASS` | `0` unscorable session rows; max session AUC abs diff `0.0`; max equal-cohort AUC abs diff `1.11e-16`. |
| Primary parity with frozen pilot `eval_v2_results.json` | `PASS` | Classical `8/8` exact (`0.0` diff); neural personal-adaptation CUDA atomic-add drift `<= 0.0002` per participant (`0.0000`–`0.0001` at 4-dp cohort mean). |
| `1.0 s` / `2.0 s` common-ID calibration & evaluation cohort matching | `PASS` | Identical calibration trial IDs across all `8` subjects and identical `7,253` surviving evaluation trials across all `76` eval sessions (`0` primary `2s` trials missing from `1s`). |
| Clean `1.0 s` pre-cue neural guard | `PASS` | Explicitly `unexecuted_incompatible` (`compatible=False`: frozen `2.0 s` classifier weight `[2, 96]` vs `[2, 48]`); no padding, resizing, or legacy `2.0 s` substitution. |
| Separately calibrated visible-cue neural diagnostic | `PASS` | Explicitly labeled `separately_calibrated_neural_diagnostic` (`8/8` participants scored). |

## 2. Reaggregated Endpoint & Seed-Dispersion Summary (`8` Dev Participants)

| Endpoint | Regime | Method (`Scale`) | Full-Precision Mean AUC | Legacy 4-dp | Seed Means (`0 / 1 / 2`) | Seed SD (Range) |
|---|---|---|---:|---:|---|---|
| `primary_3999ms_2s` | `primary_cued` | `classical_riemannian_lda` | `0.644249` | `0.6443` | deterministic | `-` |
| `primary_3999ms_2s` | `primary_cued` | `scratch_eegnet` | `0.688307` | `0.6883` | `0.6928 / 0.6979 / 0.6742` | `0.0125` (`0.0237`) |
| `primary_3999ms_2s` | `primary_cued` | `pretrained_eegnet (10%)` | `0.689587` | `0.6896` | `0.6995 / 0.6863 / 0.6830` | `0.0087` (`0.0164`) |
| `primary_3999ms_2s` | `primary_cued` | `pretrained_eegnet (30%)` | **`0.714168`** | **`0.7142`** | `0.7201 / 0.7282 / 0.6942` | `0.0178` (`0.0340`) |
| `precue_m1ms_clean_1s` | `classical_control` | `classical_riemannian_lda` | `0.501566` | `0.5016` | deterministic | `-` |
| `sens_2999ms_1s` | `classical_sensitivity` | `classical_riemannian_lda` | `0.661857` | `0.6619` | deterministic (`9,848` trials) | `-` |
| `sens_2999ms_1s_common_id` | `classical_sensitivity_common_id` | `classical_riemannian_lda` | `0.584652` | `0.5847` | deterministic (`7,253` trials) | `-` |
| `visible_cue_p1999ms_2s` | `classical_control` | `classical_riemannian_lda` | `0.595924` | `0.5959` | deterministic | `-` |
| `visible_cue_p1999ms_2s` | `separately_calibrated_neural_diagnostic` | `scratch_eegnet` | `0.621512` | `0.6215` | `0.6035 / 0.6119 / 0.6491` | `0.0243` (`0.0456`) |
| `visible_cue_p1999ms_2s` | `separately_calibrated_neural_diagnostic` | `pretrained_eegnet (10%)` | `0.595720` | `0.5957` | `0.6053 / 0.5698 / 0.6121` | `0.0227` (`0.0423`) |
| `visible_cue_p1999ms_2s` | `separately_calibrated_neural_diagnostic` | `pretrained_eegnet (30%)` | `0.621199` | `0.6212` | `0.6165 / 0.6326 / 0.6145` | `0.0099` (`0.0181`) |

## 3. Mandatory Interpretation & Reporting Guardrails

1. **Matched-trial `1.0 s (+2999 ms)` vs `2.0 s (+3999 ms)` comparison:** On the same `7,253` surviving evaluation trials (`common_id`), classical AUC is `0.5847` (`1.0 s` ending `+2999 ms`) vs `0.6442` (`2.0 s` ending `+3999 ms`, `-0.0596`), whereas full-eligible `+2999 ms` (`9,848` trials, including `2,595` earlier-terminating trials between `3.0 s` and `4.0 s`) scores `0.6619` (`+0.0772` above common-ID `1.0 s`). Thus the apparent pilot shorter-window advantage came from **which trials survived**, not superior `1.0 s` decoding on the same trials; note this comparison shifts **both** window length (`1.0 s` vs `2.0 s`) and endpoint time (`+2999 ms` vs `+3999 ms`), so it does not isolate window length alone.
2. **Visible-cue (`0..2 s`) diagnostic nuance:** Cohort-mean `scale_30pct` (`0.6212`) does not exceed `scratch_eegnet` (`0.6215`) on `visible_cue_p1999ms_2s`, helping contextualize the `+0.0259` primary transfer gain (`0.7142` vs `0.6883`, `7/8` participants improved, `3/3` seeds improved). However, participant-level `0..2 s` AUCs remain substantially above chance and show positive transfer in several subjects (e.g., `S46: 0.8077 -> 0.8321`, `S53: 0.6925 -> 0.7626`, `S1: 0.6555 -> 0.6824`), so **visual/gaze and feedback-coupled confounds are NOT eliminated**. Endpoints remain **cued, visually guided feedback-trial classification** conditioned on survival to `+3999 ms`.
3. **Pilot training ledger metrics (do not conflate regimes):**
   - `scale_10pct` (`28` shards, `21,983` overlapping train windows): `examples_seen = 5,112,344` (`~232.56` exposure passes; loop `epoch = 232`), A100 `156.8–161.7 updates/s`, final minibatch `train_loss = 0.348–0.371`, pooled pre-adaptation dev-window AUC `0.5594–0.5779` (best `0.5740–0.5795`).
   - `scale_30pct` (`111` shards, `93,174` overlapping train windows): `examples_seen = 5,119,460` (`~54.95` exposure passes; loop `epoch = 54`), A100 `152.5–163.2 updates/s`, final minibatch `train_loss = 0.523–0.545`, pooled pre-adaptation dev-window AUC `0.5910–0.6034` (best `0.5982–0.6061`).
   - Minibatch `train_loss` is a single-step noisy realization (not full-dataset fit/capacity evidence), `44`-person throughput remains unmeasured until `006B` runs, and pooled pre-adaptation window AUC (`~0.56–0.60`) is a distinct evaluation from personalized later-session participant AUC (`0.7142`).
4. **Study 2 accumulator documentation correction (for downstream summaries):** In `analysis/bciciv_ds1_request_pilot.py` and `report/final/final_report.tex`, the Study 2 leaky accumulator uses `tau_decay = 1.0 s` (`dt = 0.25 s`), clipped logit evidence relative to `p0 = 0.55` (`[-2, 2]`), re-arming below `0.50` for `0.50 s`, and `refractory_s = 1.0 s` (never `0.38` rearm or `4.0 s` refractory).
