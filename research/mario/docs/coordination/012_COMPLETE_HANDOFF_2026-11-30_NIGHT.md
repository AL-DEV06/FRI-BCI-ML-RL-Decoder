# 012 — Complete Project State & Final-Mile Handoff (2026-11-30, 21:55 CST)

**Authors:** Angel Lemus & Mario Parales (`{al5939, mp53387}@my.utexas.edu`)  
**Repository:** `C:\Users\mario\.gemini\antigravity\scratch\FRI-BCI-ML-RL-Decoder-Personal` (`branch: codex/robot-learning-design`, `HEAD: 22397704e71c98c4e97907fde30eaf5f1931530d`)

---

## 1. Everything Completed & Verified on Disk Right Now

1. **Task 006B — 44-Participant Stieger GPU Campaign (`100% Complete & Codex-Verified`):**
   - **Results bundle:** `results/phase2_capacity_budget_006B_v2_2026-11-30/` (`93` files, `SHA256SUMS.json` `86796893b32c9c74d5602708833a40fa3847d4f846cac4a516140c1022276d48`; `904,800` dev trial rows; `~169` GPU min total on local `RTX 5060 Laptop GPU` `bf16`).
   - **Headline dev ROC-AUC (`+3999 ms`, `2.0 s` causal UD, `8` dev users):** `A_small_20k` = **`0.736394`** (`8/8` > matched `scratch_small` `0.688298`; `12.65` GPU min), `B_small_100k` = `0.734398`, `C_wide_20k` = `0.699272` (`scratch_wide_32_64` = **`0.703911`**), `D_wide_100k` = `0.696988`, `classical_riemannian_lda` = `0.644249`.
   - **Local 500-shard NVMe cache (`416` source + `84` dev; `0` reserved test shards):** `C:\Users\mario\.gemini\antigravity\scratch\fri_006b_nvme\FRI_BCI\phase2_stieger_scaling\shards_100hz_9ch\`
   - **Off-machine Google Drive backup zip:** `MyDrive/FRI_BCI/phase2_006B_v2_and_004c_offmachine_recovery_2026-11-30.zip` (Drive ID `11z6KQ_J2v2cUSYVKV_0K-i8t30jkxhRZ`, SHA-256 `d935e952101099ae85c9cf22df13feceb9ee6f82a239d78e9f97c6c475d1bc21`; manifest in `results/phase2_007_off_machine_recovery_manifest.json`).

2. **Task 004c — 84-Session Dev Stream-Validity Audit (`100% Complete`):**
   - **Outputs:** `outputs/stream_validity_audit_004c_84dev/` (`SHA256SUMS.json` `af9a35f4b8adf7cc98178fcf9af0452a1a446adc5908bf1e1d5a27f8f91cdd63`): `76 / 84` clean per-run deduplicated streams; `8 / 84` (`S1_8, S2_8, S2_9, S10_1, S11_5, S17_8, S46_8, S53_10`) flagged for `13` within-run channel-jump breaks.

3. **Task 007 — Pre-Unblinding Confirmation Protocol & Runner (`100% Complete, Ready for Codex Sign-Off`):**
   - **Protocol:** `configs/phase2_007_confirmation_protocol.json` (`5efdf39b9b2563634c6ad03cae04eaf8a7145f490bd6c2247e044c3389efbe1e`) — locks `A_small_20k` vs. primary comparator `scratch_wide_32_64` (`20,000` paired bootstrap reps, seed `20261130`) on unopened reserved test subjects `[5, 6, 15, 18, 20, 27, 28, 34, 50, 54]` (`98` sessions).
   - **Runner & tests:** `eeg_decoder/phase2_confirm.py`, `scripts/run_008_reserved_confirmation.py`, `tests/test_task007_confirmation_runner.py` (`26/26` pytest passed in `outputs/agent_bridge/007_verify.log`).
   - **Freeze manifest & receipt:** `configs/phase2_007_freeze_manifest.json` (`freeze_manifest_body_sha256`: `87a6273ada88eb13cb0cc454e0b9fedce9107020710824daea3b79b6e44158b1`, `0` reserved signals opened) and `outputs/agent_bridge/007_receipt.md`.

4. **Official 20-DoF Tesollo `DG-5F` 5-Finger Embodiment Transfer (`510` CPU MuJoCo Rollouts Complete):**
   - **Environment & asset:** `C:\Users\mario\.gemini\antigravity\scratch\fri_dex_hand_env\.venv` (`mujoco 4.0.1`) + official `tesollodelto/tesollo_model` (`dg5f/dg5f_right.xml`).
   - **Runner & results:** `simulation/scripts/run_tesollo_dg5f_embodiment_study.py` $\rightarrow$ `results/tesollo_dg5f_embodiment_2026-11-30/` (note: uncached 510-rollout CPU physics across 8 workers took **`129.3 s`**; `66.91 s` in `tesollo_dg5f_metrics.json` was the cached video-render pass; low-level motion is a scripted 20-joint thumb-opposed grasp trajectory, NOT a learned RL finger policy).
   - **Measured results (`0` upstream EEG edits):** Study 1 (`270` runs): `42/45` retained lifts (`0` drops), cutting unwanted `REST` 20-joint finger motion `-41.4%` (`1.62 -> 0.95 rad` across `11/15` users). Study 2 (`240` runs): Leaky accumulator `154.0` imagery / `59.0` `REST` grasps (`0` drops) vs. Timer `123.0 / 130.0` (`4/4` humans).
   - **Videos:** `tesollo_dg5f_raw_vs_gated_S003_seed0.mp4` and `tesollo_dg5f_raw_vs_gated_S001_seed0.mp4`.

5. **Presentation Checkpoint & Paper Draft (`Ready on Disk`):**
   - **Presentation package (`Angel Lemus & Mario Parales`):** `report/presentation_checkpoint_2026-11-30/slides_checkpoint.pdf` (`11` slides), `poster_checkpoint.pdf` (`36x24 in`), `one_page_findings.pdf` (`1` page), `PRESENTATION_PLAYBOOK.md`.
   - **3-Study Paper Draft:** `report/final_dec2/final_report_dec2.pdf` (`8` pages; Tectonic binary at `C:\Users\mario\Documents\Codex\2026-06-05\files-mentioned-by-the-user-mario\work\tectonic\tectonic.exe`).

6. **Verified `BCICIV-1` Official Archives Staged Locally (Ready for Workstream 1):**
   - `C:\Users\mario\.gemini\antigravity\scratch\fri_006b_nvme\bciciv_archives\BCICIV_1_mat.zip` (SHA-256 `f7acc9420158e6d58629589040ced64b49ffd8e946c4024f85cc77896acdf686`)
   - `C:\Users\mario\.gemini\antigravity\scratch\fri_006b_nvme\bciciv_archives\true_labels.zip` (SHA-256 `b34de8373d6476ff534f3a7496397ed86726c04dd12f610d84b8baaa71e28c72`)

---

## 2. Exact Remaining Steps to Permanent Project Finish (~1.5 Hours Total)

### Step A — Run Bounded Learned Causal Request Supervisor (`Workstream 1`, ~45 min local)
- **Goal:** Build `analysis/bciciv_ds1_learned_supervisor.py` + `configs/bciciv_ds1_supervisor_protocol.json` to test Codex's core behavioral ML question: *Does a learned causal request supervisor (using multi-scale causal EEG evidence `0.75 s / 1.5 s / 2.0 s` + onset derivative + live `20 s` robot slot availability/remaining time, fitted & budget-calibrated `<= 3.0` FS/`REST`-min **strictly on Run 1** via 5-fold chronological CV with `2.0 s` guard) beat the hand-tuned `Leaky Accumulator` (`154.0` imagery / `59.0` `REST` grasps) on untouched **Evaluation Runs 2–4** (`ds1a, ds1b, ds1f, ds1g`, `720` spoken cues)?*
- **Comparators (replayed through saved `robomimic_240_summaries.json` AND `study2_240_tesollo_summaries.json`):**
  1. `learned_eeg_supervisor` (multi-scale EEG + robot slot state)
  2. `blind_slot_clock_supervisor` (same learned policy given **only** clock + robot slot state, zero EEG)
  3. `eeg_sustained_leaky_accum` (`154.0 / 59.0`)
  4. `eeg_threshold` (`129.0 / 57.7` Franka; `128.0 / 57.0` Tesollo)
  5. `periodic_clock` (`123.0 / 130.0`)
- **Hard Stop Rule:** Evaluate **once** on `Runs 2–4` without re-tuning. Report the exact scoreboard whether `learned_eeg_supervisor` wins, ties, or loses, and record `129.3 s` uncached physics runtime in `tesollo_dg5f_metrics.json`.

### Step B — Run Locked 10-Person Stieger Confirmation (`Task 008`, ~15–20 min local RTX 5060)
Once Codex approves `outputs/agent_bridge/007_receipt.md`, run this exact single command:
```powershell
Set-Location "C:\Users\mario\.gemini\antigravity\scratch\FRI-BCI-ML-RL-Decoder-Personal"
.\.venv\Scripts\python.exe scripts/run_008_reserved_confirmation.py `
  --protocol configs/phase2_007_confirmation_protocol.json `
  --freeze-manifest configs/phase2_007_freeze_manifest.json `
  --nvme-root "C:\Users\mario\.gemini\antigravity\scratch\fri_006b_nvme\FRI_BCI" `
  --out-dir results/phase2_008_reserved_confirmation_2026-12-01 `
  --device cuda `
  --confirm-unblind
```

### Step C — Final Paper + Presentation Lock & Release (~30 min local)
1. Update `report/final_dec2/final_report_dec2.tex` (`Angel Lemus & Mario Parales`, `Task 008` 10-person confirmation table, Workstream 1 Learned Request Supervisor scoreboard, and Tesollo `DG-5F` scripted-synergy embodiment section with strict attribution) and compile with `tectonic.exe`.
2. Update Slide 6 / Slide 11 / Poster / Handout in `report/presentation_checkpoint_2026-11-30/` with the Workstream 1 + `Task 008` numbers and recompile with `tectonic.exe`.
3. Run `.\.venv\Scripts\python.exe -m pytest -q`, verify all `SHA256SUMS.json` manifests, and **permanently close out the project.**

*(Note: Do NOT query `D:`—previously unplugged USB drive. Keep reserved Stieger test subjects `[5, 6, 15, 18, 20, 27, 28, 34, 50, 54]` untouched until Step B `--confirm-unblind`.)*
