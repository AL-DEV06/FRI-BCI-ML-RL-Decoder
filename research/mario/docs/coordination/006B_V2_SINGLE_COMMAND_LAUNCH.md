# Task 006B v2: Single-Command End-to-End Launch & Resume Guide

## 1. What Was Fixed
1. **`S21_Session_1` + all `111` unledgered pilot source shards (`S21..S61`):**
   - Root cause fixed in `eeg_decoder/phase2_train.py:cmd_ingest`: subset ingests now perform an **add-only merge** with `drive_shard_dir/shard_manifest.json` so dev-only or single-session ingests can never clobber existing verified Drive ledger entries.
   - Inside the single launcher (`outputs/agent_bridge/RUN_006B_V2_COLAB.py`), all `111` missing `scale_30pct` entries are restored add-only (after backing up `shard_manifest.json` and cross-checking all `3` pilot `ckpt_final.pt` checkpoints' `train_shards_manifest` plus each Drive `.npz` file's recomputed SHA-256, byte count, `(subject_id, session_id)`, `100 Hz / 9-ch` schema, and Figshare `source_md5`), reusing all `250` verified cached shards on Drive (`84` dev + `111` pilot + `55` converted on `2026-11-26`) without re-downloading.
2. **Automatic recovery from interrupted data preparation (strict checksum preservation):**
   - Stale `*.partial` temp files and interrupted local scratch shards/raw `.mat` files are cleaned automatically.
   - Any interrupted or corrupted **non-pilot** Drive `.npz` shard (missing ledger entry or SHA-256/schema mismatch) is moved (never deleted) to `phase2_capacity_budget_006B_v2/quarantine_interrupted/` with `quarantine_log.jsonl`, then automatically re-downloaded from Figshare (`expected_size` + `expected_md5`), converted, verified (`100 Hz / 9-ch` + SHA-256), and recorded in `shard_manifest.json`.
   - Frozen pilot/dev `195` shards remain **immutable fail-closed** (never overwritten), and `phase2_v2_cued_ud/campaign_ledger.json` is never touched (`A_small_20k..D_wide_100k` each have isolated `checkpoints/`, `campaign_ledger.json`, `training.log`, and `evaluation_*/` under `MyDrive/FRI_BCI/phase2_capacity_budget_006B_v2/<recipe>/`).
3. **Explicit conditional-scale scheduling fixed (`eeg_decoder/phase2_train.py`):**
   - `build_campaign_schedule(cfg, explicit_scale="scale_100pct")` and `next-job --scale scale_100pct` now schedule the `3` `scale_100pct` jobs without altering the default `6`-job pilot schedule (`scale_10pct` + `scale_30pct`).

---

## 2. Verified Artifacts & Digests
- `outputs/agent_bridge/START_006B_V2.py` — SHA-256: `cb6dcc6b3b6a51405337eab33a48da2985fcc3ec4dd2939a5e638e251c06fec4`
- `outputs/agent_bridge/RUN_006B_V2_COLAB.py` — SHA-256: `fb316c3ca120649074e6668e8c64d40db6d1f39710ac5138d30f08f3559e7e26`
- `outputs/agent_bridge/FRI_006B_V2_COLAB_UPLOAD.zip` — SHA-256: `c93b69fad174df15c37e9c9a8329de51a9d8aa67d16ca870380827b6f2aca61c`
- `outputs/agent_bridge/006B_v2_source_manifest.json` — SHA-256: `cc13ef6d59e78a6236b43683c113517ccaf5b546a519017188de6afa9dad63df`
- `outputs/agent_bridge/FRI_006B_V2_GPU_Campaign.ipynb` — SHA-256: `3dafe779ad55c40bcdd4beb7dd062ab323bbb75ffbff3e7dd9d0e9a29be09b39`
- Frozen recipe configs & diffs: `configs/phase2_006b_recipes/{B_small_100k.json,C_wide_20k.json,D_wide_100k.json,recipe_manifest.json}`

---

## 3. ONE Launch / Resume Command (Completes Preparation -> 12 GPU Jobs -> 4 Evaluations -> Measured Comparison)

### Option A — Colab GPU Runtime (Zero Drive Archive Re-Upload Required)
Either open **`outputs/agent_bridge/FRI_006B_V2_GPU_Campaign.ipynb`** directly in Colab on an **A100 High-RAM GPU** and run its single cell, **or** upload `outputs/agent_bridge/START_006B_V2.py` (`74.9 KB`) to `MyDrive/FRI_BCI/START_006B_V2.py` (it automatically verifies the already-uploaded `MyDrive/FRI_BCI/FRI_006B_COLAB_UPLOAD.zip` `b747056b...` + embedded v2 delta, or `FRI_006B_V2_COLAB_UPLOAD.zip` if present) and run this single cell:

```python
from google.colab import drive
import os, runpy

if not os.path.ismount("/content/fri_drive"):
    drive.mount("/content/fri_drive")

runpy.run_path(
    "/content/fri_drive/MyDrive/FRI_BCI/START_006B_V2.py",
    run_name="__main__",
)
```
*(Re-run this exact same cell after any Colab disconnect to resume automatically without manual intervention; pass `sys.argv = ["START_006B_V2.py", "--stage-only"]` if you optionally want to finish shard downloads on CPU first.)*

### Option B — Equivalent Existing Linux / Brev GPU CLI Command
```bash
python START_006B_V2.py --drive-base /path/to/FRI_BCI --local-dir /tmp/fri_006b_v2_runtime
```

---

## 4. Durable Outputs Written Automatically Upon Completion
Inside `MyDrive/FRI_BCI/phase2_capacity_budget_006B_v2/`:
- `campaign_spec.json`, `recipe_manifest.json`, `input_shards.json`, `staging_progress.json`, `gpu_preflight_receipt.json`, `ledger_repair/`
- `<recipe>/checkpoints/v2_scale_100pct_seed{0,1,2}_w2.0s/{ckpt_latest.pt,ckpt_best.pt,ckpt_final.pt,job_state.json}`, `<recipe>/checkpoints/campaign_ledger.json`, `<recipe>/training.log`, `<recipe>/evaluation.log`, `<recipe>/evaluation_*/{eval_v2_results.json,session_seed_metrics.json,matched_controls_and_diagnostics.json,trial_records.jsonl.gz,LAUNCHER_COMPLETE.json}`
- **`comparison_summary.json`** and **`comparison_summary.md`** (4-recipe development AUC table, matched scratch baselines for `8/16` `[1,418 params]` and `32/64` `[8,738 params]`, participant gain counts, seed dispersion, factorial contrasts `A - pilot_30pct`, `B - A`, `D - C`, `C - A`, `D - B`, exposure passes, and measured GPU time / VRAM / host RAM).
