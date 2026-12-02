# Task 006C: Dataset Staging Repair, CPU Preparation & 12-Job GPU Launch

## 1. Root Cause of the `S21_Session_1.npz` Verification Failure

1. **Exact failure observed in `Task 006B.ipynb` (`2026-11-26T21:23Z`):**
   - Immediately after `STAGED 99/500: S1_Session_9`, `RUN_006B_COLAB.py` aborted at session `100/500` (`S21_Session_1`) with:
     `RuntimeError: Unverified or changed cached shard: /content/fri_drive/MyDrive/FRI_BCI/phase2_stieger_scaling/shards_100hz_9ch/S21_Session_1.npz`
2. **Why `S21_Session_1` failed — and why all `111` pilot source shards were affected:**
   - `shards_100hz_9ch/` on Drive currently holds **`250`** `.npz` shards (`84` dev + `111` pilot `scale_30pct` source + `55` source shards converted on `2026-11-26`: `S12, S13, S14, S16, S19`, zero reserved test shards), **but** `shards_100hz_9ch/shard_manifest.json` only holds **`139`** entries (`84` dev + `55` new).
   - **Mechanism:** At pinned commit `2239770`, `eeg_decoder/phase2_train.py:cmd_ingest` writes its *local* `shard_manifest.json` and copies it over `drive_shard_dir / "shard_manifest.json"`. When the `2026-11-23` dev-only evaluation staged only `--include-dev` (`84` sessions) into a fresh runtime, it overwrote the `195`-entry pilot ledger on Drive with an `84`-entry ledger — dropping all **`111`** `scale_30pct` source entries (`subjects [21, 23, 24, 30, 36, 37, 39, 41, 42, 48, 57, 58, 61]`). `S21_Session_1` was simply the first missing entry in alphabetical order after `S1_Session_9` (`S20` is reserved).

## 2. Implemented Repair & CPU Staging Entry Point (`STAGE_006B_CPU.py`)

- **Path:** `outputs/agent_bridge/STAGE_006B_CPU.py` (SHA-256 `d49a0b75de00465b1b6b3954dfc7bde7675e74e4a2eda18df8655e2b75b33dc1`).
- **Preserves `FRI_006B_COLAB_UPLOAD.zip` (`b747056b...`), `START_006B.py`, `RUN_006B_COLAB.py`, and `phase2_capacity_budget_006B_v1` unchanged** so no source bundle re-upload or new campaign directory is needed.
- **No GPU required:** Runs on a standard Colab **CPU** runtime (or local/Brev CPU) before attaching a GPU.
- **Add-only, multi-witness ledger repair (`Phase A`):**
  1. Embeds the verbatim `111` `scale_30pct` entries from `results/phase2_v2_cued_ud_2026-11-21/shard_manifest_snapshot.json` (`023e979e...`, canonical table SHA-256 `3a167c41...`).
  2. Verifies all three pilot `v2_scale_30pct_seed{0,1,2}_w2.0s/ckpt_final.pt` checkpoints on Drive by SHA-256 and confirms their internal `train_shards_manifest` equals those `111` digests.
  3. Recomputes SHA-256 on all `111` Drive `.npz` files and verifies byte size, `(subject_id, session_id)`, `100 Hz / 9-ch` schema, Figshare `source_md5`, and reserved-participant exclusion.
  4. Saves a byte-exact backup (`ledger_repair/shard_manifest.before_<stamp>.json`) and performs an **add-only** merge (`139 -> 250` entries), never mutating existing entries. Any unknown unledgered `.npz` is moved (never deleted) to `quarantine_<stamp>/` and restaged cleanly.
- **Resumable CPU staging (`Phase B`):** Stages the remaining `250` missing `scale_100pct` source sessions (`~140 GiB` raw Figshare `.mat` downloads, one session at a time, unlinking scratch copies after Drive SHA-256 verification), seeding `local_shards/shard_manifest.json` with the full Drive ledger before each `cmd_ingest` call and asserting zero lost/altered ledger entries afterward. Writes `CPU_STAGING_COMPLETE.json` (`500/500` verified).

## 3. Execution Steps (User-Run Colab / CLI)

### Step 1 — Upload two small scripts to `MyDrive/FRI_BCI/`
Upload from `outputs/agent_bridge/` into `MyDrive/FRI_BCI/` (alongside existing `FRI_006B_COLAB_UPLOAD.zip` and `START_006B.py`):
1. `STAGE_006B_CPU.py` (repairs ledger + stages remaining `250` shards on CPU)
2. `RUN_004C_STREAM_AUDIT_CPU.py` (optional parallel CPU notebook: runs the `84`-session development stream audit using the already-cached `84` dev shards)

### Step 2 — Run CPU Staging & Ledger Repair (Colab **CPU** Runtime)
Do **not** run concurrently with `START_006B.py`:
```python
from google.colab import drive
import os, runpy

if not os.path.ismount("/content/fri_drive"):
    drive.mount("/content/fri_drive")

runpy.run_path(
    "/content/fri_drive/MyDrive/FRI_BCI/STAGE_006B_CPU.py",
    run_name="__main__",
)
```
*(Wait until `CPU STAGING COMPLETE` prints; safe to re-run after any Colab CPU disconnect.)*

### Step 2b (Parallel or Immediately After on CPU) — Run 84-Session Dev Stream Audit (`004c`)
Can run in a separate CPU Colab session (read-only on the `84` dev `.npz` shards, writes to `MyDrive/FRI_BCI/phase2_stieger_scaling/stream_validity_audit_004c_84dev`):
```python
from google.colab import drive
import os, runpy

if not os.path.ismount("/content/fri_drive"):
    drive.mount("/content/fri_drive")

runpy.run_path(
    "/content/fri_drive/MyDrive/FRI_BCI/RUN_004C_STREAM_AUDIT_CPU.py",
    run_name="__main__",
)
```

### Step 3 — Run the 12-Job GPU Campaign (Colab **GPU / A100 High-RAM** Runtime)
Once `CPU_STAGING_COMPLETE.json` is written, switch to a **GPU** runtime and run the **unchanged** `START_006B.py` cell (all `500` shards restore from Drive without Figshare downloads, then all `12` source jobs `A_small_20k`, `B_small_100k`, `C_wide_20k`, `D_wide_100k` × seeds `0,1,2` + `4` detailed dev evaluations execute automatically):
```python
from google.colab import drive
import os, runpy

if not os.path.ismount("/content/fri_drive"):
    drive.mount("/content/fri_drive")

runpy.run_path(
    "/content/fri_drive/MyDrive/FRI_BCI/START_006B.py",
    run_name="__main__",
)
```

### Equivalent Non-Colab / Brev GPU CLI Note
On an existing non-Colab Linux GPU box with `FRI_BCI` synced at `/mnt/fri_drive/MyDrive/FRI_BCI`, extract `FRI_006B_COLAB_UPLOAD.zip` (`sha256sum = b747056b...`) to `/tmp/fri_006b_source_2239770` and run `python -u -m eeg_decoder.phase2_train train --config <recipe_cfg> --scale scale_100pct --seed {0,1,2} --shard-dir <shards> --work-dir <work> --drive-dir <drive_ckpt> --device cuda [--resume]` followed by `python -u -m eeg_decoder.phase2_eval_records --config <recipe_cfg> --shard-dir <shards> --ckpt-root <drive_ckpt> --out-dir <eval_out> --scales scale_100pct --device cuda --export-detailed` per recipe in `campaign_spec.json`.
