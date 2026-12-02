# User-Run Colab Cell: Reproducible Evaluation Records & Matched Controls (Task 002)

Run this **after** reviewing and pushing the Task 002 changes so `origin/codex/robot-learning-design` contains `eeg_decoder/phase2_eval_records.py`. Do **not** execute source pretraining or 44-person scaling from this cell.

## 1. Supported vs. Explicitly Unexecuted Diagnostics

| Diagnostic / Record | Status | Details & Boundaries |
|---|---|---|
| **Primary `+3999 ms` (`2.0 s`) detailed export** | **Supported (`--export-detailed`)** | Full-precision per-trial probabilities (`trial_records.jsonl.gz`), per-session/per-seed AUCs (`session_seed_metrics.json`), explicit unscorable reasons, and legacy-identical `eval_v2_results.json` for Classical LDA, Scratch EEGNet, and Pretrained (`scale_10pct`, `scale_30pct`) × 3 seeds. |
| **Classical cue controls + full-eligible `1.0 s`** | **Supported (default)** | Common-ID `precue_m1ms_clean_1s` (`-1 ms`, `1s`), legacy `precue_m1ms_legacy_endpoint_only_2s`, `visible_cue_p1999ms_2s`, and full-eligible `sens_2999ms_1s` on Classical LDA. |
| **Classical common-trial-ID `+2999 ms` (`1.0 s`)** | **Supported (`--include-common-id-1s`)** | Independent per-session intersections (`primary_2s_ids & full_1s_ids`) within calibration and each eval session; exports both cohort sizes and both AUCs in `matched_controls_and_diagnostics.json`. |
| **Visible-cue `+1999 ms` (`2.0 s`) neural diagnostic** | **Supported (`--include-visible-cue-neural`)** | Fits EA and adapts `Scratch`, `scale_10pct`, `scale_30pct` × 3 seeds strictly on visible-cue calibration windows only (`diagnostic_regime="separately_calibrated_neural_diagnostic"`, NOT the frozen primary model on shifted windows). |
| **Clean `1.0 s` pre-cue neural control** | **Unexecuted (incompatible)** | Inspecting frozen `2.0 s` checkpoints shows `backbone.classifier.weight` is `[2, 96]` (`window_s=2.0`, `200` samples), whereas `1.0 s` (`100` samples at `100 Hz`) requires `[2, 48]`. Left explicitly unexecuted without padding, resizing, reinitializing heads, or substituting legacy `2.0 s` pre-cue windows. |

## 2. Work Breakdown & Measured Small-Fixture Timing

- **Work on `8` dev participants / `84` dev shards:**
  - Classical OAS Riemannian + TS + LDA fits: `8` subjects × (`1` primary + `5` control/sensitivity = **`48` fits**).
  - `200`-update `Phase2EEGNet` adaptations: `8` subjects × (`9` primary + `9` visible-cue neural = **`144` neural adaptations** across Scratch, `scale_10pct`, and `scale_30pct` × 3 seeds).
- **Measured synthetic fixture CPU runtime (`outputs/agent_bridge/002_verify.log`):**
  - `8` synthetic dev subjects (`2` sessions each, `adapt_updates=3`, `2,976` exported rows, CPU): **`5.609 s`**.
  - Full `84`-shard Colab GPU runtime (`adapt_updates=200`) has **not** been measured and is **not** estimated here.

## 3. Standalone User-Run Colab Cell

Paste into a new Colab cell (on GPU runtime after mounting Drive or standalone). Keep `RUN_EVAL_RECORDS = False` for preflight check first, then set `RUN_EVAL_RECORDS = True`.

```python
# Task 002 User-Run Evaluation Records Cell (new output dir; never overwrites eval_v2_results)
from pathlib import Path
import hashlib, json, os, subprocess, sys
from google.colab import drive

RUN_EVAL_RECORDS = False  # Flip to True after reviewing preflight output
PINNED_COMMIT = None      # Optionally pin to the committed revision containing phase2_eval_records.py

REPO = Path('/content/FRI-BCI-Phase2')
URL = 'https://github.com/Mohnclizzy/FRI-BCI-ML-RL-Decoder-Personal.git'
REF = 'codex/robot-learning-design'

if not REPO.exists():
    subprocess.run(['git', 'clone', '--branch', REF, URL, str(REPO)], check=True)
else:
    subprocess.run(['git', '-C', str(REPO), 'fetch', 'origin'], check=True)
target_ref = PINNED_COMMIT or f'origin/{REF}'
subprocess.run(['git', '-C', str(REPO), 'checkout', target_ref], check=True)
os.chdir(REPO)
head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
print('Repo HEAD:', head)
if PINNED_COMMIT:
    want = subprocess.check_output(['git', 'rev-parse', '--verify', f'{PINNED_COMMIT}^{{commit}}'], text=True).strip()
    assert head == want, f'HEAD mismatch: got {head}, expected {want} (PINNED_COMMIT={PINNED_COMMIT})'

EXPECTED_FILES = {
    'eeg_decoder/neural.py': '6d495b1673317a3a1bdad3c2795ac5d1257e98fd3f7b440a58aa6ff07abb406a',
    'eeg_decoder/stieger.py': '874c7f90d119badf9a35e44421ca0b69112578e574381652d65705d6a334fce9',
    'eeg_decoder/phase2_train.py': '89d8394cf8fa97e4daba845afc1e3389308f8cfb8b4753e2cb335aef536260ef',
    'eeg_decoder/phase2_eval_records.py': '84143e10d7aef845af2df93bea4c962b19cda805d329d780b690526bebbe986c',
    'configs/phase2_stieger_split.json': '8b4012a361e847e574bc8912a36620d167daf292092b67a196055cfd7fb9eead',
    'configs/phase2_training_v2.json': 'a649bf14df57230d5db602f008f6b2c064d784f75c951d2de34ed6a8f9a5f94b',
}
for rel, want in EXPECTED_FILES.items():
    got = hashlib.sha256(Path(rel).read_text(encoding='utf-8').encode()).hexdigest()
    assert got == want, f'{rel} hash mismatch: {got} != {want}'
print('Preflight 1/3 PASS: Code & frozen config SHA-256 hashes verified.')

MOUNT = '/content/fri_drive'
if not os.path.ismount(MOUNT):
    drive.mount(MOUNT)

DRIVE_ROOT = Path(MOUNT) / 'MyDrive/FRI_BCI/phase2_v2_cued_ud'
DRIVE_SHARDS = Path(MOUNT) / 'MyDrive/FRI_BCI/phase2_stieger_scaling/shards_100hz_9ch'
LOCAL_SHARDS = Path('/content/phase2_shards')
LOCAL_RAW = Path('/content/phase2_raw_tmp')
NEW_OUT_DIR = DRIVE_ROOT / 'eval_v2_detailed_2026-11-23'

EXPECTED_CKPTS = {
    'v2_scale_10pct_seed0_w2.0s/ckpt_final.pt': '679d02bef7b4c5a40b5e3cc0fcc8216991b2210c294d3af6886528e35828826e',
    'v2_scale_10pct_seed1_w2.0s/ckpt_final.pt': '0660f74498821691680e2c3796e84b4b7eacbf24fc8aac189187b5b0d0cfd929',
    'v2_scale_10pct_seed2_w2.0s/ckpt_final.pt': 'a8eac778047a099aeb9ea1b1daa82cbb5f6e3e4bab29938c3eabb32c81d277c8',
    'v2_scale_30pct_seed0_w2.0s/ckpt_final.pt': '215bc7cb472bdda63bfd5e9dbb4aec701e8ca67273d61e00245426f96dcbd7fa',
    'v2_scale_30pct_seed1_w2.0s/ckpt_final.pt': '3767cef30c22e85180cbadb963a37e53d76c470066a444c1efe9b61717036cdb',
    'v2_scale_30pct_seed2_w2.0s/ckpt_final.pt': 'a4e2d80a558293a5fb30699e8b76b72e1d3a88f624806acb8a46170a1b5daf11',
}
for rel, want in EXPECTED_CKPTS.items():
    p = DRIVE_ROOT / rel
    assert p.is_file(), f'Missing Drive checkpoint: {p}'
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    assert got == want, f'{rel} Drive hash mismatch: {got} != {want}'
print('Preflight 2/3 PASS: All 6 Drive ckpt_final.pt SHA-256 digests verified.')

assert NEW_OUT_DIR.name != 'eval_v2_results'
if NEW_OUT_DIR.exists() and any(NEW_OUT_DIR.iterdir()):
    raise FileExistsError(f'Refusing to overwrite non-empty directory {NEW_OUT_DIR}')
print('Preflight 3/3 PASS: Output target clean:', NEW_OUT_DIR)

if RUN_EVAL_RECORDS:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt', 'pyriemann', 'requests'], check=True)
    # Restore only the 84 dev shards from Drive (zero test subjects)
    subprocess.run([
        sys.executable, '-u', '-m', 'eeg_decoder.phase2_train', 'ingest',
        '--include-dev',
        '--shard-dir', str(LOCAL_SHARDS),
        '--raw-dir', str(LOCAL_RAW),
        '--drive-shard-dir', str(DRIVE_SHARDS),
    ], check=True)
    subprocess.run([
        sys.executable, '-u', '-m', 'eeg_decoder.phase2_eval_records',
        '--config', 'configs/phase2_training_v2.json',
        '--shard-dir', str(LOCAL_SHARDS),
        '--ckpt-root', str(DRIVE_ROOT),
        '--out-dir', str(NEW_OUT_DIR),
        '--scales', 'scale_10pct', 'scale_30pct',
        '--export-detailed',
        '--include-common-id-1s',
        '--include-visible-cue-neural',
        '--device', 'cuda',
    ], check=True)
    print((NEW_OUT_DIR / 'detailed_eval_summary.md').read_text(encoding='utf-8'))
    manifest = json.loads((NEW_OUT_DIR / 'detailed_eval_manifest.json').read_text(encoding='utf-8'))
    print('Manifest checks:', json.dumps(manifest['supported_and_unexecuted_diagnostics'], indent=2))
else:
    print('Dry-run preflight complete (RUN_EVAL_RECORDS=False).')
```
