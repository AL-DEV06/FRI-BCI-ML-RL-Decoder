"""Resumable Phase 2 EEG pretraining, strict Drive checkpoint verification, and v2 cross-day evaluation CLI.

Subcommands:
  - `ingest`: download/verify Figshare sessions, convert to causal 100 Hz 9-ch shards, mirror to Drive.
  - `train`: v1 (3-class) or v2 (binary UD MI vs deliberate relaxation) causal EEGNet pretraining
             with strict manifest validation, fixed effective batch size, peak host RAM logging,
             and fail-closed SHA-256 Drive checkpoint resume.
  - `status` / `next-job`: inspect/advance the resumable Colab campaign ledger.
  - `eval-v2`: evaluate Classical Riemannian+LDA, Scratch EEGNet, and Pretrained EEGNet across
               equal first-session calibration on dev participants and apply the scale-to-44 rule.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
import random
import shutil
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from torch import nn

from .alignment import apply_alignment, fit_alignment
from .neural import EEGNet
from .stieger import (
    STATE_FEEDBACK_ACTIVE_MI,
    STATE_FEEDBACK_DELIBERATE_RELAX,
    STATE_INTERTRIAL_IDLE,
    download_figshare_file,
    extract_causal_windows,
    inspect_and_convert_mat,
    load_stieger_shard,
    sha256_file,
    write_json,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLIT_CFG = REPO_ROOT / "configs" / "phase2_stieger_split.json"
DEFAULT_TRAIN_CFG = REPO_ROOT / "configs" / "phase2_training.json"
DEFAULT_MANIFEST = REPO_ROOT / "results" / "phase2_stieger_audit_2026-11-19" / "stieger_figshare_manifest.json"
FEEDBACK_STATES = {STATE_FEEDBACK_ACTIVE_MI, STATE_FEEDBACK_DELIBERATE_RELAX}


# Publisher-supplied checksums for the two empty computed_md5 fields in
# https://api.figshare.com/v2/articles/13123148/versions/1
SUPPLIED_MD5_BY_FILE_ID = {
    25267070: "5a40adbbd156b2d0e0110212aea68f5c",
    25281791: "a1bd4c983afab33e248574bee80d15d6",
}


class Phase2EEGNet(nn.Module):
    """Causal EEGNet8 wrapper supporting 2- or 3-class Phase 2 training without modifying neural.py."""

    def __init__(
        self,
        channels: int = 9,
        samples: int = 200,
        f1: int = 8,
        depth: int = 2,
        f2: int = 16,
        dropout: float = 0.25,
        n_classes: int = 3,
    ) -> None:
        super().__init__()
        self.backbone = EEGNet(channels=channels, samples=samples, f1=f1, depth=depth, f2=f2, dropout=dropout)
        if n_classes != 2:
            in_features = self.backbone.classifier.in_features
            self.backbone.classifier = nn.Linear(in_features, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    @torch.no_grad()
    def constrain_weights(self) -> None:
        self.backbone.constrain_weights()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_peak_host_ram_mb() -> float:
    """Return peak process resident/working-set memory in MiB on Linux or Windows."""
    try:
        if os.name == "nt":
            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PMC), ctypes.c_ulong]
            k32.K32GetProcessMemoryInfo.restype = ctypes.c_int
            handle = k32.GetCurrentProcess()
            if k32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return round(float(pmc.PeakWorkingSetSize) / (1024**2), 2)
        else:
            import resource

            ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            denom = (1024**2) if sys.platform == "darwin" else 1024.0
            return round(float(ru) / denom, 2)
    except Exception:
        pass
    return 0.0


def detect_compute_profile(requested_device: str = "auto", override_batch_size: int | None = None, config: dict | None = None) -> dict[str, Any]:
    """Inspect GPU/CPU runtime and pick safe micro-batch size and mixed-precision settings."""
    cuda_ok = torch.cuda.is_available()
    if requested_device == "cuda" and not cuda_ok:
        raise RuntimeError("CUDA requested but unavailable; select a GPU runtime or pass --device cpu.")
    device = torch.device("cuda" if (requested_device == "auto" and cuda_ok) or requested_device == "cuda" else "cpu")

    bs_map = (config or {}).get("source_pretraining", {}).get("default_batch_size_by_gpu", {})
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        vram_gib = round(props.total_memory / (1024**3), 2)
        bf16_ok = bool(torch.cuda.is_bf16_supported())
        amp_mode = "bf16" if bf16_ok else "fp16"
        default_bs = bs_map.get("T4", 128)
        for tag in ("H100", "A100", "L4", "T4"):
            if tag in gpu_name.upper():
                default_bs = int(bs_map.get(tag, default_bs))
                break
    else:
        gpu_name = "CPU"
        vram_gib = 0.0
        amp_mode = "fp32"
        default_bs = int(bs_map.get("CPU", 64))

    batch_size = int(override_batch_size) if override_batch_size is not None else int(default_bs)
    return {
        "device": device,
        "device_name": gpu_name,
        "vram_gib": vram_gib,
        "amp_mode": amp_mode,
        "batch_size": batch_size,
    }


def copy_with_sha256_verify(src: str | Path, dst: str | Path) -> str:
    """Atomically copy file to destination and verify exact SHA-256."""
    src_p = Path(src)
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    expected = sha256_file(src_p)
    tmp = dst_p.with_name(dst_p.name + ".partial")
    shutil.copy2(src_p, tmp)
    tmp.replace(dst_p)
    actual = sha256_file(dst_p)
    if actual != expected:
        dst_p.unlink(missing_ok=True)
        raise IOError(f"Copy SHA-256 verification failed for {dst_p}: expected {expected}, got {actual}")
    return actual


def _pair_auc_safe(y_true: np.ndarray, probs: np.ndarray, pos_cls: int, neg_cls: int) -> float | None:
    mask = (y_true == pos_cls) | (y_true == neg_cls)
    if not np.any(mask):
        return None
    ym = (y_true[mask] == pos_cls).astype(int)
    if len(np.unique(ym)) < 2:
        return None
    denom = probs[mask, pos_cls] + probs[mask, neg_cls] + 1e-12
    score = probs[mask, pos_cls] / denom
    return round(float(roc_auc_score(ym, score)), 4)


def _resolve_task_mode(requested_mode: str, cfg: dict[str, Any]) -> str:
    if requested_mode != "auto":
        return requested_mode
    t = str(cfg.get("source_pretraining", {}).get("task_type", "3class_smr_vs_relax_vs_idle"))
    if t == "v2_binary_ud":
        return "v2_binary_ud"
    return "v1_3class"


def prepare_session_tensors(
    shard_path: str | Path,
    window_s: float = 2.0,
    step_s: float = 0.25,
    bandpass_hz: tuple[float, float] = (8.0, 30.0),
    clean_idle_min_ms: float = -1000.0,
    alignment_matrix: np.ndarray | None = None,
    causal_run1_align: bool = False,
    task_mode: str = "v1_3class",
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Extract causal windows for v1 (3-class) or v2 (binary UD feedback MI vs Relax) and apply EA."""
    sh = load_stieger_shard(shard_path)
    if task_mode == "v2_binary_ud":
        include_states = (STATE_FEEDBACK_DELIBERATE_RELAX, STATE_FEEDBACK_ACTIVE_MI)
    else:
        include_states = (STATE_INTERTRIAL_IDLE, STATE_FEEDBACK_DELIBERATE_RELAX, STATE_FEEDBACK_ACTIVE_MI)

    win = extract_causal_windows(
        sh,
        window_s=window_s,
        step_s=step_s,
        bandpass_hz=bandpass_hz,
        include_states=include_states,
        min_pre_idle_ms=clean_idle_min_ms,
        use_step_zi=True,
    )
    if task_mode == "v2_binary_ud":
        win_span_ms = (round(float(window_s) * int(sh["srate_hz"])) - 1) * (1000.0 / float(int(sh["srate_hz"])))
        win_start_ms = win["times_ms"] - win_span_ms
        ud_mask = (win["tasknumber"] == 2) & np.isin(win["targetnumber"], [3, 4]) & (win_start_ms >= 2000.0)
        X = win["X"][ud_mask]
        y = (win["targetnumber"][ud_mask] == 3).astype(np.int64)  # 1 = both-hands imagery, 0 = deliberate relax
        runs = win["runnumber"][ud_mask]
    else:
        label_map = {
            STATE_INTERTRIAL_IDLE: 0,
            STATE_FEEDBACK_DELIBERATE_RELAX: 1,
            STATE_FEEDBACK_ACTIVE_MI: 2,
        }
        X = win["X"]
        y = np.vectorize(label_map.__getitem__, otypes=[np.int64])(win["state_id"]) if len(X) else np.empty((0,), dtype=np.int64)
        runs = win["runnumber"]

    if len(X) == 0:
        w_len = round(float(window_s) * int(sh["srate_hz"]))
        return np.empty((0, sh["eeg"].shape[0], w_len), dtype=np.float32), np.empty((0,), dtype=np.int64), alignment_matrix

    if alignment_matrix is not None:
        return apply_alignment(X, alignment_matrix), y, alignment_matrix

    if causal_run1_align and len(np.unique(runs)) >= 2:
        min_run = int(np.min(runs))
        cal_mask = runs == min_run
        eval_mask = runs > min_run
        if np.any(cal_mask) and np.any(eval_mask):
            mat = fit_alignment(X[cal_mask])
            return apply_alignment(X[eval_mask], mat), y[eval_mask], mat

    mat = fit_alignment(X)
    return apply_alignment(X, mat), y, mat


def load_dataset_pools(
    train_shard_paths: list[Path],
    val_shard_paths: list[Path],
    window_s: float = 2.0,
    step_s: float = 0.25,
    bandpass_hz: tuple[float, float] = (8.0, 30.0),
    task_mode: str = "v1_3class",
    n_classes: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Build training and validation window tensors with strict session/subject EA hygiene."""
    tr_x, tr_y = [], []
    for p in sorted(train_shard_paths, key=lambda item: item.name):
        X_s, y_s, _ = prepare_session_tensors(
            p, window_s=window_s, step_s=step_s, bandpass_hz=bandpass_hz, task_mode=task_mode
        )
        if len(y_s) > 0:
            tr_x.append(X_s)
            tr_y.append(y_s)

    va_x, va_y = [], []
    val_by_subj: dict[int, list[tuple[int, Path]]] = {}
    for p in val_shard_paths:
        sh = load_stieger_shard(p)
        val_by_subj.setdefault(int(sh["subject_id"]), []).append((int(sh["session_id"]), p))

    for _, items in sorted(val_by_subj.items()):
        items.sort(key=lambda t: t[0])
        if len(items) >= 2:
            _, cal_p = items[0]
            _, _, cal_mat = prepare_session_tensors(
                cal_p, window_s=window_s, step_s=step_s, bandpass_hz=bandpass_hz, task_mode=task_mode
            )
            for _, eval_p in items[1:]:
                X_v, y_v, _ = prepare_session_tensors(
                    eval_p,
                    window_s=window_s,
                    step_s=step_s,
                    bandpass_hz=bandpass_hz,
                    alignment_matrix=cal_mat,
                    task_mode=task_mode,
                )
                if len(y_v) > 0:
                    va_x.append(X_v)
                    va_y.append(y_v)
        else:
            _, single_p = items[0]
            X_v, y_v, _ = prepare_session_tensors(
                single_p,
                window_s=window_s,
                step_s=step_s,
                bandpass_hz=bandpass_hz,
                causal_run1_align=True,
                task_mode=task_mode,
            )
            if len(y_v) > 0:
                va_x.append(X_v)
                va_y.append(y_v)

    X_train = np.concatenate(tr_x, axis=0)
    y_train = np.concatenate(tr_y, axis=0)
    X_val = np.concatenate(va_x, axis=0)
    y_val = np.concatenate(va_y, axis=0)
    meta = {
        "task_mode": task_mode,
        "n_classes": int(n_classes),
        "n_train_shards": len(train_shard_paths),
        "n_val_shards": len(val_shard_paths),
        "train_windows": int(len(y_train)),
        "val_windows": int(len(y_val)),
        "train_class_counts": np.bincount(y_train, minlength=n_classes).tolist(),
        "val_class_counts": np.bincount(y_val, minlength=n_classes).tolist(),
        "window_samples": int(X_train.shape[-1]),
        "channels": int(X_train.shape[1]),
        "peak_host_ram_after_load_mb": get_peak_host_ram_mb(),
    }
    return X_train, y_train, X_val, y_val, meta


def evaluate_model(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    class_weights: torch.Tensor,
    device: torch.device,
    task_mode: str = "v1_3class",
    batch_size: int = 512,
) -> dict[str, Any]:
    """Compute validation loss, balanced accuracy, and diagnostic AUCs."""
    model.eval()
    probs_chunks = []
    total_loss = 0.0
    ce = nn.CrossEntropyLoss(weight=class_weights.to(device))
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(np.asarray(X[i : i + batch_size], dtype=np.float32)).to(device)
            yb = torch.from_numpy(np.asarray(y[i : i + batch_size], dtype=np.int64)).to(device)
            logits = model(xb)
            loss = ce(logits, yb)
            total_loss += float(loss.item()) * len(yb)
            probs_chunks.append(torch.softmax(logits, dim=1).cpu().numpy())
    probs = np.concatenate(probs_chunks, axis=0)
    preds = np.argmax(probs, axis=1)
    bal_acc = round(float(balanced_accuracy_score(y, preds)), 4)

    if task_mode == "v2_binary_ud":
        auc_ud = round(float(roc_auc_score(y, probs[:, 1])), 4) if len(np.unique(y)) == 2 else None
        return {
            "val_loss": round(total_loss / max(1, len(y)), 5),
            "val_bal_acc_ud": bal_acc,
            "val_auc_ud_mi_vs_relax": auc_ud,
        }

    auc_mi_idle = _pair_auc_safe(y, probs, 2, 0)
    auc_mi_relax = _pair_auc_safe(y, probs, 2, 1)
    auc_relax_idle = _pair_auc_safe(y, probs, 1, 0)
    valid_aucs = [v for v in (auc_mi_idle, auc_mi_relax) if v is not None]
    auc_macro = round(float(sum(valid_aucs) / len(valid_aucs)), 4) if valid_aucs else None
    return {
        "val_loss": round(total_loss / max(1, len(y)), 5),
        "val_bal_acc_3class": bal_acc,
        "val_auc_mi_vs_clean_idle": auc_mi_idle,
        "val_auc_mi_vs_deliberate_relax": auc_mi_relax,
        "val_auc_relax_vs_clean_idle": auc_relax_idle,
        "val_auc_macro_mi": auc_macro,
    }


def _rng_state_dict() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all([t.cpu() for t in state["cuda"]])


def _atomic_save_ckpt(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    torch.save(payload, tmp)
    tmp.replace(path)
    digest = sha256_file(path)
    sidecar = path.with_name(path.name + ".sha256")
    tmp_s = sidecar.with_name(sidecar.name + ".partial")
    tmp_s.write_text(f"{digest}  {path.name}\n", encoding="utf-8", newline="\n")
    tmp_s.replace(sidecar)
    return digest


def _sync_ledger(work_root: Path, drive_root: Path | None, job_id: str, job_state: dict[str, Any]) -> None:
    for root in [p for p in (work_root, drive_root) if p is not None]:
        ledger_path = root / "campaign_ledger.json"
        if ledger_path.is_file():
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        else:
            ledger = {"schema_version": "phase2-campaign-ledger-v1", "jobs": {}}
        ledger.setdefault("jobs", {})[job_id] = job_state
        write_json(ledger_path, ledger)


def _verify_ckpt_digest(ckpt_path: Path, ref_dirs: list[Path], ckpt_name: str = "ckpt_latest.pt") -> str:
    """Fail-closed SHA-256 verification before calling torch.load."""
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
    actual = sha256_file(ckpt_path)
    key = (
        "ckpt_latest_sha256"
        if ckpt_name == "ckpt_latest.pt"
        else "ckpt_best_sha256"
        if ckpt_name == "ckpt_best.pt"
        else "ckpt_final_sha256"
    )
    expected_digests: list[tuple[str, str]] = []
    for d in ref_dirs:
        js = d / "job_state.json"
        if js.is_file():
            st = json.loads(js.read_text(encoding="utf-8"))
            if st.get(key):
                expected_digests.append((str(js), str(st[key])))
        sc = d / f"{ckpt_name}.sha256"
        if sc.is_file():
            parts = sc.read_text(encoding="utf-8").strip().split()
            if parts:
                expected_digests.append((str(sc), parts[0]))
    if not expected_digests:
        raise ValueError(f"Refusing to load {ckpt_path}: no recorded SHA-256 digest found in {ref_dirs}.")
    for src_label, want in expected_digests:
        if actual != want:
            raise ValueError(
                f"Checkpoint SHA-256 mismatch against {src_label}: expected {want}, got {actual}."
            )
    return actual


def _shard_manifest_list(paths: list[Path]) -> list[dict[str, str]]:
    return [{"session_key": p.stem, "sha256": sha256_file(p)} for p in sorted(paths, key=lambda x: x.stem)]


def _assert_resume_contract(ckpt: dict[str, Any], expected: dict[str, Any]) -> None:
    mismatches = []
    for key in (
        "config_sha256",
        "split_sha256",
        "manifest_sha256",
        "train_shards_manifest",
        "val_shards_manifest",
        "seed",
        "task_mode",
        "window_samples",
        "effective_batch_size",
        "amp_mode",
        "optimizer_schedule",
    ):
        if ckpt.get(key) != expected.get(key):
            mismatches.append(f"{key} (ckpt={ckpt.get(key)!r} != expected={expected.get(key)!r})")
    if mismatches:
        raise ValueError("Refusing unsafe --resume due to metadata mismatch: " + "; ".join(mismatches))


def build_campaign_schedule(config: dict[str, Any], explicit_scale: str | None = None) -> list[dict[str, Any]]:
    pre = config["source_pretraining"]
    win_s = float(config["preprocessing"]["primary_window_s"])
    max_updates = int(pre["matched_update_budget"])
    task_mode = _resolve_task_mode("auto", config)
    tag = "ud" if task_mode == "v2_binary_ud" else "v1"
    if explicit_scale is None:
        scales_to_schedule = list(pre["scales"])
    else:
        allowed_scales = set(pre["scales"]) | set(pre.get("pilot_scales", []))
        if pre.get("conditional_scale"):
            allowed_scales.add(str(pre["conditional_scale"]))
        if explicit_scale not in allowed_scales:
            raise ValueError(
                f"Requested scale {explicit_scale!r} is not declared in config ({sorted(allowed_scales)})."
            )
        scales_to_schedule = [explicit_scale]
    jobs = []
    for scale in scales_to_schedule:
        for seed in pre["seeds"]:
            job_id = f"{scale}_seed{seed}_w{win_s:.1f}s" if tag == "v1" else f"v2_{scale}_seed{seed}_w{win_s:.1f}s"
            jobs.append({
                "job_id": job_id,
                "scale": scale,
                "seed": int(seed),
                "window_s": win_s,
                "max_updates": max_updates,
                "task_mode": task_mode,
            })
    return jobs


def _merge_drive_ledger_add_only(s_manifest: dict[str, Any], drive_shard_dir: Path | None) -> dict[str, Any]:
    """Preserve all existing Drive shard ledger entries when syncing a subset ingest."""
    s_manifest.setdefault("schema_version", "phase2-stieger-shards-v1")
    local_shards = s_manifest.setdefault("shards", {})
    if drive_shard_dir is None:
        return {}
    drive_manifest_path = drive_shard_dir / "shard_manifest.json"
    if not drive_manifest_path.is_file():
        return {}
    drive_shards = json.loads(drive_manifest_path.read_text(encoding="utf-8")).get("shards", {})
    for k, d_entry in drive_shards.items():
        if k in local_shards and local_shards[k].get("shard_sha256") != d_entry.get("shard_sha256"):
            raise ValueError(
                f"Local/Drive shard ledger SHA-256 conflict for {k}: "
                f"{local_shards[k].get('shard_sha256')} != {d_entry.get('shard_sha256')}"
            )
        local_shards.setdefault(k, dict(d_entry))
    return drive_shards


def _cleanup_partial_files(directory: Path | None) -> None:
    if directory is None or not directory.is_dir():
        return
    for p in directory.iterdir():
        if p.is_file() and p.name.endswith(".partial"):
            p.unlink(missing_ok=True)


def cmd_ingest(args: argparse.Namespace) -> int:
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    split_cfg = json.loads(Path(args.split_config).read_text(encoding="utf-8"))
    shard_dir = Path(args.shard_dir)
    raw_dir = Path(args.raw_dir) if args.raw_dir else (shard_dir.parent / "raw")
    drive_shard_dir = Path(args.drive_shard_dir) if args.drive_shard_dir else None
    auto_recover = bool(getattr(args, "recover_interrupted", False))
    shard_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    _cleanup_partial_files(shard_dir)
    _cleanup_partial_files(raw_dir)
    _cleanup_partial_files(drive_shard_dir)

    test_subs = set(split_cfg["test_subjects"])
    if args.sessions:
        want = set(args.sessions)
        target_rows = [r for r in manifest["sessions"] if r["session_key"] in want]
        if len(target_rows) != len(want):
            missing = want - {r["session_key"] for r in target_rows}
            raise KeyError(f"Sessions not found in manifest: {sorted(missing)}")
    else:
        want_subs = set()
        if args.scale:
            want_subs |= set(split_cfg["source_scales"][args.scale])
        if args.include_dev:
            want_subs |= set(split_cfg["dev_subjects"])
        if not want_subs:
            raise ValueError("Specify --sessions or --scale and/or --include-dev.")
        target_rows = [r for r in manifest["sessions"] if int(r["subject_id"]) in want_subs]

    for r in target_rows:
        if int(r["subject_id"]) in test_subs:
            raise PermissionError(f"Refusing to ingest reserved test session {r['session_key']}.")

    if args.max_sessions is not None:
        target_rows = target_rows[: args.max_sessions]

    shard_manifest_path = shard_dir / "shard_manifest.json"
    if shard_manifest_path.is_file():
        s_manifest = json.loads(shard_manifest_path.read_text(encoding="utf-8"))
    else:
        s_manifest = {"schema_version": "phase2-stieger-shards-v1", "shards": {}}

    drive_manifest = _merge_drive_ledger_add_only(s_manifest, drive_shard_dir)

    print(f"Staging {len(target_rows)} sessions into {shard_dir}...", flush=True)
    for idx, meta in enumerate(target_rows, start=1):
        key = meta["session_key"]
        source_md5 = meta["computed_md5"] or SUPPLIED_MD5_BY_FILE_ID.get(meta.get("file_id"))
        if not source_md5:
            raise ValueError(f"No published checksum for {key}.")
        local_shard = shard_dir / f"{key}.npz"
        expected_drive = drive_manifest.get(key, {}).get("shard_sha256")
        rec_sha = s_manifest["shards"].get(key, {}).get("shard_sha256")
        known_sha = expected_drive or rec_sha

        if local_shard.is_file():
            cur_sha = sha256_file(local_shard)
            if known_sha is not None and cur_sha == known_sha:
                s_manifest["shards"].setdefault(key, {
                    "session_key": key,
                    "subject_id": meta["subject_id"],
                    "session_id": meta["session_id"],
                    "partition": meta["partition"],
                    "shard_bytes": local_shard.stat().st_size,
                    "shard_sha256": cur_sha,
                    "source_md5": source_md5,
                })
                if drive_shard_dir and not (drive_shard_dir / f"{key}.npz").is_file():
                    copy_with_sha256_verify(local_shard, drive_shard_dir / f"{key}.npz")
                continue
            if auto_recover:
                local_shard.unlink(missing_ok=True)
            elif known_sha is not None and cur_sha != known_sha:
                raise IOError(f"Local shard SHA mismatch for {key}: expected {known_sha}, got {cur_sha}")
            else:
                # Legacy scratch behavior when no ledger entry existed yet: verify loadable schema & source_md5
                sh = load_stieger_shard(local_shard)
                if (int(sh["subject_id"]), int(sh["session_id"])) != (int(meta["subject_id"]), int(meta["session_id"])) or str(sh["source_md5"]).lower() != str(source_md5).lower():
                    raise IOError(f"Unledgered local shard failed provenance check: {local_shard}")
                s_manifest["shards"][key] = {
                    "session_key": key,
                    "subject_id": meta["subject_id"],
                    "session_id": meta["session_id"],
                    "partition": meta["partition"],
                    "shard_bytes": local_shard.stat().st_size,
                    "shard_sha256": cur_sha,
                    "source_md5": source_md5,
                }
                continue

        if drive_shard_dir and (drive_shard_dir / f"{key}.npz").is_file():
            drive_src = drive_shard_dir / f"{key}.npz"
            if expected_drive:
                drive_sha = sha256_file(drive_src)
                if drive_sha == expected_drive:
                    copied_sha = copy_with_sha256_verify(drive_src, local_shard)
                    s_manifest["shards"][key] = {
                        "session_key": key,
                        "subject_id": meta["subject_id"],
                        "session_id": meta["session_id"],
                        "partition": meta["partition"],
                        "shard_bytes": local_shard.stat().st_size,
                        "shard_sha256": copied_sha,
                        "source_md5": source_md5,
                    }
                    print(f"[{idx}/{len(target_rows)}] Restored verified shard {key} from Drive", flush=True)
                    continue
                if not auto_recover:
                    raise IOError(f"Drive shard SHA mismatch for {key}: expected {expected_drive}, got {drive_sha}")
            elif not auto_recover:
                raise IOError(f"Unverified Drive shard (missing ledger entry) for {key}: {drive_src}")

            # Auto-recovery for interrupted/unverified Drive shard: quarantine (never delete) and restage from Figshare
            q_dir = drive_shard_dir.parent / "quarantine_interrupted"
            q_dir.mkdir(parents=True, exist_ok=True)
            q_dst = q_dir / f"{int(time.time())}_{drive_src.name}"
            shutil.move(str(drive_src), str(q_dst))
            s_manifest["shards"].pop(key, None)
            print(f"[{idx}/{len(target_rows)}] Quarantined interrupted Drive shard {key} -> {q_dst}; restaging from Figshare", flush=True)

        free_gib = shutil.disk_usage(raw_dir).free / (1024**3)
        if free_gib < 1.2:
            raise RuntimeError(f"Low disk space ({free_gib:.2f} GiB free) in {raw_dir}; aborting safely.")
        mat_path = raw_dir / meta["filename"]
        dl = download_figshare_file(
            meta["download_url"], mat_path, expected_size=meta["size_bytes"], expected_md5=source_md5
        )
        rep = inspect_and_convert_mat(
            mat_path, local_shard, meta["subject_id"], meta["session_id"], dl["md5"], dl["sha256"]
        )
        gc.collect()
        if not args.keep_mat and mat_path.is_file():
            mat_path.unlink()
        if drive_shard_dir:
            copy_with_sha256_verify(local_shard, drive_shard_dir / f"{key}.npz")
        s_manifest["shards"][key] = {
            "session_key": key,
            "subject_id": meta["subject_id"],
            "session_id": meta["session_id"],
            "partition": meta["partition"],
            "shard_bytes": rep["shard_bytes"],
            "shard_sha256": rep["shard_sha256"],
            "source_md5": dl["md5"],
            "source_sha256": dl["sha256"],
        }
        _merge_drive_ledger_add_only(s_manifest, drive_shard_dir)
        write_json(shard_manifest_path, s_manifest)
        if drive_shard_dir:
            copy_with_sha256_verify(shard_manifest_path, drive_shard_dir / "shard_manifest.json")
        print(f"[{idx}/{len(target_rows)}] Converted & verified {key} ({rep['shard_bytes']/1e6:.2f} MB)", flush=True)

    _merge_drive_ledger_add_only(s_manifest, drive_shard_dir)
    write_json(shard_manifest_path, s_manifest)
    if drive_shard_dir:
        copy_with_sha256_verify(shard_manifest_path, drive_shard_dir / "shard_manifest.json")
    print(f"Staging complete: {len(target_rows)} sessions ready in {shard_dir}", flush=True)
    return 0


def _resolve_job_shards(args: argparse.Namespace, split_cfg: dict[str, Any], manifest: dict[str, Any]) -> tuple[list[Path], list[Path]]:
    shard_dir = Path(args.shard_dir)
    if args.train_shards and args.val_shards:
        t_paths = [Path(p) for p in args.train_shards]
        v_paths = [Path(p) for p in args.val_shards]
        for p in t_paths + v_paths:
            if not p.is_file():
                raise FileNotFoundError(f"Explicit shard missing: {p}")
        return t_paths, v_paths

    if not args.scale:
        raise ValueError("Provide either --scale or explicit --train-shards and --val-shards.")
    src_subs = set(split_cfg["source_scales"][args.scale])
    dev_subs = set(split_cfg["dev_subjects"])
    test_subs = set(split_cfg["test_subjects"])
    if src_subs & test_subs or dev_subs & test_subs:
        raise PermissionError("Split invariant violation: test_subjects overlaps train or dev.")

    train_rows = [r for r in manifest["sessions"] if int(r["subject_id"]) in src_subs]
    val_rows = [r for r in manifest["sessions"] if int(r["subject_id"]) in dev_subs]
    train_paths = [shard_dir / f"{r['session_key']}.npz" for r in sorted(train_rows, key=lambda x: x["session_key"])]
    val_paths = [shard_dir / f"{r['session_key']}.npz" for r in sorted(val_rows, key=lambda x: x["session_key"])]

    missing_train = [p.name for p in train_paths if not p.is_file()]
    missing_val = [p.name for p in val_paths if not p.is_file()]
    if missing_train:
        raise FileNotFoundError(
            f"Missing {len(missing_train)}/{len(train_paths)} source shards for {args.scale} in {shard_dir} (first: {missing_train[:3]})"
        )
    if missing_val:
        raise FileNotFoundError(
            f"Missing {len(missing_val)}/{len(val_paths)} dev shards in {shard_dir} (first: {missing_val[:3]})"
        )
    return train_paths, val_paths


def cmd_train(args: argparse.Namespace) -> int:
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    split_cfg = json.loads(Path(args.split_config).read_text(encoding="utf-8"))
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))

    task_mode = _resolve_task_mode(getattr(args, "task_mode", "auto"), cfg)
    pre = cfg["source_pretraining"]
    prep = cfg["preprocessing"]
    window_s = float(args.window_s if args.window_s is not None else prep["primary_window_s"])
    max_updates = int(args.max_updates if args.max_updates is not None else pre["matched_update_budget"])
    ckpt_every = int(args.checkpoint_every if args.checkpoint_every is not None else pre["checkpoint_every_updates"])
    eval_every = int(args.eval_every if args.eval_every is not None else pre["eval_every_updates"])
    lr = float(args.lr if args.lr is not None else pre["lr"])
    weight_decay = float(pre["weight_decay"])
    seed = int(args.seed)
    job_prefix = "v2_" if (task_mode == "v2_binary_ud" and args.scale) else ""
    job_id = args.job_id or f"{job_prefix}{args.scale or 'custom'}_seed{seed}_w{window_s:.1f}s"

    train_shards, val_shards = _resolve_job_shards(args, split_cfg, manifest)
    train_manifest_list = _shard_manifest_list(train_shards)
    val_manifest_list = _shard_manifest_list(val_shards)

    profile = detect_compute_profile(args.device, args.batch_size, cfg)
    device = profile["device"]
    micro_batch_size = int(profile["batch_size"])
    amp_mode = profile["amp_mode"]

    cfg_eff_bs = pre.get("effective_batch_size")
    eff_bs = int(args.effective_batch_size) if args.effective_batch_size is not None else int(cfg_eff_bs or micro_batch_size)
    if eff_bs < 1:
        raise ValueError("effective_batch_size must be positive.")
    if micro_batch_size > eff_bs:
        micro_batch_size = eff_bs
    if eff_bs % micro_batch_size != 0:
        raise ValueError(f"effective_batch_size ({eff_bs}) must be divisible by micro batch size ({micro_batch_size}).")
    grad_accum_steps = eff_bs // micro_batch_size

    n_classes = 2 if task_mode == "v2_binary_ud" else int(pre["architecture"]["n_classes"])

    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    split_hash = hashlib.sha256(json.dumps(split_cfg, sort_keys=True).encode()).hexdigest()
    manifest_hash = sha256_file(args.manifest)
    opt_schedule = {
        "lr": lr,
        "weight_decay": weight_decay,
        "max_updates": max_updates,
        "scheduler": "CosineAnnealingLR",
    }

    work_root = Path(args.work_dir)
    job_dir = work_root / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    drive_root = Path(args.drive_dir) if args.drive_dir else None
    drive_job_dir = (drive_root / job_id) if drive_root else None
    ckpt_latest = job_dir / "ckpt_latest.pt"
    ckpt_best = job_dir / "ckpt_best.pt"
    ckpt_final = job_dir / "ckpt_final.pt"
    state_path = job_dir / "job_state.json"

    resume_meta_expected = {
        "config_sha256": cfg_hash,
        "split_sha256": split_hash,
        "manifest_sha256": manifest_hash,
        "train_shards_manifest": train_manifest_list,
        "val_shards_manifest": val_manifest_list,
        "seed": seed,
        "task_mode": task_mode,
        "window_samples": round(window_s * int(prep["shard_srate_hz"])),
        "effective_batch_size": eff_bs,
        "amp_mode": amp_mode,
        "optimizer_schedule": opt_schedule,
    }

    ckpt_to_load: dict[str, Any] | None = None
    if args.resume:
        restored_from_drive = False
        if not ckpt_latest.is_file():
            if drive_job_dir is not None and (drive_job_dir / "ckpt_latest.pt").is_file():
                drive_ckpt = drive_job_dir / "ckpt_latest.pt"
                verified_drive_sha = _verify_ckpt_digest(drive_ckpt, [drive_job_dir], "ckpt_latest.pt")
                copied_sha = copy_with_sha256_verify(drive_ckpt, ckpt_latest)
                assert copied_sha == verified_drive_sha
                if (drive_job_dir / "ckpt_latest.pt.sha256").is_file():
                    copy_with_sha256_verify(drive_job_dir / "ckpt_latest.pt.sha256", job_dir / "ckpt_latest.pt.sha256")
                if (drive_job_dir / "job_state.json").is_file():
                    copy_with_sha256_verify(drive_job_dir / "job_state.json", state_path)
                if (drive_job_dir / "ckpt_best.pt").is_file():
                    copy_with_sha256_verify(drive_job_dir / "ckpt_best.pt", ckpt_best)
                restored_from_drive = True
            else:
                raise FileNotFoundError(
                    f"Cannot --resume job '{job_id}': no checkpoint in local {ckpt_latest} or Drive {drive_job_dir}."
                )
        ref_dirs = [d for d in (drive_job_dir, job_dir) if d is not None]
        verified_sha = _verify_ckpt_digest(ckpt_latest, ref_dirs, "ckpt_latest.pt")
        ckpt_to_load = torch.load(ckpt_latest, map_location=device, weights_only=False)
        _assert_resume_contract(ckpt_to_load, resume_meta_expected)
        origin_tag = "Drive-only cold restore" if restored_from_drive else "local verified checkpoint"
        print(f"Verified {origin_tag} SHA-256={verified_sha[:16]}... at step={ckpt_to_load['step']}/{max_updates}", flush=True)

    print(
        f"Job={job_id} ({task_mode}) | Device={profile['device_name']} ({profile['vram_gib']} GiB, amp={amp_mode}, "
        f"micro_bs={micro_batch_size}, eff_bs={eff_bs}, accum={grad_accum_steps}) "
        f"| Train shards={len(train_shards)}, Val shards={len(val_shards)}",
        flush=True,
    )

    t0_data = time.perf_counter()
    X_train, y_train, X_val, y_val, data_meta = load_dataset_pools(
        train_shards,
        val_shards,
        window_s=window_s,
        step_s=float(prep["step_s"]),
        bandpass_hz=tuple(prep["bandpass_hz"]),
        task_mode=task_mode,
        n_classes=n_classes,
    )
    data_load_s = round(time.perf_counter() - t0_data, 3)
    print(f"Loaded tensors in {data_load_s}s | train={data_meta['train_windows']} val={data_meta['val_windows']} | peak_ram={data_meta['peak_host_ram_after_load_mb']} MiB", flush=True)

    counts = np.maximum(1, np.bincount(y_train, minlength=n_classes)).astype(np.float64)
    inv_sqrt = 1.0 / np.sqrt(counts)
    class_weights = torch.tensor(inv_sqrt / inv_sqrt.mean(), dtype=torch.float32)

    arch = pre["architecture"]
    seed_all(seed)
    model = Phase2EEGNet(
        channels=data_meta["channels"],
        samples=data_meta["window_samples"],
        f1=int(arch["f1"]),
        depth=int(arch["depth"]),
        f2=int(arch["f2"]),
        dropout=float(arch["dropout"]),
        n_classes=n_classes,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, max_updates))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_mode == "fp16"))
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    step, epoch, step_offset, examples_seen = 0, 0, 0, 0
    best_score = -1.0
    history: list[dict[str, Any]] = []
    last_val_metrics: dict[str, Any] = {}

    if ckpt_to_load is not None:
        model.load_state_dict(ckpt_to_load["model_state"])
        optimizer.load_state_dict(ckpt_to_load["optimizer_state"])
        scheduler.load_state_dict(ckpt_to_load["scheduler_state"])
        if "scaler_state" in ckpt_to_load and scaler.is_enabled():
            scaler.load_state_dict(ckpt_to_load["scaler_state"])
        _restore_rng_state(ckpt_to_load["rng_state"])
        step = int(ckpt_to_load["step"])
        epoch = int(ckpt_to_load["epoch"])
        step_offset = int(ckpt_to_load.get("step_offset", ckpt_to_load.get("batch_offset", 0)))
        examples_seen = int(ckpt_to_load["examples_seen"])
        best_score = float(ckpt_to_load.get("best_score", -1.0))
        history = list(ckpt_to_load.get("history", []))
        last_val_metrics = dict(ckpt_to_load.get("val_metrics", {}))
        print(f"Restored optimizer step={step}/{max_updates} (epoch={epoch}, step_offset={step_offset})", flush=True)

    stop_requested = {"flag": False, "reason": ""}

    def _sig_handler(signum: int, _frame: Any) -> None:
        stop_requested["flag"] = True
        stop_requested["reason"] = f"signal_{signum}"

    prev_sigint = signal.signal(signal.SIGINT, _sig_handler)
    prev_sigterm = signal.signal(signal.SIGTERM, _sig_handler)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_train_start = time.perf_counter()
    start_step = step
    start_examples = examples_seen
    last_saved_step = step

    def persist_checkpoint(status_label: str, val_m: dict[str, Any] | None = None, is_best: bool = False) -> dict[str, Any]:
        nonlocal last_saved_step
        elapsed_now = max(1e-6, time.perf_counter() - t_train_start)
        delta_steps = step - start_step
        delta_ex = examples_seen - start_examples
        upd_per_s = delta_steps / elapsed_now
        win_per_s = delta_ex / elapsed_now
        peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0
        peak_host_mb = get_peak_host_ram_mb()
        est_total_min = round((max_updates / upd_per_s) / 60.0, 2) if upd_per_s > 0 else None

        payload = {
            **resume_meta_expected,
            "job_id": job_id,
            "scale": args.scale,
            "window_s": window_s,
            "n_classes": n_classes,
            "step": step,
            "max_updates": max_updates,
            "epoch": epoch,
            "step_offset": step_offset,
            "batch_offset": step_offset,
            "examples_seen": examples_seen,
            "best_score": best_score,
            "val_metrics": val_m or last_val_metrics,
            "history": history,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "rng_state": _rng_state_dict(),
        }
        latest_sha = _atomic_save_ckpt(ckpt_latest, payload)
        best_sha = _atomic_save_ckpt(ckpt_best, payload) if (is_best and task_mode != "v2_binary_ud") else (
            sha256_file(ckpt_best) if ckpt_best.is_file() else None
        )
        final_sha = _atomic_save_ckpt(ckpt_final, payload) if (step >= max_updates) else (
            sha256_file(ckpt_final) if ckpt_final.is_file() else None
        )
        last_saved_step = step

        drive_verified = False
        if drive_job_dir is not None:
            copy_with_sha256_verify(ckpt_latest, drive_job_dir / "ckpt_latest.pt")
            copy_with_sha256_verify(job_dir / "ckpt_latest.pt.sha256", drive_job_dir / "ckpt_latest.pt.sha256")
            if ckpt_best.is_file():
                copy_with_sha256_verify(ckpt_best, drive_job_dir / "ckpt_best.pt")
            if ckpt_final.is_file():
                copy_with_sha256_verify(ckpt_final, drive_job_dir / "ckpt_final.pt")
                copy_with_sha256_verify(job_dir / "ckpt_final.pt.sha256", drive_job_dir / "ckpt_final.pt.sha256")
            drive_verified = True

        job_state = {
            "job_id": job_id,
            "status": status_label,
            "task_mode": task_mode,
            "scale": args.scale,
            "seed": seed,
            "window_s": window_s,
            "step": step,
            "max_updates": max_updates,
            "epoch": epoch,
            "step_offset": step_offset,
            "examples_seen": examples_seen,
            "best_score": best_score,
            "val_metrics": val_m or last_val_metrics,
            "data_meta": data_meta,
            "runtime": {
                "device_name": profile["device_name"],
                "vram_gib": profile["vram_gib"],
                "amp_mode": amp_mode,
                "micro_batch_size": micro_batch_size,
                "effective_batch_size": eff_bs,
                "grad_accum_steps": grad_accum_steps,
                "data_load_s": data_load_s,
                "windows_per_sec": round(win_per_s, 1),
                "updates_per_sec": round(upd_per_s, 2),
                "peak_vram_mb": peak_vram_mb,
                "peak_host_ram_mb": peak_host_mb,
                "estimated_full_run_min": est_total_min,
            },
            "ckpt_latest_sha256": latest_sha,
            "ckpt_best_sha256": best_sha,
            "ckpt_final_sha256": final_sha,
            "drive_verified": drive_verified,
            "history": history,
        }
        write_json(state_path, job_state)
        if drive_job_dir is not None:
            copy_with_sha256_verify(state_path, drive_job_dir / "job_state.json")
        _sync_ledger(work_root, drive_root, job_id, job_state)
        return job_state

    try:
        n_train = len(X_train)
        amp_dtype = torch.bfloat16 if amp_mode == "bf16" else torch.float16 if amp_mode == "fp16" else None
        target_stop = min(max_updates, step + args.stop_after_updates) if args.stop_after_updates is not None else max_updates

        while step < target_stop and not stop_requested["flag"]:
            gen = torch.Generator().manual_seed(seed + epoch)
            perm = torch.randperm(n_train, generator=gen).numpy()
            eff_batches = [perm[i : i + eff_bs] for i in range(0, n_train, eff_bs)]
            for b_idx in range(step_offset, len(eff_batches)):
                if step >= target_stop or stop_requested["flag"]:
                    break
                eff_idx = eff_batches[b_idx]
                model.train()
                optimizer.zero_grad(set_to_none=True)

                total_mb = len(eff_idx)
                eff_loss_val = 0.0
                for mb_start in range(0, total_mb, micro_batch_size):
                    mb_idx = eff_idx[mb_start : mb_start + micro_batch_size]
                    xb = torch.from_numpy(X_train[mb_idx]).to(device, non_blocking=True)
                    yb = torch.from_numpy(y_train[mb_idx]).to(device, non_blocking=True)
                    scale_w = len(mb_idx) / float(total_mb)
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                        logits = model(xb)
                        mb_loss = criterion(logits, yb) * scale_w
                    if not torch.isfinite(mb_loss):
                        raise FloatingPointError(f"Non-finite loss encountered at step {step + 1}.")
                    scaler.scale(mb_loss).backward()
                    eff_loss_val += float(mb_loss.item())

                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                model.constrain_weights()

                step += 1
                step_offset = b_idx + 1
                examples_seen += total_mb

                need_eval = (step % eval_every == 0) or (step == max_updates) or (step == target_stop)
                need_ckpt = (step % ckpt_every == 0) or (step == max_updates) or (step == target_stop) or stop_requested["flag"]

                if need_eval:
                    last_val_metrics = evaluate_model(model, X_val, y_val, class_weights, device, task_mode=task_mode)
                    last_val_metrics["step"] = step
                    last_val_metrics["train_loss"] = round(eff_loss_val, 5)
                    last_val_metrics["lr"] = round(float(optimizer.param_groups[0]["lr"]), 7)
                    history.append(last_val_metrics)
                    if task_mode == "v2_binary_ud":
                        score_cur = float(last_val_metrics["val_auc_ud_mi_vs_relax"] or last_val_metrics["val_bal_acc_ud"])
                        msg_m = f"bal_acc_ud={last_val_metrics['val_bal_acc_ud']:.4f} auc_ud={last_val_metrics['val_auc_ud_mi_vs_relax']}"
                    else:
                        score_cur = float(last_val_metrics["val_auc_macro_mi"] or last_val_metrics["val_bal_acc_3class"])
                        msg_m = (
                            f"bal_acc3={last_val_metrics['val_bal_acc_3class']:.4f} "
                            f"auc_mi_idle={last_val_metrics['val_auc_mi_vs_clean_idle']} "
                            f"auc_mi_relax={last_val_metrics['val_auc_mi_vs_deliberate_relax']}"
                        )
                    is_best = score_cur > best_score
                    if is_best:
                        best_score = score_cur
                    print(f"[step {step}/{max_updates}] loss={eff_loss_val:.4f} val_loss={last_val_metrics['val_loss']:.4f} {msg_m}", flush=True)
                else:
                    is_best = False

                if need_ckpt:
                    st_lbl = "completed" if step >= max_updates else "in_progress"
                    persist_checkpoint(st_lbl, last_val_metrics, is_best=is_best)

            if step_offset >= len(eff_batches):
                epoch += 1
                step_offset = 0

        if stop_requested["flag"] and step > last_saved_step:
            last_val_metrics = evaluate_model(model, X_val, y_val, class_weights, device, task_mode=task_mode)
            last_val_metrics["step"] = step
            persist_checkpoint("interrupted", last_val_metrics, is_best=False)
            print(f"Interrupted cleanly via {stop_requested['reason']} at step {step}.", flush=True)
            return 130

        if not last_val_metrics or step != last_saved_step:
            last_val_metrics = evaluate_model(model, X_val, y_val, class_weights, device, task_mode=task_mode)
            last_val_metrics["step"] = step
            final_lbl = "completed" if step >= max_updates else "in_progress"
            persist_checkpoint(final_lbl, last_val_metrics, is_best=False)

        final_state = json.loads(state_path.read_text(encoding="utf-8"))
        rt = final_state["runtime"]
        print(
            f"Finished phase step={step}/{max_updates} ({final_state['status']}) | "
            f"throughput={rt['windows_per_sec']} win/s | peak_vram={rt['peak_vram_mb']} MiB | "
            f"peak_host_ram={rt['peak_host_ram_mb']} MiB | drive_verified={final_state['drive_verified']}",
            flush=True,
        )
        return 0
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)


def _read_ledger(work_root: Path, drive_root: Path | None) -> dict[str, Any]:
    for root in [p for p in (drive_root, work_root) if p is not None]:
        lp = Path(root) / "campaign_ledger.json"
        if lp.is_file():
            return json.loads(lp.read_text(encoding="utf-8"))
    return {"schema_version": "phase2-campaign-ledger-v1", "jobs": {}}


def cmd_next_job(args: argparse.Namespace) -> int:
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    schedule = build_campaign_schedule(cfg, explicit_scale=args.scale)
    if not schedule:
        raise ValueError("Campaign schedule resolved to zero jobs; refusing silent no-op.")
    ledger = _read_ledger(Path(args.work_dir), Path(args.drive_dir) if args.drive_dir else None)
    jobs_state = ledger.get("jobs", {})

    resumable, pending, completed = [], [], []
    for job in schedule:
        st = jobs_state.get(job["job_id"])
        if st and st.get("status") == "completed" and int(st.get("step", 0)) >= job["max_updates"]:
            completed.append(job)
        elif st and int(st.get("step", 0)) > 0:
            resumable.append({**job, "resume_step": int(st["step"]), "status": st.get("status")})
        else:
            pending.append({**job, "resume_step": 0, "status": "pending"})

    chosen = resumable[0] if resumable else (pending[0] if pending else None)
    summary = {
        "completed_count": len(completed),
        "total_count": len(schedule),
        "next_job": chosen,
        "completed_jobs": [j["job_id"] for j in completed],
    }
    print(json.dumps(summary, indent=2), flush=True)
    if args.execute and chosen is not None:
        run_args = argparse.Namespace(
            config=args.config,
            split_config=args.split_config,
            manifest=args.manifest,
            shard_dir=args.shard_dir,
            work_dir=args.work_dir,
            drive_dir=args.drive_dir,
            scale=chosen["scale"],
            seed=chosen["seed"],
            window_s=chosen["window_s"],
            max_updates=chosen["max_updates"],
            checkpoint_every=args.checkpoint_every,
            eval_every=args.eval_every,
            batch_size=args.batch_size,
            effective_batch_size=args.effective_batch_size,
            lr=args.lr,
            device=args.device,
            task_mode=chosen["task_mode"],
            job_id=chosen["job_id"],
            resume=chosen["resume_step"] > 0,
            stop_after_updates=args.stop_after_updates,
            train_shards=None,
            val_shards=None,
        )
        return cmd_train(run_args)
    return 0


def extract_v2_ud_trial_decisions(
    shard_path: str | Path,
    window_s: float = 2.0,
    end_time_ms: float = 3999.0,
    require_feedback: bool = True,
    allowed_trial_indices: set[int] | None = None,
    bandpass_hz: tuple[float, float] = (8.0, 30.0),
) -> dict[str, Any]:
    """Extract one causal step-matched `sosfilt` decision window per eligible UD trial."""
    from scipy.signal import butter, sosfilt, sosfilt_zi

    sh = load_stieger_shard(shard_path)
    srate = int(sh["srate_hz"])
    w_len = round(float(window_s) * srate)
    sos = butter(4, list(bandpass_hz), btype="bandpass", fs=float(srate), output="sos")
    zi_unit = sosfilt_zi(sos)

    eeg = np.asarray(sh["eeg"], dtype=np.float64)
    tms = np.asarray(sh["times_ms"], dtype=np.float64)
    st = np.asarray(sh["state_id"], dtype=np.int8)
    offs = np.asarray(sh["trial_offsets"], dtype=np.int32)
    tasks = np.asarray(sh["tasknumber"], dtype=np.int16)
    targets = np.asarray(sh["targetnumber"], dtype=np.int16)
    artifact = np.asarray(sh["artifact"], dtype=bool)

    xs, ys, trial_ids = [], [], []
    tot_mi, tot_rx, el_mi, el_rx, early_mi, early_rx = 0, 0, 0, 0, 0, 0

    for tr in range(len(offs) - 1):
        if int(tasks[tr]) != 2 or int(targets[tr]) not in (3, 4):
            continue
        tgt = int(targets[tr])
        if allowed_trial_indices is not None and tr not in allowed_trial_indices:
            continue
        if tgt == 3:
            tot_mi += 1
        else:
            tot_rx += 1
        if bool(artifact[tr]):
            continue

        s, e = int(offs[tr]), int(offs[tr + 1])
        tr_t = tms[s:e]
        tr_st = st[s:e]
        hits = np.where(np.isclose(tr_t, end_time_ms, atol=1e-3))[0]
        if len(hits) == 0 or int(hits[0]) - (w_len - 1) < 0:
            if tgt == 3:
                early_mi += 1
            else:
                early_rx += 1
            continue
        i_end = int(hits[0])
        i_start = i_end - (w_len - 1)
        if require_feedback and (int(tr_st[i_start]) not in FEEDBACK_STATES or int(tr_st[i_end]) not in FEEDBACK_STATES):
            if tgt == 3:
                early_mi += 1
            else:
                early_rx += 1
            continue

        sig_tr = eeg[:, s:e]
        zi = np.einsum("sj,c->scj", zi_unit, sig_tr[:, 0])
        sig_bp, _ = sosfilt(sos, sig_tr, axis=-1, zi=zi)
        xs.append(sig_bp[:, i_start : i_end + 1].astype(np.float32))
        ys.append(1 if tgt == 3 else 0)
        trial_ids.append(tr)
        if tgt == 3:
            el_mi += 1
        else:
            el_rx += 1

    n_ch = eeg.shape[0]
    X_out = np.stack(xs, axis=0) if xs else np.empty((0, n_ch, w_len), dtype=np.float32)
    return {
        "session_key": Path(shard_path).stem,
        "subject_id": int(sh["subject_id"]),
        "session_id": int(sh["session_id"]),
        "X": X_out,
        "y": np.asarray(ys, dtype=np.int64),
        "trial_idx": np.asarray(trial_ids, dtype=np.int32),
        "imagery_total": tot_mi,
        "relaxation_total": tot_rx,
        "eligible_imagery": el_mi,
        "eligible_relaxation": el_rx,
        "excluded_early_imagery": early_mi,
        "excluded_early_relaxation": early_rx,
        "session_unique_minutes_approx": round(float(eeg.shape[1]) / (float(srate) * 60.0), 3),
    }


def _fit_classical_riemannian_lda(X_cal: np.ndarray, y_cal: np.ndarray) -> Pipeline:
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace

    clf = Pipeline([
        ("cov", Covariances(estimator="oas")),
        ("ts", TangentSpace(metric="riemann")),
        ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    ])
    clf.fit(X_cal.astype(np.float64) * 1e6, y_cal)
    return clf


def _adapt_and_eval_neural(
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    eval_sessions: list[tuple[np.ndarray, np.ndarray]],
    window_samples: int,
    seed: int,
    device: torch.device,
    adapt_updates: int,
    adapt_batch_size: int,
    adapt_lr: float,
    adapt_wd: float,
    arch: dict[str, Any],
    init_ckpt_path: Path | None = None,
) -> list[float | None]:
    """Fit/adapt EEGNet strictly on X_cal for fixed updates, then score later sessions unchanged."""
    seed_all(seed)
    model = Phase2EEGNet(
        channels=X_cal.shape[1],
        samples=window_samples,
        f1=int(arch["f1"]),
        depth=int(arch["depth"]),
        f2=int(arch["f2"]),
        dropout=float(arch["dropout"]),
        n_classes=2,
    ).to(device)
    if init_ckpt_path is not None:
        ref_dirs = [init_ckpt_path.parent]
        _verify_ckpt_digest(init_ckpt_path, ref_dirs, init_ckpt_path.name)
        ckpt = torch.load(init_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])

    counts = np.maximum(1, np.bincount(y_cal, minlength=2)).astype(np.float64)
    inv_sqrt = 1.0 / np.sqrt(counts)
    weights = torch.tensor(inv_sqrt / inv_sqrt.mean(), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=adapt_lr, weight_decay=adapt_wd)

    rng = np.random.default_rng(seed + 1000)
    model.train()
    n_cal = len(X_cal)
    for _ in range(adapt_updates):
        idx = rng.choice(n_cal, size=min(adapt_batch_size, n_cal), replace=(n_cal < adapt_batch_size))
        xb = torch.from_numpy(X_cal[idx]).to(device)
        yb = torch.from_numpy(y_cal[idx]).to(device)
        opt.zero_grad(set_to_none=True)
        loss = criterion(model(xb), yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        model.constrain_weights()

    model.eval()
    aucs: list[float | None] = []
    with torch.no_grad():
        for X_ev, y_ev in eval_sessions:
            if len(np.unique(y_ev)) < 2:
                aucs.append(None)
                continue
            xb = torch.from_numpy(X_ev).to(device)
            probs = torch.softmax(model(xb), dim=1)[:, 1].cpu().numpy()
            aucs.append(round(float(roc_auc_score(y_ev, probs)), 4))
    return aucs


def compute_scale_decision(
    participant_rows: list[dict[str, Any]],
    candidate_method: str = "pretrained_scale_30pct",
    min_gain: float = 0.02,
    min_pos_count: int = 5,
    expected_n: int = 8,
) -> dict[str, Any]:
    """Apply pre-registered 8-person stronger-baseline + paired-gain rule for 13 -> 44 decision."""
    if len(participant_rows) != expected_n:
        raise ValueError(f"Scale decision requires {expected_n} defined dev participants, got {len(participant_rows)}.")
    for r in participant_rows:
        for m in ("classical_riemannian_lda", "scratch_eegnet", candidate_method):
            if r.get(m) is None or not math.isfinite(float(r[m])):
                raise ValueError(f"Participant S{r['subject_id']} missing finite score for {m}.")

    mean_cls = float(np.mean([r["classical_riemannian_lda"] for r in participant_rows]))
    mean_scr = float(np.mean([r["scratch_eegnet"] for r in participant_rows]))
    stronger = "classical_riemannian_lda" if mean_cls >= mean_scr else "scratch_eegnet"
    stronger_mean = max(mean_cls, mean_scr)
    cand_mean = float(np.mean([r[candidate_method] for r in participant_rows]))
    diffs = {f"S{r['subject_id']}": round(float(r[candidate_method] - r[stronger]), 4) for r in participant_rows}
    n_pos = sum(1 for d in diffs.values() if d > 0.0)
    gain = round(cand_mean - stronger_mean, 4)
    advance = bool((gain >= min_gain) and (n_pos >= min_pos_count))
    return {
        "candidate_method": candidate_method,
        "stronger_baseline": stronger,
        "classical_mean_auc": round(mean_cls, 4),
        "scratch_mean_auc": round(mean_scr, 4),
        "stronger_baseline_mean_auc": round(stronger_mean, 4),
        "candidate_mean_auc": round(cand_mean, 4),
        "mean_auc_gain_vs_stronger_baseline": gain,
        "paired_diffs_vs_stronger_baseline": diffs,
        "n_positive_paired": int(n_pos),
        "n_participants": len(participant_rows),
        "threshold_min_gain": min_gain,
        "threshold_min_positive": min_pos_count,
        "advance_to_scale_100pct_44_subjects": advance,
    }


def cmd_eval_v2(args: argparse.Namespace) -> int:
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    split_cfg = json.loads(Path(args.split_config).read_text(encoding="utf-8"))
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))

    profile = detect_compute_profile(args.device, None, cfg)
    device = profile["device"]
    prep = cfg["preprocessing"]
    pre = cfg["source_pretraining"]
    tgt_cfg = cfg["target_calibration_and_comparison"]
    rule = cfg["aggregation_and_scale_rule"]["advance_13_to_44_rule"]
    seeds = [int(s) for s in pre["seeds"]]
    scales = list(args.scales or cfg["source_pretraining"]["pilot_scales"])
    shard_dir = Path(args.shard_dir)
    ckpt_root = Path(args.ckpt_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_subjects = sorted(int(s) for s in (args.subjects or split_cfg["dev_subjects"]))
    if not args.allow_custom_subjects:
        test_set = set(split_cfg["test_subjects"])
        if set(eval_subjects) & test_set:
            raise PermissionError("Refusing to evaluate reserved test_subjects during development.")
        if set(eval_subjects) != set(split_cfg["dev_subjects"]):
            raise ValueError("Development comparison must include all 8 dev_subjects unless --allow-custom-subjects.")

    ckpt_name = args.ckpt_filename
    ckpts_by_scale: dict[str, dict[int, Path]] = {}
    for sc in scales:
        ckpts_by_scale[sc] = {}
        for sd in seeds:
            jid = f"v2_{sc}_seed{sd}_w{float(prep['primary_window_s']):.1f}s"
            p = ckpt_root / jid / ckpt_name
            if not p.is_file():
                raise FileNotFoundError(f"Missing fixed source checkpoint for {sc} seed {sd}: {p}")
            _verify_ckpt_digest(p, [p.parent], ckpt_name)
            ckpts_by_scale[sc][sd] = p

    sess_by_sub: dict[int, list[dict[str, Any]]] = {}
    for row in manifest["sessions"]:
        sid = int(row["subject_id"])
        if sid in eval_subjects:
            sess_by_sub.setdefault(sid, []).append(row)
    for sid in eval_subjects:
        if sid not in sess_by_sub:
            raise FileNotFoundError(f"No sessions found in manifest for subject S{sid}.")
        sess_by_sub[sid].sort(key=lambda r: int(r["session_id"]))
        for r in sess_by_sub[sid]:
            sp = shard_dir / f"{r['session_key']}.npz"
            if not sp.is_file():
                raise FileNotFoundError(f"Missing evaluation dev shard: {sp}")

    adapt_u = int(args.adapt_updates if args.adapt_updates is not None else tgt_cfg["adapt_updates"])
    adapt_bs = int(tgt_cfg["adapt_batch_size"])
    adapt_lr = float(tgt_cfg["adapt_lr"])
    adapt_wd = float(tgt_cfg["adapt_weight_decay"])

    participant_rows = []
    control_rows = []
    session_audit_rows = []

    for sid in eval_subjects:
        ordered_paths = [shard_dir / f"{r['session_key']}.npz" for r in sess_by_sub[sid]]
        extracted = [extract_v2_ud_trial_decisions(p, window_s=2.0, end_time_ms=3999.0, require_feedback=True) for p in ordered_paths]

        cal_idx = None
        for idx, ext in enumerate(extracted):
            if len(np.unique(ext["y"])) == 2:
                cal_idx = idx
                break
        if cal_idx is None:
            raise ValueError(f"Participant S{sid} has no eligible calibration session with both classes.")

        cal_ext = extracted[cal_idx]
        cal_mat = fit_alignment(cal_ext["X"])
        X_cal_ea = apply_alignment(cal_ext["X"], cal_mat)
        y_cal = cal_ext["y"]

        later_exts = extracted[cal_idx + 1 :]
        if not later_exts:
            raise ValueError(f"Participant S{sid} has no evaluation sessions after calibration {cal_ext['session_key']}.")

        eval_ea_pairs = [(apply_alignment(ext["X"], cal_mat), ext["y"]) for ext in later_exts]

        clf = _fit_classical_riemannian_lda(cal_ext["X"], y_cal)
        cls_sess_aucs: list[float | None] = []
        single_class_sessions = []
        for ext in later_exts:
            if len(np.unique(ext["y"])) < 2:
                cls_sess_aucs.append(None)
                single_class_sessions.append(ext["session_key"])
            else:
                prob = clf.predict_proba(ext["X"].astype(np.float64) * 1e6)[:, 1]
                cls_sess_aucs.append(round(float(roc_auc_score(ext["y"], prob)), 4))
            session_audit_rows.append({
                "subject_id": sid,
                "session_key": ext["session_key"],
                "role": "eval",
                "imagery_total": ext["imagery_total"],
                "relaxation_total": ext["relaxation_total"],
                "eligible_imagery": ext["eligible_imagery"],
                "eligible_relaxation": ext["eligible_relaxation"],
                "excluded_early_imagery": ext["excluded_early_imagery"],
                "excluded_early_relaxation": ext["excluded_early_relaxation"],
                "classical_auc": cls_sess_aucs[-1],
            })

        session_audit_rows.append({
            "subject_id": sid,
            "session_key": cal_ext["session_key"],
            "role": "calibration",
            "imagery_total": cal_ext["imagery_total"],
            "relaxation_total": cal_ext["relaxation_total"],
            "eligible_imagery": cal_ext["eligible_imagery"],
            "eligible_relaxation": cal_ext["eligible_relaxation"],
            "excluded_early_imagery": cal_ext["excluded_early_imagery"],
            "excluded_early_relaxation": cal_ext["excluded_early_relaxation"],
            "classical_auc": None,
        })

        valid_cls = [a for a in cls_sess_aucs if a is not None]
        cls_mean = round(float(np.mean(valid_cls)), 4) if valid_cls else None

        scr_seed_means = []
        for sd in seeds:
            aucs_s = _adapt_and_eval_neural(
                X_cal_ea, y_cal, eval_ea_pairs, round(2.0 * 100), sd, device, adapt_u, adapt_bs, adapt_lr, adapt_wd, pre["architecture"], None
            )
            vals = [a for a in aucs_s if a is not None]
            if vals:
                scr_seed_means.append(float(np.mean(vals)))
        scr_mean = round(float(np.mean(scr_seed_means)), 4) if scr_seed_means else None

        row_p: dict[str, Any] = {
            "subject_id": sid,
            "calibration_session": cal_ext["session_key"],
            "calibration_minutes_approx": cal_ext["session_unique_minutes_approx"],
            "calibration_trials_eligible": int(len(y_cal)),
            "calibration_mi_relax": f"{cal_ext['eligible_imagery']}/{cal_ext['eligible_relaxation']}",
            "n_eval_sessions_total": len(later_exts),
            "n_eval_sessions_scored": len(valid_cls),
            "single_class_or_missing_sessions": single_class_sessions,
            "classical_riemannian_lda": cls_mean,
            "scratch_eegnet": scr_mean,
        }
        for sc in scales:
            pre_seed_means = []
            for sd in seeds:
                aucs_p = _adapt_and_eval_neural(
                    X_cal_ea, y_cal, eval_ea_pairs, round(2.0 * 100), sd, device, adapt_u, adapt_bs, adapt_lr, adapt_wd, pre["architecture"], ckpts_by_scale[sc][sd]
                )
                vals = [a for a in aucs_p if a is not None]
                if vals:
                    pre_seed_means.append(float(np.mean(vals)))
            row_p[f"pretrained_{sc}"] = round(float(np.mean(pre_seed_means)), 4) if pre_seed_means else None
        participant_rows.append(row_p)

        ctrl_entry: dict[str, Any] = {"subject_id": sid}
        eligible_id_sets = [set(ext["trial_idx"].tolist()) for ext in extracted]
        for cname, w_s, t_end_ms, req_fb, use_same_ids in (
            ("sens_2999ms_1s", 1.0, 2999.0, True, False),
            ("precue_m1ms_clean_1s", 1.0, -1.0, False, True),
            ("precue_m1ms_legacy_endpoint_only_2s", 2.0, -1.0, False, True),
            ("visible_cue_p1999ms_2s", 2.0, 1999.0, False, True),
        ):
            c_exts = [
                extract_v2_ud_trial_decisions(
                    p,
                    window_s=w_s,
                    end_time_ms=t_end_ms,
                    require_feedback=req_fb,
                    allowed_trial_indices=(eligible_id_sets[idx] if use_same_ids else None),
                )
                for idx, p in enumerate(ordered_paths)
            ]
            c_cal = c_exts[cal_idx]
            if len(np.unique(c_cal["y"])) < 2:
                ctrl_entry[cname] = None
                continue
            c_clf = _fit_classical_riemannian_lda(c_cal["X"], c_cal["y"])
            c_aucs = []
            for ext in c_exts[cal_idx + 1 :]:
                if len(np.unique(ext["y"])) == 2:
                    prob = c_clf.predict_proba(ext["X"].astype(np.float64) * 1e6)[:, 1]
                    c_aucs.append(float(roc_auc_score(ext["y"], prob)))
            ctrl_entry[cname] = round(float(np.mean(c_aucs)), 4) if c_aucs else None
        control_rows.append(ctrl_entry)

    scale_decision = None
    if f"pretrained_{rule['source_scale_candidate']}" in participant_rows[0]:
        scale_decision = compute_scale_decision(
            participant_rows,
            candidate_method=f"pretrained_{rule['source_scale_candidate']}",
            min_gain=float(rule["min_mean_auc_gain_over_stronger_baseline"]),
            min_pos_count=int(rule["min_positive_paired_participants"]),
            expected_n=len(eval_subjects),
        )

    results_json = {
        "schema_version": "phase2-eval-v2-results",
        "endpoint": cfg["endpoint_name"],
        "scales_evaluated": scales,
        "participants": participant_rows,
        "controls_and_sensitivity_classical": control_rows,
        "session_level_audit": session_audit_rows,
        "scale_decision": scale_decision,
    }
    write_json(out_dir / "eval_v2_results.json", results_json)

    lines = [
        "# Phase 2 v2 Cued Cross-Day UD Evaluation",
        "",
        "| Participant | Calib Sess (MI/Relax) | Eval Sess Scored | Classical LDA | Scratch EEGNet | " + " | ".join(f"Pretrained {s}" for s in scales) + " |",
        "|---|---|---:|---:|---:|" + "|".join("---:" for _ in scales) + "|",
    ]
    for r in participant_rows:
        sc_vals = " | ".join(f"{r[f'pretrained_{sc}']:.4f}" for sc in scales)
        lines.append(
            f"| `S{r['subject_id']}` | `{r['calibration_session']}` ({r['calibration_mi_relax']}) | "
            f"{r['n_eval_sessions_scored']}/{r['n_eval_sessions_total']} | "
            f"{r['classical_riemannian_lda']:.4f} | {r['scratch_eegnet']:.4f} | {sc_vals} |"
        )
    if scale_decision:
        lines.extend([
            "",
            f"- **Stronger baseline:** `{scale_decision['stronger_baseline']}` ({scale_decision['stronger_baseline_mean_auc']:.4f})",
            f"- **Candidate `{scale_decision['candidate_method']}`:** {scale_decision['candidate_mean_auc']:.4f} (gain `{scale_decision['mean_auc_gain_vs_stronger_baseline']:+.4f}`, improved `{scale_decision['n_positive_paired']}/{scale_decision['n_participants']}`)",
            f"- **Decision (`>= +0.02` AND `>= 5/8`):** `{'ADVANCE TO 44 SUBJECTS' if scale_decision['advance_to_scale_100pct_44_subjects'] else 'STOP AT 13 SUBJECTS'}`",
        ])
    (out_dir / "eval_v2_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved v2 evaluation to {out_dir}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 2 Stieger causal ingestion, resumable training, and v2 eval.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Stage verified causal 100 Hz Stieger shards.")
    p_ing.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p_ing.add_argument("--split-config", type=Path, default=DEFAULT_SPLIT_CFG)
    p_ing.add_argument("--shard-dir", type=Path, required=True)
    p_ing.add_argument("--raw-dir", type=Path, default=None)
    p_ing.add_argument("--drive-shard-dir", type=Path, default=None)
    p_ing.add_argument("--scale", choices=["scale_10pct", "scale_30pct", "scale_100pct"], default=None)
    p_ing.add_argument("--include-dev", action="store_true")
    p_ing.add_argument("--sessions", nargs="+", default=None)
    p_ing.add_argument("--max-sessions", type=int, default=None)
    p_ing.add_argument("--keep-mat", action="store_true")
    p_ing.add_argument("--recover-interrupted", action="store_true", help="Quarantine unverified/interrupted shards and restage cleanly.")
    p_ing.set_defaults(func=cmd_ingest)

    p_tr = sub.add_parser("train", help="Run resumable causal EEGNet pretraining.")
    p_tr.add_argument("--config", type=Path, default=DEFAULT_TRAIN_CFG)
    p_tr.add_argument("--split-config", type=Path, default=DEFAULT_SPLIT_CFG)
    p_tr.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p_tr.add_argument("--shard-dir", type=Path, required=True)
    p_tr.add_argument("--work-dir", type=Path, required=True)
    p_tr.add_argument("--drive-dir", type=Path, default=None)
    p_tr.add_argument("--scale", choices=["scale_10pct", "scale_30pct", "scale_100pct"], default=None)
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--window-s", type=float, default=None)
    p_tr.add_argument("--max-updates", type=int, default=None)
    p_tr.add_argument("--checkpoint-every", type=int, default=None)
    p_tr.add_argument("--eval-every", type=int, default=None)
    p_tr.add_argument("--batch-size", type=int, default=None)
    p_tr.add_argument("--effective-batch-size", type=int, default=None)
    p_tr.add_argument("--lr", type=float, default=None)
    p_tr.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p_tr.add_argument("--task-mode", choices=["auto", "v1_3class", "v2_binary_ud"], default="auto")
    p_tr.add_argument("--job-id", type=str, default=None)
    p_tr.add_argument("--resume", action="store_true")
    p_tr.add_argument("--stop-after-updates", type=int, default=None)
    p_tr.add_argument("--train-shards", nargs="+", default=None)
    p_tr.add_argument("--val-shards", nargs="+", default=None)
    p_tr.set_defaults(func=cmd_train)

    for cmd_name in ("status", "next-job"):
        p_nx = sub.add_parser(cmd_name, help="Inspect or launch next incomplete Phase 2 job.")
        p_nx.add_argument("--config", type=Path, default=DEFAULT_TRAIN_CFG)
        p_nx.add_argument("--split-config", type=Path, default=DEFAULT_SPLIT_CFG)
        p_nx.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
        p_nx.add_argument("--shard-dir", type=Path, default=Path("outputs/phase2_stieger_cache/shards"))
        p_nx.add_argument("--work-dir", type=Path, default=Path("outputs/phase2_work"))
        p_nx.add_argument("--drive-dir", type=Path, default=None)
        p_nx.add_argument("--scale", choices=["scale_10pct", "scale_30pct", "scale_100pct"], default=None)
        p_nx.add_argument("--checkpoint-every", type=int, default=None)
        p_nx.add_argument("--eval-every", type=int, default=None)
        p_nx.add_argument("--batch-size", type=int, default=None)
        p_nx.add_argument("--effective-batch-size", type=int, default=None)
        p_nx.add_argument("--lr", type=float, default=None)
        p_nx.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        p_nx.add_argument("--stop-after-updates", type=int, default=None)
        p_nx.add_argument("--execute", action="store_true")
        p_nx.set_defaults(func=cmd_next_job)

    p_ev = sub.add_parser("eval-v2", help="Run v2 cued cross-day UD comparison across participants.")
    p_ev.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "phase2_training_v2.json")
    p_ev.add_argument("--split-config", type=Path, default=DEFAULT_SPLIT_CFG)
    p_ev.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p_ev.add_argument("--shard-dir", type=Path, required=True)
    p_ev.add_argument("--ckpt-root", type=Path, required=True)
    p_ev.add_argument("--out-dir", type=Path, required=True)
    p_ev.add_argument("--scales", nargs="+", default=None)
    p_ev.add_argument("--ckpt-filename", type=str, default="ckpt_final.pt")
    p_ev.add_argument("--adapt-updates", type=int, default=None)
    p_ev.add_argument("--subjects", nargs="+", type=int, default=None)
    p_ev.add_argument("--allow-custom-subjects", action="store_true")
    p_ev.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p_ev.set_defaults(func=cmd_eval_v2)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
