"""Local NVMe + RTX 5060 end-to-end runner for Task 006B v2 (single-copy shard storage).

Reuses the exact verified functions and RECIPES of outputs/agent_bridge/RUN_006B_V2_COLAB.py
without duplicating the 500 shards (7.57 GiB) across two directories on C:.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import uuid

REPO = Path(__file__).resolve().parents[1]
BRIDGE = REPO / "outputs" / "agent_bridge"


def load_v2_module():
    runner_p = BRIDGE / "RUN_006B_V2_COLAB.py"
    spec = importlib.util.spec_from_file_location("run_006b_v2", runner_p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Task 006B v2 end-to-end on local RTX 5060 + NVMe.")
    parser.add_argument(
        "--nvme-root",
        type=Path,
        default=Path(r"C:\Users\mario\.gemini\antigravity\scratch\fri_006b_nvme\FRI_BCI"),
        help="Single-copy NVMe root holding shards_100hz_9ch and phase2_capacity_budget_006B_v2.",
    )
    parser.add_argument("--batch-size", type=int, default=256, help="Micro-batch size on 8 GiB RTX 5060 (effective batch stays 256).")
    args = parser.parse_args(argv)

    import psutil
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in current Python environment.")

    v2 = load_v2_module()
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    os.chdir(REPO)
    from eeg_decoder import phase2_train as pt

    # Verify extracted v2 bundle files match local repo files recorded in 006B_v2_source_manifest.json
    manifest_doc = json.loads((BRIDGE / "006B_v2_source_manifest.json").read_text(encoding="utf-8"))
    for rel, want_sha in manifest_doc["files"].items():
        raw = (REPO / rel).read_bytes()
        if rel.endswith(".py"):
            raw = raw.replace(b"\r\n", b"\n")
        got_sha = hashlib.sha256(raw).hexdigest()
        if got_sha != want_sha:
            raise RuntimeError(f"Local source file {rel} differs from verified 006B v2 manifest ({got_sha} != {want_sha})")

    gpu_name = torch.cuda.get_device_name(0)
    print(f"Verified 006B v2 source tree ({len(manifest_doc['files'])} files) | GPU: {gpu_name} (bf16={torch.cuda.is_bf16_supported()})", flush=True)

    drivebase = Path(args.nvme_root).resolve()
    shared = drivebase / "phase2_stieger_scaling" / "shards_100hz_9ch"
    oldwork = drivebase / "phase2_v2_cued_ud"
    root = drivebase / "phase2_capacity_budget_006B_v2"
    raw = drivebase / "_raw_tmp"
    work_base = drivebase / "_work_tmp"
    for p in (root, shared, raw, work_base):
        p.mkdir(parents=True, exist_ok=True)

    basepath = REPO / "configs/phase2_training_v2.json"
    splitpath = REPO / "configs/phase2_stieger_split.json"
    manpath = REPO / "results/phase2_stieger_audit_2026-11-19/stieger_figshare_manifest.json"
    recipe_man_path = REPO / "configs/phase2_006b_recipes/recipe_manifest.json"
    base, split, manifest = (json.loads(p.read_text(encoding="utf-8")) for p in (basepath, splitpath, manpath))

    source = set(int(x) for x in split["source_scales"]["scale_100pct"])
    pilot_30 = set(int(x) for x in split["source_scales"][v2.PILOT_SCALE])
    dev = set(int(x) for x in split["dev_subjects"])
    reserved = set(int(x) for x in split["test_subjects"])
    rows = sorted([r for r in manifest["sessions"] if int(r["subject_id"]) in (source | dev)], key=lambda r: r["session_key"])
    expected = {r["session_key"]: r for r in rows}
    immutable_pilot_keys = {r["session_key"] for r in rows if int(r["subject_id"]) in (pilot_30 | dev)}

    shutil.copy2(BRIDGE / "RUN_006B_V2_COLAB.py", root / "launcher_colab_v2.py")
    shutil.copy2(Path(__file__).resolve(), root / "launcher_local_rtx5060.py")
    shutil.copy2(recipe_man_path, root / "recipe_manifest.json")

    v2.save_json(
        root / "campaign_spec.json",
        {
            "campaign_version": v2.CAMPAIGN_VERSION,
            "base_revision": v2.BASE_PIN,
            "source_manifest_sha256": v2.SOURCE_MANIFEST_SHA,
            "recipes": [(n, f1, f2, stp) for n, f1, f2, stp, _ in v2.RECIPES],
            "seeds": [0, 1, 2],
            "source_subjects": sorted(source),
            "dev_subjects": sorted(dev),
            "reserved_subjects": sorted(reserved),
            "base_config_sha256": v2.sha(basepath),
            "recipe_manifest_sha256": v2.sha(recipe_man_path),
            "split_sha256": v2.sha(splitpath),
            "manifest_sha256": v2.sha(manpath),
        },
        immutable=True,
    )

    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + uuid.uuid4().hex[:6]
    subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        stdout=(root / f"environment_{stamp}.txt").open("w", encoding="utf-8"),
        check=True,
    )

    # Single-copy in-place NVMe staging (shared == local_shards -> 7.57 GiB total instead of 15.14 GiB)
    pilot_ckpts = {s: oldwork / f"v2_{v2.PILOT_SCALE}_seed{s}_w2.0s" / "ckpt_final.pt" for s in (0, 1, 2)}
    md5_lookup = lambda r: r.get("computed_md5") or pt.SUPPLIED_MD5_BY_FILE_ID.get(r.get("file_id"))

    def _ingest_one_in_place(session_key: str) -> None:
        ing_args = pt.build_parser().parse_args([
            "ingest",
            "--sessions", session_key,
            "--shard-dir", str(shared),
            "--raw-dir", str(raw),
            "--recover-interrupted",
        ])
        last_err = None
        for attempt in range(1, 6):
            try:
                pt.cmd_ingest(ing_args)
                return
            except Exception as exc:
                last_err = exc
                print(f"Transient ingest error on {session_key} (attempt {attempt}/5): {exc}", flush=True)
                for p in raw.glob("*"):
                    if p.is_file():
                        p.unlink(missing_ok=True)
                time.sleep(5 * attempt)
        assert last_err is not None
        raise last_err

    def _noop_same_path_copy(src: str | Path, dst: str | Path) -> str:
        if Path(src).resolve() == Path(dst).resolve():
            return v2.sha(src)
        return pt.copy_with_sha256_verify(src, dst)

    hashes, statuses = v2.reconcile_and_stage_shards(
        rows=rows,
        shared=shared,
        local_shards=shared,
        raw_dir=raw,
        root=root,
        channels=base["preprocessing"]["channels"],
        reserved=reserved,
        immutable_pilot_keys=immutable_pilot_keys,
        restore_table=v2.RESTORE_TABLE,
        pilot_ckpt_paths=pilot_ckpts,
        ckpt_loader=lambda p: torch.load(p, map_location="cpu", weights_only=False),
        md5_lookup=md5_lookup,
        ingest_one_fn=_ingest_one_in_place,
        copy_verify_fn=_noop_same_path_copy,
        min_free_headroom_bytes=int(1.25 * 2**30),
        stamp=stamp,
        log=lambda msg: print(msg, flush=True),
    )

    train_manifest = [{"session_key": k, "sha256": hashes[k]} for k in sorted(hashes) if int(expected[k]["subject_id"]) in source]
    val_manifest = [{"session_key": k, "sha256": hashes[k]} for k in sorted(hashes) if int(expected[k]["subject_id"]) in dev]
    if len(train_manifest) != v2.EXPECTED_SOURCE_ROWS or len(val_manifest) != v2.EXPECTED_DEV_ROWS:
        raise RuntimeError("Prepared shard manifests do not match 416 source + 84 dev sessions.")
    v2.save_json(root / "input_shards.json", {"train": train_manifest, "dev": val_manifest}, immutable=True)
    print("ALL 500/500 SHARDS VERIFIED IN PLACE ON NVMe.", flush=True)

    available_gib = psutil.virtual_memory().available / 2**30
    print(f"Host RAM available before trainer load: {available_gib:.1f} GiB", flush=True)
    preflight = v2.run_gpu_preflight(work_base, "cuda")
    v2.save_json(root / "gpu_preflight_receipt.json", {"gpu": gpu_name, "checks": preflight})
    print("GPU preflight PASS:", json.dumps(preflight), flush=True)

    progress_file = root / "campaign_progress.json"
    results = json.loads(progress_file.read_text(encoding="utf-8")) if progress_file.is_file() else {}
    recipe_eval_dirs: dict[str, Path] = {}
    recipe_ckpt_dirs: dict[str, Path] = {}

    for name, f1, f2, steps, cfg_rel in v2.RECIPES:
        cfgpath = REPO / cfg_rel
        cfg = json.loads(cfgpath.read_text(encoding="utf-8"))
        rr = root / name
        rr.mkdir(parents=True, exist_ok=True)
        v2.save_json(rr / "config_frozen.json", cfg, immutable=True)

        work = work_base / name
        drivework = rr / "checkpoints"
        drivework.mkdir(parents=True, exist_ok=True)
        recipe_ckpt_dirs[name] = drivework

        profile = pt.detect_compute_profile("cuda", args.batch_size, cfg)
        for seed in (0, 1, 2):
            job = f"v2_scale_100pct_seed{seed}_w2.0s"
            dj, lj = drivework / job, work / job
            contract = {
                "config_sha256": v2.canonical_hash(cfg),
                "split_sha256": v2.canonical_hash(split),
                "manifest_sha256": v2.sha(manpath),
                "train_shards_manifest": train_manifest,
                "val_shards_manifest": val_manifest,
                "seed": seed,
                "task_mode": "v2_binary_ud",
                "window_samples": 200,
                "effective_batch_size": 256,
                "amp_mode": profile["amp_mode"],
                "optimizer_schedule": {
                    "lr": cfg["source_pretraining"]["lr"],
                    "weight_decay": cfg["source_pretraining"]["weight_decay"],
                    "max_updates": steps,
                    "scheduler": "CosineAnnealingLR",
                },
            }

            def _check_completed_dir(cand_dir: Path) -> bool:
                p = cand_dir / "ckpt_final.pt"
                js = cand_dir / "job_state.json"
                if not p.is_file() or not js.is_file():
                    return False
                pt._verify_ckpt_digest(p, [cand_dir], p.name)
                ck = torch.load(p, map_location="cpu", weights_only=False)
                pt._assert_resume_contract(ck, contract)
                st = json.loads(js.read_text(encoding="utf-8"))
                if int(ck.get("step", -1)) != steps or int(st.get("step", -1)) != steps or st.get("status") != "completed":
                    raise RuntimeError(f"Incomplete final checkpoint state in {cand_dir}")
                return True

            if _check_completed_dir(dj):
                print(f"SKIP VERIFIED COMPLETED JOB: {name} seed {seed}", flush=True)
                continue

            v2.cleanup_partials(dj, lj)
            latest = lj / "ckpt_latest.pt" if (lj / "ckpt_latest.pt").is_file() else (dj / "ckpt_latest.pt")
            resume = latest.is_file()
            if resume:
                pt._verify_ckpt_digest(latest, [latest.parent], latest.name)
                ck = torch.load(latest, map_location="cpu", weights_only=False)
                pt._assert_resume_contract(ck, contract)
                del ck
            else:
                for orphan_dir in (lj, dj):
                    if (orphan_dir / "job_state.json").is_file() and not (orphan_dir / "ckpt_latest.pt").is_file():
                        st_orph = json.loads((orphan_dir / "job_state.json").read_text(encoding="utf-8"))
                        if int(st_orph.get("step", 0)) == 0:
                            (orphan_dir / "job_state.json").unlink()
                        else:
                            raise RuntimeError(f"Non-zero job_state without recoverable ckpt_latest.pt: {orphan_dir}")

            cmd = [
                sys.executable, "-u", "-m", "eeg_decoder.phase2_train", "train",
                "--config", str(cfgpath),
                "--scale", "scale_100pct",
                "--seed", str(seed),
                "--shard-dir", str(shared),
                "--work-dir", str(work),
                "--drive-dir", str(drivework),
                "--batch-size", str(args.batch_size),
                "--device", "cuda",
            ]
            if resume:
                cmd.append("--resume")
            v2.run_logged(cmd, rr / "training.log")
            if not _check_completed_dir(dj):
                raise RuntimeError(f"Training exited before verified completion for {name} seed {seed}; rerun to resume.")
            # Free local scratch duplicate of completed job once verified in drivework
            if lj.is_dir():
                shutil.rmtree(lj, ignore_errors=True)

        signature = {
            "config_sha256": v2.canonical_hash(cfg),
            "input_shards_sha256": v2.canonical_hash(hashes),
            "base_revision": v2.BASE_PIN,
            "campaign_version": v2.CAMPAIGN_VERSION,
            "ckpts": {str(s): v2.sha(drivework / f"v2_scale_100pct_seed{s}_w2.0s/ckpt_final.pt") for s in (0, 1, 2)},
        }
        pointer = rr / "evaluation_complete_pointer.json"
        out = Path(json.loads(pointer.read_text(encoding="utf-8"))["path"]) if pointer.is_file() else (rr / f"evaluation_{stamp}")
        if not v2.verify_eval_receipt(out, signature):
            out = rr / ("evaluation_" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + uuid.uuid4().hex[:6])
            v2.run_logged(
                [
                    sys.executable, "-u", "-m", "eeg_decoder.phase2_eval_records",
                    "--config", str(cfgpath),
                    "--shard-dir", str(shared),
                    "--ckpt-root", str(drivework),
                    "--out-dir", str(out),
                    "--scales", "scale_100pct",
                    "--device", "cuda",
                    "--export-detailed",
                    "--include-common-id-1s",
                    "--include-visible-cue-neural",
                ],
                rr / "evaluation.log",
            )
            em = json.loads((out / "detailed_eval_manifest.json").read_text(encoding="utf-8"))
            for fname, digest in em["output_artifacts_sha256"].items():
                if v2.sha(out / fname) != digest:
                    raise RuntimeError(f"Evaluation artifact digest mismatch on {name}: {fname}")
            artifacts = dict(em["output_artifacts_sha256"])
            artifacts["detailed_eval_manifest.json"] = v2.sha(out / "detailed_eval_manifest.json")
            v2.save_json(out / "LAUNCHER_COMPLETE.json", {"signature": signature, "outputs": artifacts})
            v2.save_json(pointer, {"path": str(out)})

        recipe_eval_dirs[name] = out
        evaluated = json.loads((out / "eval_v2_results.json").read_text(encoding="utf-8"))
        compact = {}
        for method in ("classical_riemannian_lda", "scratch_eegnet", "pretrained_scale_100pct"):
            vals = [r.get(method) for r in evaluated["participants"]]
            compact[method] = {
                "mean_participant_auc": round(sum(vals) / len(vals), 4) if vals and all(v is not None for v in vals) else None,
                "defined_participants": sum(v is not None for v in vals),
            }
        results[name] = {
            "steps_per_seed": steps,
            "f1": f1,
            "f2": f2,
            "checkpoints": str(drivework),
            "evaluation": str(out),
            "rounded_primary_summary": compact,
        }
        v2.save_json(progress_file, results)
        print(f"RECIPE COMPLETE: {name} ->", json.dumps(compact), flush=True)

    comp_json, comp_md = v2.build_comparison_report(recipe_eval_dirs, recipe_ckpt_dirs)
    v2.save_json(root / "comparison_summary.json", comp_json)
    (root / "comparison_summary.md").write_text(comp_md, encoding="utf-8")
    print("\n" + comp_md, flush=True)
    print("CAMPAIGN 006B COMPLETE ->", root / "comparison_summary.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
