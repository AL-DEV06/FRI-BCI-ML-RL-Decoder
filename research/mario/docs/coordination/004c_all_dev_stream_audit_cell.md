# User-Run CPU Colab Cell: 84-Session Development Stream-Validity Audit (Task 004c)

> **Execution prerequisite:** Do **not** run this cell until Task 004b is reviewed, committed, and pushed to `origin/codex/robot-learning-design`, and you paste that exact 40-character commit SHA into `PINNED_COMMIT`. Floating branch checkouts and placeholder pins are blocked by preflight.

## 1. Scope & Guardrails
- **CPU-only read-only audit:** Runs on standard Colab CPU runtime (`CUDA_VISIBLE_DEVICES=""`); requires no GPU, model fitting, raw `.mat` downloads, raw reconstruction, or reserved-cohort access.
- **Exact 84-session manifest verification:** Derives the exact `84` expected development session keys (`dev_subjects = [1, 2, 10, 11, 17, 22, 46, 53]`) from the hash-pinned `configs/phase2_stieger_split.json` and `results/phase2_stieger_audit_2026-11-19/stieger_figshare_manifest.json`. Never globs arbitrary `.npz` files, never touches `test_subjects = [5, 6, 15, 18, 20, 27, 28, 34, 50, 54]`, and validates filename plus internal scalar metadata before reading signal arrays.
- **Interrupt-safe & fail-closed:** Audits one shard at a time (`per_session_progress.jsonl` flushed after every shard). If any of the `84` development shards is missing or execution is interrupted, partial CSV/JSON/Markdown/SHA256 diagnostics are preserved on Drive with `cohort_verdict = "incomplete_dev_cohort_coverage_fail"` or `"interrupted_partial_not_cohort_pass"` and a non-zero exit code—never labeled a cohort pass.
- **Interpretation boundary:** Even `84/84` completion establishes **within-run stream reconstruction feasibility under the stated engineering assumptions**, not a validated asynchronous EEG controller.

## 2. Self-Contained Colab Cell (CPU Runtime)

1. Run once with `RUN_ALL_DEV_AUDIT = False` (after filling `PINNED_COMMIT`) to verify repository checkout, file hashes, Drive mount, all `84` expected development shard paths, and clean output directory.
2. Set `RUN_ALL_DEV_AUDIT = True` and re-run to execute the `84`-session CPU audit.

```python
# Task 004c: Pinned 84-Session Development Stream-Validity CPU Audit (Read-Only)
from pathlib import Path
import hashlib, json, os, re, shutil, subprocess, sys, tempfile
from google.colab import drive

RUN_ALL_DEV_AUDIT = False  # Flip to True ONLY after preflight succeeds
PINNED_COMMIT = ""         # REQUIRED: exact 40-hex commit SHA pushed to origin after Task 004b review

if not re.fullmatch(r"[0-9a-f]{40}", PINNED_COMMIT.strip()):
    raise RuntimeError(
        "Refusing to execute: set PINNED_COMMIT to the exact reviewed 40-character commit SHA "
        "pushed to origin/codex/robot-learning-design (floating branch checkouts are forbidden)."
    )
PINNED_COMMIT = PINNED_COMMIT.strip()

REPO = Path("/content/FRI-BCI-StreamAudit")
URL = "https://github.com/Mohnclizzy/FRI-BCI-ML-RL-Decoder-Personal.git"
BRANCH = "codex/robot-learning-design"

if not REPO.exists():
    subprocess.run(["git", "clone", "--no-checkout", URL, str(REPO)], check=True)
subprocess.run(["git", "-C", str(REPO), "fetch", "origin", BRANCH], check=True)

# Verify PINNED_COMMIT exists on remote branch history and checkout detached
remote_contains = subprocess.check_output(
    ["git", "-C", str(REPO), "branch", "-r", "--contains", PINNED_COMMIT], text=True
)
if f"origin/{BRANCH}" not in remote_contains:
    raise RuntimeError(f"Commit {PINNED_COMMIT} is not reachable on origin/{BRANCH}; push reviewed commit first.")

subprocess.run(["git", "-C", str(REPO), "checkout", "--detach", PINNED_COMMIT], check=True)
os.chdir(REPO)

head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
assert head == PINNED_COMMIT, f"HEAD mismatch: got {head}, expected {PINNED_COMMIT}"
assert dirty == "", f"Checkout must be clean, found dirty state:\n{dirty}"

EXPECTED_NORM_LF_SHA256 = {
    "eeg_decoder/stieger.py": "874c7f90d119badf9a35e44421ca0b69112578e574381652d65705d6a334fce9",
    "analysis/audit_stieger_stream_validity.py": "e57331072cf729dc04193c5f1d7860ed80dd524239c4efda27dc5b906fda88a0",
    "configs/phase2_stieger_split.json": "8b4012a361e847e574bc8912a36620d167daf292092b67a196055cfd7fb9eead",
    "results/phase2_stieger_audit_2026-11-19/stieger_figshare_manifest.json": "c4b64225fc98ebbf9cecd4b76f4bf19a1b0a72818d90efcf8e9b09ce667e8dd7",
}
for rel_path, want_sha in EXPECTED_NORM_LF_SHA256.items():
    norm_bytes = Path(rel_path).read_bytes().replace(b"\r\n", b"\n")
    got_sha = hashlib.sha256(norm_bytes).hexdigest()
    assert got_sha == want_sha, f"Normalized SHA-256 mismatch on {rel_path}: {got_sha} != {want_sha}"
print(f"Preflight 1/3 PASS: Clean detached HEAD {head[:12]} and all code/config/manifest hashes verified.")

MOUNT = "/content/fri_drive"
if not os.path.ismount(MOUNT):
    drive.mount(MOUNT)

DRIVE_SHARDS = Path(MOUNT) / "MyDrive/FRI_BCI/phase2_stieger_scaling/shards_100hz_9ch"
RAW_EMPTY_GUARD = Path("/content/empty_no_raw_mat")  # Ensures no accidental raw directory scan
NEW_OUT_DIR = Path(MOUNT) / "MyDrive/FRI_BCI/phase2_stieger_scaling/stream_validity_audit_004c_84dev"

assert DRIVE_SHARDS.is_dir(), f"Missing Drive shard directory: {DRIVE_SHARDS}"
if NEW_OUT_DIR.exists() and any(NEW_OUT_DIR.iterdir()):
    raise FileExistsError(f"Refusing to overwrite existing output directory: {NEW_OUT_DIR}")

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from analysis.audit_stieger_stream_validity import load_and_verify_manifest_dev_set

split_cfg = json.loads(Path("configs/phase2_stieger_split.json").read_text(encoding="utf-8"))
_, expected_dev_keys, _ = load_and_verify_manifest_dev_set(
    Path("results/phase2_stieger_audit_2026-11-19/stieger_figshare_manifest.json"),
    split_cfg,
    allow_synthetic_no_manifest=False,
)
assert len(expected_dev_keys) == 84, f"Expected 84 dev keys, got {len(expected_dev_keys)}"

# Explicit key lookup only (no globbing or touching reserved shards)
present_dev = [k for k in expected_dev_keys if (DRIVE_SHARDS / f"{k}.npz").is_file()]
missing_dev = [k for k in expected_dev_keys if not (DRIVE_SHARDS / f"{k}.npz").is_file()]
print(f"Preflight 2/3: Expected dev shards present on Drive = {len(present_dev)}/84; missing = {len(missing_dev)}")
if missing_dev:
    print("WARNING — Missing expected dev shards (audit will record incomplete fail):", missing_dev)
print("Preflight 3/3 PASS: New output target clean ->", NEW_OUT_DIR)

if RUN_ALL_DEV_AUDIT:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "numpy", "scipy", "scikit-learn"], check=True)
    RAW_EMPTY_GUARD.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    tmp_log = Path(tempfile.mktemp(prefix="audit_004c_", suffix=".log"))
    cmd = [
        sys.executable, "-u", "-m", "analysis.audit_stieger_stream_validity",
        "--shard-dir", str(DRIVE_SHARDS),
        "--raw-dir", str(RAW_EMPTY_GUARD),
        "--out-dir", str(NEW_OUT_DIR),
        "--split-config", "configs/phase2_stieger_split.json",
        "--manifest", "results/phase2_stieger_audit_2026-11-19/stieger_figshare_manifest.json",
        "--require-full-dev-cohort",
        "--fail-if-out-exists",
    ]
    rc = 1
    try:
        with tmp_log.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
            for line in proc.stdout:
                sys.stdout.write(line)
                lf.write(line)
            rc = proc.wait()
    finally:
        if NEW_OUT_DIR.is_dir() and tmp_log.is_file():
            shutil.copy2(tmp_log, NEW_OUT_DIR / "audit_execution.log")

    summary_path = NEW_OUT_DIR / "audit_summary.json"
    sums_path = NEW_OUT_DIR / "SHA256SUMS.json"
    if summary_path.is_file():
        rep = json.loads(summary_path.read_text(encoding="utf-8"))
        cov = rep["coverage"]
        pooled_status = {}
        pooled_causes = {}
        for s in rep["sessions"]:
            for k, v in s["boundary_status_counts"].items():
                pooled_status[k] = pooled_status.get(k, 0) + v
            cs = s["cause_attribution_status"]
            pooled_causes[cs] = pooled_causes.get(cs, 0) + 1
        print("\n=== Compact 84-Session Audit Status ===")
        print(f"Exit code: {rc} | Cohort verdict: {rep['cohort_verdict']}")
        print(f"Unique dev coverage: {cov['n_audited_unique_sessions']}/{cov['n_expected_dev_cohort_sessions']} "
              f"(full_complete={cov['is_full_dev_cohort_complete']}, missing={cov['missing_from_dev_cohort']})")
        print("Pooled boundary classifications:", json.dumps(pooled_status, indent=2))
        print("Raw cause attribution statuses:", json.dumps(pooled_causes, indent=2))
        print("Per-participant UD exclusions & usable seconds:")
        for p in cov["per_participant_coverage"]:
            print(f"  S{p['subject_id']:02d}: sess={p['audited_sessions']}/{p['expected_dev_sessions']} "
                  f"(feas={p['feasible_sessions']}, recon={p['requires_reconstruction_sessions']}), "
                  f"UD_art_trials={p['ud_trials_artifact']}, UD_<3999ms={p['ud_trials_ended_before_3999ms_non_artifact']}, "
                  f"warmup_lost_s={p['ud_warmup_lost_s']}, usable_MI/Relax/Idle_s="
                  f"{p['ud_usable_feedback_mi_s']}/{p['ud_usable_feedback_relax_s']}/{p['ud_usable_intertrial_idle_s']}")
    if sums_path.is_file():
        print("SHA256SUMS manifest saved at:", sums_path)
    if rc != 0:
        raise SystemExit(f"Audit did NOT achieve full 84-session completion (exit code {rc}); partial diagnostics preserved at {NEW_OUT_DIR}.")
else:
    print("Dry-run preflight complete (RUN_ALL_DEV_AUDIT=False). Flip to True to run CPU audit.")
```
