"""Original publisher subset download and EEG-only, phase-audited wrist reader.

MOABB is unavailable in the project EEG environment. Use the same original
Figshare EDFs referenced by its PerezBlanco2026 loader; NEMAR metadata is a
secondary cross-check, not the source of participant handedness.
"""

import csv
import hashlib
import json
from pathlib import Path
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor

import mne
import numpy as np
import requests


EEG = ["C3", "C1", "Cz", "C2", "C4", "CP3", "CPz", "CP4"]
EMG = ["M1L", "M1R", "M2L", "M2R", "M3L", "M3R", "M4L", "M4R"]
TASK = "wrist_four_direction_execution"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def checksum(path, algorithm="sha256"):
    result = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(part)
    return result.hexdigest()


def download(entry, path):
    path = Path(path)
    if not path.exists():
        response = requests.get(entry["download_url"], timeout=120)
        response.raise_for_status()
        partial = path.with_suffix(path.suffix + ".part")
        partial.write_bytes(response.content)
        if partial.stat().st_size != entry["size"] or checksum(partial, "md5") != entry["computed_md5"]:
            raise ValueError(f"Publisher checksum mismatch: {path.name}")
        partial.replace(path)
    if path.stat().st_size != entry["size"] or checksum(path, "md5") != entry["computed_md5"]:
        raise ValueError(f"Existing file fails publisher checksum: {path.name}")


def select_cohort(metadata_path):
    with Path(metadata_path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    right = sorted([row for row in rows if row.get("handedness", "").lower() == "r"],
                   key=lambda row: int(row["participant_id"].split("-")[-1]))
    if len(right) < 5:
        raise ValueError("Cannot verify five right-handed participants from original metadata.")
    return right[:5]


def prepare_download(config):
    root = Path(config["data_dir"])
    root.mkdir(parents=True, exist_ok=True)
    article = root / "figshare_article.json"
    if not article.exists():
        response = requests.get("https://api.figshare.com/v2/articles/29666735", timeout=45)
        response.raise_for_status()
        write_json(article, response.json())
    files = {f["name"]: f for f in read_json(article)["files"]}
    for name in ["participants.tsv", "participants.json", "task-WristPointingTask_eeg.json", "task-WristPointingTask_events.json"]:
        download(files[name], root / ("original_" + name))
    selected = select_cohort(root / "original_participants.tsv")
    subjects = [int(row["participant_id"].split("-")[-1]) for row in selected]
    if subjects != config["subjects"]:
        raise ValueError(f"Metadata cohort changed: {subjects}")

    def subject_download(subject):
        entry = files[f"sub-{subject:02d}.zip"]
        path = root / entry["name"]
        download(entry, path)
        selected_files = []
        with zipfile.ZipFile(path) as archive:
            edfs = sorted(n for n in archive.namelist() if n.endswith("_eeg.edf"))
            if len(edfs) < 8:
                raise ValueError(f"Fewer than eight task EDFs: {path.name}")
            # Use the first eight numerically sorted recorded task runs; the
            # publisher filenames contain gaps. Save the physical/logical map.
            for logical, member in enumerate(edfs[:8], 1):
                destination = root / "original" / member
                resolved = destination.resolve()
                if not resolved.is_relative_to((root / "original").resolve()):
                    raise ValueError("Unsafe archive member path.")
                content = archive.read(member)
                expected = hashlib.sha256(content).hexdigest()
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    if checksum(destination) != expected:
                        raise ValueError("Extracted EDF differs from verified archive.")
                else:
                    destination.write_bytes(content)
                selected_files.append({"subject": subject, "logical_run": logical, "source_member": member,
                                       "path": destination.as_posix(), "sha256": expected})
        print(f"Verified and extracted eight runs for S{subject:02d}; extra files not opened.", flush=True)
        return {"subject": subject, "archive": entry["name"], "publisher_md5": entry["computed_md5"],
                "archive_sha256": checksum(path), "files": selected_files, "unused_edfs": edfs[8:]}
    with ThreadPoolExecutor(max_workers=3) as executor:
        downloaded = list(executor.map(subject_download, subjects))
    manifest = {"cohort": selected, "downloaded_subjects": subjects, "untouched_confirmation_subjects": [s for s in range(1, 46) if s not in subjects],
                "source": "Original Figshare article 29666735 (same EDF source as MOABB PerezBlanco2026)",
                "moabb_available": False, "return_all_modalities": False,
                "metadata_sha256": checksum(root / "original_participants.tsv"), "subjects": downloaded,
                "license": "CC-BY-4.0 per original Figshare; original BIDS description says PD"}
    write_json(root / "verified_manifest.json", manifest)
    return manifest


def edges(samples):
    return np.flatnonzero(np.diff((samples > .5).astype(int), prepend=0) == 1)


def phase_windows(states, fs, n_samples, subject, run):
    """Use measured state edges, never nominal TSV times or learned boundaries."""
    onset = edges(states["movement"])
    all_targets, fixation, returns = edges(states["preview"]), edges(states["fixation"]), edges(states["return"])
    records = []
    if len(onset) != 40:
        raise ValueError(f"Expected 40 movement events, got {len(onset)}: S{subject} R{run}")
    for ordinal, start in enumerate(onset):
        target = int(round(states["target"][start]))
        if target not in [1, 2, 3, 4]:
            raise ValueError("Invalid CurrentTarget code.")
        preview_candidates = all_targets[all_targets < start]
        fixation_candidates = fixation[fixation < start]
        end_candidates = returns[returns > start]
        if not len(preview_candidates) or not len(fixation_candidates) or not len(end_candidates):
            raise ValueError("Missing phase edge.")
        preview, trial_start, end = int(preview_candidates[-1]), int(fixation_candidates[-1]), int(end_candidates[0])
        prior_end = int(returns[returns < start][-1]) if np.any(returns < start) else -1
        rest = (max(preview, int(start) - round(2 * fs)), int(start))
        parent = (int(start) + round(.5 * fs), min(int(start) + round(2.5 * fs), end))
        mrcp = (int(start), int(start) + round(2 * fs))
        if (not trial_start < preview <= rest[0] < rest[1] == start < end <= n_samples
                or not (2.9 < (preview - trial_start)/fs < 3.1 and 1.9 < (start-preview)/fs < 2.1 and 2.4 < (end-start)/fs < 2.6)
                or trial_start <= prior_end or mrcp[1] > end or parent[0] >= parent[1]):
            raise ValueError("Phase timing or REST/movement boundary audit failed.")
        common = {"task": TASK, "subject": subject, "run": run, "trial_ordinal": ordinal,
                  "movement_onset_sample": int(start), "fixation_sample": trial_start, "preview_sample": preview,
                  "return_sample": end, "original_target_code": target}
        for label, bounds_parent, bounds_mrcp in [(0, rest, rest), (target, parent, mrcp)]:
            key = f"PerezBlanco2026:S{subject:02d}:R{run:02d}:T{ordinal:02d}:" + ("REST" if label == 0 else "MOVE")
            records.append({**common, "trial_id": key, "label": label, "parent_bounds_samples": list(bounds_parent),
                            "beta_bounds_samples": list(bounds_parent), "mrcp_bounds_samples": list(bounds_mrcp),
                            "parent_bounds_seconds": [s/fs for s in bounds_parent],
                            "beta_bounds_seconds": [s/fs for s in bounds_parent],
                            "mrcp_bounds_seconds": [s/fs for s in bounds_mrcp]})
    if np.bincount([r["label"] for r in records], minlength=5).tolist() != [40, 10, 10, 10, 10]:
        raise ValueError("Expected 10 trials per movement class and 40 paired REST windows.")
    return records


def load_recording(entry, *, return_all_modalities=False):
    if return_all_modalities is not False:
        raise ValueError("Wrist benchmark enforces EEG-only data.")
    path = Path(entry["path"])
    if checksum(path) != entry["sha256"]:
        raise ValueError("EDF checksum changed.")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN axis encountered")
        raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    if raw.info["sfreq"] != 512 or raw.ch_names[:16] != [f"Ch{i}" for i in range(1, 17)]:
        raise ValueError("Unexpected original EEG/EMG layout or sample rate; no resampling allowed.")
    raw.rename_channels(dict(zip(raw.ch_names[:16], EEG + EMG)))
    raw.set_channel_types({name: "emg" for name in EMG}, verbose=False)
    prefixes = {"movement": "TrialInitMovStam", "preview": "AllTargetShowSta", "fixation": "TrialInitStamp",
                "return": "TrialEndMovStamp", "target": "CurrentTarget"}
    states = {}
    for role, prefix in prefixes.items():
        matches = [ch for ch in raw.ch_names if ch.startswith(prefix)]
        if len(matches) != 1:
            raise ValueError("Missing or ambiguous BCI2000 phase channel.")
        states[role] = raw.get_data(picks=matches)[0]
    rows = phase_windows(states, 512, raw.n_times, entry["subject"], entry["logical_run"])
    raw.pick(EEG)
    if raw.ch_names != EEG or any(ch in raw.ch_names for ch in EMG) or len(mne.pick_types(raw.info, emg=True)):
        raise ValueError("EMG leakage into EEG-only recording.")
    if len(mne.pick_types(raw.info, eeg=True)) != 8 or not np.isfinite(raw.get_data()).all():
        raise ValueError("Nonfinite EEG or incorrect EEG channel count.")
    return raw, rows
