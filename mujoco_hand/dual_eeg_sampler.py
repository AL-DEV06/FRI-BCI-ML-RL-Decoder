"""Read-only, provenance-checked joint trial resampling for two EEG tasks."""

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path

import numpy as np


HAND = "hand_open_close"
WRIST = "wrist_four_direction_execution"
LABELS = {HAND: ("HOLD", "OPEN", "CLOSE"),
          WRIST: ("HOLD", "WRIST_FLEXION", "WRIST_EXTENSION", "WRIST_RADIAL", "WRIST_ULNAR")}
INTENTS = {task: ("REST", *names[1:]) for task, names in LABELS.items()}
ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_files(entries, root=ROOT):
    for entry in entries:
        path = root / entry["path"]
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Artifact checksum mismatch: {path}")


@dataclass(frozen=True)
class EEGOutcome:
    task: str
    emitted_command: str
    parent_score: float
    child_probs: tuple | None
    participant_id: int
    trial_id: str
    child_command: str


def parse_rows(rows, task, *, authenticated_legacy_hand=False):
    """Legacy hand integers are accepted only behind verified registry provenance."""
    if task not in LABELS or not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty, task-specific prediction list.")
    names, indexed, seen, probability_flags = LABELS[task], {}, set(), set()
    for row in rows:
        if row.get("task") != task:
            if not (task == HAND and authenticated_legacy_hand and "task" not in row):
                raise ValueError("Wrong or missing explicit decoder task marker.")
        codes = [row.get(key) for key in ("label", "output", "child")]
        if any(type(code) is not int or code < 0 or code >= len(names) for code in codes) or codes[2] == 0:
            raise ValueError("Invalid task class IDs.")
        truth, emitted, child = (names[code] for code in codes)
        for key, expected in [("label_name", truth), ("output_name", emitted), ("child_name", child)]:
            if row.get(key) != expected and not (task == HAND and authenticated_legacy_hand and key not in row):
                raise ValueError("Missing, invalid or cross-task string label.")
        trial_id, subject = row.get("trial_id"), row.get("subject")
        if not isinstance(trial_id, str) or not trial_id or trial_id in seen or type(subject) is not int or subject not in range(1, 6):
            raise ValueError("Trial IDs must be unique and participant IDs must be S01-S05.")
        prefix = "Ofner2017" if task == HAND else "PerezBlanco2026"
        if not trial_id.startswith(f"{prefix}:S{subject:02d}:"):
            raise ValueError("Dataset/participant identity does not match trial ID.")
        seen.add(trial_id)
        score = float(row["movement_score"])
        if not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Nonfinite or invalid parent probability.")
        probability = row.get("child_probability")
        probability_flags.add(probability is not None)
        if probability is not None:
            p = np.asarray(probability, dtype=float)
            if p.shape != (len(names)-1,) or not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1) or abs(p.sum()-1) > 1e-10:
                raise ValueError("Invalid saved child probabilities.")
            if int(p.argmax()) + 1 != row["child"]:
                raise ValueError("Saved child choice disagrees with probabilities.")
            probability = tuple(float(value) for value in p)
        if row["output"] != (row["child"] if score >= .65 else 0):
            raise ValueError("Saved gate and emitted command disagree.")
        outcome = EEGOutcome(task, emitted, score, probability, subject, trial_id, child)
        indexed.setdefault((subject, "REST" if codes[0] == 0 else truth), []).append(outcome)
    if len(probability_flags) != 1:
        raise ValueError("Child probabilities must be consistently present or absent across a module.")
    for subject in range(1, 6):
        for intent in INTENTS[task]:
            if (subject, intent) not in indexed:
                raise ValueError("Missing participant/intent empirical bucket.")
    return {key: tuple(value) for key, value in indexed.items()}


def load_artifacts(config, root=ROOT):
    inputs = config["inputs"]
    verify_files([inputs["hand_registry"]], root)
    registry = read(root / inputs["hand_registry"]["path"])
    if registry.get("task") != HAND or registry.get("selected_variant") != "reference9_car":
        raise ValueError("Wrong frozen hand registry.")
    manifest_entry = registry["artifact_manifest"]
    verify_files([manifest_entry], root)
    manifest_path = root / manifest_entry["path"]
    manifest = read(manifest_path)
    verify_files([{"path": str(manifest_path.parent / e["path"]), "sha256": e["sha256"]} for e in manifest["files"]], root)
    hand_rows = []
    paths = []
    for subject in range(1, 6):
        relative = f"held_{subject:03d}/predictions.json"
        entry = next((e for e in manifest["files"] if e["path"] == relative), None)
        if entry is None:
            raise ValueError("Hand predictions absent from pinned manifest.")
        path = manifest_path.parent / relative
        rows = read(path)
        split = read(path.parent / "split.json")
        if [r["trial_id"] for r in rows] != split["target_test"]:
            raise ValueError("Hand prediction IDs differ from frozen evaluated split.")
        hand_rows.extend(rows)
        paths.append({"task": HAND, "path": str(path), "sha256": digest(path)})
    verify_files(inputs["wrist_lock"], root)
    for entry in inputs["wrist_lock"]:
        payload = read(root / entry["path"])
        if Path(entry["path"]).name == "independent_audit.json" and payload.get("passed") is not True:
            raise ValueError("Wrist audit did not pass.")
        if Path(entry["path"]).name == "operating_profile.json" and (payload.get("task") != WRIST or payload.get("candidate") != "native_mrcp_blend_18"):
            raise ValueError("Expected the selected native early MRCP wrist profile.")
    wrist_rows = []
    for entry in inputs["wrist_predictions"]:
        verify_files([entry], root)
        path = root / entry["path"]
        wrist_rows.extend(read(path))
        paths.append({"task": WRIST, "path": str(path), "sha256": digest(path)})
    if len(hand_rows) != 540 or len(wrist_rows) != 2000:
        raise ValueError("Expected the full frozen hand and selected native wrist test cohorts.")
    hand = parse_rows(hand_rows, HAND, authenticated_legacy_hand=True)
    wrist = parse_rows(wrist_rows, WRIST)
    return {HAND: hand, WRIST: wrist}, paths


class DualEEGTrialSampler:
    def __init__(self, config, rng=None, root=ROOT):
        self.config = config
        self.rng = rng if rng is not None else np.random.default_rng()
        if not isinstance(self.rng, np.random.Generator):
            raise TypeError("Use a numpy Generator.")
        self.records, self.provenance = load_artifacts(config, root)
        self.pooled = {task: {intent: tuple(row for subject in range(1, 6) for row in buckets[subject, intent])
                              for intent in INTENTS[task]} for task, buckets in self.records.items()}
        self.has_child_probs = {task: next(iter(buckets.values()))[0].child_probs is not None for task, buckets in self.records.items()}
        self.subjects = {}
        self.mode = config["sampling_mode"]
        self.pairing = config["participant_pairing"]
        self.concurrent_policy = config["concurrent_policy"]
        if self.mode not in ("per_subject", "pooled_empirical") or self.pairing not in ("independent", "same_numeric_id"):
            raise ValueError("Unknown sampling/participant pairing mode.")
        if self.concurrent_policy not in ("independent_concurrent", "max_margin_single_dof"):
            raise ValueError("Unknown concurrent firing policy.")

    def reset(self, rng=None):
        if rng is not None:
            if not isinstance(rng, np.random.Generator):
                raise TypeError("Use a numpy Generator.")
            self.rng = rng
        hand = int(self.rng.integers(1, 6))
        wrist = hand if self.pairing == "same_numeric_id" else int(self.rng.integers(1, 6))
        self.subjects = {HAND: hand, WRIST: wrist}
        return self.subjects.copy()

    def sample(self, task, true_intent):
        if task not in LABELS or true_intent not in INTENTS[task]:
            raise ValueError("Use explicit task-specific intent strings, not integer aliases.")
        if self.mode == "per_subject":
            if task not in self.subjects:
                raise RuntimeError("Reset the sampler before per-subject sampling.")
            bucket = self.records[task][self.subjects[task], true_intent]
        else:
            bucket = self.pooled[task][true_intent]
        return bucket[int(self.rng.integers(len(bucket)))]

    def draw(self, hand_intent, wrist_intent):
        raw = {HAND: self.sample(HAND, hand_intent), WRIST: self.sample(WRIST, wrist_intent)}
        effective = raw.copy()
        suppressed = None
        if self.concurrent_policy == "max_margin_single_dof" and all(row.emitted_command != "HOLD" for row in raw.values()):
            # Equal margins deterministically favor hand; probabilities remain
            # the exact saved scores even when arbitration suppresses a command.
            suppressed = WRIST if raw[HAND].parent_score >= raw[WRIST].parent_score else HAND
            effective[suppressed] = replace(raw[suppressed], emitted_command="HOLD")
        return effective, {"raw_outcomes": raw, "suppressed_task": suppressed}
