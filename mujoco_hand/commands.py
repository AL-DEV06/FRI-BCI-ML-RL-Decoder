"""Read decoder outputs independently from ground-truth evaluation labels."""

from dataclasses import dataclass
from enum import IntEnum
import json
import math
from pathlib import Path


class Command(IntEnum):
    HOLD = 0
    OPEN = 1
    CLOSE = 2


@dataclass(frozen=True)
class DecoderTrial:
    trial_id: str
    command: Command
    truth: Command
    movement_score: float


def load_decoder_trials(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Decoder predictions must be a nonempty list.")
    seen, trials = set(), []
    for row in rows:
        if row.get("task") not in (None, "hand_open_close"):
            raise ValueError("Hand adapter rejects other tasks, including wrist predictions.")
        key = row["trial_id"]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("Trial IDs must be nonempty and unique.")
        seen.add(key)
        # The emitted output already contains the parent gate decision. Truth
        # is retained only for the separate evaluator, never as the policy input.
        score = float(row["movement_score"])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Invalid movement score on {key}.")
        command = Command(row["output"])
        truth = Command(row["label"])
        trials.append(DecoderTrial(key, command, truth, score))
    return trials
