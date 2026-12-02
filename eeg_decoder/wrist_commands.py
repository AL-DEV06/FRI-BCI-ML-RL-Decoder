"""Task-isolated wrist prediction reader; no hand-pose aliases or simulator calls."""

from enum import IntEnum
import json
import math
from pathlib import Path


TASK = "wrist_four_direction_execution"


class WristCommand(IntEnum):
    HOLD = 0
    WRIST_FLEXION = 1
    WRIST_EXTENSION = 2
    WRIST_RADIAL = 3
    WRIST_ULNAR = 4


def load_wrist_predictions(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected nonempty wrist predictions.")
    seen = set()
    for row in rows:
        if row.get("task") != TASK:
            raise ValueError("Wrist adapter requires an explicit wrist task; hand predictions are incompatible.")
        key = row["trial_id"]
        if not key or key in seen:
            raise ValueError("Wrist trial IDs must be unique.")
        seen.add(key)
        for code, name in [("output", "output_name"), ("label", "label_name")]:
            if WristCommand(row[code]).name != row[name]:
                raise ValueError("Wrist label and numeric code disagree.")
        score = float(row["movement_score"])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid wrist movement probability.")
    return rows
