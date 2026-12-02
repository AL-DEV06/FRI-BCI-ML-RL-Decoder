"""Portable signal bundles and one sample clock shared by both replay windows."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .commands import Command


@dataclass
class SignalReplay:
    samples: np.ndarray  # trial, channel, sample, in volts
    metadata: dict

    def __post_init__(self):
        x, meta = self.samples, self.metadata
        if (meta.get("format_version") != 1 or meta.get("units") != "V"
                or meta.get("mode") not in ("recorded", "synthetic")):
            raise ValueError("Unsupported signal replay format, mode or units.")
        if (x.ndim != 3 or min(x.shape) < 1 or not np.isfinite(x).all()
                or len(meta["trials"]) != len(x) or len(meta["channels"]) != x.shape[1]):
            raise ValueError("Signal dimensions, metadata or finite samples do not match.")
        fs = float(meta["sample_rate_hz"])
        if not np.isfinite(fs) or fs <= 80:
            raise ValueError("The monitor requires a finite sample rate above 80 Hz.")
        if meta.get("continuous") and (meta["mode"] != "synthetic" or len(x) != 1):
            raise ValueError("Continuous streams require one synthetic signal.")
        seen = set()
        for row in meta["trials"]:
            if meta.get("continuous") and "command_events" not in row:
                raise ValueError("Continuous streams require a command event schedule.")
            if not row["trial_id"] or row["trial_id"] in seen:
                raise ValueError("Signal trial IDs must be nonempty and unique.")
            seen.add(row["trial_id"])
            cue, decision = row["cue_seconds"], row["decision_seconds"]
            if not (0 <= cue < decision < x.shape[-1] / fs):
                raise ValueError("Invalid cue or decision timing.")
            Command(row["command"])
            score = row.get("movement_score")
            if score is not None and not (np.isfinite(score) and 0 <= score <= 1):
                raise ValueError("Invalid movement score.")
            if meta["mode"] == "synthetic" and row["command"] != 0 and not meta.get("demo_commands"):
                raise ValueError("Synthetic actuation requires explicit demo command labeling.")
            if "command_events" in row:
                if not meta.get("continuous") or not meta.get("demo_commands"):
                    raise ValueError("Command events require an explicitly labeled continuous demo.")
                previous = -1.
                if not row["command_events"] or row["command_events"][0]["seconds"] != 0:
                    raise ValueError("Command events must start at zero.")
                for event in row["command_events"]:
                    when = event["seconds"]
                    if not (np.isfinite(when) and previous < when < x.shape[-1] / fs):
                        raise ValueError("Command events must be ordered and inside the signal.")
                    Command(event["command"])
                    previous = when

    @property
    def fs(self):
        return float(self.metadata["sample_rate_hz"])

    @property
    def duration(self):
        return self.samples.shape[-1] / self.fs

    def end_sample(self, seconds):
        """Only expose samples already reached by the simulation clock."""
        return min(self.samples.shape[-1], max(0, int(np.floor(seconds * self.fs + 1e-8))))

    def command_at(self, trial, seconds):
        row = self.metadata["trials"][trial]
        if "command_events" in row:
            command = Command.HOLD
            arrived = self.end_sample(seconds)
            for event in row["command_events"]:
                if round(event["seconds"] * self.fs) > arrived:
                    break
                command = Command(event["command"])
            return command
        ready = self.end_sample(seconds) >= round(row["decision_seconds"] * self.fs)
        return Command(row["command"]) if ready else Command.HOLD

    def past(self, trial, seconds, history=4.):
        end = self.end_sample(seconds)
        start = max(0, end - round(history * self.fs))
        return np.arange(start, end) / self.fs, self.samples[trial, :, start:end]

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation prevents replacing an experiment artifact by accident.
        with path.open("xb") as stream:
            np.savez_compressed(stream, samples=self.samples.astype(np.float32),
                                metadata=np.array(json.dumps(self.metadata, allow_nan=False)))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            return cls(archive["samples"], json.loads(str(archive["metadata"].item())))


def spectrum(samples_volts, fs):
    """Welch PSD and absolute band power of available history, in uV^2/Hz."""
    from scipy.signal import welch
    if samples_volts.shape[-1] < round(fs):
        return None  # Do not imply stable low-frequency estimates at startup.
    segment = min(samples_volts.shape[-1], round(4 * fs))
    frequencies, psd = welch(samples_volts * 1e6, fs=fs, window="hann",
                             nperseg=segment, noverlap=segment // 2, axis=-1)
    bands = {}
    for name, low, high in [("MRCP 0.3-3", .3, 3), ("Alpha 8-13", 8, 13),
                            ("Child beta 15-25", 15, 25), ("Parent 8-30", 8, 30)]:
        # Integrate with interpolated edges so narrow bands don't vanish at bin boundaries.
        grid = np.r_[low, frequencies[(frequencies > low) & (frequencies < high)], high]
        interpolated = np.stack([np.interp(grid, frequencies, row) for row in psd])
        bands[name] = float(np.trapezoid(interpolated, grid, axis=-1).mean())
    return frequencies, psd, bands
