"""Inspect baseline labels and raw EEG windows without modifying the model."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.datasets import eegbci

from eeg_decoder.baseline import load_config


def main():
    config = load_config(Path("configs/baseline.json"))
    records = json.loads(Path(config["output_dir"], "metadata.json").read_text())
    out = Path("outputs/window_inspection")
    out.mkdir(parents=True, exist_ok=True)
    issues, stats = [], []
    for subject in config["subjects"]:
        examples = []
        for run in config["runs"]:
            path = Path(config["data_dir"]) / "MNE-eegbci-data" / "files" / "eegmmidb" / "1.0.0" / f"S{subject:03d}" / f"S{subject:03d}R{run:02d}.edf"
            raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
            eegbci.standardize(raw)
            raw.pick(config["channels"])
            raw.reorder_channels(config["channels"])
            annotations = raw.annotations
            for record in (r for r in records if r["subject"] == subject and r["run"] == run):
                idx = int(record["trial_id"].split(":")[-1])
                onset, duration = float(annotations.onset[idx]), float(annotations.duration[idx])
                code = str(annotations.description[idx])
                boundary = min(onset + duration, float(annotations.onset[idx + 1]) if idx + 1 < len(annotations) else raw.n_times / raw.info["sfreq"])
                start, end = record["window_start_seconds"], record["window_end_seconds"]
                if code != record["source_annotation"] or record["label_id"] != (0 if code == "T0" else 1) or start < onset or end > boundary + 1e-9 or abs(start - onset - 1) > 1e-6:
                    issues.append(record["trial_id"])
                samples = raw.get_data(start=round(start * raw.info["sfreq"]), stop=round(end * raw.info["sfreq"])) * 1e6
                p2p = np.ptp(samples, axis=1)
                stats.append({"trial_id": record["trial_id"], "code": code, "max_p2p_uv": float(p2p.max()), "channel": config["channels"][int(np.argmax(p2p))]})
                if run == 4 and sum(e[0]["source_annotation"] == code for e in examples) < 2:
                    examples.append((record, samples))
            raw.close()
        fig, axes = plt.subplots(3, 2, figsize=(14, 11), sharex=True, constrained_layout=True)
        examples.sort(key=lambda e: e[0]["source_annotation"])
        for ax, (record, samples) in zip(axes.flat, examples):
            time = np.arange(samples.shape[1]) / config["sample_rate_hz"]
            for ch, values in enumerate(samples):
                ax.plot(time, values + (8-ch)*300, linewidth=0.65)
            ax.set_yticks(np.arange(9)*300, list(reversed(config["channels"])))
            ax.set_title(f"{record['trial_id']} {record['source_annotation']} {record['label']} | {record['window_start_seconds']:.2f}-{record['window_end_seconds']:.2f}s")
            ax.set_xlabel("Seconds within window")
            ax.grid(alpha=.2)
        fig.suptitle(f"Subject {subject:03d}, run 04: raw EEG (microvolts; 300 uV spacing)")
        fig.savefig(out / f"subject_{subject:03d}.png", dpi=130)
        plt.close(fig)
    stats.sort(key=lambda s: s["max_p2p_uv"], reverse=True)
    report = {"windows_checked": len(records), "timing_or_label_issues": issues, "exploratory_p2p_over_150uv": sum(s["max_p2p_uv"] > 150 for s in stats), "largest_raw_peak_to_peak_uv": stats[:15], "note": "150 uV is an exploratory flag, not a diagnosis or rejection rule; raw selected channels with original reference. Plots show two T0, two T1, two T2 windows from run 4 per subject."}
    (out / "inspection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
