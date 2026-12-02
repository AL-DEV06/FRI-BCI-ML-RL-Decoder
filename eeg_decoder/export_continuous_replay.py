"""Build a prolonged looping synthetic EEG demo using development runs only."""

import argparse
from pathlib import Path

import numpy as np

from .export_hand_replay import recording_trials
from .ofner2017 import load_config, read_json
from mujoco_hand.eeg_replay import SignalReplay
from mujoco_hand.synthetic_stream import continuous_surrogate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/ofner2017.json")
    parser.add_argument("--subjects", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--seconds", type=float, default=600)
    parser.add_argument("--seed", type=int, default=97)
    parser.add_argument("--hold-seconds", type=float, default=1.5, help="Initial HOLD per interval in simulated seconds (default: 1.5).")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    if (not args.subjects or len(set(args.subjects)) != len(args.subjects)
            or not set(args.subjects) <= set(config["subjects"])):
        parser.error("Use distinct development subjects from 1-5.")
    if not np.isfinite(args.seconds) or not 15 <= args.seconds <= 3600:
        parser.error("Choose a duration from 15 to 3600 seconds.")
    if not np.isfinite(args.hold_seconds) or not 1 / config["sample_rate_hz"] <= args.hold_seconds < 6:
        parser.error("Choose --hold-seconds from one sample to below 6 seconds.")
    if Path(args.output).exists():
        parser.error("Choose a new output filename.")
    published = {r["key"]: r for r in read_json(Path(config["data_dir"]) / "record.json")["files"]}
    pool, sources = [], []
    fs = config["sample_rate_hz"]
    for subject in args.subjects:
        for run in [1, 2, 3, 4]:
            for samples, row in recording_trials(config, subject, run, published):
                pool.append(samples[:, 4 * fs:7 * fs])
                sources.append(row)
        print(f"Loaded S{subject:03d} development snippets", flush=True)
    samples, events, segments = continuous_surrogate(
        np.stack(pool), [r["label_id"] for r in sources], [r["subject"] for r in sources],
        fs, args.seconds, args.seed, args.hold_seconds)
    metadata = {"format_version": 1, "mode": "synthetic", "units": "V",
                "sample_rate_hz": fs, "channels": config["channels"],
                "dataset_doi": "10.5281/zenodo.834976", "license": "CC-BY-4.0",
                "continuous": True, "demo_commands": True, "evaluation_eligible": False,
                "seed": args.seed, "source_subjects": args.subjects, "source_runs": [1, 2, 3, 4],
                "hold_seconds": args.hold_seconds,
                "source_trials": sources, "segments": segments,
                "generator": "Per-snippet mean removal; per-subject/class task template + shared-phase randomized residual; gain 0.8-1.2; 5% residual-SD noise; 0.25s joins/wrap.",
                "command_source": f"Random scheduled DEMO conditions, 6-12s dwell, HOLD for first {args.hold_seconds:g}s; NOT decoder inference.",
                "timing": "Continuous synthetic stream repeats; hand state persists at wrap. Not original acquisition timing.",
                "trials": [{"trial_id": f"synthetic:continuous:seed{args.seed}", "cue_seconds": 0.,
                            "decision_seconds": args.hold_seconds, "command": 0, "movement_score": None,
                            "command_events": events}]}
    SignalReplay(samples, metadata).save(args.output)
    print(f"Saved {args.seconds:g}s continuous demo with {len(segments)} random state intervals to {args.output}")


if __name__ == "__main__":
    main()
