"""Export original Ofner trial replay or training-only randomized surrogates."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from mujoco_hand.commands import load_decoder_trials
from mujoco_hand.eeg_replay import SignalReplay
from .ofner2017 import load_config, read_json, read_recording, window_records
from .ofner_download import digest


def randomized_surrogate(pool, labels, count, seed):
    """Class-average template + phase-randomized multichannel residual and noise.

    All pool samples must be from declared development runs. Common phases at
    each frequency retain residual cross-spectral structure before noise/gain.
    Class labels specify the source condition, not a guaranteed generated intent.
    """
    pool, labels = np.asarray(pool), np.asarray(labels)
    if (pool.ndim != 3 or len(pool) != len(labels) or not np.isfinite(pool).all()
            or set(labels) != {0, 1, 2} or count < 1):
        raise ValueError("Use finite training trials from REST, OPEN and CLOSE.")
    rng = np.random.default_rng(seed)
    # Balanced as far as possible, with randomized trial order.
    conditions = np.resize(np.arange(3), count)
    rng.shuffle(conditions)
    output, provenance = [], []
    for condition in conditions:
        choices = np.flatnonzero(labels == condition)
        index = int(rng.choice(choices))
        template = pool[choices].mean(axis=0)
        residual = pool[index] - template
        fft = np.fft.rfft(residual, axis=-1)
        phase = rng.uniform(-np.pi, np.pi, fft.shape[-1])
        phase[0] = 0
        if pool.shape[-1] % 2 == 0:
            phase[-1] = 0
        randomized = np.fft.irfft(fft * np.exp(1j * phase), n=pool.shape[-1], axis=-1)
        gain = float(rng.uniform(.8, 1.2))
        noise_scale = .05 * residual.std(axis=-1, keepdims=True)
        signal = gain * (template + randomized) + rng.normal(size=template.shape) * noise_scale
        output.append(signal.astype(np.float32))
        provenance.append({"source_index": index, "source_condition": int(condition), "gain": gain})
    return np.stack(output), provenance


def recording_trials(config, subject, run, published):
    path = Path(config["data_dir"]) / f"motorimagination_subject{subject}_run{run}.gdf"
    entry = published[path.name]
    algorithm, checksum = entry["checksum"].split(":")
    if path.stat().st_size != entry["size"] or digest(path, algorithm) != checksum:
        raise ValueError(f"Publisher checksum mismatch: {path.name}")
    raw, _ = read_recording(path, config)
    try:
        rows, _ = window_records(raw.annotations, raw.n_times, subject, run, config)
        fs = config["sample_rate_hz"]
        for row in rows:
            # Four seconds before the cue, followed by three seconds of task
            # and two seconds to observe actuation. Preserve original timing.
            start = round((row["annotation_onset_seconds"] - 4) * fs)
            stop = start + 9 * fs
            if start < 0 or stop > raw.n_times:
                raise ValueError("Replay context would cross a recording boundary.")
            samples = raw.get_data(picks=config["channels"], start=start, stop=stop).astype(np.float32)
            yield samples, {**row, "recording": path.name, "source_start_sample": start,
                            "source_checksum": entry["checksum"], "cue_seconds": 4., "decision_seconds": 7.}
    finally:
        raw.close()


def export(args):
    config = load_config(args.config)
    published = {r["key"]: r for r in read_json(Path(config["data_dir"]) / "record.json")["files"]}
    metadata = {"format_version": 1, "mode": args.mode, "units": "V",
                "sample_rate_hz": config["sample_rate_hz"], "channels": config["channels"],
                "dataset_doi": "10.5281/zenodo.834976", "license": "CC-BY-4.0",
                "source_paper": "https://doi.org/10.1371/journal.pone.0182578",
                "timing": "Independent 9-second episodes; cue at 4s; command available at 7s.",
                "signal_processing": "Original unit-corrected samples; no display bandpass or artifact cleaning."}
    signals, rows = [], []
    if args.mode == "recorded":
        if not args.predictions or args.demo_commands:
            raise ValueError("Recorded replay requires --predictions and disallows --demo-commands.")
        trials = load_decoder_trials(args.predictions)
        groups = defaultdict(list)
        for trial in trials:
            match = re.fullmatch(r"Ofner2017:S(\d+):MI:R(\d+):(\d+)", trial.trial_id)
            if not match:
                raise ValueError("Only the current Ofner REST/OPEN/CLOSE imagery trial IDs are supported.")
            subject, run, _ = map(int, match.groups())
            if subject not in config["subjects"]:
                raise ValueError("Keep previously unexamined subjects out of development replay.")
            groups[subject, run].append(trial)
        found = {}
        for (subject, run), selected in groups.items():
            by_id = {row["trial_id"]: (samples, row) for samples, row in recording_trials(config, subject, run, published)}
            for trial in selected:
                samples, row = by_id[trial.trial_id]
                if row["label_id"] != int(trial.truth):
                    raise ValueError("Prediction and original annotation disagree on trial identity.")
                found[trial.trial_id] = (samples, {**row, "command": int(trial.command),
                                                 "movement_score": trial.movement_score})
        for trial in trials:
            samples, row = found[trial.trial_id]
            signals.append(samples)
            rows.append(row)
        metadata["predictions_sha256"] = hashlib.sha256(Path(args.predictions).read_bytes()).hexdigest()
        metadata["command_source"] = "Saved decoder output, released after parent +1 to +3s window; not fresh inference."
    else:
        if args.predictions:
            raise ValueError("Do not attach unmodified recorded predictions to synthetic EEG.")
        if (not set(args.runs) <= {1, 2, 3, 4} or len(set(args.runs)) != len(args.runs)
                or not args.runs or args.subject not in config["subjects"]):
            raise ValueError("Synthetic sources are restricted to development subjects 1-5 and runs 1-4.")
        for run in args.runs:
            for samples, row in recording_trials(config, args.subject, run, published):
                signals.append(samples)
                rows.append(row)
        pool = np.stack(signals)
        signals, provenance = randomized_surrogate(pool, [r["label_id"] for r in rows], args.trials, args.seed)
        source_rows = rows
        rows = []
        for i, details in enumerate(provenance):
            source = source_rows[details["source_index"]]
            rows.append({"trial_id": f"synthetic:seed{args.seed}:{i}", "cue_seconds": 4., "decision_seconds": 7.,
                         "source_trial_id": source["trial_id"], "source_condition": details["source_condition"],
                         "gain": details["gain"], "movement_score": None,
                         "command": details["source_condition"] if args.demo_commands else 0})
        metadata.update({"seed": args.seed, "source_subject": args.subject, "source_runs": args.runs,
                         "source_trials": source_rows, "demo_commands": args.demo_commands,
                         "generator": "Class-average template + shared-phase randomized residual; gain U(0.8,1.2); 5% residual-SD Gaussian noise.",
                         "command_source": "Scheduled source-condition DEMO commands; NOT decoder inference." if args.demo_commands
                         else "HOLD only; synthetic signals have not been decoded.",
                         "evaluation_eligible": False})
    metadata["trials"] = rows
    replay = SignalReplay(np.stack(signals), metadata)
    replay.save(args.output)
    print(f"Saved {len(rows)} {args.mode} episodes to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/ofner2017.json")
    parser.add_argument("--mode", choices=["recorded", "synthetic"], default="recorded")
    parser.add_argument("--predictions")
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--runs", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--seed", type=int, default=97)
    parser.add_argument("--demo-commands", action="store_true", help="Explicit synthetic scheduled commands, not decoder predictions.")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error("Choose a new output file.")
    export(args)


if __name__ == "__main__":
    main()
