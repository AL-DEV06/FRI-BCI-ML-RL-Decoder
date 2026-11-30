"""Fixed REST / OPEN / CLOSE imagery experiment on Ofner2017 GDF recordings."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import struct

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
from mne.preprocessing import ICA
import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from .baseline import build_model, preprocess_run, write_json
from .compare_subjects import build_riemannian_model
from .offline_cleaning import FixedVoltageAutoReject, filter_raw, reject_audit
from .ofner_download import digest

EOG = ["eog-l", "eog-m", "eog-r"]
CUE_CODES = {str(code) for code in range(1536, 1543)}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_config(path):
    config = read_json(path)
    if (config["dataset"] != "Ofner2017" or config["session"] != "motorimagination"
            or config["subjects"] != [1, 2, 3, 4, 5]
            or config["training_runs"] != list(range(1, 9)) or config["test_runs"] != [9, 10]
            or config["class_names"] != ["REST", "HAND_OPEN", "HAND_CLOSE"]
            or config["event_codes"] != {"REST": 1542, "HAND_OPEN": 1541, "HAND_CLOSE": 1540}
            or config["sample_rate_hz"] != 512 or config["window_seconds"] != 2
            or config["offset_seconds"] != 1):
        raise ValueError("Use the fixed initial Ofner imagery protocol.")
    return config


def read_recording(path, config):
    """Read original GDF 2.10, correcting its unspecified microvolt units."""
    with path.open("rb") as stream:
        if stream.read(8) != b"GDF 2.10":
            raise ValueError("Unexpected GDF version.")
        stream.seek(252)
        count = struct.unpack("<H", stream.read(2))[0]
        stream.seek(256 + 102 * count)
        units = np.frombuffer(stream.read(2 * count), dtype="<u2")[:64]
    if count != 96 or not np.isin(units, [0, 4275]).all():
        raise ValueError("Unexpected Ofner physical units or channel count.")
    # Unit 0 has no automatic MNE scale. MOABB's Ofner reader applies 1e-6.
    # A file declaring microvolts (4275) is already scaled by MNE.
    factors = np.where(units == 0, 1e-6, 1.0)
    raw = mne.io.read_raw_gdf(path, eog=EOG, misc=list(range(64, 96)),
                              preload=False, verbose="ERROR")
    # The released S01 execution files number the EEG electrodes. Ofner's
    # montage order is documented in MOABB's upper_limb.Ofner2017 reader.
    if path.name.startswith("motorexecution_subject1_") and raw.ch_names[:61] == [f"eeg-{i}" for i in range(61)]:
        electrodes = ("F3 F1 Fz F2 F4 FFC5h FFC3h FFC1h FFC2h FFC4h FFC6h FC5 FC3 FC1 FCz FC2 FC4 FC6 "
                      "FTT7h FCC5h FCC3h FCC1h FCC2h FCC4h FCC6h FTT8h C5 C3 C1 Cz C2 C4 C6 TTP7h CCP5h "
                      "CCP3h CCP1h CCP2h CCP4h CCP6h TTP8h CP5 CP3 CP1 CPz CP2 CP4 CP6 CPP5h CPP3h CPP1h "
                      "CPP2h CPP4h CPP6h P3 P1 Pz P2 P4 PPO1h PPO2h").split()
        raw.rename_channels(dict(zip(raw.ch_names[:61], electrodes, strict=True)))
    raw.pick(raw.ch_names[:64]).load_data(verbose=False)
    original_samples = int(raw.n_times)
    finite = np.isfinite(raw.get_data()).all(axis=0)
    invalid = np.flatnonzero(~finite)
    padding = 0
    if len(invalid):
        first = int(invalid[0])
        last_trial_end = max(t for t, code in zip(raw.annotations.onset, raw.annotations.description) if code == "33536")
        if (finite[first:].any() or raw.n_times - first > config["sample_rate_hz"]
                or first / raw.info["sfreq"] <= last_trial_end):
            raise ValueError("Nonfinite EEG/EOG inside the recording requires inspection.")
        padding = int(raw.n_times - first)
        raw.crop(tmax=(first - 1) / raw.info["sfreq"])
    raw.apply_function(lambda data: data * factors[:, None], picks=list(range(64)),
                       channel_wise=False, verbose=False)
    if (raw.info["sfreq"] != config["sample_rate_hz"] or len(mne.pick_types(raw.info, eeg=True)) != 61
            or any(ch not in raw.ch_names for ch in config["channels"] + EOG)
            or not np.isfinite(raw.get_data()).all()):
        raise ValueError("Unexpected channel layout, sample rate or nonfinite EEG/EOG.")
    raw.set_montage("colin27_1005")
    return raw, {"gdf_unit_codes": sorted(set(int(u) for u in units)),
                 "extra_scale_after_mne": sorted(set(float(f) for f in factors)),
                 "original_samples": original_samples, "trailing_invalid_padding_samples_removed": padding,
                 "eeg_channels": 61, "eog_channels": 3, "sample_rate_hz": raw.info["sfreq"]}


def window_records(annotations, n_samples, subject, run, config):
    codes = [str(code) for code in annotations.description]
    cue_indices = [i for i, code in enumerate(codes) if code in CUE_CODES]
    counts = Counter(codes[i] for i in cue_indices)
    if counts != {code: 6 for code in CUE_CODES}:
        raise ValueError(f"Expected six trials of every movement/rest class in S{subject:02d} run {run}.")
    mapping = {str(config["event_codes"][name]): label for label, name in enumerate(config["class_names"])}
    fs = config["sample_rate_hz"]
    records, slices = [], []
    for ordinal, index in enumerate(cue_indices):
        code = codes[index]
        if code not in mapping:
            continue
        onset = float(annotations.onset[index])
        next_cue = annotations.onset[cue_indices[ordinal + 1]] if ordinal + 1 < len(cue_indices) else np.inf
        ends = [float(time) for time, desc in zip(annotations.onset, codes)
                if desc == "33536" and onset < time < next_cue]
        # Cue annotations are impulses. The trial-end marker defines the state.
        if len(ends) != 1 or abs(ends[0] - onset - 3) > 1 / fs:
            raise ValueError("Unexpected cue-to-trial-end timing.")
        start = int(round((onset + config["offset_seconds"]) * fs))
        stop = start + int(config["window_seconds"] * fs)
        if stop > n_samples or stop > round(ends[0] * fs):
            raise ValueError("EEG window crosses its trial end.")
        label = mapping[code]
        records.append({"trial_id": f"Ofner2017:S{subject:02d}:MI:R{run:02d}:{ordinal}",
                        "subject": subject, "run": run, "session": "motorimagination",
                        "source_annotation": code, "label_id": label, "label": config["class_names"][label],
                        "annotation_onset_seconds": onset, "trial_end_seconds": ends[0],
                        "window_start_seconds": start / fs, "window_end_seconds": stop / fs})
        slices.append((start, stop))
    return records, slices


def make_epochs(arrays, info):
    return mne.EpochsArray(np.concatenate(arrays), info.copy(), baseline=None, verbose=False)


def fit_cleaner(epochs, records, config):
    if not records or any(r["subject"] not in config["subjects"] or r["run"] not in config["training_runs"] for r in records):
        raise ValueError("Cleaner fitting accepts training runs only.")
    if len(epochs) != len(records):
        raise ValueError("Cleaner arrays and metadata are misaligned.")
    return FixedVoltageAutoReject(config["cleaner"]).fit(epochs)


def plot_training_examples(arrays, records, config, output):
    names = ["causal"] + (["cleaned"] if "cleaned" in arrays else [])
    fig, axes = plt.subplots(3, len(names), figsize=(7 * len(names), 10), squeeze=False,
                             constrained_layout=True)
    time = np.arange(arrays["causal"].shape[-1]) / config["sample_rate_hz"]
    offsets = np.arange(len(config["channels"]))[::-1] * 100
    for label in range(3):
        index = next(i for i, r in enumerate(records) if r["run"] == 1 and r["label_id"] == label)
        for column, name in enumerate(names):
            ax = axes[label, column]
            selected = index
            if name == "cleaned":
                found = np.flatnonzero(arrays["kept_indices"] == index)
                if not len(found):
                    ax.text(.5, .5, "Rejected window", transform=ax.transAxes, ha="center")
                    continue
                selected = found[0]
            values = arrays[name][selected]
            ax.plot(time, (values - values.mean(axis=1, keepdims=True)).T * 1e6 + offsets, lw=.6)
            ax.set(yticks=offsets, yticklabels=config["channels"], xlabel="Seconds in window",
                   title=f"{records[index]['label']} / {name}")
    fig.suptitle("First run-1 training example per class. EEG in microvolts, 100 µV channel spacing")
    fig.savefig(output / "training_examples.png", dpi=130)
    plt.close(fig)


def clean_subject(subject, config, broad, records, output):
    settings = config["cleaner"]
    train = np.array([i for i, r in enumerate(records) if r["run"] in config["training_runs"]])
    train_records = [records[i] for i in train]
    training = broad[train]
    print(f"S{subject:02d}: pre-ICA AutoReject", flush=True)
    pre = fit_cleaner(training, train_records, config)
    pre_log = pre.get_reject_log(training)
    good = np.flatnonzero(~pre_log.bad_epochs)
    if len(good) < 20:
        raise ValueError("Fewer than 20 accepted epochs for ICA.")
    print(f"S{subject:02d}: Picard ICA on {len(good)} training windows", flush=True)
    ica = ICA(n_components=settings["ica_components"], method="picard", max_iter=1000,
              random_state=config["random_state"])
    ica.fit(training[good], picks="eeg", verbose=False)
    if ica.n_iter_ >= 1000:
        raise RuntimeError("ICA did not converge.")
    correlations = []
    for name in EOG:
        _, scores = ica.find_bads_eog(training[good], ch_name=name, measure="correlation",
                                    threshold=settings["ica_frontal_correlation_threshold"], verbose=False)
        correlations.append(np.abs(scores))
    maximum = np.max(correlations, axis=0)
    candidates = np.argsort(maximum)[::-1]
    ica.exclude = [int(i) for i in candidates if maximum[i] >= settings["ica_frontal_correlation_threshold"]][:settings["ica_max_exclusions"]]
    fig = ica.plot_components(picks=candidates[:4], show=False)
    fig.savefig(output / "ica_candidates.png", dpi=130)
    plt.close(fig)
    write_json(output / "ica_review.json", {"excluded_components": ica.exclude,
               "eog_channels": EOG, "max_abs_eog_correlations": maximum.tolist(),
               "fit_trial_ids": [train_records[i]["trial_id"] for i in good],
               "n_iter": int(ica.n_iter_), "provisional_exclusions_require_review": True})
    ica.save(output / "cleaning-ica.fif", overwrite=True, verbose=False)

    after_arrays, after_records = [], []
    for run in config["training_runs"] + config["test_runs"]:
        path = Path(config["data_dir"]) / f"motorimagination_subject{subject}_run{run}.gdf"
        raw, _ = read_recording(path, config)
        filter_raw(raw, settings["ica_fit_bandpass_hz"])
        raw.set_eeg_reference("average", projection=False, verbose=False)
        ica.apply(raw, verbose=False)
        filter_raw(raw, config["bandpass_hz"])
        metadata, slices = window_records(raw.annotations, raw.n_times, subject, run, config)
        samples = raw.get_data()
        after_arrays.append(np.stack([samples[:, a:b] for a, b in slices]))
        after_records.extend(metadata)
        raw.close()
    if after_records != records:
        raise ValueError("ICA application changed trial alignment.")
    after = make_epochs(after_arrays, broad.info)
    print(f"S{subject:02d}: post-ICA AutoReject", flush=True)
    repair = fit_cleaner(after[train], train_records, config)
    cleaned, log = repair.transform(after, return_log=True)
    cleaned.pick(config["channels"]).reorder_channels(config["channels"])
    X = cleaned.get_data()
    X -= X.mean(axis=1, keepdims=True)
    keep = np.flatnonzero(~log.bad_epochs)
    joblib.dump({"pre": pre, "post": repair}, output / "cleaners.joblib")
    write_json(output / "pre_ica_rejection.json", reject_audit(pre_log, train_records))
    write_json(output / "rejection_log.json", reject_audit(log, records))
    write_json(output / "cleaning_fit.json", {
        "fit_trial_ids": [r["trial_id"] for r in train_records],
        "pre_n_interpolate": pre.n_interpolate_["eeg"], "pre_consensus": pre.consensus_["eeg"],
        "post_n_interpolate": repair.n_interpolate_["eeg"], "post_consensus": repair.consensus_["eeg"],
        "post_thresholds_volts": repair.threshes_,
    })
    return X, keep


def prepare(config, output, with_cleaner):
    output.mkdir(parents=True, exist_ok=True)
    protocol = {"config": config, "with_cleaner": with_cleaner}
    saved = output / "protocol.json"
    if saved.exists() and read_json(saved) != protocol:
        raise ValueError("Choose a new output directory for a changed protocol.")
    write_json(saved, protocol)
    manifest = read_json(Path(config["data_dir"]) / "record.json")
    published = {entry["key"]: entry for entry in manifest["files"]}
    for subject in config["subjects"]:
        folder = output / f"subject_{subject:03d}"
        if (folder / "prepared.json").exists():
            checkpoint = read_json(folder / "prepared.json")
            if digest(folder / "windows.npz", "sha256") != checkpoint["windows_sha256"]:
                raise ValueError("Prepared array checkpoint checksum mismatch.")
            continue
        folder.mkdir(exist_ok=True)
        causal, broad_arrays, records, audit = [], [], [], []
        for run in config["training_runs"] + config["test_runs"]:
            path = Path(config["data_dir"]) / f"motorimagination_subject{subject}_run{run}.gdf"
            source = published[path.name]
            algorithm, checksum = source["checksum"].split(":")
            if path.stat().st_size != source["size"] or digest(path, algorithm) != checksum:
                raise ValueError(f"Source checksum changed: {path}")
            source_sha256 = digest(path, "sha256")
            raw, header = read_recording(path, config)
            metadata, slices = window_records(raw.annotations, raw.n_times, subject, run, config)
            samples = raw.get_data(picks=config["channels"])
            filtered = preprocess_run(samples, config)
            causal.append(np.stack([filtered[:, a:b] for a, b in slices]))
            audit.append({"file": path.name, "sha256": source_sha256, **header,
                          "annotation_counts": dict(Counter(raw.annotations.description.tolist())),
                          "selected_counts": dict(Counter(r["label"] for r in metadata)),
                          "raw_eeg_peak_to_peak_uv_median": float(np.median(np.ptp(raw.get_data(picks="eeg"), axis=1)) * 1e6)})
            if with_cleaner:
                filter_raw(raw, config["cleaner"]["ica_fit_bandpass_hz"])
                raw.set_eeg_reference("average", projection=False, verbose=False)
                broad_arrays.append(np.stack([raw.get_data(start=a, stop=b) for a, b in slices]))
                info = raw.info.copy()
            records.extend(metadata)
            raw.close()
        causal = np.concatenate(causal)
        arrays = {"causal": causal}
        if with_cleaner:
            broad = make_epochs(broad_arrays, info)
            arrays["cleaned"], arrays["kept_indices"] = clean_subject(subject, config, broad, records, folder)
        np.savez_compressed(folder / "windows.npz", **arrays)
        plot_training_examples(arrays, records, config, folder)
        write_json(folder / "metadata.json", records)
        write_json(folder / "audit.json", audit)
        write_json(folder / "prepared.json", {"windows_sha256": digest(folder / "windows.npz", "sha256"),
                   "metadata_sha256": digest(folder / "metadata.json", "sha256")})
        print(f"S{subject:02d}: prepared {len(records)} windows", flush=True)


def metrics(y, predicted, all_records, selected_records):
    matrix = confusion_matrix(y, predicted, labels=[0, 1, 2])
    by_id = {r["trial_id"]: int(p) for r, p in zip(selected_records, predicted)}
    adjusted = np.mean([sum(by_id.get(r["trial_id"], -1) == label for r in all_records if r["label_id"] == label)
                        / sum(r["label_id"] == label for r in all_records) for label in range(3)])
    return {"balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
            "macro_f1": float(f1_score(y, predicted, labels=[0, 1, 2], average="macro", zero_division=0)),
            "confusion_matrix": matrix.tolist(), "coverage": len(y) / len(all_records),
            "coverage_adjusted_balanced_correct_fraction": float(adjusted),
            "rest_false_movement_fraction": float(matrix[0, 1:].sum() / matrix[0].sum()),
            "per_class_recall": (matrix.diagonal() / matrix.sum(axis=1)).tolist(),
            "test_counts": dict(Counter(r["label"] for r in selected_records))}


def evaluate(config, output, with_cleaner):
    if (output / "comparison.json").exists():
        raise FileExistsError("This test has already been scored. Use a new output directory for a repeat.")
    data = {}
    for subject in config["subjects"]:
        folder = output / f"subject_{subject:03d}"
        checkpoint = read_json(folder / "prepared.json")
        if any(digest(folder / name, "sha256") != checkpoint[key] for name, key in
               [("windows.npz", "windows_sha256"), ("metadata.json", "metadata_sha256")]):
            raise ValueError("Prepared inputs changed.")
        with np.load(folder / "windows.npz", allow_pickle=False) as arrays:
            data[subject] = {name: arrays[name] for name in arrays.files}
        data[subject]["records"] = read_json(folder / "metadata.json")
    write_json(output / "evaluation_started.json", {
        "utc": datetime.now(timezone.utc).isoformat(), "protocol_sha256": digest(output / "protocol.json", "sha256"),
        "source_sha256": {name: digest(Path(name), "sha256") for name in
                          ("eeg_decoder/ofner2017.py", "eeg_decoder/ofner_download.py", "eeg_decoder/compare_subjects.py")},
        "versions": {name: version(name) for name in ("numpy", "mne", "scikit-learn", "pyriemann", "autoreject")},
    })
    summary = []
    for subject in [None, *config["subjects"]]:
        scope = "pooled" if subject is None else f"subject_{subject:03d}"
        subjects = config["subjects"] if subject is None else [subject]
        total = [r for s in subjects for r in data[s]["records"] if r["run"] in config["test_runs"]]
        shared_ids = {data[s]["records"][i]["trial_id"] for s in subjects
                      for i in data[s].get("kept_indices", np.arange(len(data[s]["records"])))
                      if data[s]["records"][i]["run"] in config["test_runs"]}
        for preprocessing in (["causal", "cleaned"] if with_cleaner else ["causal"]):
            records = [r for s in subjects for i, r in enumerate(data[s]["records"])
                       if preprocessing == "causal" or i in data[s]["kept_indices"]]
            X = np.concatenate([data[s][preprocessing] for s in subjects])
            train = np.array([i for i, r in enumerate(records) if r["run"] in config["training_runs"]])
            test = np.array([i for i, r in enumerate(records) if r["run"] in config["test_runs"]])
            y = np.array([r["label_id"] for r in records])
            if set(y[train]) != {0, 1, 2} or set(y[test]) != {0, 1, 2}:
                raise ValueError("Every class must survive in train and test.")
            for family in ("csp", "tangent"):
                estimator = build_model(config) if family == "csp" else build_riemannian_model()
                estimator.fit(X[train], y[train])
                prediction = estimator.predict(X[test])
                probability = estimator.predict_proba(X[test])
                test_records = [records[i] for i in test]
                result = metrics(y[test], prediction, total, test_records)
                shared = np.array([r["trial_id"] in shared_ids for r in test_records])
                result["shared_accepted_balanced_accuracy"] = float(balanced_accuracy_score(y[test][shared], prediction[shared]))
                destination = output / scope / f"{family}_{preprocessing}"
                destination.mkdir(parents=True, exist_ok=True)
                joblib.dump({"model": estimator, "config": config, "dataset": "Ofner2017",
                             "class_names": config["class_names"], "preprocessing": preprocessing,
                             "calibration_subject": subject}, destination / "model.joblib")
                write_json(destination / "metrics.json", result)
                write_json(destination / "training_trial_ids.json", [records[i]["trial_id"] for i in train])
                write_json(destination / "predictions.json", [{**r, "prediction": int(p),
                           "probabilities": proba.tolist()} for r, p, proba in zip(test_records, prediction, probability)])
                summary.append({"scope": scope, "family": family, "preprocessing": preprocessing, **result})
                print(f"{scope} {family} {preprocessing}: BA={result['balanced_accuracy']:.1%}, coverage={result['coverage']:.1%}", flush=True)
    write_json(output / "comparison.json", summary)
    write_report(config, output, summary, with_cleaner)


def write_report(config, output, summary, with_cleaner):
    lines = ["# Ofner2017 initial three-class imagery experiment", "",
             "Class order: REST, HAND_OPEN, HAND_CLOSE. Participants 1-5. Train runs 1-8, test runs 9-10. Native 512 Hz, causal 8-30 Hz baseline, nine central EEG channels. Chance BA: 33.3%.", "",
             "| Model | Family | Processing | BA | Macro F1 | Rest false movement | Coverage | Coverage-adjusted score | BA on shared test windows |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in summary:
        lines.append(f"| {row['scope']} | {row['family']} | {row['preprocessing']} | {row['balanced_accuracy']:.1%} | {row['macro_f1']:.3f} | {row['rest_false_movement_fraction']:.1%} | {row['coverage']:.1%} | {row['coverage_adjusted_balanced_correct_fraction']:.1%} | {row['shared_accepted_balanced_accuracy']:.1%} |")
    lines += ["", "## Mean individual model results", "",
              "| Family | Processing | Mean BA | Mean rest false movement | Mean coverage-adjusted score |",
              "|---|---|---:|---:|---:|"]
    for family in ("csp", "tangent"):
        for preprocessing in (["causal", "cleaned"] if with_cleaner else ["causal"]):
            group = [r for r in summary if r["scope"] != "pooled" and r["family"] == family and r["preprocessing"] == preprocessing]
            values = [np.mean([r[key] for r in group]) for key in
                      ("balanced_accuracy", "rest_false_movement_fraction", "coverage_adjusted_balanced_correct_fraction")]
            lines.append(f"| {family} | {preprocessing} | {values[0]:.1%} | {values[1]:.1%} | {values[2]:.1%} |")
    if with_cleaner:
        lines += ["", "## Cleaning audit", "",
                  "| Participant | ICA exclusions | Pre-ICA windows kept | Test windows repaired | Test windows rejected | Kept test windows with unrepaired flags |",
                  "|---|---|---:|---:|---:|---:|"]
        for subject in config["subjects"]:
            folder = output / f"subject_{subject:03d}"
            review = read_json(folder / "ica_review.json")
            log = read_json(folder / "rejection_log.json")
            test = [r for r in log if r["run"] in config["test_runs"]]
            kept = [r for r in test if not r["rejected"]]
            repaired = sum(bool(r["interpolated_channels"]) for r in kept)
            residual = sum(bool(set(r["flagged_channels"]) - set(r["interpolated_channels"])) for r in kept)
            lines.append(f"| S{subject:02d} | {review['excluded_components']} | {len(review['fit_trial_ids'])} | {repaired} | {len(test)-len(kept)} | {residual} |")
    lines += ["", "The cleaner combines offline filtering, full-cap reference, EOG-assisted ICA and fixed-voltage AutoReject with spline repair. Both families retain their original covariance settings. Models are retrained on Ofner; this is calibrated within-person evaluation and pooled same-person evaluation. It is not a reproduction of the original paper's slow-potential method. Test results become exploratory after this inspection. No wrist-flexion or fingertip-opposition classes are inferred."]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pooled = [r for r in summary if r["scope"] == "pooled"]
    fig, axes = plt.subplots(1, len(pooled), figsize=(4 * len(pooled), 4), squeeze=False, constrained_layout=True)
    for ax, row in zip(axes[0], pooled):
        matrix = np.array(row["confusion_matrix"])
        normalized = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{matrix[i, j]}\n{normalized[i, j]:.0%}", ha="center", va="center",
                        color="white" if normalized[i, j] > .5 else "black")
        names = ["REST", "OPEN", "CLOSE"]
        ax.set(xticks=range(3), yticks=range(3), xticklabels=names, yticklabels=names,
               xlabel="Predicted", ylabel="True", title=f"{row['family']} / {row['preprocessing']}\nBA {row['balanced_accuracy']:.1%}")
    fig.savefig(output / "confusion_matrices.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/ofner2017.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cleaner", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    mne.set_log_level("WARNING")
    with threadpool_limits(limits=1):
        prepare(config, args.output, args.cleaner)
        if not args.prepare_only:
            evaluate(config, args.output, args.cleaner)


if __name__ == "__main__":
    main()
