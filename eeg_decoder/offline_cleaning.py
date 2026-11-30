"""Fixed offline artifact-cleaning experiment; never suitable for live replay."""
import argparse
import json
from functools import partial
from importlib.metadata import version
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from autoreject import AutoReject
from mne.datasets import eegbci
from mne.decoding import CSP
from mne.preprocessing import ICA
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from .baseline import CLASS_NAMES, extract_windows, load_config, preprocess_run, score, write_json


def zero_phase(samples, sfreq, band, order=4):
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or not np.isfinite(samples).all():
        raise ValueError("Expected finite [channels, time] data.")
    sos = butter(order, band, fs=sfreq, btype="bandpass", output="sos")
    return sosfiltfilt(sos, samples, axis=-1)


def model(reg, n_channels):
    return Pipeline([
        ("csp", CSP(n_components=4, reg=reg, log=True, norm_trace=False,
                    rank={"eeg": n_channels - 1})),
        ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    ])


def filter_raw(raw, band):
    return raw.filter(band[0], band[1], method="iir", phase="zero",
                      iir_params={"order": 4, "ftype": "butter", "output": "sos"}, verbose=False)


def fixed_thresholds(epochs, picks, voltage, **kwargs):
    return {epochs.ch_names[p]: voltage for p in picks}


class FixedVoltageAutoReject:
    """Fixed thresholds with autoreject 0.5.1's native repair/consensus CV.

    AutoReject.fit ignores its constructor's thresh_func argument in this
    release. Use the pinned internal CV routine rather than overwrite learned
    thresholds after selection (which would invalidate the selection).
    """

    def __init__(self, settings):
        self.settings = settings

    def fit(self, epochs):
        if version("autoreject") != "0.5.1":
            raise RuntimeError("Fixed-voltage adapter requires autoreject==0.5.1.")
        from autoreject.autoreject import _run_local_reject_cv
        voltage = float(self.settings["autoreject_threshold_uv"]) * 1e-6
        if not np.isfinite(voltage) or voltage <= 0:
            raise ValueError("Voltage threshold must be positive and finite.")
        picks = mne.pick_types(epochs.info, eeg=True, exclude="bads")
        candidates = self.settings["autoreject_interpolate"]
        cap = int(np.floor(len(picks) * self.settings["autoreject_max_repair_fraction"]))
        if not candidates or min(candidates) < 1 or max(candidates) > cap:
            raise ValueError("Interpolation grid exceeds the channel repair cap.")
        consensus = self.settings["autoreject_consensus"]
        if not consensus or min(consensus) <= 0 or max(consensus) > 1:
            raise ValueError("Consensus must be in (0, 1].")
        self.local_, loss = _run_local_reject_cv(
            epochs, partial(fixed_thresholds, voltage=voltage), picks,
            candidates, KFold(self.settings["autoreject_cv"]), consensus,
            None, False)
        average = loss.mean(axis=-1)
        if not np.isfinite(average).any():
            raise ValueError("No valid repair/consensus candidate survived training CV.")
        i, j = np.unravel_index(average.argmin(), average.shape)
        self.local_.consensus_["eeg"] = consensus[i]
        self.local_.n_interpolate_["eeg"] = candidates[j]
        self.threshes_ = self.local_.threshes_
        self.consensus_ = self.local_.consensus_
        self.n_interpolate_ = self.local_.n_interpolate_
        self.loss_ = {"eeg": loss}
        self.processor_ = AutoReject(verbose=False)
        for name in ("threshes_", "consensus_", "n_interpolate_", "loss_"):
            setattr(self.processor_, name, getattr(self, name))
        self.processor_.picks_ = picks
        self.processor_.dots = None
        self.processor_.local_reject_ = {"eeg": self.local_}
        return self

    def get_reject_log(self, epochs):
        return self.processor_.get_reject_log(epochs)

    def transform(self, epochs, return_log=False):
        return self.processor_.transform(epochs, return_log=return_log)


def autoreject_model(settings):
    if settings.get("autoreject_threshold_uv") is not None:
        return FixedVoltageAutoReject(settings)
    return AutoReject(n_interpolate=settings["autoreject_interpolate"],
                      consensus=settings["autoreject_consensus"],
                      cv=settings["autoreject_cv"], thresh_method="random_search",
                      random_state=settings["random_state"], n_jobs=1, verbose=False)


def assert_training_records(records):
    if not records or any(r["run"] not in (4, 8) or r["subject"] not in range(1, 6) for r in records):
        raise ValueError("Cleaning fit accepts only development subjects 1-5, runs 4/8.")


def fit_repair(epochs, records, settings):
    assert_training_records(records)
    if len(epochs) != len(records):
        raise ValueError("Cleaning epochs and records are misaligned.")
    return autoreject_model(settings).fit(epochs)


def coverage_metrics(predictions, total):
    by_id = {p["trial_id"]: p["prediction"] for p in predictions}
    if len(by_id) != len(predictions) or not set(by_id) <= {r["trial_id"] for r in total}:
        raise ValueError("Duplicate or unexpected prediction IDs.")
    if {r["label_id"] for r in total} != {0, 1}:
        raise ValueError("Coverage scoring requires both reference classes.")
    correct = np.mean([sum(by_id.get(r["trial_id"], -1) == label for r in total if r["label_id"] == label)
                       / sum(r["label_id"] == label for r in total) for label in (0, 1)])
    return {"test_coverage": len(predictions)/len(total),
            "coverage_adjusted_balanced_correct_fraction": float(correct)}


def epoch_runs(raws, config, subject):
    arrays, records = [], []
    for run, raw in raws.items():
        annotations = [dict(onset=float(o), duration=float(d), description=str(c))
                       for o, d, c in zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description)]
        data, metadata, _ = extract_windows(raw.get_data(), annotations, subject, run, config)
        arrays.append(data)
        records.extend(metadata)
    return mne.EpochsArray(np.concatenate(arrays), next(iter(raws.values())).info.copy(),
                           tmin=0, baseline=None, verbose=False), records


def reject_audit(log, records):
    return [{**record, "rejected": bool(log.bad_epochs[i]),
             "interpolated_channels": [log.ch_names[j] for j in np.flatnonzero(log.labels[i] == 2)],
             "flagged_channels": [log.ch_names[j] for j in np.flatnonzero(log.labels[i] >= 1)]}
            for i, record in enumerate(records)]


def diagnostic_plot(subject, before, after, repaired, records, log, channels, folder):
    selected = [before.ch_names.index(ch) for ch in channels]
    # Pick by pre-cleaning amplitude, without using class or classifier output.
    original = before.get_data()[:, selected]
    worst = int(np.argmax(np.ptp(original, axis=-1).max(axis=1)))
    trial = records[worst]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    for ax, data, title in zip(axes, [original[worst], after.get_data()[worst, selected], None],
                               ["Before ICA / repair", "ICA before repair", "ICA + spline repair"]):
        if data is None:
            kept = np.flatnonzero(~log.bad_epochs)
            found = np.flatnonzero(kept == worst)
            if not len(found):
                ax.text(.5, .5, "Rejected: no command", ha="center", transform=ax.transAxes)
                ax.set_title(title)
                continue
            data = repaired.get_data()[found[0], selected]
        data = data - data.mean(axis=0)
        t = np.arange(data.shape[-1]) / before.info["sfreq"]
        for ch, values in enumerate(data):
            ax.plot(t, values * 1e6 + (len(channels)-ch-1)*100, lw=.7)
        ax.set_yticks(np.arange(len(channels))*100, list(reversed(channels)))
        ax.set(title=title, xlabel="Seconds in window")
    fig.suptitle(f"S{subject:03d} largest pre-cleaning window: {trial['trial_id']} | 100 uV spacing")
    fig.savefig(folder / "cleaning_example.png", dpi=130)
    plt.close(fig)


def clean_subject(subject, base, settings, folder):
    folder.mkdir(parents=True, exist_ok=True)
    raws, controls = {}, {"causal": [], "zero_phase": []}
    for run in (4, 8, 12):
        path = Path(base["data_dir"]) / "MNE-eegbci-data/files/eegmmidb/1.0.0" / f"S{subject:03d}" / f"S{subject:03d}R{run:02d}.edf"
        raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
        eegbci.standardize(raw)
        raw.set_montage("colin27_1005")
        if raw.info["sfreq"] != base["sample_rate_hz"] or len(raw.ch_names) != 64:
            raise ValueError("Unexpected recording layout.")
        channels = [raw.ch_names.index(ch) for ch in base["channels"]]
        data = raw.get_data()[channels]
        controls["causal"].append(preprocess_run(data, base))
        controls["zero_phase"].append(zero_phase(data-data.mean(axis=0), raw.info["sfreq"], base["bandpass_hz"]))
        filter_raw(raw, settings.get("ica_fit_bandpass_hz", [1, 40]))
        raw.set_eeg_reference("average", projection=False, verbose=False)
        raws[run] = raw
    training_raws = {run: raws[run] for run in (4, 8)}
    training, fit_records = epoch_runs(training_raws, base, subject)
    assert_training_records(fit_records)
    print(f"S{subject:03d}: pre-ICA AutoReject", flush=True)
    pre = fit_repair(training, fit_records, settings)
    pre_log = pre.get_reject_log(training)
    good = np.flatnonzero(~pre_log.bad_epochs)
    if len(good) < 20:
        raise ValueError("Too few training epochs for a reliable ICA fit.")
    print(f"S{subject:03d}: ICA on {len(good)} training epochs", flush=True)
    ica = ICA(n_components=settings["ica_components"], method=settings["ica_method"],
              random_state=settings["random_state"], max_iter=settings["ica_max_iter"])
    ica.fit(training[good], verbose=False)
    if ica.n_iter_ >= settings["ica_max_iter"]:
        raise RuntimeError("ICA did not converge; inspect rather than silently applying it.")
    correlations = []
    for proxy in ("Fp1", "Fp2"):
        _, values = ica.find_bads_eog(training[good], ch_name=proxy,
                                    threshold=settings["ica_frontal_correlation_threshold"],
                                    measure="correlation", verbose=False)
        correlations.append(np.abs(values))
    proxy_scores = np.max(correlations, axis=0)
    candidates = np.argsort(proxy_scores)[::-1]
    ica.exclude = [int(i) for i in candidates if proxy_scores[i] >= settings["ica_frontal_correlation_threshold"]][:settings["ica_max_exclusions"]]
    fig = ica.plot_components(picks=candidates[:4], show=False)
    fig.savefig(folder / "ica_candidates.png", dpi=130)
    plt.close(fig)
    # These are proxy-based provisional exclusions, not verified ocular labels.
    ica.save(folder / "cleaning-ica.fif", overwrite=True, verbose=False)
    write_json(folder / "ica_review.json", {
        "excluded_components": ica.exclude, "max_abs_frontal_correlations": proxy_scores.tolist(),
        "fit_trial_ids": [fit_records[i]["trial_id"] for i in good],
        "n_iter": int(ica.n_iter_), "method": settings["ica_method"],
        "rule": f"Provisional Fp1/Fp2 correlation >= {settings['ica_frontal_correlation_threshold']}, at most {settings['ica_max_exclusions']}; no dedicated EOG available."})
    before_raws, after_raws = {}, {}
    for run, raw in raws.items():
        before = filter_raw(raw.copy(), [8, 30])
        cleaned = ica.apply(raw.copy(), verbose=False)
        filter_raw(cleaned, [8, 30])
        before_raws[run], after_raws[run] = before, cleaned
    after_training, after_fit_records = epoch_runs({r: after_raws[r] for r in (4, 8)}, base, subject)
    assert_training_records(after_fit_records)
    print(f"S{subject:03d}: post-ICA AutoReject", flush=True)
    repair = fit_repair(after_training, after_fit_records, settings)
    before, records = epoch_runs(before_raws, base, subject)
    after, check_records = epoch_runs(after_raws, base, subject)
    if records != check_records:
        raise ValueError("Pre/post records differ.")
    cleaned, log = repair.transform(after, return_log=True)
    kept = np.flatnonzero(~log.bad_epochs)
    repaired = cleaned.copy().pick(base["channels"])
    repaired.reorder_channels(base["channels"])
    X = repaired.get_data()
    X -= X.mean(axis=1, keepdims=True)
    selected_records = [records[i] for i in kept]
    joblib.dump({"pre_ica_autoreject": pre, "post_ica_autoreject": repair,
                 "config": settings, "decoder_channels": base["channels"]}, folder / "cleaners.joblib")
    write_json(folder / "pre_ica_rejection.json", reject_audit(pre_log, fit_records))
    write_json(folder / "rejection_log.json", reject_audit(log, records))
    write_json(folder / "cleaning_fit.json", {"subject": subject, "fit_trial_ids": [r["trial_id"] for r in fit_records],
               "post_fit_trial_ids": [r["trial_id"] for r in after_fit_records],
               "thresholds_volts": {k: float(v) for k, v in repair.threshes_.items()},
               "n_interpolate": int(repair.n_interpolate_["eeg"]), "consensus": float(repair.consensus_["eeg"]),
               "ica_fit_bandpass_hz": settings.get("ica_fit_bandpass_hz", [1, 40]),
               "pre_thresholds_volts": {k: float(v) for k, v in pre.threshes_.items()},
               "pre_n_interpolate": int(pre.n_interpolate_["eeg"]),
               "pre_consensus": float(pre.consensus_["eeg"])})
    diagnostic_plot(subject, before, after, cleaned, records, log, base["channels"], folder)
    # Raw controls use the same annotation/window builder, with nine-channel info.
    control_arrays = {}
    for name, runs in controls.items():
        blocks = []
        for run, samples in zip((4, 8, 12), runs):
            ann = [dict(onset=float(o), duration=float(d), description=str(c)) for o, d, c in zip(raws[run].annotations.onset, raws[run].annotations.duration, raws[run].annotations.description)]
            block, metadata, _ = extract_windows(samples, ann, subject, run, base)
            blocks.append(block)
        control_arrays[name] = np.concatenate(blocks)
    np.savez_compressed(folder / "windows.npz", clean=X, causal=control_arrays["causal"], zero_phase=control_arrays["zero_phase"], kept_indices=kept)
    write_json(folder / "metadata.json", records)
    return dict(records=records, clean_records=selected_records, clean=X, controls=control_arrays)


def evaluate(X, records, estimator, folder, *, replay_metadata=None):
    train_ids = np.array([i for i, r in enumerate(records) if r["run"] in (4, 8)])
    test_ids = np.array([i for i, r in enumerate(records) if r["run"] == 12])
    y = np.array([r["label_id"] for r in records])
    if any(set(y[ids]) != {0, 1} for ids in (train_ids, test_ids)):
        raise ValueError("Both classes must survive in train and test.")
    estimator.fit(X[train_ids], y[train_ids])
    predicted = estimator.predict(X[test_ids])
    folder.mkdir(parents=True, exist_ok=True)
    artifact = estimator if replay_metadata is None else {**replay_metadata, "model": estimator}
    joblib.dump(artifact, folder / "model.joblib")
    report = {"scores": score(y[test_ids], predicted),
              "training_trial_ids": [records[i]["trial_id"] for i in train_ids],
              "test_trial_ids": [records[i]["trial_id"] for i in test_ids],
              "predictions": [{**records[i], "prediction": int(p)} for i, p in zip(test_ids, predicted)]}
    write_json(folder / "metrics.json", report)
    return report


def write_report(summary, output):
    lines = ["# Fixed offline cleaning experiment", "", "Provisional frontal-proxy ICA exclusions require visual review. No dedicated EOG. AutoReject is experimental, not established optimal. ICA and both AutoReject stages fit runs 4/8 only. No CSP hyperparameter search. Run 12 is exploratory. Offline filtering uses future samples and can smear transients across annotations.", "", "| Model | Arm | Accepted BA | Test coverage | BA on shared accepted windows | Coverage-adjusted correct fraction |", "|---|---|---:|---:|---:|---:|"]
    for r in summary:
        lines.append(f"| {r['scope']} | {r['arm']} | {r['scores']['balanced_accuracy']:.1%} | {r['test_coverage']:.1%} | {r['shared_accepted_scores']['balanced_accuracy']:.1%} | {r['coverage_adjusted_balanced_correct_fraction']:.1%} |")
    lines += ["", "Rejected windows are abstentions; coverage-adjusted correct fraction counts these as unsuccessful trials. Shared accepted-window scores compare the controls with cleaned data on identical test IDs, while their training sets may differ. ICA/spline repair/full-cap reference effects are combined in the full arm. Ledoit-Wolf shrinks covariance, not sample amplitudes. See docs/offline_cleaning.md for protocol and sources.", "", "## Retention and ICA review", "", "| Participant | Train rest kept | Train imagery kept | Test rest kept | Test imagery kept | Provisional ICA exclusions |", "|---|---:|---:|---:|---:|---|"]
    for path in sorted(output.glob("subject_*/rejection_log.json")):
        records = json.loads(path.read_text())
        review = json.loads((path.parent / "ica_review.json").read_text())
        counts = []
        for runs in ((4, 8), (12,)):
            for label in (0, 1):
                group = [r for r in records if r["run"] in runs and r["label_id"] == label]
                counts.append(f"{sum(not r['rejected'] for r in group)}/{len(group)}")
        lines.append(f"| {path.parent.name} | " + " | ".join(counts) + f" | {review['excluded_components']} |")
    config_path = output / "config.json"
    if config_path.exists():
        settings = json.loads(config_path.read_text())["offline"]
        lines += ["", "## Cleaning settings", "",
                  f"Voltage threshold: {settings.get('autoreject_threshold_uv', 'learned per channel')} microvolts peak-to-peak (fixed when numeric), at both pre-ICA and post-ICA stages.",
                  f"ICA fitting band: {settings.get('ica_fit_bandpass_hz', [1, 40])} Hz; the original experiment already used the 1 Hz high-pass.",
                  f"Repair candidates: {settings['autoreject_interpolate']}; consensus candidates: {settings['autoreject_consensus']}.",
                  "", "A repair limit does not cap the number of flagged channels in a retained window. Standard AutoReject may leave some flagged channels unrepaired when the consensus rejection threshold is not reached.",
                  "", "| Participant | Pre-ICA repair / consensus | Post-ICA repair / consensus | Test windows kept with unrepaired flags | Maximum repaired channels per kept test window |", "|---|---|---|---:|---:|"]
        for path in sorted(output.glob("subject_*/cleaning_fit.json")):
            fit = json.loads(path.read_text())
            if "pre_n_interpolate" not in fit:
                continue
            rows = json.loads((path.parent / "rejection_log.json").read_text())
            kept = [r for r in rows if r["run"] == 12 and not r["rejected"]]
            residual = sum(bool(set(r["flagged_channels"]) - set(r["interpolated_channels"])) for r in kept)
            lines.append(f"| {path.parent.name} | {fit['pre_n_interpolate']} / {fit['pre_consensus']} | {fit['n_interpolate']} / {fit['consensus']} | {residual} | {max((len(r['interpolated_channels']) for r in kept), default=0)} |")
    (output / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/offline_cleaning.json")
    args = parser.parse_args()
    base = load_config("configs/baseline.json")
    settings = json.loads(Path(args.config).read_text())
    if settings["subjects"] != [1, 2, 3, 4, 5] or settings["training_runs"] != [4, 8] or settings["exploratory_run"] != 12:
        raise ValueError("Only the development experiment is enabled.")
    output = Path(settings["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", {"baseline": base, "offline": settings})
    mne.set_log_level("WARNING")
    all_data = {}
    with threadpool_limits(limits=1):
        for subject in settings["subjects"]:
            all_data[subject] = clean_subject(subject, base, settings, output / f"subject_{subject:03d}")
        summary = []
        for scope, subjects in [("pooled", settings["subjects"])] + [(f"subject_{s:03d}", [s]) for s in settings["subjects"]]:
            records = [r for s in subjects for r in all_data[s]["records"]]
            cleaned_records = [r for s in subjects for r in all_data[s]["clean_records"]]
            allowed = {r["trial_id"] for r in cleaned_records if r["run"] == 12}
            for arm, source, reg in [("causal", "causal", .1), ("zero_phase", "zero_phase", .1),
                                     ("zero_phase_lw", "zero_phase", "ledoit_wolf"), ("clean_lw", None, "ledoit_wolf")]:
                used_records = cleaned_records if source is None else records
                X = np.concatenate([all_data[s]["clean"] if source is None else all_data[s]["controls"][source] for s in subjects])
                report = evaluate(X, used_records, model(reg, X.shape[1]), output / scope / arm)
                predictions = report["predictions"]
                shared = [p for p in predictions if p["trial_id"] in allowed]
                shared_scores = score(np.array([p["label_id"] for p in shared]), np.array([p["prediction"] for p in shared]))
                total = [r for r in records if r["run"] == 12]
                row = {"scope": scope, "arm": arm, "scores": report["scores"], "shared_accepted_scores": shared_scores,
                       **coverage_metrics(predictions, total)}
                summary.append(row)
                print(f"{scope} {arm}: BA={report['scores']['balanced_accuracy']:.3f}, coverage={row['test_coverage']:.1%}", flush=True)
    write_json(output / "comparison.json", summary)
    write_json(output / "versions.json", {n: version(n) for n in ("mne", "autoreject", "python-picard", "numpy", "scipy", "scikit-learn")})
    write_report(summary, output)


if __name__ == "__main__":
    main()
