"""Reproduce pooled/individual comparison and inspect amplitude flags.

Run from the project root: python -m scripts.compare_individual_baselines
"""
import copy
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.datasets import eegbci

from eeg_decoder.baseline import load_config, preprocess_run, train, write_json


def inspect(config, records, sources, output, prepared_windows):
    """Measure all windows, then show extreme flags with full-run filtering."""
    stats, recordings = [], {}
    prepared_by_id = {r["trial_id"]: prepared_windows[i] for i, r in enumerate(records)}
    sfreq = config["sample_rate_hz"]
    for source in sources:
        subject, run = source["subject"], source["run"]
        with mne.io.read_raw_edf(source["file"], preload=True, verbose="ERROR") as raw:
            eegbci.standardize(raw)
            raw.pick(config["channels"])
            raw.reorder_channels(config["channels"])
            assert np.isclose(raw.info["sfreq"], sfreq)
            samples = raw.get_data()
            processed = preprocess_run(samples, config)
            annotations = list(zip(raw.annotations.onset.tolist(), raw.annotations.duration.tolist(), raw.annotations.description.tolist()))
        recordings[subject, run] = (samples, processed, annotations)
        for record in (r for r in records if r["subject"] == subject and r["run"] == run):
            start, end = [round(record[key] * sfreq) for key in ("window_start_seconds", "window_end_seconds")]
            np.testing.assert_allclose(processed[:, start:end], prepared_by_id[record["trial_id"]], rtol=1e-10, atol=1e-15)
            p2p = np.ptp(samples[:, start:end], axis=1) * 1e6
            filtered_p2p = np.ptp(processed[:, start:end], axis=1) * 1e6
            stats.append({**record, "raw_max_p2p_uv": float(p2p.max()),
                          "processed_max_p2p_uv": float(filtered_p2p.max()),
                          "largest_raw_channel": config["channels"][int(p2p.argmax())],
                          "flag_over_150uv": bool(p2p.max() > 150)})
    stats.sort(key=lambda row: row["raw_max_p2p_uv"], reverse=True)
    selected = {r["trial_id"]: r for r in stats[:15]}
    for subject in config["subjects"]:
        row = next(r for r in stats if r["subject"] == subject)
        selected[row["trial_id"]] = row
    plot_dir = output / "flagged_windows"
    plot_dir.mkdir(parents=True, exist_ok=True)
    for record in selected.values():
        samples, processed, annotations = recordings[record["subject"], record["run"]]
        start, end = record["window_start_seconds"], record["window_end_seconds"]
        lo, hi = max(0, start - 2), min(samples.shape[1] / sfreq, end + 2)
        a, b = round(lo * sfreq), round(hi * sfreq)
        time = np.arange(a, b) / sfreq
        fig, axes = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
        for col, (values, name) in enumerate(((samples, "Raw / original reference"), (processed, "Selected-channel mean reference + causal 8-30 Hz"))):
            ax = axes[0, col]
            for ch, channel in enumerate(config["channels"]):
                ax.plot(time, values[ch, a:b] * 1e6 + (len(config["channels"])-1-ch)*300, lw=.65)
            ax.set_yticks(np.arange(len(config["channels"]))*300, list(reversed(config["channels"])))
            ax.set_title(name + "\n300 microvolt channel spacing", fontsize=11)
            ax.axvspan(start, end, color="green", alpha=.12)
            ax.set_xlabel("Recording time (seconds)")
            ax.grid(alpha=.15)
        channel = config["channels"].index(record["largest_raw_channel"])
        ax = axes[1, 0]
        ax.plot(time, samples[channel, a:b]*1e6, label="Raw", lw=.9)
        ax.plot(time, processed[channel, a:b]*1e6, label="Processed", lw=.9)
        ax.axvspan(start, end, color="green", alpha=.12)
        ax.set(xlabel="Recording time (seconds)", ylabel="Microvolts", title=f"Largest raw excursion: {record['largest_raw_channel']}")
        ax.legend()
        ax = axes[1, 1]
        for onset, duration, code in annotations:
            if onset < hi and onset + duration > lo:
                left, right = max(lo, onset), min(hi, onset+duration)
                ax.broken_barh([(left, right-left)], (0, 1), facecolors={"T0":"#b7b7b7", "T1":"#65a9db", "T2":"#dfa34f"}.get(code, "red"))
                ax.text((left+right)/2, .5, code, ha="center", va="center")
        ax.axvline(start, color="green", ls="--")
        ax.axvline(end, color="green", ls="--")
        ax.set(xlim=(lo, hi), ylim=(0, 1), yticks=[], xlabel="Recording time (seconds)", title="EDF labels; dashed lines enclose decoder window")
        fig.suptitle(f"{record['trial_id']} | {record['source_annotation']} {record['label']}\nWindow max peak-to-peak: raw {record['raw_max_p2p_uv']:.1f}, processed {record['processed_max_p2p_uv']:.1f} microvolts", fontsize=13)
        filename = record["trial_id"].replace(":", "_") + ".png"
        fig.savefig(plot_dir / filename, dpi=120)
        plt.close(fig)
        record["plot"] = "flagged_windows/" + filename
    write_json(output / "amplitude_audit.json", stats)
    write_json(output / "selected_flags.json", list(selected.values()))
    return stats, list(selected.values())


def main():
    config = load_config("configs/baseline.json")
    source_dir = Path(config["output_dir"])
    if json.loads((source_dir / "prepared_config.json").read_text()) != config:
        raise ValueError("Run the baseline again: prepared configuration differs.")
    records = json.loads((source_dir / "metadata.json").read_text())
    audit = json.loads((source_dir / "data_audit.json").read_text())
    with np.load(source_dir / "windows.npz", allow_pickle=False) as arrays:
        X, y = arrays["X"], arrays["y"]
    if len(X) != len(records) or not np.array_equal(y, [r["label_id"] for r in records]):
        raise ValueError("Prepared data and labels do not align.")
    if config["test_subjects"]:
        raise ValueError("Comparison requires same-subject held-out-run evaluation.")
    output = Path("outputs/individual_comparison")
    output.mkdir(parents=True, exist_ok=True)
    stats, selected = inspect(config, records, audit["sources"], output, X)
    print(f"Plotted {len(selected)} extreme windows; measured all {len(stats)}.", flush=True)
    reports = {}
    for subject in [None] + config["subjects"]:
        name = "pooled" if subject is None else f"subject_{subject:03d}"
        folder = output / name
        folder.mkdir(parents=True, exist_ok=True)
        experiment = copy.deepcopy(config)
        experiment["output_dir"] = str(folder)
        if subject is not None:
            experiment["subjects"] = [subject]
        indices = [i for i, r in enumerate(records) if subject is None or r["subject"] == subject]
        subset = [records[i] for i in indices]
        np.savez_compressed(folder / "windows.npz", X=X[indices], y=y[indices])
        write_json(folder / "metadata.json", subset)
        write_json(folder / "prepared_config.json", experiment)
        write_json(folder / "config.json", experiment)
        print(f"Training {name}", flush=True)
        reports[name] = train(experiment)
        if subject is not None:
            expected = [r["trial_id"] for r in records if r["subject"] == subject and r["run"] == config["test_run"]]
            assert reports[name]["test_trial_ids"] == expected
            assert set(expected) <= set(reports["pooled"]["test_trial_ids"])
            assert not set(expected) & set(reports[name]["training_trial_ids"])
    rows = []
    for subject in config["subjects"]:
        individual = reports[f"subject_{subject:03d}"]
        pooled = reports["pooled"]["per_subject"][str(subject)]
        rows.append({"subject": subject, "individual": individual["csp_lda"], "pooled": pooled,
                     "individual_training_windows": individual["training_windows"],
                     "test_windows": individual["test_windows"]})
    write_json(output / "comparison.json", rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    positions = np.arange(len(rows))
    for ax, key, label in zip(axes, ["balanced_accuracy", "rest_false_activation_fraction"], ["Balanced accuracy", "Rest false-activation fraction"]):
        ax.bar(positions-.18, [r["pooled"][key] for r in rows], width=.36, label="Pooled")
        ax.bar(positions+.18, [r["individual"][key] for r in rows], width=.36, label="Individual")
        ax.set(xticks=positions, xticklabels=[str(r["subject"]) for r in rows], xlabel="Participant", ylabel=label, ylim=(0, 1))
        ax.legend()
    axes[0].axhline(.5, color="gray", ls="--")
    fig.savefig(output / "comparison.png", dpi=150)
    plt.close(fig)
    lines = ["# Pooled versus individual EEG baselines", "", "Identical prepared windows, channels, reference, causal filter, CSP/LDA settings and run split. Runs 4/8 train; run 12 tests. No amplitude exclusions or tuning. Pooled training uses 300 windows; individual training uses 60; each participant has 30 test windows. This comparison changes both participant composition and training-set size, so it does not isolate a causal pooling effect.", "", "| Participant | Pooled balanced accuracy | Individual balanced accuracy | Pooled rest false activation | Individual rest false activation |", "|---|---:|---:|---:|---:|"]
    for row in rows:
        p, i = row["pooled"], row["individual"]
        lines.append(f"| {row['subject']} | {p['balanced_accuracy']:.1%} | {i['balanced_accuracy']:.1%} | {p['rest_false_activation_fraction']:.1%} | {i['rest_false_activation_fraction']:.1%} |")
    for method in ("pooled", "individual"):
        lines.append(f"\nMean participant balanced accuracy ({method}): {np.mean([r[method]['balanced_accuracy'] for r in rows]):.1%}.")
    lines += ["", "## Flag inspection", "", f"Measured {len(stats)} windows; {sum(r['flag_over_150uv'] for r in stats)} exceeded an exploratory raw 150 microvolt peak-to-peak flag on at least one selected channel. Plotted the 15 largest plus each participant's largest flag (deduplicated). The threshold is not a validated rejection criterion. Raw and processed panels share 300 microvolt channel spacing. Processing is applied to the full recording before cropping; green shading marks the decoder window. Processing combines referencing and filtering, so reductions cannot be assigned to filtering alone.", "", "These are descriptive results on five participants and one test run each. Test recordings have already been inspected; results are exploratory, not a new blind evaluation. Select future artifact rules using training-only validation. Artifacts cannot be diagnosed from amplitude alone.", ""]
    lines.extend(f"- [{r['trial_id']}]({r['plot']}): raw {r['raw_max_p2p_uv']:.1f}, processed {r['processed_max_p2p_uv']:.1f} microvolts." for r in selected)
    (output / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(lines[:15]))


if __name__ == "__main__":
    main()
