"""A separate plotting process follows the hand's clock without driving it."""

import multiprocessing as mp
from pathlib import Path
from queue import Empty, Full

import numpy as np

from .commands import Command
from .eeg_replay import SignalReplay, spectrum


class EEGFigure:
    def __init__(self, replay):
        import matplotlib.pyplot as plt
        self.replay = replay
        self.fig = plt.figure(figsize=(11, 7), layout="constrained")
        grid = self.fig.add_gridspec(2, 2, height_ratios=[1.3, 1])
        self.trace = self.fig.add_subplot(grid[0, :])
        self.psd = self.fig.add_subplot(grid[1, 0])
        self.power = self.fig.add_subplot(grid[1, 1])
        self.title = self.fig.suptitle("", fontsize=10)
        names = replay.metadata["channels"]
        self.picks = [names.index(name) for name in ("C3", "Cz", "C4") if name in names]
        if not self.picks:
            self.picks = list(range(min(3, len(names))))
        self.names = [names[i] for i in self.picks]
        self.fig.canvas.manager.set_window_title("EEG monitor | RUKA-v2 synchronized replay")

    def draw(self, trial, seconds, command, pose_error):
        replay = self.replay
        row = replay.metadata["trials"][trial]
        times, samples = replay.past(trial, seconds)
        displayed = samples[self.picks] * 1e6
        for ax in (self.trace, self.psd, self.power):
            ax.clear()
            ax.grid(alpha=.2)
        if displayed.shape[-1]:
            centered = displayed - displayed.mean(axis=-1, keepdims=True)
            spacing = max(30., float(np.quantile(np.abs(centered), .98)) * 2.5)
            offsets = np.arange(len(self.picks))[::-1] * spacing
            for name, data, offset in zip(self.names, centered, offsets):
                self.trace.plot(times, data + offset, label=name, lw=.8)
            self.trace.set_yticks(offsets, self.names)
            self.trace.set_ylabel(f"Centered traces (uV); spacing {spacing:.0f} uV")
        self.trace.set_xlim(max(0, seconds - 4), max(4, seconds))
        self.trace.set_xlabel(("Loop time" if replay.metadata.get("continuous") else "Episode time") + " (s); only samples already replayed")
        self.trace.set_title("Original samples" if replay.metadata["mode"] == "recorded" else "SYNTHETIC Ofner-derived surrogates")
        markers = [("cue_seconds", "#536ea5", "Task cue"),
                   ("decision_seconds", "#bd6331", "Command available")]
        if replay.metadata.get("continuous"):
            for event in row["command_events"]:
                if max(0, seconds - 4) <= event["seconds"] <= seconds:
                    self.trace.axvline(event["seconds"], color="#bd6331", ls="--",
                                       label=f"DEMO {Command(event['command']).name}")
        else:
            for key, color, label in markers:
                self.trace.axvline(row[key], color=color, ls="--", label=label)
        self.trace.legend(loc="upper left", fontsize=8, ncols=3)
        estimate = spectrum(samples[self.picks], replay.fs)
        if estimate is not None:
            frequencies, psd, bands = estimate
            use = (frequencies >= .25) & (frequencies <= 40)
            for name, values in zip(self.names, psd):
                self.psd.plot(frequencies[use], 10 * np.log10(np.maximum(values[use], 1e-20)), label=name)
            self.psd.legend(fontsize=8)
            self.power.bar(np.arange(len(bands)), list(bands.values()), color=["#536ea5", "#4c927d", "#bb8653", "#829b52"])
            self.power.set_xticks(np.arange(len(bands)), list(bands), rotation=18, ha="right", fontsize=8)
            self.power.set_yscale("symlog", linthresh=.01)
            self.power.set_ylim(0, max(.1, max(bands.values()) * 2))
        else:
            self.psd.text(.5, .5, "Collecting at least 1 second of signal", ha="center", transform=self.psd.transAxes)
        self.psd.set(xlabel="Frequency (Hz)", ylabel="PSD (dB re 1 uV²/Hz)", xlim=(0, 40),
                     title="Trailing Welch spectrum (up to 4 s)")
        self.power.set(ylabel="Mean channel power (uV²)", title="Display band power (bands overlap)")
        mode = "RECORDED / saved decoder" if replay.metadata["mode"] == "recorded" else "SYNTHETIC / " + ("scheduled DEMO commands" if replay.metadata.get("demo_commands") else "HOLD, no decoder inference")
        if replay.metadata.get("continuous"):
            segment = next((s for s in replay.metadata.get("segments", [])
                            if s["start_seconds"] <= seconds < s["stop_seconds"]), None)
            if segment:
                condition = ["REST", "OPEN", "CLOSE"][segment["source_condition"]]
                mode += f" | template S{segment['source_subject']:03d} / {condition}"
        score = row.get("movement_score") if seconds >= row["decision_seconds"] else None
        score_text = f" | P(active)={score:.2f}" if score is not None else ""
        self.title.set_text(f"{mode}\n{row['trial_id']} | t={seconds:.2f}s | Hand: {Command(command).name}{score_text} | pose error={pose_error:.3f}")
        self.fig.canvas.draw_idle()


def _plot_process(path, frames, stop):
    # Tk and pyplot live only in this process's main thread on Windows.
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    plot = EEGFigure(SignalReplay.load(path))

    def update():
        if stop.is_set():
            plt.close(plot.fig)
            return
        latest = None
        while True:
            try:
                latest = frames.get_nowait()
            except Empty:
                break
        if latest is not None:
            plot.draw(*latest)

    timer = plot.fig.canvas.new_timer(interval=150)
    timer.add_callback(update)
    timer.start()
    try:
        plt.show()
    finally:
        stop.set()


class EEGMonitor:
    def __init__(self, path):
        context = mp.get_context("spawn")
        self.frames = context.Queue(maxsize=2)
        self.stop = context.Event()
        self.process = context.Process(target=_plot_process, args=(str(Path(path).resolve()), self.frames, self.stop))

    def start(self):
        self.process.start()

    def publish(self, trial, seconds, command, pose_error):
        try:
            self.frames.put_nowait((trial, seconds, int(command), pose_error))
        except Full:
            pass  # Drop display updates rather than delaying the simulator.

    def close(self):
        self.stop.set()
        if self.process.pid is not None:
            self.process.join(timeout=3)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=2)
        self.frames.close()


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Render a reproducible EEG-monitor snapshot without opening either window.")
    parser.add_argument("--eeg-replay", required=True)
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--time", type=float, default=8.)
    parser.add_argument("--snapshot", required=True)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    replay = SignalReplay.load(args.eeg_replay)
    plot = EEGFigure(replay)
    plot.draw(args.trial, args.time, replay.command_at(args.trial, args.time), 0.)
    output = Path(args.snapshot)
    output.parent.mkdir(parents=True, exist_ok=True)
    plot.fig.savefig(output, dpi=130)
    plt.close(plot.fig)


if __name__ == "__main__":
    main()
