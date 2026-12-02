import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from mujoco_hand.commands import Command
from mujoco_hand.eeg_replay import SignalReplay, spectrum


def example_replay():
    fs = 512
    time = np.arange(9 * fs) / fs
    samples = (10e-6 * np.sin(2 * np.pi * 20 * time))[None, None, :]
    return SignalReplay(samples, {"format_version": 1, "mode": "recorded", "units": "V",
                                 "sample_rate_hz": fs, "channels": ["C3"],
                                 "trials": [{"trial_id": "one", "cue_seconds": 4., "decision_seconds": 7.,
                                             "command": 1, "movement_score": .8}]})


class SignalReplayTests(unittest.TestCase):
    def test_clock_excludes_future_samples_and_delays_command(self):
        replay = example_replay()
        self.assertEqual(replay.command_at(0, 6.999), Command.HOLD)
        self.assertEqual(replay.command_at(0, 7.), Command.OPEN)
        times, past = replay.past(0, 2.01)
        self.assertTrue(np.all(times < 2.01))
        np.testing.assert_array_equal(past, replay.samples[0, :, :replay.end_sample(2.01)])
        replay.samples[..., replay.end_sample(2.01):] = 999.
        np.testing.assert_array_equal(past, replay.past(0, 2.01)[1])

    def test_welch_frequency_units_and_integrated_power(self):
        replay = example_replay()
        result = spectrum(replay.samples[0, :, :4 * 512], replay.fs)
        frequencies, psd, bands = result
        self.assertAlmostEqual(float(frequencies[psd[0].argmax()]), 20., places=6)
        # 10 uV peak sine -> 50 uV^2 mean-square power.
        self.assertAlmostEqual(bands["Child beta 15-25"], 50., places=3)
        self.assertLess(bands["MRCP 0.3-3"], 1e-6)
        self.assertIsNone(spectrum(replay.samples[0, :, :100], replay.fs))

    def test_bundle_roundtrip_and_reject_unsafe_synthetic_commands(self):
        replay = example_replay()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "signals.npz"
            replay.save(path)
            restored = SignalReplay.load(path)
            np.testing.assert_allclose(restored.samples, replay.samples)
            self.assertEqual(restored.metadata, replay.metadata)
            with self.assertRaises(FileExistsError):
                replay.save(path)
        meta = copy.deepcopy(replay.metadata)
        meta["mode"] = "synthetic"
        with self.assertRaisesRegex(ValueError, "demo"):
            SignalReplay(replay.samples, meta)

    def test_plot_hides_saved_probability_until_decision_time(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from mujoco_hand.eeg_monitor import EEGFigure
        plot = EEGFigure(example_replay())
        try:
            plot.draw(0, 6., Command.HOLD, .2)
            self.assertNotIn("P(active)", plot.title.get_text())
            plot.draw(0, 7., Command.OPEN, .2)
            self.assertIn("P(active)=0.80", plot.title.get_text())
            self.assertEqual(plot.trace.lines[0].get_xdata().max(), (7 * 512 - 1) / 512)
        finally:
            plt.close(plot.fig)

    @unittest.skipUnless(Path("third_party/ruka_v2/scene.xml").exists(), "Build hand assets first")
    def test_physics_replay_transition_occurs_after_parent_window(self):
        from mujoco_hand.env import RukaPoseEnv
        from mujoco_hand.view import run_eeg_replay
        env = RukaPoseEnv(episode_seconds=9.)
        try:
            result = run_eeg_replay(env, example_replay(), seconds=9.1, realtime=False)
            self.assertEqual(result["transitions"], [{"trial": 0, "seconds": 7., "command": "OPEN"}])
            self.assertEqual(env.command, Command.HOLD)  # New episode resets signal and hand together.
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
