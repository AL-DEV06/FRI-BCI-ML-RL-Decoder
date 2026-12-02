import copy
import unittest
from unittest.mock import patch

import numpy as np

from mujoco_hand.eeg_replay import SignalReplay
from mujoco_hand.synthetic_stream import continuous_surrogate


def make_stream(seed=97):
    fs = 128
    t = np.arange(3 * fs) / fs
    labels = np.repeat([0, 1, 2], 3)
    pool = np.stack([np.sin(2 * np.pi * (5 + label * 5) * t)[None] * 10e-6
                     for label in labels])
    samples, events, segments = continuous_surrogate(pool, labels, np.ones(9), fs, 20, seed)
    meta = {"format_version": 1, "mode": "synthetic", "units": "V", "continuous": True,
            "demo_commands": True, "sample_rate_hz": fs, "channels": ["C3"],
            "trials": [{"trial_id": "loop", "cue_seconds": 0, "decision_seconds": 1.5,
                        "command": 0, "command_events": events}]}
    return SignalReplay(samples, meta), segments


class ContinuousTests(unittest.TestCase):
    def test_slow_playback_paces_wall_time_without_changing_sample_clock(self):
        from mujoco_hand.view import pace_frame
        with patch("mujoco_hand.view.time.monotonic", return_value=10.005), patch("mujoco_hand.view.time.sleep") as sleep:
            pace_frame(10., .02, .75)
            self.assertAlmostEqual(sleep.call_args.args[0], .02 / .75 - .005)
            pace_frame(9., .02, .75)
            sleep.assert_called_with(0)

    def test_demo_hold_is_one_point_five_seconds_per_interval(self):
        replay, segments = make_stream()
        events = replay.metadata["trials"][0]["command_events"]
        for segment in segments:
            start = segment["start_seconds"]
            self.assertEqual(int(replay.command_at(0, start + 1.5 - 1 / replay.fs)), 0)
            if start + 1.5 < segment["stop_seconds"]:
                self.assertIn({"seconds": start + 1.5, "command": segment["source_condition"]}, events)
                self.assertEqual(int(replay.command_at(0, start + 1.5)), segment["source_condition"])

    def test_reproducibility_source_condition_and_smooth_loop(self):
        replay, segments = make_stream()
        repeat, repeated_segments = make_stream()
        changed, _ = make_stream(98)
        np.testing.assert_array_equal(replay.samples, repeat.samples)
        self.assertEqual(segments, repeated_segments)
        self.assertFalse(np.array_equal(replay.samples, changed.samples))
        np.testing.assert_array_equal(replay.samples[..., 0], replay.samples[..., -1])
        for segment in segments:
            for tile in segment["tiles"]:
                self.assertEqual(tile["source_index"] // 3, segment["source_condition"])

    def test_schedule_never_releases_future_commands_and_rejects_unlabeled_events(self):
        replay, _ = make_stream()
        events = replay.metadata["trials"][0]["command_events"]
        for index, event in enumerate(events[1:], 1):
            self.assertEqual(int(replay.command_at(0, event["seconds"] - 1 / replay.fs)), events[index - 1]["command"])
            self.assertEqual(int(replay.command_at(0, event["seconds"])), event["command"])
        meta = copy.deepcopy(replay.metadata)
        meta["demo_commands"] = False
        with self.assertRaisesRegex(ValueError, "demo"):
            SignalReplay(replay.samples, meta)

    def test_simulation_wrap_preserves_hand_state(self):
        from mujoco_hand.env import RukaPoseEnv
        from mujoco_hand.view import run_eeg_replay
        replay, _ = make_stream()
        env = RukaPoseEnv(episode_seconds=replay.duration)
        try:
            with patch.object(env, "reset", wraps=env.reset) as reset:
                result = run_eeg_replay(env, replay, seconds=45, realtime=False)
                self.assertEqual(reset.call_count, 1)
                self.assertEqual(result["steps"], round(45 / env.control_seconds))
                self.assertTrue(np.isfinite(env.data.qpos).all())
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
