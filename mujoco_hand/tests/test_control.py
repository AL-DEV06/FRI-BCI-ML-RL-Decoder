import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from mujoco_hand.commands import Command, load_decoder_trials
from mujoco_hand.env import RukaPoseEnv
from mujoco_hand.evaluate import measure


class CommandTests(unittest.TestCase):
    def test_decoder_output_controls_command_independent_of_truth(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.json"
            rows = [{"trial_id": "held-test", "output": 2, "label": 0, "movement_score": .8}]
            path.write_text(json.dumps(rows), encoding="utf-8")
            trial = load_decoder_trials(path)[0]
            self.assertEqual(trial.command, Command.CLOSE)
            self.assertEqual(trial.truth, Command.HOLD)
            rows[0]["label"] = 1
            path.write_text(json.dumps(rows), encoding="utf-8")
            self.assertEqual(load_decoder_trials(path)[0].command, Command.CLOSE)


@unittest.skipUnless(Path("third_party/ruka_v2/scene.xml").exists(), "Download and build RUKA-v2 assets first")
class MuJoCoTests(unittest.TestCase):
    def setUp(self):
        self.env = RukaPoseEnv(episode_seconds=1.5)

    def tearDown(self):
        self.env.close()

    def test_hold_keeps_targets_and_command_switch_is_in_observation(self):
        env = self.env
        env.reset(seed=1, options={"command": Command.CLOSE})
        for _ in range(10):
            env.step(env.scripted_action())
        previous_targets = env.targets.copy()
        env.set_command(Command.HOLD)
        observation, _, _, _, _ = env.step(np.ones(env.action_space.shape))
        np.testing.assert_array_equal(env.targets, previous_targets)
        np.testing.assert_array_equal(observation[-3:], [1, 0, 0])
        self.assertTrue(np.isfinite(observation).all())
        env.set_command(Command.OPEN)
        observation, _, _, _, _ = env.step(env.scripted_action())
        np.testing.assert_array_equal(observation[-3:], [0, 1, 0])

    def test_scripted_controller_meets_pose_dwell_for_all_commands(self):
        from mujoco_hand.commands import DecoderTrial
        trials = [DecoderTrial(str(c), c, c, float(c != Command.HOLD)) for c in Command]
        result = measure(self.env, trials)
        self.assertEqual(result["per_class_success"], {"HOLD": 1., "OPEN": 1., "CLOSE": 1.})


if __name__ == "__main__":
    unittest.main()
