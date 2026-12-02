import copy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from mujoco_hand.dual_eeg_sampler import (HAND, WRIST, INTENTS, LABELS, ROOT, DualEEGTrialSampler,
                                         parse_rows, verify_files)
from mujoco_hand.dual_bci_env import DualBCIEnv, load_config


AVAILABLE = (ROOT / "outputs/hand_grasp_reference9_car_v1/artifact_manifest.json").exists() and (ROOT / "third_party/ruka_v2/scene.xml").exists()


def fake_rows(task):
    rows = []
    for subject in range(1,6):
        for label in range(len(LABELS[task])):
            child = max(1, label)
            probability = np.full(len(LABELS[task])-1, .1)
            probability[child-1] = 1-.1*(len(probability)-1)
            row = {"task": task, "trial_id": f"{'Ofner2017' if task == HAND else 'PerezBlanco2026'}:S{subject:02d}:{label}",
                   "subject": subject, "label": label, "label_name": LABELS[task][label], "child": child,
                   "child_name": LABELS[task][child], "child_probability": probability.tolist(),
                   "output": label, "output_name": LABELS[task][label], "movement_score": .2 if label == 0 else .8}
            rows.append(row)
    return rows


class IsolationTests(unittest.TestCase):
    def test_cross_task_labels_and_raw_integers_are_rejected(self):
        for task, other in [(HAND, WRIST), (WRIST, HAND)]:
            rows = fake_rows(task)
            self.assertTrue(parse_rows(rows, task))
            with self.assertRaisesRegex(ValueError, "task marker"):
                parse_rows(rows, other, authenticated_legacy_hand=True)
            modified = copy.deepcopy(rows)
            modified[0]["output_name"] = "WRIST_FLEXION" if task == HAND else "OPEN"
            with self.assertRaisesRegex(ValueError, "label"):
                parse_rows(modified, task)
        rows = fake_rows(HAND)
        for row in rows:
            for key in ["task", "label_name", "output_name", "child_name"]:
                row.pop(key)
        with self.assertRaisesRegex(ValueError, "task marker"):
            parse_rows(rows, HAND)
        self.assertTrue(parse_rows(rows, HAND, authenticated_legacy_hand=True))

    def test_tampered_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "artifact.json"
            path.write_text("changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verify_files([{"path": str(path), "sha256": "0"*64}])


@unittest.skipUnless(AVAILABLE, "Prepare frozen EEG artifacts and RUKA assets first")
class FrozenSamplerTests(unittest.TestCase):
    def test_seed_reproducibility_and_subject_scoping(self):
        config = load_config()
        first, second = [DualEEGTrialSampler(config, np.random.default_rng(7)) for _ in range(2)]
        self.assertEqual(first.reset(), second.reset())
        for _ in range(80):
            a, b = first.draw("OPEN", "WRIST_FLEXION"), second.draw("OPEN", "WRIST_FLEXION")
            self.assertEqual(a, b)
            for task, row in a[0].items():
                self.assertEqual(row.participant_id, first.subjects[task])
                self.assertIsInstance(row.emitted_command, str)
                self.assertIn(row, first.pooled[task]["OPEN" if task == HAND else "WRIST_FLEXION"])
        config["participant_pairing"] = "same_numeric_id"
        paired = DualEEGTrialSampler(config)
        subjects = paired.reset(np.random.default_rng(3))
        self.assertEqual(subjects[HAND], subjects[WRIST])

    def test_empirical_joint_fidelity_25000_ticks_per_intent(self):
        from mujoco_hand.dual_bci_verify import empirical_fidelity
        report = empirical_fidelity(load_config())
        self.assertTrue(report["passed"])
        self.assertEqual(report["total_ticks"], 200000)

    def test_concurrent_margin_policy_preserves_raw_packet(self):
        cfg = load_config()
        sampler = DualEEGTrialSampler(cfg)
        hand = next(r for r in sampler.pooled[HAND]["OPEN"] if r.emitted_command != "HOLD")
        wrist = next(r for r in sampler.pooled[WRIST]["WRIST_FLEXION"] if r.emitted_command != "HOLD")
        hand, wrist = replace(hand, parent_score=.9), replace(wrist, parent_score=.8)
        with patch.object(sampler, "sample", side_effect=[hand, wrist]):
            effective, info = sampler.draw("OPEN", "WRIST_FLEXION")
        self.assertEqual(effective, {HAND: hand, WRIST: wrist})
        sampler.concurrent_policy = "max_margin_single_dof"
        with patch.object(sampler, "sample", side_effect=[hand, wrist]):
            effective, info = sampler.draw("OPEN", "WRIST_FLEXION")
        self.assertEqual(effective[WRIST].emitted_command, "HOLD")
        self.assertEqual(info["raw_outcomes"][WRIST], wrist)
        self.assertEqual(effective[WRIST].child_probs, wrist.child_probs)
        self.assertEqual(effective[HAND], hand)


@unittest.skipUnless(AVAILABLE, "Prepare frozen EEG artifacts and RUKA assets first")
class DualEnvironmentTests(unittest.TestCase):
    def setUp(self):
        config = load_config()
        config["episode_ticks"] = 24
        self.env = DualBCIEnv(config)

    def tearDown(self):
        self.env.close()

    def test_dimensions_timing_ranges_and_reward_components(self):
        env = self.env
        obs, info = env.reset(seed=3)
        self.assertEqual(obs.shape, (80,))
        self.assertEqual(env.action_space.shape, (20,))
        self.assertEqual(env.physics_substeps, 125)
        for _ in range(4):
            obs, reward, _, _, info = env.step(np.ones(20, dtype=np.float32))
        self.assertAlmostEqual(env.data.time, 1., places=10)
        self.assertTrue(np.isfinite(reward))
        self.assertTrue(env.observation_space.contains(obs))
        self.assertTrue(np.all(env.data.ctrl >= env.base.low))
        self.assertTrue(np.all(env.data.ctrl <= env.base.high))
        self.assertEqual(env.data.ctrl[env.neutral_controls].tolist(), [0.])
        self.assertAlmostEqual(reward, sum(info["reward_terms"][key] for key in ["hand_reward", "wrist_reward", "smoothness_reward"]))
        np.testing.assert_array_equal(obs[42:62], np.ones(20))

    def test_schedule_oracle_goals_do_not_enter_observation(self):
        env = self.env
        env.reset(seed=9)
        before = env._observation().copy()
        env.schedule[0]["hand_intent"] = "CLOSE"
        env.schedule[0]["wrist_intent"] = "WRIST_ULNAR"
        env._set_phase(0)
        env.hand_goal[:] = .123
        env.wrist_goal[:] = .234
        np.testing.assert_array_equal(before, env._observation())
        for forbidden in ["latent_intent", "target_angles", "camera", "object_pose", "trial_id", "participant_id"]:
            self.assertNotIn(forbidden, env.observation_layout)

    def test_missing_child_probabilities_are_omitted_without_placeholders(self):
        buckets = {}
        for task in [HAND, WRIST]:
            rows = fake_rows(task)
            for row in rows:
                row.pop("child_probability")
            buckets[task] = parse_rows(rows, task)
        with patch("mujoco_hand.dual_eeg_sampler.load_artifacts", return_value=(buckets, [])):
            env = DualBCIEnv(load_config())
        try:
            obs, _ = env.reset(seed=3)
            self.assertEqual(obs.shape, (74,))
            for key in ["hand_child_probs", "wrist_child_probs"]:
                start, stop = env.observation_layout[key]
                self.assertEqual(start, stop)
        finally:
            env.close()

    def test_seeded_trajectories_and_episode_truncation(self):
        env = self.env
        actions = np.random.default_rng(4).uniform(-1,1,(24,20)).astype(np.float32)
        traces = []
        for _ in range(2):
            initial, _ = env.reset(seed=61)
            trace = [initial]
            for action in actions:
                obs, reward, term, trunc, info = env.step(action)
                trace.append(np.r_[obs, reward])
            self.assertFalse(term)
            self.assertTrue(trunc)
            traces.append(trace)
        for a,b in zip(*traces):
            np.testing.assert_array_equal(a,b)
        with self.assertRaisesRegex(RuntimeError, "Reset"):
            env.step(actions[0])

    def test_uneven_clock_and_cross_task_schedule_rejected(self):
        config = load_config()
        config["bci_tick_sec"] = .251
        with self.assertRaisesRegex(ValueError, "integer"):
            DualBCIEnv(config)
        with self.assertRaisesRegex(ValueError, "intent"):
            self.env.reset(seed=2, options={"schedule": [{"hand_intent": "WRIST_RADIAL", "wrist_intent": "REST", "ticks": 24}]})

    def test_both_modules_and_phase_hold_for_requested_duration(self):
        schedule = [{"hand_intent": "OPEN", "wrist_intent": "WRIST_RADIAL", "ticks": 8},
                    {"hand_intent": "CLOSE", "wrist_intent": "WRIST_ULNAR", "ticks": 16}]
        _, info = self.env.reset(seed=9, options={"schedule": schedule})
        for i in range(24):
            _, _, _, _, info = self.env.step(np.zeros(20, dtype=np.float32))
            expected = "OPEN" if i < 8 else "CLOSE"
            self.assertEqual(info["action_interval_intent"]["hand_intent"], expected)
            if i == 7:
                self.assertEqual(info["latent_intent"]["hand_intent"], "CLOSE")


if __name__ == "__main__":
    unittest.main()
