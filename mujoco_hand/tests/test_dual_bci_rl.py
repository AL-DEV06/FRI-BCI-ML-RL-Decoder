import copy
import inspect
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure

from mujoco_hand.classical_bci_controller import ClassicalBCIController, NeutralHoldController
from mujoco_hand.dual_bci_env import DualBCIEnv, load_config
from mujoco_hand.dual_eeg_sampler import ROOT, HAND, WRIST
from mujoco_hand.eval_dual_bci import evaluate_controller
from mujoco_hand.rl_common import episode_suite, make_vector, make_environment
from mujoco_hand.synergy_wrapper import ControlCalibration, SynergyActionWrapper
from mujoco_hand.train_dual_bci_rl import FixedSuiteEvalCallback, SaveBestNormalization


AVAILABLE = (ROOT/"outputs/hand_grasp_reference9_car_v1/artifact_manifest.json").exists() and (ROOT/"third_party/ruka_v2/scene.xml").exists()


@unittest.skipUnless(AVAILABLE, "Local frozen predictions and RUKA assets required")
class DualBCIRLTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.settings=json.loads((ROOT/"configs/mujoco_dual_bci_rl.json").read_text())
        self.settings.update(n_envs=1, vec_backend="dummy")
        self.config=load_config()

    def test_synergy_maps_public_poses_and_physical_limits(self):
        env=SynergyActionWrapper(DualBCIEnv())
        self.addCleanup(env.close)
        c=env.calibration
        for aperture,expected in [(-1,c.closed_rad),(0,c.neutral_rad),(1,c.open_rad)]:
            np.testing.assert_allclose(c.radians(env.action([aperture,0,0])),expected,atol=2e-7)
        for pitch in [-1,1]:
            for yaw in [-1,1]:
                values=c.radians(env.action([0,pitch,yaw]))
                np.testing.assert_allclose(values[-2:],[pitch*.3,yaw*.3],atol=2e-7)
                self.assertTrue(np.all(values>=c.low-1e-7) and np.all(values<=c.high+1e-7))
        for bad in [[0,0], [0,np.nan,0], [0,2,0]]:
            with self.assertRaises(ValueError):
                env.action(bad)
        obs,_=env.reset(seed=3)
        self.assertEqual(obs.shape,(80,))
        self.assertEqual(env.step(np.zeros(3))[0].shape,(80,))

    def test_controllers_only_accept_observations_and_static_calibration(self):
        env=DualBCIEnv()
        self.addCleanup(env.close)
        c=ControlCalibration.from_environment(env)
        actor=ClassicalBCIController(c)
        self.assertEqual(list(inspect.signature(actor.predict).parameters),["observation"])
        self.assertFalse(any(isinstance(v,DualBCIEnv) for v in actor.__dict__.values()))
        obs,_=env.reset(seed=4)
        before=actor.predict(obs)
        # Mutating privileged simulator goals does not change a reset actor's prediction.
        env.hand_goal[:]=100
        env.wrist_goal[:]=-100
        actor.reset()
        np.testing.assert_array_equal(before,actor.predict(obs))
        np.testing.assert_array_equal(NeutralHoldController(c).predict(obs),c.normalized(c.neutral_rad))
        with self.assertRaises(ValueError):
            actor.predict(np.zeros(81))

    def test_ema_is_causal_and_hold_decays_belief(self):
        env=DualBCIEnv()
        self.addCleanup(env.close)
        c=ControlCalibration.from_environment(env)
        obs,_=env.reset(seed=2)
        active=obs.copy()
        active[62:65]=[0,1,0]
        active[65]=.9
        active[67:69]=[.95,.05]
        hold=active.copy()
        hold[62:65]=[1,0,0]
        a,b=ClassicalBCIController(c),ClassicalBCIController(c)
        prefix=[active]*5+[hold]*2
        first=[a.predict(x) for x in prefix+[active]*3]
        second=[b.predict(x) for x in prefix+[hold]*3]
        np.testing.assert_array_equal(first[:7],second[:7])
        self.assertGreater(a.belief[0],b.belief[0])
        previous=b.belief[0]
        for _ in range(20):
            b.predict(hold)
        self.assertLess(abs(b.belief[0]),abs(previous))

    def test_forced_profile_and_suite_seed_are_reproducible(self):
        suite=episode_suite(20000,1)
        a=make_environment(self.config,suite=suite)
        b=make_environment(self.config,suite=suite)
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        for expected in range(1,6):
            x,ix=a.reset()
            y,iy=b.reset(seed=999)
            np.testing.assert_array_equal(x,y)
            self.assertEqual(ix["episode_subjects"],{HAND:expected,WRIST:expected})
            self.assertEqual(ix["raw_eeg_outcomes"],iy["raw_eeg_outcomes"])
        a.get_wrapper_attr("restart_suite")()
        self.assertEqual(a.reset()[1]["episode_subjects"][HAND],1)

    def test_frame_stack_normalization_reload_determinism(self):
        with tempfile.TemporaryDirectory() as directory:
            train=make_vector(self.config,self.settings)
            train.seed(99)
            train.reset()
            for _ in range(12):
                train.step(np.zeros((1,20),dtype=np.float32))
            path=Path(directory)/"stats.pkl"
            train.save(str(path))
            train.close()
            suite=episode_suite(20000,1)[:1]
            a=make_vector(self.config,self.settings,training=False,suite=suite,stats_path=path)
            b=make_vector(self.config,self.settings,training=False,suite=suite,stats_path=path)
            try:
                x,y=a.reset(),b.reset()
                self.assertEqual(x.shape,(1,800))
                np.testing.assert_array_equal(x,y)
                initial_count=a.obs_rms.count
                for _ in range(8):
                    action=np.full((1,20),.1,dtype=np.float32)
                    ax,ar,ad,_=a.step(action)
                    bx,br,bd,_=b.step(action)
                    np.testing.assert_array_equal(ax,bx)
                    np.testing.assert_array_equal(ar,br)
                self.assertEqual(a.obs_rms.count,initial_count)
                self.assertFalse(a.training or a.norm_reward)
            finally:
                a.close()
                b.close()

    def test_best_model_callback_saves_matching_normalization(self):
        with tempfile.TemporaryDirectory() as directory:
            directory=Path(directory)
            train=make_vector(self.config,self.settings)
            validation=make_vector(self.config,self.settings,training=False,suite=episode_suite(10000,1)[:1])
            try:
                model=PPO("MlpPolicy",train,n_steps=8,batch_size=8,n_epochs=1,seed=88,device="cpu",policy_kwargs={"net_arch":[16]})
                model.set_logger(configure(str(directory),["csv"]))
                callback=FixedSuiteEvalCallback(validation,callback_on_new_best=SaveBestNormalization(directory),
                          best_model_save_path=str(directory),eval_freq=8,n_eval_episodes=1,verbose=0)
                model.learn(8,callback=callback)
                self.assertTrue((directory/"best_model.zip").exists())
                reloaded=make_vector(self.config,self.settings,training=False,suite=episode_suite(10000,1)[:1],
                                     stats_path=directory/"best_vec_normalize.pkl")
                try:
                    np.testing.assert_array_equal(reloaded.obs_rms.mean,train.obs_rms.mean)
                    np.testing.assert_array_equal(reloaded.obs_rms.mean,validation.obs_rms.mean)
                    self.assertFalse(validation.norm_reward or validation.training)
                    count=reloaded.obs_rms.count
                    reloaded.reset()
                    self.assertEqual(count,reloaded.obs_rms.count)
                finally:
                    reloaded.close()
            finally:
                model.logger.close()
                train.close()
                validation.close()

    def test_evaluation_repeats_and_raw_traces_pair_across_controllers(self):
        suite=episode_suite(20000,1)[:1]
        a,ae=evaluate_controller(self.config,self.settings,suite,"neutral")
        b,be=evaluate_controller(self.config,self.settings,suite,"neutral")
        _,ce=evaluate_controller(self.config,self.settings,suite,"classical")
        self.assertEqual(a,b)
        self.assertEqual(ae,be)
        self.assertEqual(ae[0]["raw_trace_sha256"],ce[0]["raw_trace_sha256"])
        self.assertEqual(sum(x["ticks"] for x in a["per_intent"]["full"].values()),192)
        self.assertAlmostEqual(sum(a["reward_components_mean"].values()),a["return_mean"],places=5)

    def test_steady_state_scores_action_interval_not_next_phase(self):
        cfg=copy.deepcopy(self.config)
        cfg["episode_ticks"]=8
        env=make_environment(cfg,telemetry=True)
        self.addCleanup(env.close)
        obs,_=env.reset(seed=5,options={"schedule":[{"hand_intent":"OPEN","wrist_intent":"REST","ticks":4},
                                                        {"hand_intent":"CLOSE","wrist_intent":"WRIST_FLEXION","ticks":4}]})
        actor=NeutralHoldController(ControlCalibration.from_environment(env))
        flags=[]
        for tick in range(8):
            obs,_,_,_,info=env.step(actor.predict(obs))
            flags.append(info["tracking"]["steady"])
            self.assertEqual(info["action_interval_intent"]["hand_intent"],"OPEN" if tick<4 else "CLOSE")
        self.assertEqual(flags,[False,False,True,True,False,False,True,True])


if __name__ == "__main__":
    unittest.main()
