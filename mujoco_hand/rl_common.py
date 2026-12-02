"""Shared vectorization and evaluation instrumentation, separate from actor inputs."""

import copy
import numpy as np
import gymnasium as gym
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecFrameStack, VecNormalize

from .dual_bci_env import DualBCIEnv
from .dual_eeg_sampler import HAND, WRIST
from .synergy_wrapper import SynergyActionWrapper


def episode_suite(base, per_profile):
    return [{"profile": subject, "seed": base+subject*100+episode} for subject in range(1,6) for episode in range(per_profile)]


class ScheduledResetEnv(gym.Wrapper):
    def __init__(self, env, suite):
        super().__init__(env)
        self.suite, self.cursor = suite, 0

    def restart_suite(self):
        self.cursor = 0

    def reset(self, *, seed=None, options=None):
        case = self.suite[self.cursor % len(self.suite)]
        self.cursor += 1
        return self.env.reset(seed=case["seed"], options={"participant_ids": {HAND:case["profile"], WRIST:case["profile"]}})


class TrackingTelemetry(gym.Wrapper):
    """Privileged scoring only. Controllers receive neither this info nor env access."""
    def reset(self, **kwargs):
        self.last_delta = np.zeros(20)
        return self.env.reset(**kwargs)

    def step(self, action):
        base = self.env.unwrapped
        hand_goal, wrist_goal = base.hand_goal.copy(), base.wrist_goal.copy()
        previous = base.prev_action.copy()
        phase = base.schedule[base.phase]
        elapsed = base.tick-phase["start_tick"]
        steady = elapsed >= (phase["end_tick"]-phase["start_tick"])/2
        obs, reward, terminated, truncated, info = self.env.step(action)
        hand_diff = base.data.qpos[base.base.qpos_ids[base.finger_controls]]-hand_goal[base.finger_controls]
        wrist_diff = base.data.qpos[base.base.qpos_ids[base.wrist_controls]]-wrist_goal
        delta = base.prev_action-previous
        eligible = (np.abs(delta)>1e-4)&(np.abs(self.last_delta)>1e-4)
        reversals = eligible & (delta*self.last_delta<0)
        self.last_delta = delta.copy()
        info["tracking"] = {"hand_mae": float(np.abs(hand_diff).mean()), "hand_mse": float(np.square(hand_diff).mean()),
             "pitch_abs": float(abs(wrist_diff[0])), "yaw_abs": float(abs(wrist_diff[1])),
             "pitch_sq": float(wrist_diff[0]**2), "yaw_sq": float(wrist_diff[1]**2),
             "steady": bool(steady), "action_delta_l2": float(np.linalg.norm(delta)),
             "reversals": int(reversals.sum()), "eligible_reversals": int(eligible.sum()),
             "pitch_reward": float(-.5*base.config["reward_weights"]["wrist_error"]*(wrist_diff[0]/base.base.span[base.wrist_controls[0]])**2),
             "yaw_reward": float(-.5*base.config["reward_weights"]["wrist_error"]*(wrist_diff[1]/base.base.span[base.wrist_controls[1]])**2)}
        return obs, reward, terminated, truncated, info


def make_environment(config, synergy=False, suite=None, monitor_file=None, telemetry=False):
    env = DualBCIEnv(config)
    if telemetry:
        env = TrackingTelemetry(env)
    if synergy:
        env = SynergyActionWrapper(env)
    if suite is not None:
        env = ScheduledResetEnv(env, suite)
    return Monitor(env, filename=monitor_file)


def make_vector(env_config, rl_config, *, synergy=False, training=True, suite=None, log_dir=None, stats_path=None, stacked=True):
    count = rl_config["n_envs"] if training else 1
    factories = []
    for worker in range(count):
        monitor_file = str(log_dir / f"worker_{worker}.csv") if log_dir else None
        def factory(cfg=copy.deepcopy(env_config), monitor=monitor_file):
            return make_environment(cfg, synergy=synergy, suite=suite, monitor_file=monitor, telemetry=not training)
        factories.append(factory)
    backend = SubprocVecEnv if training and count>1 and rl_config["vec_backend"]=="subproc" else DummyVecEnv
    vec = backend(factories, start_method="spawn") if backend is SubprocVecEnv else backend(factories)
    if stacked:
        vec = VecFrameStack(vec, n_stack=rl_config["n_stack"])
    if stats_path:
        vec = VecNormalize.load(str(stats_path), vec)
        vec.training = False
        vec.norm_reward = False
    else:
        settings = dict(rl_config["normalize"])
        settings["norm_reward"] = settings["norm_reward"] and training
        vec = VecNormalize(vec, gamma=rl_config["ppo"]["gamma"], **settings)
        vec.training = training
    return vec
