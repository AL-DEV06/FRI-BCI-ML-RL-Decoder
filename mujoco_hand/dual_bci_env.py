"""RUKA joint-servo environment with empirical dual EEG and no oracle observation."""

import copy
from dataclasses import asdict
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from .commands import Command
from .dual_eeg_sampler import HAND, WRIST, INTENTS, LABELS, ROOT, DualEEGTrialSampler, digest, read
from .env import RukaPoseEnv


def load_config(path=None):
    return read(path or ROOT / "configs/mujoco_dual_bci.json")


class DualBCIEnv(gym.Env):
    """One action per BCI tick; proprioception plus effective EEG output only."""
    metadata = {"render_modes": ["rgb_array"], "render_fps": 4}

    def __init__(self, config=None, render_mode=None):
        super().__init__()
        self.config = copy.deepcopy(config or load_config())
        cfg = self.config
        if (type(cfg["episode_ticks"]) is not int or any(type(n) is not int for n in cfg["phase_ticks"])
                or cfg["rest_setpoint"] != "neutral" or not 0 <= cfg["hand_neutral_closed_fraction"] <= 1
                or any(intent not in INTENTS[HAND] for intent in cfg["hand_intents"])
                or any(intent not in INTENTS[WRIST] for intent in cfg["wrist_intents"])):
            raise ValueError("Invalid schedule or unsupported latent neutral setpoint.")
        numbers = [cfg[key] for key in ["bci_tick_sec", "velocity_scale_rad_sec", "max_target_rate_rad_sec", "wrist_setpoint_rad"]]
        numbers += list(cfg["reward_weights"].values())
        if not np.isfinite(numbers).all() or any(value < 0 for value in cfg["reward_weights"].values()):
            raise ValueError("All numeric settings must be finite and reward weights nonnegative.")
        model_path = ROOT / cfg["model_xml"]
        if digest(model_path) != cfg["model_sha256"]:
            raise ValueError("MuJoCo model changed; review mappings and pin the intended model explicitly.")
        self.base = RukaPoseEnv(model_path, render_mode=render_mode)
        self.model, self.data = self.base.model, self.base.data
        self.sampler = DualEEGTrialSampler(cfg)
        ratio = cfg["bci_tick_sec"] / self.model.opt.timestep
        self.physics_substeps = int(round(ratio))
        if self.physics_substeps < 1 or abs(ratio-self.physics_substeps) > 1e-9:
            raise ValueError("BCI interval must be an exact positive integer number of physics substeps.")
        if cfg["episode_ticks"] < 1 or cfg["phase_ticks"][0] < 1 or cfg["phase_ticks"][1] < cfg["phase_ticks"][0]:
            raise ValueError("Invalid episode/phase duration.")
        if cfg["velocity_scale_rad_sec"] <= 0 or cfg["max_target_rate_rad_sec"] <= 0:
            raise ValueError("Velocity normalization and target slew rate must be positive.")
        self.finger_controls = self.base.finger_controls.copy()
        names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, int(j)) for j in self.base.joint_ids]
        self.wrist_controls = np.array([names.index(name) for name in cfg["wrist_joint_names"]])
        self.neutral_controls = np.array([names.index(name) for name in cfg["neutral_joint_names"]])
        self.controls = np.r_[self.finger_controls, self.wrist_controls]
        if len(self.finger_controls) != 18 or len(self.wrist_controls) != 2 or len(np.unique(self.controls)) != 20:
            raise ValueError("Expected 18 independent finger servo controls and two wrist joint controls.")
        if set(self.controls) & set(self.neutral_controls) or set(np.r_[self.controls, self.neutral_controls]) != set(range(self.model.nu)):
            raise ValueError("Every servo must have exactly one active or neutral role.")
        self.action_space = spaces.Box(-1., 1., shape=(len(self.controls),), dtype=np.float32)
        self.observation_layout = {}
        offset = 0
        for name, width in [("qpos_normalized", self.model.nq), ("qvel_normalized", self.model.nv),
                            ("prev_action", len(self.controls)), ("hand_command", 3), ("hand_parent_score_margin", 2),
                            ("hand_child_probs", 2 if self.sampler.has_child_probs[HAND] else 0),
                            ("wrist_command", 5), ("wrist_parent_score_margin", 2),
                            ("wrist_child_probs", 4 if self.sampler.has_child_probs[WRIST] else 0)]:
            self.observation_layout[name] = [offset, offset+width]
            offset += width
        self.observation_space = spaces.Box(-1., 1., shape=(offset,), dtype=np.float32)
        self.prev_action = np.zeros(len(self.controls), dtype=np.float32)
        self.neutral = np.clip(np.zeros(self.model.nu), self.base.low, self.base.high)
        self.hand_neutral = self.base.open_pose + cfg["hand_neutral_closed_fraction"] * (self.base.closed_pose-self.base.open_pose)
        self.hand_goal = self.hand_neutral.copy()
        self.wrist_goal = np.zeros(2)
        amplitude = float(cfg["wrist_setpoint_rad"])
        if amplitude <= 0 or np.any(-amplitude < self.base.low[self.wrist_controls]) or np.any(amplitude > self.base.high[self.wrist_controls]):
            raise ValueError("Latent wrist targets exceed the actual actuator ranges.")
        self.wrist_targets = {"REST": [0., 0.], "WRIST_FLEXION": [amplitude, 0.], "WRIST_EXTENSION": [-amplitude, 0.],
                              "WRIST_RADIAL": [0., amplitude], "WRIST_ULNAR": [0., -amplitude]}
        self.schedule, self.phase, self.tick = [], 0, 0
        self.outcomes, self.arbitration = {}, {}
        self.render_mode = render_mode
        self.observation_clip = False

    def _schedule(self, supplied):
        if supplied is None:
            phases, total = [], 0
            while total < self.config["episode_ticks"]:
                duration = int(self.np_random.integers(self.config["phase_ticks"][0], self.config["phase_ticks"][1]+1))
                phases.append({"hand_intent": str(self.np_random.choice(self.config["hand_intents"])),
                               "wrist_intent": str(self.np_random.choice(self.config["wrist_intents"])), "ticks": duration})
                total += duration
        else:
            phases = copy.deepcopy(supplied)
        if not phases:
            raise ValueError("Episode schedule must be nonempty.")
        total = 0
        for phase in phases:
            if (phase["hand_intent"] not in INTENTS[HAND] or phase["wrist_intent"] not in INTENTS[WRIST]
                    or type(phase["ticks"]) is not int or phase["ticks"] < 1):
                raise ValueError("Use explicit hand/wrist intent strings and positive integer ticks.")
            phase["start_tick"], phase["end_tick"] = total, total+phase["ticks"]
            total += phase["ticks"]
        if total < self.config["episode_ticks"]:
            raise ValueError("Supplied schedule must span the configured episode.")
        return phases

    def _set_phase(self, phase):
        self.phase = phase
        intent = self.schedule[phase]
        hand = intent["hand_intent"]
        self.hand_goal = (self.base.open_pose if hand == "OPEN" else self.base.closed_pose if hand == "CLOSE" else self.hand_neutral).copy()
        self.wrist_goal = np.asarray(self.wrist_targets[intent["wrist_intent"]], dtype=float)

    def _sample_eeg(self):
        phase = self.schedule[self.phase]
        self.outcomes, self.arbitration = self.sampler.draw(phase["hand_intent"], phase["wrist_intent"])

    def _observation(self):
        positions = 2*(self.data.qpos[self.base.qpos_ids]-self.base.low)/self.base.span-1
        velocities = self.data.qvel[self.base.qvel_ids]/self.config["velocity_scale_rad_sec"]
        self.observation_clip = bool(np.any(np.abs(positions) > 1) or np.any(np.abs(velocities) > 1))
        pieces = [np.clip(positions, -1, 1), np.clip(velocities, -1, 1), self.prev_action]
        for task in [HAND, WRIST]:
            row = self.outcomes[task]
            pieces.extend([np.eye(len(LABELS[task]))[LABELS[task].index(row.emitted_command)],
                           np.array([row.parent_score, row.parent_score-.65])])
            if self.sampler.has_child_probs[task]:
                pieces.append(np.asarray(row.child_probs))
        observation = np.concatenate(pieces).astype(np.float32)
        if not self.observation_space.contains(observation):
            raise FloatingPointError("Observation is nonfinite or out of the documented bounds.")
        return observation

    def _info(self, terms=None, applied=None, action_intent=None):
        phase = self.schedule[self.phase]
        return {"tick": self.tick, "simulation_seconds": float(self.data.time), "phase": self.phase,
                "latent_intent": {"hand_intent": phase["hand_intent"], "wrist_intent": phase["wrist_intent"]},
                "action_interval_intent": action_intent,
                "episode_subjects": self.sampler.subjects.copy(), "eeg_outcomes": {k: asdict(v) for k,v in self.outcomes.items()},
                "arbitration_suppressed": self.arbitration["suppressed_task"],
                "raw_eeg_outcomes": {k: asdict(v) for k,v in self.arbitration["raw_outcomes"].items()},
                "reward_terms": terms or {}, "observation_clipped": self.observation_clip,
                "applied_control_targets": None if applied is None else applied.copy()}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.base.reset(seed=int(self.np_random.integers(0, 2**31)), options={"command": Command.HOLD})
        self.data.ctrl[self.wrist_controls] = 0.
        self.data.qpos[self.base.qpos_ids[self.wrist_controls]] = 0.
        self.data.qvel[:] = 0.
        self.data.ctrl[self.neutral_controls] = self.neutral[self.neutral_controls]
        mujoco.mj_forward(self.model, self.data)
        self.prev_action = np.zeros(self.action_space.shape, dtype=np.float32)
        self.sampler.reset(self.np_random)
        forced_subjects = (options or {}).get("participant_ids")
        if forced_subjects is not None:
            if set(forced_subjects) != {HAND, WRIST} or any(type(value) is not int or value not in range(1, 6) for value in forced_subjects.values()):
                raise ValueError("Specify valid S01-S05 participant IDs for both modules.")
            self.sampler.subjects = forced_subjects.copy()
        self.schedule = self._schedule((options or {}).get("schedule"))
        self.tick = 0
        self._set_phase(0)
        self._sample_eeg()
        return self._observation(), self._info()

    def step(self, action):
        if not self.schedule or self.tick >= self.config["episode_ticks"]:
            raise RuntimeError("Reset before stepping a new or completed episode.")
        action = np.asarray(action, dtype=float)
        if action.shape != self.action_space.shape or not np.isfinite(action).all() or np.any(np.abs(action) > 1):
            raise ValueError("Actions must be finite normalized values in [-1,1].")
        phase = self.schedule[self.phase]
        action_intent = {key: phase[key] for key in ["hand_intent", "wrist_intent"]}
        desired = self.base.low[self.controls] + (action+1)*.5*self.base.span[self.controls]
        previous_action = self.prev_action.copy()
        delta = self.config["max_target_rate_rad_sec"] * self.model.opt.timestep
        for _ in range(self.physics_substeps):
            self.data.ctrl[self.controls] += np.clip(desired-self.data.ctrl[self.controls], -delta, delta)
            self.data.ctrl[self.controls] = np.clip(self.data.ctrl[self.controls], self.base.low[self.controls], self.base.high[self.controls])
            self.data.ctrl[self.neutral_controls] = self.neutral[self.neutral_controls]
            mujoco.mj_step(self.model, self.data)
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise FloatingPointError("Nonfinite MuJoCo state.")
        finger_error = float(np.mean(((self.data.qpos[self.base.qpos_ids[self.finger_controls]] -
                                      self.hand_goal[self.finger_controls])/self.base.span[self.finger_controls])**2))
        wrist_error = float(np.mean(((self.data.qpos[self.base.qpos_ids[self.wrist_controls]] -
                                     self.wrist_goal)/self.base.span[self.wrist_controls])**2))
        rate = float(np.sum((action-previous_action)**2))
        weights = self.config["reward_weights"]
        terms = {"hand_error": finger_error, "wrist_error": wrist_error, "action_rate": rate,
                 "hand_reward": -weights["hand_error"]*finger_error, "wrist_reward": -weights["wrist_error"]*wrist_error,
                 "smoothness_reward": -weights["action_rate"]*rate}
        reward = sum(terms[key] for key in ["hand_reward", "wrist_reward", "smoothness_reward"])
        self.prev_action = action.astype(np.float32)
        self.tick += 1
        truncated = self.tick >= self.config["episode_ticks"]
        applied = self.data.ctrl.copy()
        if not truncated:
            if self.tick >= self.schedule[self.phase]["end_tick"]:
                self._set_phase(self.phase+1)
            self._sample_eeg()
        # Returned EEG is for the next action, not a delayed command applied
        # during the interval that has just ended. Terminal observations retain it.
        return self._observation(), float(reward), False, truncated, self._info(terms, applied, action_intent)

    def mapping(self):
        return {"nq": self.model.nq, "nv": self.model.nv, "nu": self.model.nu, "ntendon": self.model.ntendon,
                "physics_timestep": self.model.opt.timestep, "physics_substeps": self.physics_substeps,
                "observation_dim": self.observation_space.shape[0], "action_dim": self.action_space.shape[0],
                "observation_layout": self.observation_layout,
                "action_mapping": [{"action_index": i, "actuator_id": int(control),
                    "actuator": mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, int(control)),
                    "joint": mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, int(self.base.joint_ids[control])),
                    "ctrlrange": self.model.actuator_ctrlrange[control].tolist()} for i, control in enumerate(self.controls)],
                "neutral_actuators": [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, int(c)) for c in self.neutral_controls]}

    def render(self):
        return self.base.render()

    def close(self):
        self.base.close()
