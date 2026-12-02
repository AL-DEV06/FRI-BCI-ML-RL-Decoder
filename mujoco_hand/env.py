"""Gymnasium environment for command-conditioned RUKA-v2 finger poses."""

from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from .commands import Command


class RukaPoseEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, model_path="third_party/ruka_v2/scene.xml", episode_seconds=4.0, render_mode=None):
        super().__init__()
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError("Build the RUKA model first with python -m mujoco_hand.assets --download --build.")
        if episode_seconds <= 0:
            raise ValueError("Episode duration must be positive.")
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path.resolve()))
        self.data = mujoco.MjData(self.model)
        if self.model.nq != self.model.nv or self.model.nu != self.model.njnt:
            raise ValueError("Expected the compiled single-DOF RUKA joint model.")
        self.joint_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(self.model.njnt)]
        self.joint_ids = self.model.actuator_trnid[:, 0].astype(int)
        self.qpos_ids = self.model.jnt_qposadr[self.joint_ids]
        self.qvel_ids = self.model.jnt_dofadr[self.joint_ids]
        self.low, self.high = self.model.actuator_ctrlrange.T.copy()
        self.span = self.high - self.low
        self.open_pose = np.clip(np.zeros(self.model.nu), self.low, self.high)
        self.closed_pose = self.open_pose.copy()
        for i, joint_id in enumerate(self.joint_ids):
            name = self.joint_names[joint_id]
            if name.endswith(("_dip", "_pip", "_ip")):
                self.closed_pose[i] = min(self.high[i], 1.0)
            elif name.endswith("_mcp"):
                self.closed_pose[i] = min(self.high[i], .65)
            elif name == "thumb_cmc":
                self.closed_pose[i] = .45
        self.finger_controls = np.array([i for i, j in enumerate(self.joint_ids)
                                        if self.joint_names[j] not in ("wrist_yaw", "base_pitch", "base_yaw")])
        if not len(self.finger_controls) or np.any(self.span <= 0):
            raise ValueError("Missing finger actuators or invalid control ranges.")
        self.action_space = spaces.Box(-1., 1., shape=(len(self.finger_controls),), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(3 * self.model.nu + 3,), dtype=np.float32)
        self.frame_skip = 10
        self.control_seconds = self.frame_skip * self.model.opt.timestep
        self.horizon = max(1, round(episode_seconds / self.control_seconds))
        self.required_dwell = max(1, round(.5 / self.control_seconds))
        self.render_mode = render_mode
        self.renderer = None
        self.command = Command.HOLD
        self.targets = self.open_pose.copy()
        self.goal = self.targets.copy()
        self.steps = 0
        self.dwell = 0

    def _observation(self):
        positions = (self.data.qpos[self.qpos_ids] - self.low) / self.span
        velocities = self.data.qvel[self.qvel_ids]
        targets = (self.targets - self.low) / self.span
        command = np.eye(3)[int(self.command)]
        return np.concatenate((positions, velocities, targets, command)).astype(np.float32)

    def set_command(self, command):
        """HOLD preserves the last servo targets, including mid-motion targets."""
        self.command = Command(command)
        self.goal = (self.open_pose.copy() if self.command == Command.OPEN else
                     self.closed_pose.copy() if self.command == Command.CLOSE else self.targets.copy())
        self.dwell = 0

    def pose_error(self, goal=None):
        if goal is None:
            goal = self.goal
        return float(np.mean(np.abs(self.data.qpos[self.qpos_ids] - goal) / self.span))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        mujoco.mj_resetData(self.model, self.data)
        fraction = float(self.np_random.uniform(.15, .85))
        start = self.open_pose + fraction * (self.closed_pose - self.open_pose)
        self.data.qpos[self.qpos_ids] = start
        self.targets = start.copy()
        self.data.ctrl[:] = self.targets
        self.steps = self.dwell = 0
        self.set_command(options.get("command", self.np_random.integers(0, 3)))
        mujoco.mj_forward(self.model, self.data)
        return self._observation(), {"command": self.command.name}

    def scripted_action(self):
        controls = self.finger_controls
        return (2 * (self.goal[controls] - self.low[controls]) / self.span[controls] - 1).astype(np.float32)

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError("Actions must be finite and match the finger-control shape.")
        previous = self.targets.copy()
        if self.command != Command.HOLD:
            controls = self.finger_controls
            desired = self.low[controls] + (np.clip(action, -1, 1) + 1) * .5 * self.span[controls]
            # Bound each target update to avoid instant full-range jumps.
            self.targets[controls] += np.clip(desired - self.targets[controls], -.10, .10)
        self.data.ctrl[:] = self.targets
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        finite = np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()
        if not finite:
            raise FloatingPointError("MuJoCo produced a nonfinite hand state.")
        error = self.pose_error()
        self.dwell = self.dwell + 1 if error <= .06 else 0
        reward = 1 - 4 * error - .01 * float(np.mean(((self.targets - previous) / self.span) ** 2))
        info = {"command": self.command.name, "normalized_pose_error": error,
                "success": self.dwell >= self.required_dwell, "simulation_seconds": self.steps * self.control_seconds}
        return self._observation(), float(reward), False, self.steps >= self.horizon, info

    def render(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.lookat[:] = [.0, -.08, -.05]
        camera.distance = .55
        camera.azimuth = 130
        camera.elevation = -15
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
