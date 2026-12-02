"""Static public action calibration and a three-DOF action-space ablation."""

from dataclasses import dataclass
import gymnasium as gym
from gymnasium import spaces
import numpy as np


@dataclass
class ControlCalibration:
    low: np.ndarray
    high: np.ndarray
    open_rad: np.ndarray
    closed_rad: np.ndarray
    neutral_rad: np.ndarray
    qpos_indices: np.ndarray
    velocity_scale: float
    wrist_amplitude: float
    tick_seconds: float

    @classmethod
    def from_environment(cls, env):
        """Read static model/control definitions only, never mjData or latent goals."""
        base = env.unwrapped
        ids = base.controls
        low, high = base.base.low[ids].copy(), base.base.high[ids].copy()
        opened, closed = base.base.open_pose[ids].copy(), base.base.closed_pose[ids].copy()
        neutral = opened + base.config["hand_neutral_closed_fraction"] * (closed-opened)
        neutral[-2:] = opened[-2:] = closed[-2:] = 0.
        return cls(low, high, opened, closed, neutral, ids.copy(), base.config["velocity_scale_rad_sec"],
                   base.config["wrist_setpoint_rad"], base.config["bci_tick_sec"])

    def normalized(self, radians):
        return np.clip(2*(np.asarray(radians)-self.low)/(self.high-self.low)-1, -1, 1).astype(np.float32)

    def radians(self, action):
        return self.low+(np.asarray(action)+1)*.5*(self.high-self.low)

    def synergy_radians(self, action):
        # aperture -1=CLOSE, 0=neutral midpoint, +1=OPEN.
        action = np.asarray(action, dtype=float)
        if action.shape != (3,) or not np.isfinite(action).all() or np.any(np.abs(action)>1):
            raise ValueError("Use three finite normalized synergy controls.")
        result = self.closed_rad+(action[0]+1)*.5*(self.open_rad-self.closed_rad)
        result[-2:] = action[1:]*self.wrist_amplitude
        return np.clip(result, self.low, self.high)


class SynergyActionWrapper(gym.ActionWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.calibration = ControlCalibration.from_environment(env)
        self.action_space = spaces.Box(-1., 1., shape=(3,), dtype=np.float32)

    def action(self, action):
        return self.calibration.normalized(self.calibration.synergy_radians(action))
