"""Observation-only neutral and causal EMA/PD controllers with static calibration."""

import numpy as np


class NeutralHoldController:
    def __init__(self, calibration):
        self.calibration = calibration
        self.action = calibration.normalized(calibration.neutral_rad)

    def reset(self):
        pass

    def predict(self, observation):
        return self.action.copy()


class ClassicalBCIController:
    def __init__(self, calibration, active_tau=.75, hold_tau=2., kp=.25, kd=.02, target_rate_rad_sec=2.):
        self.calibration = calibration
        self.active_tau, self.hold_tau = active_tau, hold_tau
        self.kp, self.kd, self.rate = kp, kd, target_rate_rad_sec
        self.reset()

    def reset(self):
        self.belief = np.zeros(3)
        self.previous_targets = self.calibration.neutral_rad.copy()

    def predict(self, observation):
        observation = np.asarray(observation)
        if observation.shape != (80,) or not np.isfinite(observation).all():
            raise ValueError("EMA controller requires the documented 80-value raw observation.")
        # No environment, info, latent intent or episode target is accessible.
        hand_command = int(observation[62:65].argmax())
        wrist_command = int(observation[69:74].argmax())
        hand_score, wrist_score = observation[65], observation[74]
        hand_p, wrist_p = observation[67:69], observation[76:80]
        evidence = np.array([hand_p[0]-hand_p[1], wrist_p[0]-wrist_p[1], wrist_p[2]-wrist_p[3]])
        forwarded = [hand_command != 0 and hand_score >= .65, wrist_command != 0 and wrist_score >= .65]
        for i in range(3):
            active = forwarded[0 if i == 0 else 1]
            tau = self.active_tau if active else self.hold_tau
            alpha = 1-np.exp(-self.calibration.tick_seconds/tau)
            self.belief[i] += alpha*((evidence[i] if active else 0.)-self.belief[i])
        goal = self.calibration.synergy_radians(np.clip(self.belief,-1,1))
        ids = self.calibration.qpos_indices
        qpos = self.calibration.low+(observation[:21][ids]+1)*.5*(self.calibration.high-self.calibration.low)
        qvel = observation[21:42][ids]*self.calibration.velocity_scale
        desired = goal+self.kp*(goal-qpos)-self.kd*qvel
        change = self.rate*self.calibration.tick_seconds
        targets = self.previous_targets+np.clip(desired-self.previous_targets, -change, change)
        targets = np.clip(targets, self.calibration.low, self.calibration.high)
        self.previous_targets = targets.copy()
        return self.calibration.normalized(targets)
