"""Causal command filtering for REST/HOLD, OPEN and CLOSE scores."""

from collections import deque

import numpy as np


class TemporalCommandGate:
    """Consume one parent score and a conditional OPEN/CLOSE score pair per tick."""

    def __init__(self, macro_enter=.65, macro_exit=None, child_enter=.5, child_exit=None,
                 margin=0., alpha=None, votes=(1, 1)):
        self.macro_enter = macro_enter
        self.macro_exit = macro_enter if macro_exit is None else macro_exit
        self.child_enter = child_enter
        self.child_exit = child_enter if child_exit is None else child_exit
        self.margin = margin
        self.alpha = alpha
        self.k, n = votes
        if (not 0 <= self.macro_exit <= self.macro_enter <= 1
                or not .5 <= self.child_exit <= self.child_enter <= 1
                or not 0 <= margin <= 1 or not 1 <= self.k <= n
                or (alpha is not None and not 0 < alpha <= 1)):
            raise ValueError("Invalid temporal gate settings.")
        self.history = deque(maxlen=n)
        self.ema = None
        self.active = 0

    def step(self, movement, p_open, p_close):
        direction = 1 if p_open >= p_close else 2
        confidence = max(p_open, p_close)
        enough_margin = abs(p_open - p_close) + 1e-12 >= self.margin
        vote = direction if enough_margin and movement >= self.macro_enter and confidence >= self.child_enter else 0
        self.history.append(vote)
        if self.alpha is None:
            if vote and self.history.count(vote) >= self.k:
                return vote, "accepted"
            if movement < self.macro_enter:
                return 0, "macro_hold"
            return 0, "child_margin_hold" if not enough_margin else "child_confirmation_hold"

        # Smooth P(OPEN) and P(CLOSE) weighted by P(MOVEMENT), so rest
        # contributes to the macro state without a strong subtype vote.
        joint = (movement * p_open, movement * p_close)
        if self.ema is None:
            self.ema = joint
        else:
            old = 1 - self.alpha
            self.ema = (old * self.ema[0] + self.alpha * joint[0], old * self.ema[1] + self.alpha * joint[1])
        smoothed_movement = sum(self.ema)
        smoothed_confidence = self.ema[direction - 1] / smoothed_movement if smoothed_movement else .5
        if not enough_margin:
            was_active = self.active
            self.active = 0
            return 0, "child_margin_hold" if was_active or smoothed_movement >= self.macro_enter else "macro_hold"
        if self.active:
            if (self.active == direction and smoothed_movement >= self.macro_exit
                    and smoothed_confidence >= self.child_exit):
                return self.active, "retained"
            self.active = 0
            return 0, "released"
        if smoothed_movement < self.macro_enter:
            return 0, "macro_hold"
        # EMA-only entry uses the current direction and smoothed confidence.
        # A voting policy additionally requires recent qualifying raw votes.
        confirmed = self.history.maxlen == 1 or self.history.count(direction) >= self.k
        if confirmed and smoothed_confidence >= self.child_enter:
            self.active = direction
            return direction, "accepted"
        return 0, "child_confirmation_hold"


def apply_policy(scores, settings):
    """Run one policy across a recording, resetting only at its first tick."""
    scores = np.asarray(scores, dtype=float)
    if (scores.ndim != 2 or scores.shape[1] != 3 or not np.isfinite(scores).all()
            or (scores < 0).any() or (scores > 1).any()
            or not np.allclose(scores[:, 1:].sum(axis=1), 1, rtol=0, atol=1e-8)):
        raise ValueError("Expected finite [movement, OPEN given movement, CLOSE given movement] probabilities.")
    policy = TemporalCommandGate(**settings)
    pairs = [policy.step(*row) for row in scores]
    return np.array([action for action, _ in pairs], dtype=int), [reason for _, reason in pairs]
