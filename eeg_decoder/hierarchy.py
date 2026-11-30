"""Two-stage tangent-space decoder with a fixed movement-score gate."""

import numpy as np

from .compare_subjects import build_riemannian_model


class HierarchicalTangentDecoder:
    """Use broad-band REST/MOVEMENT first, then band-specific OPEN/CLOSE.

    The caller supplies aligned windows from independently maintained filters.
    A child pipeline computes covariance only for windows passing the gate.
    """

    def __init__(self, movement_threshold=0.7, parent_priors=(0.5, 0.5)):
        if not 0.5 <= movement_threshold <= 1:
            raise ValueError("Movement threshold must lie between 0.5 and 1.")
        self.movement_threshold = movement_threshold
        priors = np.asarray(parent_priors, dtype=float)
        if priors.shape != (2,) or not np.isfinite(priors).all() or (priors <= 0).any() or not np.isclose(priors.sum(), 1):
            raise ValueError("Parent priors must be two positive probabilities summing to one.")
        self.parent_priors = parent_priors

    def fit(self, broad, narrow, labels, narrow_available):
        self._check_windows(broad, narrow, narrow_available)
        labels = np.asarray(labels)
        if labels.shape != (len(broad),) or set(labels) != {0, 1, 2}:
            raise ValueError("Training requires REST=0, OPEN=1 and CLOSE=2.")
        self.parent_ = build_riemannian_model()
        self.parent_.set_params(lda__priors=np.asarray(self.parent_priors))
        self.parent_.fit(broad, (labels != 0).astype(int))
        movement = labels != 0
        narrow_movement = movement & narrow_available
        if set(labels[narrow_movement]) != {1, 2}:
            raise ValueError("Both movement subclasses must have valid narrow-band training windows.")
        self.children_ = {}
        for name, X, mask in (("broad", broad, movement), ("narrow", narrow, narrow_movement)):
            child = build_riemannian_model()
            child.fit(X[mask], labels[mask])
            self.children_[name] = child
        return self

    @staticmethod
    def _check_windows(broad, narrow, narrow_available):
        if broad.ndim != 3 or narrow.shape != broad.shape or narrow_available.shape != (len(broad),):
            raise ValueError("Broad and narrow windows and availability must align.")
        if narrow_available.dtype != bool:
            raise ValueError("Narrow-band availability must be boolean.")
        if not np.isfinite(broad).all() or not np.isfinite(narrow[narrow_available]).all():
            raise ValueError("Available windows must contain finite EEG samples.")

    def decide(self, broad, narrow, narrow_available, child_band="narrow"):
        if child_band not in ("broad", "narrow"):
            raise ValueError("Choose broad or narrow child band.")
        self._check_windows(broad, narrow, narrow_available)
        movement_score = self.parent_.predict_proba(broad)[:, 1]
        above_gate = movement_score >= self.movement_threshold
        available = np.ones(len(broad), dtype=bool) if child_band == "broad" else narrow_available
        forwarded = above_gate & available
        predictions = np.zeros(len(broad), dtype=int)
        conditional_scores = np.full((len(broad), 2), np.nan)
        if forwarded.any():
            X = broad if child_band == "broad" else narrow
            child = self.children_[child_band]
            scores = child.predict_proba(X[forwarded])
            predictions[forwarded] = child.classes_[scores.argmax(axis=1)]
            conditional_scores[forwarded] = scores
        reasons = np.full(len(broad), "parent_rest", dtype=object)
        reasons[(movement_score >= .5) & ~above_gate] = "movement_below_gate"
        reasons[above_gate & ~available] = "child_artifact_hold"
        reasons[forwarded] = "movement_accepted"
        return {"predictions": predictions, "movement_score": movement_score,
                "forwarded": forwarded, "conditional_scores": conditional_scores,
                "reasons": reasons}
