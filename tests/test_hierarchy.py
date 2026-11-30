import numpy as np
import pytest

from eeg_decoder.hierarchy import HierarchicalTangentDecoder
from eeg_decoder.ofner_hierarchy import split_records, stage_scores


class FakeParent:
    def predict_proba(self, windows):
        movement = windows[:, 0, 0]
        return np.column_stack([1 - movement, movement])


class RecordingChild:
    classes_ = np.array([1, 2])

    def __init__(self):
        self.seen = []

    def predict_proba(self, windows):
        self.seen.extend(windows[:, 0, 1].tolist())
        return np.tile([.2, .8], (len(windows), 1))


def test_child_receives_only_confident_available_movement_windows():
    model = HierarchicalTangentDecoder(.7)
    model.parent_ = FakeParent()
    child = RecordingChild()
    model.children_ = {"broad": RecordingChild(), "narrow": child}
    broad = np.zeros((4, 3, 8))
    broad[:, 0, 0] = [.2, .6, .7, .9]
    narrow = np.zeros_like(broad)
    narrow[:, 0, 1] = [10, 20, 30, 40]
    narrow[3] = np.nan
    decision = model.decide(broad, narrow, np.array([True, True, True, False]))
    assert child.seen == [30]
    assert decision["predictions"].tolist() == [0, 0, 2, 0]
    assert decision["reasons"].tolist() == ["parent_rest", "movement_below_gate", "movement_accepted", "child_artifact_hold"]


def test_no_child_covariance_is_computed_when_no_windows_pass():
    model = HierarchicalTangentDecoder(.7)
    model.parent_ = FakeParent()
    child = RecordingChild()
    model.children_ = {"narrow": child}
    X = np.full((3, 3, 8), .2)
    model.decide(X, X, np.ones(3, dtype=bool))
    assert child.seen == []


def test_validation_cannot_share_fit_and_score_runs():
    with pytest.raises(ValueError, match="disjoint"):
        split_records([{"run": 7}], [1, 7], [7, 8])


def test_low_score_movement_holds_count_as_classification_errors():
    records = [{"trial_id": str(i), "label_id": i, "label": label}
               for i, label in enumerate(["REST", "HAND_OPEN", "HAND_CLOSE"])]
    decision = {"predictions": np.array([0, 0, 0]), "movement_score": np.array([.1, .6, .6]),
                "forwarded": np.zeros(3, dtype=bool),
                "reasons": np.array(["parent_rest", "movement_below_gate", "movement_below_gate"])}
    scores = stage_scores(np.array([0, 1, 2]), decision, records, records)
    assert scores["coverage"] == 1
    assert scores["balanced_accuracy"] == pytest.approx(1 / 3)
    assert scores["true_movement_pass_fraction"] == 0
    assert scores["macro_gate_balanced_accuracy"] == .5


def test_fitted_hierarchy_roundtrip_and_child_training_classes(tmp_path):
    import joblib

    rng = np.random.default_rng(12)
    y = np.arange(36) % 3
    broad = rng.normal(size=(36, 3, 80)) * 1e-6
    narrow = rng.normal(size=(36, 3, 80)) * 1e-6
    available = np.ones(36, dtype=bool)
    for i, label in enumerate(y):
        broad[i, label] *= 4
        narrow[i, label] *= 4
    model = HierarchicalTangentDecoder().fit(broad, narrow, y, available)
    assert model.parent_.classes_.tolist() == [0, 1]
    assert all(child.classes_.tolist() == [1, 2] for child in model.children_.values())
    before = model.decide(broad, narrow, available)
    path = tmp_path / "hierarchy.joblib"
    joblib.dump(model, path)
    after = joblib.load(path).decide(broad, narrow, available)
    np.testing.assert_array_equal(before["predictions"], after["predictions"])
    np.testing.assert_allclose(before["movement_score"], after["movement_score"])
