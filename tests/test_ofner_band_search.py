import numpy as np
import pytest

from eeg_decoder.ofner_band_search import gate_metrics, select_finalists


def candidate(band, threshold, pooled_ba, individual_ba, child_ba=.6, missed=.3,
              phase="validation", processing="causal"):
    shared = {"phase": phase, "processing": processing, "band_hz": band,
              "threshold": threshold, "child_only_open_close_ba": child_ba,
              "movement_below_threshold_fraction": missed, "coverage": 1.,
              "movement_artifact_hold_fraction": 0., "rest_false_movement_fraction": .2}
    return [{**shared, "scope": "pooled", "balanced_accuracy": pooled_ba},
            {**shared, "scope": "subject_001", "balanced_accuracy": individual_ba}]


def test_selection_prioritizes_pooled_ba_over_individual_and_child_ba():
    rows = candidate([15, 25], .6, .6, .4, child_ba=.5, missed=.4)
    rows += candidate([20, 30], .8, .5, .9, child_ba=.9, missed=.1)
    assert select_finalists(rows)[0]["band_hz"] == [15, 25]


def test_test_scores_and_leaky_cleaner_validation_cannot_change_selection():
    rows = candidate([15, 25], .6, .6, .5) + candidate([15, 30], .65, .55, .5)
    selected = select_finalists(rows)
    rows += candidate([25, 30], .8, 1., 1., phase="exploratory_test")
    rows += candidate([20, 25], .7, 1., 1., processing="cleaned")
    assert select_finalists(rows) == selected


def test_tied_pooled_ba_uses_child_ba_then_individual_ba():
    rows = candidate([15, 25], .6, .6, .7, child_ba=.55)
    rows += candidate([20, 30], .65, .6, .5, child_ba=.6)
    rows += candidate([20, 30], .7, .6, .55, child_ba=.6)
    selected = select_finalists(rows)
    assert [r["threshold"] for r in selected] == [.7, .65]


def test_threshold_misses_exclude_artifact_holds_and_include_boundary_correctly():
    labels = np.array([0, 1, 1, 2])
    decision = {"movement_score": np.array([.2, .59, .6, .8]),
                "reasons": np.array(["parent_rest", "movement_below_gate",
                                     "movement_accepted", "child_artifact_hold"])}
    metrics = gate_metrics(labels, decision, .6)
    assert metrics["movement_below_threshold_fraction"] == pytest.approx(1 / 3)
    assert metrics["movement_artifact_hold_fraction"] == pytest.approx(1 / 3)
    assert gate_metrics(labels, decision, .8)["movement_below_threshold_fraction"] == pytest.approx(2 / 3)
