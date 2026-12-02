import json
from pathlib import Path

import numpy as np
import pytest

from eeg_decoder.perezblanco_data import EEG, TASK, phase_windows, select_cohort
from eeg_decoder.perezblanco_wrist import axis_diagnostic, filtering, load_config, metrics, split_indices
from eeg_decoder.wrist_commands import load_wrist_predictions
from mujoco_hand.commands import load_decoder_trials


def phase_fixture():
    fs, n = 512, 401*512
    states = {key: np.zeros(n) for key in ["movement", "preview", "fixation", "return", "target"]}
    for trial in range(40):
        start = trial*10*fs
        for role, offset in [("fixation", 0), ("preview", 3*fs), ("movement", 5*fs), ("return", round(7.5*fs))]:
            states[role][start+offset:start+offset+4] = 1
        states["target"][start+5*fs] = trial % 4 + 1
    return states, fs, n


def test_rest_and_active_windows_never_cross_measured_phases():
    states, fs, n = phase_fixture()
    # Return starts five samples earlier than nominal in one trial.
    states["return"][round(7.5*fs):round(7.5*fs)+4] = 0
    states["return"][round(7.5*fs)-5:round(7.5*fs)-1] = 1
    rows = phase_windows(states, fs, n, 1, 1)
    assert len(rows) == 80
    assert np.bincount([r["label"] for r in rows]).tolist() == [40, 10, 10, 10, 10]
    rest, active = rows[:2]
    assert rest["parent_bounds_samples"] == [3*fs, 5*fs]
    assert active["parent_bounds_samples"] == [round(5.5*fs), round(7.5*fs)-5]
    assert active["mrcp_bounds_samples"] == [5*fs, 7*fs]
    assert rest["parent_bounds_samples"][1] <= active["mrcp_bounds_samples"][0]
    states["preview"][:] = 0
    with pytest.raises(ValueError, match="phase edge"):
        phase_windows(states, fs, n, 1, 1)


def test_cohort_is_numeric_right_handed_not_first_five_rows(tmp_path):
    path = tmp_path / "participants.tsv"
    path.write_text("participant_id\thandedness\nsub-10\tr\nsub-01\tl\nsub-06\tr\nsub-02\tr\nsub-05\tr\nsub-03\tr\nsub-04\tr\n")
    assert [row["participant_id"] for row in select_cohort(path)] == ["sub-02", "sub-03", "sub-04", "sub-05", "sub-06"]


def test_both_filters_are_causal_and_car_uses_only_eight_eeg_channels():
    config = load_config("configs/perezblanco_wrist.json")
    x = np.random.default_rng(3).normal(0, 1e-5, (8, 4096))
    altered = x.copy(); altered[0, 2048:] += 1e-3
    for reference in ["car", "native"]:
        a, b = [filtering(samples, [.3, 3], reference, config) for samples in [x, altered]]
        np.testing.assert_array_equal(a[:, :2048], b[:, :2048])
    np.testing.assert_allclose(filtering(x, [8, 30], "car", config).mean(axis=0), 0, atol=1e-15)
    with pytest.raises(ValueError, match="eight"):
        filtering(np.zeros((16, 100)), [8, 30], "car", config)


def test_budget_counts_and_disjoint_target_splits():
    data = {}
    for subject in range(1, 6):
        records = []
        for run in range(1, 9):
            for trial in range(40):
                for label in [0, trial % 4 + 1]:
                    records.append({"trial_id": f"S{subject}:R{run}:T{trial}:L{label}", "run": run, "label": label})
        data[subject] = {"records": records, "labels": np.array([r["label"] for r in records]), "runs": np.array([r["run"] for r in records])}
    split, calibration, test = split_indices(data, 2)
    assert len(calibration) == 72 and len(test) == 400
    assert len(split["source_parent_fit"]) == 2560
    assert not set(split["target_child_calibration"]) & set(split["target_test"])


def test_wrist_and_hand_adapters_reject_each_others_tasks(tmp_path):
    path = tmp_path / "predictions.json"
    wrist = {"task": TASK, "trial_id": "wrist-one", "label": 1, "label_name": "WRIST_FLEXION",
             "output": 1, "output_name": "WRIST_FLEXION", "movement_score": .8}
    path.write_text(json.dumps([wrist]))
    assert load_wrist_predictions(path)[0]["output_name"] == "WRIST_FLEXION"
    with pytest.raises(ValueError, match="wrist"):
        load_decoder_trials(path)
    path.write_text(json.dumps([{"trial_id": "hand-one", "output": 1, "label": 1, "movement_score": .8}]))
    assert int(load_decoder_trials(path)[0].command) == 1
    with pytest.raises(ValueError, match="hand"):
        load_wrist_predictions(path)


def test_axis_polarity_denominators_do_not_hide_cross_axis_mistakes():
    matrix = np.array([[4, 2, 1, 1], [2, 4, 1, 1], [1, 1, 4, 2], [1, 1, 2, 4]])
    result = axis_diagnostic(matrix)
    assert result["axis_accuracy"] == .75
    assert result["within_correct_axis_polarity_accuracy"] == 16/24
    assert result["n_axis_crossing"] == 8 and result["n_opposite_direction_within_axis"] == 8
