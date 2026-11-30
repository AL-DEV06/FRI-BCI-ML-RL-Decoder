import numpy as np

from eeg_decoder.ofner_calibration import fit_fold_methods, select_gate


def test_later_run_labels_do_not_influence_calibration_or_scoring_inputs():
    rng = np.random.default_rng(37)
    fit_records = [{"subject": subject, "label_id": label} for subject in (1, 2)
                   for label in np.tile([0, 1, 2], 8)]
    target_records = [{"run": run, "label_id": label} for run in (1, 2)
                      for label in np.tile([0, 1, 2], 6)]
    source = rng.normal(size=(48, 3, 80))
    target = rng.normal(size=(36, 3, 80))
    fit_kept = np.ones(48, dtype=bool)
    target_kept = np.ones(36, dtype=bool)
    inputs = target, target, target_kept, target_kept
    original = fit_fold_methods(source, source, fit_kept, fit_records, inputs, target_records, .65, (.5, .5))
    relabeled = [row if row["run"] == 1 else {**row, "label_id": (row["label_id"] + 1) % 3}
                 for row in target_records]
    modified = fit_fold_methods(source, source, fit_kept, fit_records, inputs, relabeled, .65, (.5, .5))
    for name, (scores, child, threshold, metadata) in original.items():
        other_scores, other_child, other_threshold, other_metadata = modified[name]
        np.testing.assert_array_equal(scores, other_scores)
        np.testing.assert_array_equal(child, other_child)
        assert threshold == other_threshold
        assert metadata == other_metadata


def test_adaptive_gate_penalizes_false_and_wrong_actions_over_holds():
    labels = np.array([0, 0, 1, 2])
    scores = np.array([.1, .7, .9, .7])
    available = np.ones(4, dtype=bool)
    predictions = np.array([1, 1, 2, 2])
    # The only high-scoring movement is confidently assigned the wrong subtype.
    assert select_gate(labels, scores, predictions, available, .65) > .9
    predictions[2] = 1
    threshold = select_gate(labels, scores, predictions, available, .65)
    assert .7 < threshold <= .9
