from argparse import Namespace
from unittest.mock import patch

import numpy as np
import pytest

from eeg_decoder.export_hand_replay import export, randomized_surrogate


def test_surrogates_are_reproducible_finite_and_preserve_source_class_provenance():
    pool = np.random.default_rng(2).normal(0, 20e-6, (12, 3, 1024))
    labels = np.repeat([0, 1, 2], 4)
    first, rows = randomized_surrogate(pool, labels, 12, 97)
    repeat, repeat_rows = randomized_surrogate(pool, labels, 12, 97)
    changed, _ = randomized_surrogate(pool, labels, 12, 98)
    np.testing.assert_array_equal(first, repeat)
    assert rows == repeat_rows
    assert not np.array_equal(first, changed)
    assert np.isfinite(first).all()
    for generated, row in zip(first, rows):
        assert labels[row["source_index"]] == row["source_condition"]
        assert not np.array_equal(generated, pool[row["source_index"]])
    assert np.bincount([r["source_condition"] for r in rows]).tolist() == [4, 4, 4]


def test_synthetic_export_refuses_test_runs_and_recorded_predictions(tmp_path):
    args = Namespace(config="configs/ofner2017.json", mode="synthetic", predictions=None,
                     runs=[5], subject=1, trials=3, seed=97, demo_commands=False,
                     output=str(tmp_path / "never.npz"))
    # The run guard must fail before reading any source recording.
    with patch("eeg_decoder.export_hand_replay.read_json", return_value={"files": []}):
        with pytest.raises(ValueError, match="runs 1-4"):
            export(args)
        args.runs = [1, 2]
        args.predictions = "recorded-decisions.json"
        with pytest.raises(ValueError, match="synthetic EEG"):
            export(args)
    assert not (tmp_path / "never.npz").exists()
