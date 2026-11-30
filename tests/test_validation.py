import numpy as np
import pytest

from eeg_decoder.baseline import load_config
from eeg_decoder.validation import select_settings


def development_data():
    from pathlib import Path
    config = load_config(Path(__file__).parents[1] / "configs/baseline.json")
    config["subjects"] = [1]
    records = [{"subject": 1, "run": run, "trial_id": f"{run}:{i}", "label_id": i % 2}
               for run in (4, 8) for i in range(4)]
    X = np.zeros((8, 9, 320))
    X[:, 0, 0] = [r["run"] * 10 + i % 4 for i, r in enumerate(records)]
    y = np.array([r["label_id"] for r in records])
    return config, records, X, y


def test_selection_refits_on_disjoint_complete_runs_and_stable_ties(monkeypatch):
    config, records, X, y = development_data()
    fits, validations = [], []

    class SpyModel:
        def fit(self, samples, labels):
            fits.append(samples[:, 0, 0].tolist())
            self.training_ids = set(samples[:, 0, 0])

        def predict(self, samples):
            assert not self.training_ids & set(samples[:, 0, 0])
            validations.append(samples[:, 0, 0].tolist())
            return samples[:, 0, 0].astype(int) % 2

    monkeypatch.setattr("eeg_decoder.validation.build_model", lambda settings: SpyModel())
    candidates = [{"csp_components": n, "csp_regularization": .1} for n in (4, 2)]
    result = select_settings(X, y, records, config, candidates)
    assert result["selected_settings"] == candidates[0]
    assert fits == [[40, 41, 42, 43], [80, 81, 82, 83]] * 2
    assert validations == [[80, 81, 82, 83], [40, 41, 42, 43]] * 2


def test_selection_rejects_run12_before_fitting(monkeypatch):
    config, records, X, y = development_data()
    records[0]["run"] = 12
    monkeypatch.setattr("eeg_decoder.validation.build_model", lambda _: pytest.fail("Model must not fit"))
    with pytest.raises(ValueError, match="only runs 4 and 8"):
        select_settings(X, y, records, config, [{"csp_components": 4, "csp_regularization": .1}])


def test_selection_rejects_reserved_subject_and_preprocessing_search():
    config, records, X, y = development_data()
    records[0]["subject"] = 6
    with pytest.raises(ValueError, match="Unexpected subjects"):
        select_settings(X, y, records, config, [{"csp_components": 4, "csp_regularization": .1}])
    records[0]["subject"] = 1
    with pytest.raises(ValueError, match="CSP settings only"):
        select_settings(X, y, records, config, [{"bandpass_hz": [7, 30]}])
