import numpy as np
import pytest

pytest.importorskip("autoreject")
from eeg_decoder.offline_cleaning import coverage_metrics, fit_repair, model, zero_phase


def test_fixed_voltage_repairs_and_rejects_and_survives_serialization(tmp_path):
    import joblib
    import mne
    from eeg_decoder.offline_cleaning import FixedVoltageAutoReject
    names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2"]
    info = mne.create_info(names, 160, "eeg")
    info.set_montage("colin27_1005")
    rng = np.random.default_rng(2)
    data = rng.normal(size=(12, 10, 320)) * 2e-6
    epochs = mne.EpochsArray(data, info, baseline=None, verbose=False)
    settings = {"autoreject_threshold_uv": 150, "autoreject_max_repair_fraction": .3,
                "autoreject_interpolate": [3], "autoreject_consensus": [.6], "autoreject_cv": 3}
    repair = FixedVoltageAutoReject(settings).fit(epochs)
    changed = data[:3].copy()
    changed[0, 0, 100] = 200e-6  # repair one channel
    changed[1, :6, 100] = 200e-6  # reject at consensus
    changed[2, 0, 100] = 100e-6  # keep below voltage threshold
    test = mne.EpochsArray(changed, info, baseline=None, verbose=False)
    cleaned, log = repair.transform(test, return_log=True)
    assert np.allclose(list(repair.threshes_.values()), 150e-6)
    assert log.bad_epochs.tolist() == [False, True, False]
    assert log.labels[0, 0] == 2
    assert np.ptp(cleaned.get_data()[0, 0]) < 150e-6
    assert max((row == 2).sum() for row in log.labels) <= 3
    path = tmp_path / "fixed.joblib"
    joblib.dump(repair, path)
    restored = joblib.load(path)
    np.testing.assert_allclose(restored.transform(test).get_data(), cleaned.get_data())
    with pytest.raises(ValueError, match="cap"):
        FixedVoltageAutoReject({**settings, "autoreject_interpolate": [4]}).fit(epochs)


def test_offline_filter_uses_future_samples():
    original = np.zeros((3, 1000))
    altered = original.copy()
    altered[:, 500] = 1
    first = zero_phase(original, 160, [8, 30])
    second = zero_phase(altered, 160, [8, 30])
    assert np.max(np.abs(first[:, 480:500] - second[:, 480:500])) > .001
    assert np.isfinite(second).all()


@pytest.mark.parametrize("subject,run", [(1, 12), (6, 4)])
def test_repair_does_not_fit_exploratory_or_reserved_data(monkeypatch, subject, run):
    monkeypatch.setattr("eeg_decoder.offline_cleaning.autoreject_model", lambda _: pytest.fail("Must reject before creating fitter"))
    with pytest.raises(ValueError, match="runs 4/8"):
        fit_repair([None], [{"subject": subject, "run": run}], {})


def test_rejected_windows_reduce_coverage_adjusted_score():
    records = [{"trial_id": str(i), "label_id": i % 2} for i in range(4)]
    predictions = [{**r, "prediction": r["label_id"]} for r in records[:2]]
    result = coverage_metrics(predictions, records)
    assert result["test_coverage"] == .5
    assert result["coverage_adjusted_balanced_correct_fraction"] == .5
    with pytest.raises(ValueError, match="Duplicate"):
        coverage_metrics(predictions + predictions, records)


def test_ledoit_wolf_csp_handles_average_reference():
    rng = np.random.default_rng(17)
    X = rng.normal(size=(40, 9, 320)) * 1e-6
    y = np.arange(40) % 2
    for i in range(40):
        X[i, y[i]] *= 5
    X -= X.mean(axis=1, keepdims=True)
    estimator = model("ledoit_wolf", 9)
    estimator.fit(X[:30], y[:30])
    predicted = estimator.predict(X[30:])
    assert np.mean(predicted == y[30:]) >= .9
    assert np.isfinite(estimator.predict_proba(X[30:])).all()
