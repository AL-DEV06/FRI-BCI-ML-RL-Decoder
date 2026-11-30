from pathlib import Path
import struct

import mne
import numpy as np
import pytest

from eeg_decoder.ofner2017 import fit_cleaner, load_config, metrics, read_recording, window_records


@pytest.fixture
def config():
    return load_config(Path(__file__).parents[1] / "configs/ofner2017.json")


def test_ofner_marker_mapping_uses_cue_and_trial_end(config):
    onset, descriptions = [], []
    for repetition in range(6):
        for code in range(1536, 1543):
            cue = 2 + (7 * repetition + code - 1536) * 8
            onset.extend([cue, cue + 3])
            descriptions.extend([str(code), "33536"])
    annotations = mne.Annotations(onset, np.full(len(onset), 1 / 512), descriptions)
    records, slices = window_records(annotations, 400 * 512, 1, 1, config)
    assert len(records) == 18
    assert {r["source_annotation"]: r["label"] for r in records} == {
        "1540": "HAND_CLOSE", "1541": "HAND_OPEN", "1542": "REST"}
    assert all(stop - start == 1024 for start, stop in slices)
    assert all(r["window_end_seconds"] == r["trial_end_seconds"] for r in records)
    selected_end = descriptions.index("1540") + 1
    annotations.onset[selected_end] += 1
    with pytest.raises(ValueError, match="timing"):
        window_records(annotations, 400 * 512, 1, 1, config)


def test_ofner_cleaner_rejects_test_run_before_fitting(config, monkeypatch):
    monkeypatch.setattr("eeg_decoder.ofner2017.FixedVoltageAutoReject",
                        lambda _: pytest.fail("Must reject test data before constructing cleaner"))
    with pytest.raises(ValueError, match="training runs"):
        fit_cleaner([None], [{"subject": 1, "run": 9}], config)


def test_three_class_metrics_count_missing_prediction_as_unsuccessful():
    names = ["REST", "HAND_OPEN", "HAND_CLOSE"]
    records = [{"trial_id": str(i), "label_id": i % 3, "label": names[i % 3]} for i in range(6)]
    selected = records[:3]
    result = metrics(np.array([0, 1, 2]), np.array([0, 1, 2]), records, selected)
    assert result["balanced_accuracy"] == 1
    assert result["coverage"] == .5
    assert result["coverage_adjusted_balanced_correct_fraction"] == .5
    assert result["rest_false_movement_fraction"] == 0


def test_current_model_families_support_three_average_referenced_classes(config):
    from eeg_decoder.baseline import build_model
    from eeg_decoder.compare_subjects import build_riemannian_model

    rng = np.random.default_rng(17)
    X = rng.normal(size=(60, 9, 128)) * 1e-6
    y = np.arange(60) % 3
    for i, label in enumerate(y):
        X[i, label] *= 5
    X -= X.mean(axis=1, keepdims=True)
    for model in (build_model(config), build_riemannian_model()):
        model.fit(X[:45], y[:45])
        probability = model.predict_proba(X[45:])
        assert probability.shape == (15, 3)
        assert np.isfinite(probability).all()
        np.testing.assert_allclose(probability.sum(axis=1), 1)
        np.testing.assert_allclose(model.predict_proba(X[45:46])[0], probability[0], rtol=1e-5)


def test_gdf_unspecified_units_and_trailing_padding_are_handled_without_zero_fill(config, tmp_path, monkeypatch):
    path = tmp_path / "sample.gdf"
    header = bytearray(256 + 104 * 96)
    header[:8] = b"GDF 2.10"
    struct.pack_into("<H", header, 252, 96)
    path.write_bytes(header)
    montage = mne.channels.make_standard_montage("colin27_1005")
    names = config["channels"] + [name for name in montage.ch_names if name not in config["channels"]][:52]
    names += ["eog-l", "eog-m", "eog-r"]
    info = mne.create_info(names, 512, ["eeg"] * 61 + ["eog"] * 3)
    samples = np.full((64, 2048), 10.)
    samples[:, -127:] = np.nan

    def fake_raw(*args, **kwargs):
        raw = mne.io.RawArray(samples, info, verbose=False)
        raw.set_annotations(mne.Annotations([2.5], [1 / 512], ["33536"]))
        return raw

    monkeypatch.setattr(mne.io, "read_raw_gdf", fake_raw)
    raw, audit = read_recording(path, config)
    assert raw.n_times == 2048 - 127
    assert audit["trailing_invalid_padding_samples_removed"] == 127
    np.testing.assert_allclose(raw.get_data(), 10e-6)
    samples[0, 500] = np.nan
    with pytest.raises(ValueError, match="inside the recording"):
        read_recording(path, config)
