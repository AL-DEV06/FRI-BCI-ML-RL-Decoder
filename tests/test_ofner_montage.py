from types import SimpleNamespace

import numpy as np
import pytest

from eeg_decoder.baseline import preprocess_run
from eeg_decoder.ofner_montage import (CORE, EXTRA, GRID, REFERENCE, availability, filter_selected,
                                       load_protocol, montage_definitions, needs_decoupling, screening, split_ids, variants)
from eeg_decoder.ofner_montage_audit import recompute


def test_exact_requested_montages_and_missing_channel_logging():
    config, _, _ = load_protocol("configs/ofner_montage.json")
    montages = montage_definitions(config)
    assert [len(c) for c in montages.values()] == [9, 8, 15, 22]
    assert list(montages.values()) == [REFERENCE, CORE, GRID, GRID + EXTRA]
    audit = availability([c for c in GRID + EXTRA if c != "CPP3h"], montages)
    assert audit["tier2"] == ["CPP3h"]
    assert audit["tier1"] == []
    assert len(variants(config)) == 6
    for forbidden in ["Fp1", "AFz", "F7", "T7", "FTT7h", "TP8", "O1", "POz", "PPO1h"]:
        with pytest.raises(ValueError, match="excluded"):
            montage_definitions({**config, "tier2_additions": EXTRA + [forbidden]})


def test_reference_filtering_is_causal_and_car_uses_only_selected_channels():
    _, _, base = load_protocol("configs/ofner_montage.json")
    samples = np.random.default_rng(97).normal(0, 10e-6, (9, 4096))
    for reference in ["car", "native"]:
        original = filter_selected(samples, REFERENCE, base, [.3, 3], reference)
        altered = samples.copy()
        altered[0, 2048:] += 200e-6
        changed = filter_selected(altered, REFERENCE, base, [.3, 3], reference)
        np.testing.assert_array_equal(original[:, :2048], changed[:, :2048])
    car = filter_selected(samples, REFERENCE, base, [.3, 3], "car")
    np.testing.assert_array_equal(car, preprocess_run(samples, {**base, "bandpass_hz": [.3, 3]}))
    np.testing.assert_allclose(car.mean(axis=0), 0, atol=1e-15)
    assert not np.allclose(car, filter_selected(samples, REFERENCE, base, [.3, 3], "native"), atol=1e-10)


def test_split_has_no_held_person_in_source_or_calibration_in_test():
    config, primer, base = load_protocol("configs/ofner_montage.json")
    data = {}
    labels = np.tile(np.repeat([0, 1, 2], 6), 10)
    runs = np.repeat(np.arange(1, 11), 18)
    for subject in range(1, 6):
        records = [{"trial_id": f"Ofner2017:S{subject:02d}:MI:R{run:02d}:{i}", "run": int(run), "label_id": int(label)}
                   for i, (run, label) in enumerate(zip(runs, labels))]
        data[subject] = SimpleNamespace(records=records, parent_data=SimpleNamespace(labels=labels, runs=runs))
    split, calibration, test = split_ids(data, 3, base, config, primer)
    assert len(split["source_parent_fit"]) == 576 and len(split["source_child_fit"]) == 384
    assert len(split["source_rest_alignment"]) == 192
    assert calibration.sum() == 36 and test.sum() == 108
    assert not set(split["target_child_calibration"]) & set(split["target_test"])
    assert all(":S03:" not in key for key in split["source_parent_fit"])


def test_screen_and_conditional_trigger_obey_prespecified_boundaries():
    config, _, _ = load_protocol("configs/ofner_montage.json")
    ref = {"child_ba": .56, "system_ba": .44, "wrong_per_forwarded": .36,
           "rest_false": .16, "held_per_movement": .61}
    assert screening({**ref, "child_ba": .59, "rest_false": .18}, ref, config["screen"])["go"]
    assert not screening({**ref, "child_ba": .59, "rest_false": .181}, ref, config["screen"])["go"]
    assert not screening({**ref, "child_ba": .60, "system_ba": .439}, ref, config["screen"])["go"]
    assert screening({**ref, "wrong_per_forwarded": .33}, ref, config["screen"])["go"]
    assert not needs_decoupling(ref, ref)
    assert needs_decoupling(ref, {**ref, "held_per_movement": .62})
    assert needs_decoupling(ref, {**ref, "rest_false": .17})


def test_independent_metrics_distinguish_forwarded_and_all_movement_errors():
    rows = [{"label": label, "child": child, "output": output} for label, child, output in
            [(0, 1, 0), (0, 2, 2), (1, 1, 1), (1, 2, 0), (2, 1, 1), (2, 2, 0)]]
    result = recompute(rows)
    assert result["child_ba"] == .5
    assert result["rest_false"] == .5
    assert result["held_per_movement"] == .5
    assert result["wrong_per_movement"] == .25
    assert result["wrong_per_forwarded"] == .5
