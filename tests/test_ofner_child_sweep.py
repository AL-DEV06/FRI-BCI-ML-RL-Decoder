import numpy as np

from eeg_decoder.ofner_child_sweep import Session, choose, summarize


def test_holds_cannot_improve_child_only_metrics():
    records = [{"label": y, "child": p, "output": p} for y, p in [(0, 1), (1, 1), (1, 2), (2, 2), (2, 1)]]
    passed = summarize(records)
    held = summarize([{**r, "output": 0} for r in records])
    assert held["wrong_per_movement"] == 0 and passed["wrong_per_movement"] == .5
    assert held["child_ba"] == passed["child_ba"] == .5
    assert held["child_precision"] == passed["child_precision"]
    assert held["wrong_per_forwarded"] is None


def test_selection_does_not_read_outer_target_data():
    rng = np.random.default_rng(23)
    sources = [1, 2, 3, 4]
    data = {}
    labels = np.tile([0, 1, 2], 8)
    runs = np.repeat([1, 2], 12)
    for s in sources:
        features = rng.normal(size=(2, 24, 3))
        data[s, "imagery"] = Session(features, features, labels, runs, [])
    # No outer participant or execution session available to this inner search.
    index, scores = choose(data, sources, "imagery", [(8, 30, 1, 3), (13, 30, 1, 3)], [1, 2], 1)
    assert index == 1 and len(scores) == 1
