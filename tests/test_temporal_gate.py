import numpy as np

from eeg_decoder.temporal_gate import apply_policy


def test_two_confident_votes_must_be_for_same_direction_in_last_three_ticks():
    scores = [[.8, .8, .2], [.8, .2, .8], [.8, .8, .2],
              [.9, .51, .49], [.9, .2, .8], [.9, .2, .8]]
    outputs, reasons = apply_policy(scores, {"votes": [2, 3], "child_enter": .60, "margin": .10})
    np.testing.assert_array_equal(outputs, [0, 0, 1, 0, 0, 2])
    assert reasons[3] == "child_margin_hold"


def test_hysteresis_retains_below_enter_and_releases_below_exit():
    # Smoothed movement scores are .80, .60, .50, .60, .65.
    scores = [[.8, .8, .2], [.4, .8, .2], [.4, .8, .2], [.7, .8, .2], [.7, .8, .2]]
    settings = {"alpha": .5, "macro_exit": .55, "child_enter": .60, "child_exit": .55, "margin": .10}
    outputs, _ = apply_policy(scores, settings)
    np.testing.assert_array_equal(outputs, [1, 1, 0, 0, 1])


def test_near_tie_forces_hold_even_while_smoothed_command_would_be_retained():
    settings = {"alpha": .1, "macro_exit": .55, "child_enter": .60, "child_exit": .55, "margin": .10}
    scores = [[.9, .95, .05], [.9, .51, .49], [.9, .05, .95]]
    outputs, reasons = apply_policy(scores, settings)
    np.testing.assert_array_equal(outputs, [1, 0, 0])
    assert reasons[1] == "child_margin_hold"
    np.testing.assert_array_equal(apply_policy(scores[:2], settings)[0], outputs[:2])
