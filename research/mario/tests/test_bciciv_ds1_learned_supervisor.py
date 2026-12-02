import numpy as np
import pytest
from analysis import bciciv_ds1_learned_supervisor as s

def test_features_are_causal_and_time_aligned():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(1000,9))
    a,t,e = s.features(x,list(range(9)))
    changed = x.copy()
    changed[600:] += rng.normal(size=(400,9))*100
    b,tt,ee = s.features(changed,list(range(9)))
    np.testing.assert_array_equal(a[e <= 600],b[e <= 600])
    assert t[0] == 2.25 and np.all(np.diff(t) == .25)
    assert a.shape[1] == 54
    np.testing.assert_array_equal(t,tt)
    np.testing.assert_array_equal(e,ee)

def test_blind_design_does_not_observe_eeg():
    t = np.arange(2,10,.25)
    np.testing.assert_array_equal(s.design(np.zeros((len(t),54)),t,'blind_slot_clock'),
                                  s.design(np.ones((len(t),54))*999,t,'blind_slot_clock'))

def test_fold_exclusion_covers_feature_support():
    t = np.arange(2.25,30,.25)
    held = np.arange(30,40)
    mask = s.fold_train_mask(t,held,np.ones(len(t),bool))
    assert not mask[(t >= t[30]-2.5) & (t <= t[39]+2.5)].any()
    assert mask[0] and mask[-1]

def test_controller_busy_rearm_transition_carryover_and_deadline():
    t = np.arange(2.25,60,.25)
    p = np.ones(len(t))*.9
    assert s.requests(p,t,.8,60) == [2.25]  # No truth/slot reset rearms.
    p[(t >= 10) & (t <= 11)] = .1
    assert s.requests(p,t,.8,60) == [2.25,20.0]
    assert s.requests(p,t,1.1,60) == []
    assert s.requests(np.ones(12),np.arange(17.25,20,.25),.8,20) == []
    assert s.requests(np.ones(8),np.arange(40,42,.25),.8,43) == []
    p[:] = np.nan
    assert s.requests(p,t,.8,60) == []

def test_calibration_budget_is_full_precision_and_hold_feasible():
    times = np.arange(2.25,20,.25)
    intervals = [(0,19.999,0)]  # One false start exceeds 3/min, just barely.
    chosen = s.calibrate(np.ones(len(times))*.9,times,20,intervals)
    assert chosen['threshold'] > .9
    assert chosen['oof_metrics']['false_starts'] == 0

def test_replay_matches_exact_clock_and_rejects_busy_and_tail():
    tables = {'robot':{(seed,k):{'terminal_retained':k < 350,'post_acquisition_loss':False}
                       for seed in range(3) for k in range(1,400,5)}}
    events = s.replay([2.25,3.,20.,40.],[(0,10,0),(10,43,1)],43,tables)
    assert [e['status'] for e in events] == ['accepted','busy','accepted','tail']
    assert events[0]['robot_start_step'] == 46
    assert events[2]['robot_start_step'] == 1
    assert events[0]['retained']['robot'] == [True]*3
    with pytest.raises(ValueError,match='grid'):
        s.replay([2.1],[],20,tables)
    assert s.constrain_frozen([2.25,3.,19.,20.,39.,40.],43) == [2.25,20.]

def test_controller_prefix_invariant_to_future_scores():
    times = np.arange(2.25,80,.25)
    p = .5+.45*np.sin(times)
    full = s.requests(p,times,.6,80)
    prefix = s.requests(p[times<40],times[times<40],.6,80)
    assert prefix == [t for t in full if t<40]

def test_legacy_lookup_reproduces_published_franka_accumulator():
    import json
    tables = s.lookups()
    old = json.loads((s.OLD/'exported_timestamped_requests_runs234.json').read_text())
    sums = {state:0. for state in ('imagery','rest','transition')}
    for person in old.values():
        for e in person['eeg_sustained_leaky_accum']['events']:
            if e['scheduler_status'] == 'accepted':
                k = e['robot_start_step_20hz']
                sums[e['state']] += np.mean([tables['franka'][seed,k]['terminal_retained'] and
                                            not tables['franka'][seed,k]['post_acquisition_loss'] for seed in range(3)])
    assert sums == {'imagery':154.,'rest':59.,'transition':57.}
