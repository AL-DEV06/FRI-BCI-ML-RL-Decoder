"""Frozen, exploratory supervised request policy. Fit and score are separate commands."""
from __future__ import annotations
import argparse
import io
import json
import zipfile
from pathlib import Path
import joblib
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfilt
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from analysis import bciciv_ds1_request_pilot as pilot

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "configs/bciciv_ds1_supervisor_protocol.json"
OLD = ROOT / "results/bciciv_ds1_request_pilot_2026-11-19"
TES = ROOT / "results/tesollo_dg5f_embodiment_2026-11-30/study2_240_tesollo_summaries.json"
METHODS = ("learned_eeg_slot", "matched_eeg_only", "blind_slot_clock")

def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")

def features(cnt, channels):
    x = np.asarray(cnt[:, channels], dtype=float).T
    x -= x.mean(axis=0, keepdims=True)
    x = sosfilt(butter(4, [8, 30], fs=100, btype="bandpass", output="sos"), x, axis=-1)
    ends = np.arange(200, x.shape[1] + 1, 25)
    z = np.array([np.concatenate([np.log(np.maximum(x[:, e-w:e].var(axis=1), 1e-12))
                                  for w in (75, 150, 200)]) for e in ends])
    if len(z) < 2:
        raise ValueError("Run too short")
    return np.c_[z[1:], np.diff(z, axis=0)], ends[1:] / 100, ends[1:]

def design(x, times, method):
    phase = (np.asarray(times) % 20) / 20
    clock = np.c_[phase, 1-phase, np.sin(2*np.pi*phase), np.cos(2*np.pi*phase)]
    if method == "blind_slot_clock":
        return clock
    if method == "matched_eeg_only":
        return x
    if method == "learned_eeg_slot":
        return np.c_[x, clock]
    raise ValueError(method)

def fold_train_mask(times, heldout, valid):
    return valid & ((times < times[heldout[0]] - 2.5) | (times > times[heldout[-1]] + 2.5))

def requests(prob, times, threshold, duration):
    """Only scores, timestamps and own request state enter this causal controller."""
    emitted, occupied = [], set()
    armed, low_since, last = True, None, -1e9
    for p, t in zip(prob, times):
        if not armed:
            if p < .5:
                if low_since is None:
                    low_since = t
                if t-low_since >= .5-1e-9 and t-last >= 1-1e-9:
                    armed = True
            else:
                low_since = None
        slot = int(t // 20)
        available = slot < int(duration // 20) and slot not in occupied and t % 20 <= 17
        if armed and available and p >= threshold and t-last >= 1-1e-9:
            emitted.append(float(t))
            occupied.add(slot)
            armed, low_since, last = False, None, t
    return emitted

def constrain_frozen(req, duration):
    occupied, out = set(), []
    for t in req:
        slot = int(t//20)
        if slot < int(duration//20) and slot not in occupied and t % 20 <= 17:
            out.append(t)
            occupied.add(slot)
    return out

def metrics(reqs, intervals):
    result = pilot.score_requests_multi_run(reqs, intervals)
    rest_min = sum(e-s for run in intervals for s,e,y in run if y == 0) / 60
    if rest_min <= 0:
        raise ValueError("Missing REST exposure")
    result["rest_minutes_full_precision"] = rest_min
    result["false_starts_per_rest_min_full_precision"] = result["false_starts"] / rest_min
    return result

def calibrate(prob, times, duration, intervals):
    feasible = []
    for threshold in [*np.linspace(.05, .99, 95), 1.1]:
        m = metrics([requests(prob, times, threshold, duration)], [intervals])
        if m["false_starts_per_rest_min_full_precision"] <= 3:
            feasible.append((m["detected_episodes"], -m["false_starts"], float(threshold), m))
    best = max(feasible, key=lambda row: row[:3])
    return {"threshold": best[2], "oof_metrics": best[3]}

def verified_inputs(data_dir):
    paths = [data_dir/"BCICIV_1_mat.zip", data_dir/"true_labels.zip", PROTOCOL,
             Path(__file__), Path(pilot.__file__), OLD/"exported_timestamped_requests_runs234.json",
             OLD/"robomimic_240_summaries.json", TES]
    hashes = {str(p): pilot.sha256_file(p) for p in paths}
    for p, expected in zip(paths, [pilot.EXPECTED_MAT_ZIP_SHA256, pilot.EXPECTED_LABELS_ZIP_SHA256]):
        if hashes[str(p)] != expected:
            raise ValueError(f"Archive checksum mismatch: {p}")
    return hashes

def load_subject(data_dir, subject):
    with zipfile.ZipFile(data_dir/"BCICIV_1_mat.zip") as z:
        m = loadmat(io.BytesIO(z.read(f"BCICIV_eval_ds1{subject}.mat")), squeeze_me=True, struct_as_record=False)
    with zipfile.ZipFile(data_dir/"true_labels.zip") as z:
        y = loadmat(io.BytesIO(z.read(f"BCICIV_eval_ds1{subject}_1000Hz_true_y.mat")), squeeze_me=True)["true_y"]
    cnt = m["cnt"].astype(float)*.1
    if len(y) != len(cnt)*10:
        raise ValueError("Signal/label timebase mismatch")
    channels = [list(m["nfo"].clab).index(c) for c in pilot.CHANNELS_9]
    return cnt, y, channels, pilot.get_4_runs_100hz(y)

def run_data(cnt, y, channels, bounds):
    start, stop = bounds
    x,t,e = features(cnt[start:stop], channels)
    labels = y[start*10:stop*10]
    endpoint = labels[e*10-1]
    return x,t,endpoint,pilot.extract_unmasked_intervals(labels),(stop-start)/100

def fit(data_dir, out):
    if out.exists():
        raise FileExistsError("Fit destination exists; preserve the previous freeze")
    hashes = verified_inputs(data_dir)
    config = json.loads(PROTOCOL.read_text())
    out.mkdir(parents=True)
    frozen = {"input_hashes": hashes, "protocol": config, "subjects": {}}
    for sub in config["subjects"]:
        cnt,y,ch,runs = load_subject(data_dir, sub)
        x,t,labels,intervals,duration = run_data(cnt,y,ch,runs[0])
        valid = np.isfinite(labels)
        target = (labels != 0).astype(int)
        records, models, probabilities = {}, {}, {}
        for method in METHODS:
            X = design(x,t,method)
            oof = np.full(len(t), np.nan)
            kwargs = dict(config["estimator"])
            kwargs.pop("name")
            for block in np.array_split(np.arange(len(t)), 5):
                train = fold_train_mask(t, block, valid)
                if len(np.unique(target[train])) != 2:
                    raise ValueError(f"Unscorable training fold {sub}/{method}")
                model = HistGradientBoostingClassifier(**kwargs)
                model.fit(X[train], target[train], sample_weight=np.where(target[train] == 0, 2., 1.))
                oof[block] = model.predict_proba(X[block])[:,1]
            if not np.isfinite(oof).all():
                raise ValueError("Incomplete OOF scores")
            records[method] = calibrate(oof,t,duration,intervals)
            model = HistGradientBoostingClassifier(**kwargs)
            model.fit(X[valid],target[valid],sample_weight=np.where(target[valid] == 0, 2., 1.))
            models[method] = model
            probabilities[method] = oof
        joblib.dump(models, out/f"ds1{sub}_models.joblib")
        np.savez_compressed(out/f"ds1{sub}_run1_oof.npz", times=t, **probabilities)
        frozen["subjects"][sub] = records
        print(f"Fitted ds1{sub}: " + str({k:v['threshold'] for k,v in records.items()}),flush=True)
    frozen["artifact_hashes"] = {p.name:pilot.sha256_file(p) for p in out.iterdir() if p.is_file()}
    write_json(out/"fit_freeze.json", frozen)

def lookups():
    f = json.loads((OLD/"robomimic_240_summaries.json").read_text())["rollouts_by_seed"]
    t = json.loads(TES.read_text())
    tables = {"franka": {(int(s),int(k)):r for s,rows in f.items() for k,r in rows.items()},
              "tesollo": {(r["seed"],r["window_start"]):r for r in t}}
    expected = {(s,k) for s in range(3) for k in range(1,400,5)}
    for table in tables.values():
        if set(table) != expected:
            raise ValueError("Incomplete or duplicate physics lookup grid")
    return tables

def replay(req, intervals, duration, tables):
    occupied, events = set(), []
    for t in req:
        slot = int(t//20)
        state = next(("imagery" if y else "rest" for a,b,y in intervals if a <= t < b), "transition")
        status = "tail" if slot >= int(duration//20) else "busy" if slot in occupied else "accepted"
        event = {"time_s":t,"slot":slot,"state":state,"status":status,"retained":{}}
        if status == "accepted":
            occupied.add(slot)
            step = round((t%20)*20)+1
            if step not in range(1,400,5):
                raise ValueError("Request is not on the 4 Hz / 20 Hz lookup grid")
            event["robot_start_step"] = step
            for name, table in tables.items():
                event["retained"][name] = [bool(table[s,step]["terminal_retained"] and not table[s,step]["post_acquisition_loss"]) for s in range(3)]
        events.append(event)
    return events

def evaluate(data_dir, out):
    frozen = json.loads((out/"fit_freeze.json").read_text())
    if verified_inputs(data_dir) != frozen["input_hashes"]:
        raise ValueError("Frozen input/code changed")
    for name, sha in frozen["artifact_hashes"].items():
        if pilot.sha256_file(out/name) != sha:
            raise ValueError(f"Frozen artifact changed: {name}")
    dest = out/"evaluation"
    dest.mkdir(exist_ok=False)
    tables = lookups()
    old = json.loads((OLD/"exported_timestamped_requests_runs234.json").read_text())
    result = {"interpretation":frozen["protocol"]["interpretation"],"participants":{},"fit_freeze_sha256":pilot.sha256_file(out/"fit_freeze.json")}
    all_events = []
    for sub in frozen["protocol"]["subjects"]:
        cnt,y,ch,runs = load_subject(data_dir,sub)
        models = joblib.load(out/f"ds1{sub}_models.joblib")
        streams, ints, evs = {}, [], {}
        scores = {}
        for number in (2,3,4):
            x,t,labels,intervals,duration = run_data(cnt,y,ch,runs[number-1])
            ints.append(intervals)
            methods = {}
            for method in METHODS:
                prob = models[method].predict_proba(design(x,t,method))[:,1]
                methods[method] = requests(prob,t,frozen["subjects"][sub][method]["threshold"],duration)
                scores[f"run{number}_{method}"] = prob
            scores[f"run{number}_times"] = t
            for method, data in old[f"ds1{sub}"].items():
                methods[method] = [e["request_time_s"] for e in data["events"] if e["eval_run"] == number]
            methods["frozen_accumulator_same_slot_constraints"] = constrain_frozen(methods["eeg_sustained_leaky_accum"], duration)
            for method, req in methods.items():
                streams.setdefault(method,[]).append(req)
                records = [{"subject":sub,"run":number,"method":method,**e} for e in replay(req,intervals,duration,tables)]
                evs.setdefault(method,[]).extend(records)
                all_events.extend(records)
        person = {}
        for method, reqs in streams.items():
            m = metrics(reqs,ints)
            m["accepted"] = {state:sum(e["status"] == "accepted" and e["state"] == state for e in evs[method]) for state in ("imagery","rest","transition")}
            m["retained_seed_means"] = {robot:{state:sum(np.mean(e["retained"][robot]) for e in evs[method] if e["status"] == "accepted" and e["state"] == state) for state in ("imagery","rest","transition")} for robot in tables}
            person[method] = m
        result["participants"][sub] = person
        np.savez_compressed(dest/f"ds1{sub}_score_streams.npz",**scores)
        print(f"Scored ds1{sub}",flush=True)
    aggregate = {}
    for method in next(iter(result["participants"].values())):
        rows = [p[method] for p in result["participants"].values()]
        aggregate[method] = {"detected":sum(p["detected_episodes"] for p in rows),"episodes":sum(p["n_imagery_episodes"] for p in rows),
            "mean_false_starts_per_rest_min":float(np.mean([p["false_starts_per_rest_min_full_precision"] for p in rows])),
            "retained":{r:{s:sum(p["retained_seed_means"][r][s] for p in rows) for s in ("imagery","rest","transition")} for r in tables}}
    result["aggregate"] = aggregate
    write_json(dest/"metrics.json",result)
    write_json(dest/"request_events.json",all_events)
    lines = ["# Exploratory learned request supervisor", "",result["interpretation"],"", "All methods shown; calibration budget is not an evaluation guarantee. Robot counts are lookup-based seed means, not new simulations.","", "| Method | Detected / 720 | Mean FS/REST-min | Franka imagery / REST / transition | Tesollo imagery / REST / transition |", "|---|---:|---:|---|---|"]
    for method,row in aggregate.items():
        vals = [" / ".join(f"{row['retained'][r][s]:.1f}" for s in ("imagery","rest","transition")) for r in tables]
        lines.append(f"| {method} | {row['detected']} / {row['episodes']} | {row['mean_false_starts_per_rest_min']:.3f} | {vals[0]} | {vals[1]} |")
    lines += ["", "The matched EEG-only model uses identical features, estimator, folds, threshold selection and hard slot constraints. This isolates slot-clock model inputs. The constrained frozen accumulator isolates hard scheduling rules. Legacy baselines retain their original earlier first prediction and calibration.", "", "Labels only enter fitting/calibration/scoring, never online features or action state. No pretrained Stieger backbone is transferred. Rearming and scheduling are engineered. Tesollo uses scripted motion, Franka an external pretrained BC-RNN. Harness retention criteria differ. Four people and previously inspected evaluation runs limit inference."]
    (dest/"summary.md").write_text("\n".join(lines),encoding="utf-8")
    write_json(dest/"SHA256SUMS.json",{p.name:pilot.sha256_file(p) for p in dest.iterdir() if p.is_file()})

def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=["fit","evaluate"])
    p.add_argument("--data-dir",type=Path,required=True)
    p.add_argument("--out-dir",type=Path,required=True)
    a = p.parse_args()
    with threadpool_limits(limits=2):
        (fit if a.stage == "fit" else evaluate)(a.data_dir,a.out_dir)

if __name__ == "__main__":
    main()
