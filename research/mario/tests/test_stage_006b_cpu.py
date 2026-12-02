"""Regression tests for the 006B CPU staging + add-only shard-ledger repair entry point."""
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "outputs" / "agent_bridge" / "STAGE_006B_CPU.py"
SNAPSHOT = REPO / "results" / "phase2_v2_cued_ud_2026-11-21" / "shard_manifest_snapshot.json"
CHANNELS = ["FC3", "FCz", "FC4", "C3", "Cz", "C4", "CP3", "CPz", "CP4"]
RESERVED = {5, 6, 15, 18, 20, 27, 28, 34, 50, 54}


@pytest.fixture(scope="module")
def st():
    spec = importlib.util.spec_from_file_location("stage_006b_cpu", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_npz(path, sid, sess, md5="a" * 32, channels=CHANNELS, srate=100, payload=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        np.savez(f, subject_id=np.int64(sid), session_id=np.int64(sess), srate_hz=np.int64(srate),
                 channels=np.array(channels), source_md5=np.array(md5), x=np.full(8, payload, dtype=np.float32))
    return path


def entry(path, sid, sess, md5="a" * 32):
    return {"session_key": path.stem, "subject_id": sid, "session_id": sess, "partition": "source_train",
            "shard_bytes": path.stat().st_size, "shard_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "source_md5": md5}


def row(sid, sess):
    return {"session_key": f"S{sid}_Session_{sess}", "subject_id": sid, "session_id": sess,
            "filename": f"S{sid}_Session_{sess}.mat", "size_bytes": 10}


def test_embedded_restore_table_is_intact_and_matches_pilot_snapshot(st):
    table = st.check_restore_table()
    assert len(table) == 111
    assert {st.subject_of(k) for k in table} == {21, 23, 24, 30, 36, 37, 39, 41, 42, 48, 57, 58, 61}
    assert not {st.subject_of(k) for k in table} & RESERVED
    assert table["S21_Session_1"]["shard_sha256"] == "c8f32ded3f4c09f3fb3543ac141a77af53f407fd61c62e53d8adac0082d416ef"
    if SNAPSHOT.is_file():
        raw = SNAPSHOT.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == st.PILOT_SNAPSHOT_SHA256
        snap = json.loads(raw)["shards"]
        assert all(snap[k] == v for k, v in table.items())


def test_tampered_restore_table_is_rejected(st):
    table = json.loads(json.dumps(st.RESTORE_TABLE))
    table["S21_Session_1"]["shard_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="modified"):
        st.check_restore_table(table)


def test_plan_separates_restorable_unknown_and_rejects_unsafe(st):
    table = {"S21_Session_1": {"session_key": "S21_Session_1", "shard_sha256": "x"}}
    allowed = {"S21_Session_1", "S21_Session_2", "S1_Session_1"}
    restore, unknown = st.plan_ledger_repair(["S1_Session_1", "S21_Session_1", "S21_Session_2"],
                                             {"S1_Session_1": {"shard_sha256": "d"}}, table, allowed, RESERVED)
    assert restore == ["S21_Session_1"] and unknown == ["S21_Session_2"]
    with pytest.raises(PermissionError):
        st.plan_ledger_repair(["S20_Session_1"], {}, table, allowed | {"S20_Session_1"}, RESERVED)
    with pytest.raises(RuntimeError, match="outside"):
        st.plan_ledger_repair(["S99_Session_1"], {}, table, allowed, RESERVED)
    with pytest.raises(RuntimeError, match="disagrees"):
        st.plan_ledger_repair([], {"S21_Session_1": {"shard_sha256": "other"}}, table, allowed, RESERVED)


def test_ledger_repair_is_add_only_with_byte_exact_backup(st, tmp_path):
    shared = tmp_path / "shared"
    a = make_npz(shared / "S1_Session_1.npz", 1, 1)
    b = make_npz(shared / "S21_Session_1.npz", 21, 1, payload=1)
    ledger_path = shared / "shard_manifest.json"
    ledger_path.write_text(json.dumps({"schema_version": "v1", "shards": {"S1_Session_1": entry(a, 1, 1)}}, indent=2))
    original = ledger_path.read_bytes()
    receipt = st.apply_ledger_repair(ledger_path, {"S21_Session_1": entry(b, 21, 1)}, tmp_path / "ev", "T1", {"k": 1})
    assert Path(receipt["backup"]).read_bytes() == original
    after = json.loads(ledger_path.read_text())["shards"]
    assert after["S1_Session_1"] == entry(a, 1, 1) and after["S21_Session_1"] == entry(b, 21, 1)
    assert receipt["entries_before"] == 1 and receipt["entries_after"] == 2
    assert (tmp_path / "ev" / "ledger_repair_T1.json").is_file()
    bad = dict(entry(a, 1, 1), shard_sha256="0" * 64)
    with pytest.raises(RuntimeError, match="overwrite"):
        st.apply_ledger_repair(ledger_path, {"S1_Session_1": bad}, tmp_path / "ev", "T2", {})


def test_verify_shard_file_checks_digest_size_identity_schema_and_source(st, tmp_path):
    p = make_npz(tmp_path / "S21_Session_1.npz", 21, 1)
    e = entry(p, 21, 1)
    r = row(21, 1)
    assert st.verify_shard_file(p, r, CHANNELS, "a" * 32, RESERVED, e["shard_sha256"], e["shard_bytes"]) == e["shard_sha256"]
    with pytest.raises(RuntimeError, match="SHA-256"):
        st.verify_shard_file(p, r, CHANNELS, "a" * 32, RESERVED, "0" * 64, e["shard_bytes"])
    with pytest.raises(RuntimeError, match="size"):
        st.verify_shard_file(p, r, CHANNELS, "a" * 32, RESERVED, e["shard_sha256"], e["shard_bytes"] + 1)
    with pytest.raises(RuntimeError, match="identity"):
        st.verify_shard_file(p, row(21, 2), CHANNELS, "a" * 32, RESERVED)
    with pytest.raises(RuntimeError, match="provenance"):
        st.verify_shard_file(p, r, CHANNELS, "b" * 32, RESERVED)
    with pytest.raises(RuntimeError, match="schema"):
        st.verify_shard_file(p, r, CHANNELS[::-1], "a" * 32, RESERVED)
    with pytest.raises(PermissionError):
        st.verify_shard_file(p, row(20, 1), CHANNELS, "a" * 32, RESERVED)


def test_pilot_checkpoint_cross_check(st, tmp_path, monkeypatch):
    table = {"S21_Session_1": {"session_key": "S21_Session_1", "shard_sha256": "h1"},
             "S23_Session_1": {"session_key": "S23_Session_1", "shard_sha256": "h2"}}
    paths = {}
    for s in (0, 1, 2):
        paths[s] = tmp_path / f"ck{s}.pt"
        paths[s].write_bytes(f"ckpt{s}".encode())
    monkeypatch.setattr(st, "PILOT_CKPT_FINAL_SHA256", {s: hashlib.sha256(p.read_bytes()).hexdigest() for s, p in paths.items()})
    good = [{"session_key": "S21_Session_1", "sha256": "h1"}, {"session_key": "S23_Session_1", "sha256": "h2"}]
    load = lambda p: {"scale": "scale_30pct", "seed": int(Path(p).stem[-1]), "train_shards_manifest": good}
    ev = st.verify_pilot_checkpoints(paths, table, load)
    assert set(ev) == {"0", "1", "2"} and ev["0"]["n_train_shards"] == 2
    with pytest.raises(RuntimeError, match="disagrees"):
        st.verify_pilot_checkpoints(paths, table, lambda p: dict(load(p), train_shards_manifest=good[:1]))
    paths[1].write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="SHA-256"):
        st.verify_pilot_checkpoints(paths, table, load)


def test_quarantine_moves_without_deleting(st, tmp_path):
    shared = tmp_path / "shared"
    p = make_npz(shared / "S21_Session_2.npz", 21, 2)
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    moved = st.quarantine_files(shared, ["S21_Session_2"], tmp_path / "q")
    assert not p.exists()
    assert hashlib.sha256((tmp_path / "q" / "S21_Session_2.npz").read_bytes()).hexdigest() == digest
    assert moved[0]["sha256"] == digest and (tmp_path / "q" / "QUARANTINE_RECORD.json").is_file()


def _fake_cmd_ingest(shared, local, clobber=False):
    """Mimic pinned phase2_train.cmd_ingest: convert locally, copy to Drive, copy local ledger over Drive ledger."""
    calls = []

    def ingest(key):
        calls.append(key)
        sid, sess = int(key.split("_")[0][1:]), int(key.rsplit("_", 1)[1])
        lp = make_npz(local / f"{key}.npz", sid, sess, payload=7)
        shutil.copy2(lp, shared / lp.name)
        ledger_file = local / "shard_manifest.json"
        ledger = {"schema_version": "v1", "shards": {}} if clobber else json.loads(ledger_file.read_text())
        ledger["shards"][key] = entry(lp, sid, sess)
        ledger_file.write_text(json.dumps(ledger))
        shutil.copy2(ledger_file, shared / "shard_manifest.json")
    return ingest, calls


def _setup_stage(tmp_path):
    shared, local = tmp_path / "shared", tmp_path / "local"
    a = make_npz(shared / "S1_Session_1.npz", 1, 1)
    b = make_npz(shared / "S21_Session_1.npz", 21, 1, payload=1)
    (shared / "shard_manifest.json").write_text(json.dumps(
        {"schema_version": "v1", "shards": {"S1_Session_1": entry(a, 1, 1), "S21_Session_1": entry(b, 21, 1)}}))
    rows = [row(1, 1), row(21, 1), row(21, 2)]
    return shared, local, rows


def test_stage_all_verifies_cached_and_ingests_missing_once(st, tmp_path):
    shared, local, rows = _setup_stage(tmp_path)
    ingest, calls = _fake_cmd_ingest(shared, local)
    verify = lambda p, r, s, b: st.verify_shard_file(p, r, CHANNELS, "a" * 32, RESERVED, s, b)
    cleaned = []
    hashes, status = st.stage_all(rows, shared, local, ingest, verify, tmp_path / "progress.json",
                                  cleanup_fn=lambda r: cleaned.append(r["session_key"]), log=lambda s: None)
    assert calls == ["S21_Session_2"] and cleaned == ["S21_Session_2"]
    assert status == {"S1_Session_1": "verified_cached", "S21_Session_1": "verified_cached", "S21_Session_2": "staged_new"}
    progress = json.loads((tmp_path / "progress.json").read_text())
    assert progress["expected_count"] == 3 and progress["verified"] == hashes
    assert set(json.loads((shared / "shard_manifest.json").read_text())["shards"]) == set(hashes)


def test_stage_all_detects_ledger_clobber(st, tmp_path):
    shared, local, rows = _setup_stage(tmp_path)
    ingest, _ = _fake_cmd_ingest(shared, local, clobber=True)
    verify = lambda p, r, s, b: st.verify_shard_file(p, r, CHANNELS, "a" * 32, RESERVED, s, b)
    with pytest.raises(RuntimeError, match="lost or changed"):
        st.stage_all(rows, shared, local, ingest, verify, tmp_path / "progress.json", log=lambda s: None)


def test_stage_all_refuses_unledgered_cached_shard(st, tmp_path):
    shared, local, rows = _setup_stage(tmp_path)
    make_npz(shared / "S21_Session_2.npz", 21, 2)
    ingest, calls = _fake_cmd_ingest(shared, local)
    verify = lambda p, r, s, b: st.verify_shard_file(p, r, CHANNELS, "a" * 32, RESERVED, s, b)
    with pytest.raises(RuntimeError, match="Unledgered"):
        st.stage_all(rows, shared, local, ingest, verify, tmp_path / "progress.json", log=lambda s: None)
    assert calls == []


def test_run_004c_cpu_bundle_tree_verification(tmp_path):
    runner_path = REPO / "outputs" / "agent_bridge" / "RUN_004C_STREAM_AUDIT_CPU.py"
    bundle_path = REPO / "outputs" / "agent_bridge" / "FRI_006B_COLAB_UPLOAD.zip"
    if not bundle_path.is_file():
        pytest.skip("FRI_006B_COLAB_UPLOAD.zip not present.")
    spec = importlib.util.spec_from_file_location("run_004c_cpu", runner_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    work = tmp_path / "tree"
    mod.prepare_verified_tree(bundle_path, work)
    assert (work / "analysis" / "audit_stieger_stream_validity.py").is_file()
    assert (work / "eeg_decoder" / "stieger.py").is_file()
