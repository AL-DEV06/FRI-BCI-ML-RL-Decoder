"""Regression test locking in Task 005 real-data detailed evaluation verification."""
from pathlib import Path
import pytest

from analysis.audit_phase2_detailed_eval_005 import DETAILED_DIR, run_audit


def test_task005_real_data_detailed_eval_passes_all_checks():
    if not (DETAILED_DIR / "trial_records.jsonl.gz").is_file():
        pytest.skip("Real-data detailed eval bundle not present locally.")
    report = run_audit()
    assert report["overall_gate_status"] == "PASS"
    assert all(v == "PASS" for v in report["checklist"].values())
    assert report["n_trial_rows_verified"] == 294600
    assert report["unscorable_session_rows_count"] == 0
    assert report["max_session_auc_abs_diff"] <= 1e-12
    assert report["max_group_auc_abs_diff"] <= 1e-12
    assert report["primary_parity_vs_frozen_pilot"]["max_classical_participant_abs_diff"] == 0.0
    assert report["primary_parity_vs_frozen_pilot"]["max_neural_participant_abs_diff"] <= 5e-4
