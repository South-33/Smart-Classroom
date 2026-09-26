from __future__ import annotations

import json

from jetson.services.read_validation_audit_opportunities import safe_snapshot


def test_safe_snapshot_exposes_only_candidate_blind_opportunity_fields() -> None:
    status = {
        "pid": 42,
        "implementation_sha256": "c" * 64,
        "mode": "background",
        "validation_audit_active": False,
        "validation_audit_duration_seconds": 300.0,
        "validation_audit_interval_seconds": 900.0,
        "validation_audit_jitter_seconds": 300.0,
        "validation_audit_require_passage_input_usable": True,
        "validation_audit_schedule_persisted": True,
        "validation_audit_schedule_boot_id": "boot-a",
        "validation_audit_opportunity_count": 1,
        "validation_audit_input_usable_count": 1,
        "tracks": [{"person": "must-not-leak"}],
    }
    schedule = {
        "boot_id": "boot-a",
        "next_monotonic_seconds": 999.0,
        "opportunity_count": 1,
        "input_usable_count": 1,
    }
    ledger = (
        json.dumps(
            {
                "schema_version": 1,
                "opportunity_id": "boot-a:100.000000",
                "observed_at_utc": "2026-09-10T23:00:00+00:00",
                "boot_id": "boot-a",
                "scheduled_monotonic_seconds": 100.0,
                "lateness_seconds": 0.1,
                "disposition": "recording_started",
                "session_id": "20260911_060000_abcd",
                "input": {
                    "camera": "A",
                    "signal_gate_enabled": True,
                    "usable": True,
                    "luma": 55.0,
                    "contrast": 20.0,
                    "face_name": "must-not-leak",
                },
                "runtime_binding": {
                    "mode": "active_residual",
                    "candidate_id": "active-residual-h025-s421",
                    "qualification_only": True,
                    "parent_model_sha256": "a" * 64,
                    "rolling_proposer_model_sha256": "b" * 64,
                    "pair_scorer_sha256": "c" * 64,
                    "event_id": "must-not-leak",
                },
                "trigger_reasons": ["must-not-leak"],
            }
        )
        + "\n"
    ).encode()

    snapshot = safe_snapshot(
        status,
        schedule,
        ledger,
        collector_source_sha256="d" * 64,
    )
    serialized = json.dumps(snapshot)

    assert snapshot["collector"]["pid"] == 42
    assert snapshot["collector"]["implementation_sha256"] == "c" * 64
    assert snapshot["collector"]["source_file_sha256"] == "d" * 64
    assert snapshot["ledger"]["row_count"] == 1
    assert snapshot["ledger"]["rows"][0]["session_id"] == "20260911_060000_abcd"
    assert "must-not-leak" not in serialized
    assert "tracks" not in snapshot["collector"]
    safe_row = snapshot["ledger"]["rows"][0]
    assert "trigger_reasons" not in safe_row
    assert "event_id" not in safe_row["runtime_binding"]
    assert "face_name" not in safe_row["input"]
    assert safe_row["runtime_binding"] == {
        "mode": "active_residual",
        "candidate_id": "active-residual-h025-s421",
        "qualification_only": True,
        "parent_model_sha256": "a" * 64,
        "rolling_proposer_model_sha256": "b" * 64,
        "pair_scorer_sha256": "c" * 64,
    }


def test_safe_snapshot_represents_absent_ledger_as_empty_boundary() -> None:
    snapshot = safe_snapshot({}, {}, None)

    assert snapshot["ledger"]["present"] is False
    assert snapshot["ledger"]["row_count"] == 0
    assert snapshot["ledger"]["sha256"] == (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )
