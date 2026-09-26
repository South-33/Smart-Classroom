from __future__ import annotations

import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "services" / "check_pilot_preflight.py"
SPEC = importlib.util.spec_from_file_location("check_pilot_preflight", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _expected() -> dict:
    return {
        "candidate_id": "candidate",
        "mode": "active_residual",
        "qualification_only": True,
        "hashes": {
            "model_sha256": "parent",
            "parent_model_sha256": "parent",
            "rolling_proposer_model_sha256": "proposer",
            "pair_scorer_sha256": "scorer",
        },
    }


def _status() -> dict:
    return {
        "state": "running",
        "health": {"target_pair_fps": 30.0},
        "streams": {
            "A": {
                "processed": {"current_30s": 29.5},
                "detector_signal": {"enabled": True, "usable": True},
                "exposure": {"adaptive_exposure_decision": "hold"},
            },
            "B": {"processed": {"current_30s": 29.5}},
        },
        "passage": {
            "candidate_id": "candidate",
            "mode": "active_residual",
            "qualification_only": True,
            "model_sha256": "parent",
            "parent_model_sha256": "parent",
            "rolling_proposer_model_sha256": "proposer",
            "pair_scorer_sha256": "scorer",
            "qualification_worker": {
                "state": "running",
                "queue_depth": 0,
                "queue_capacity": 8,
                "dropped_batches": 0,
                "last_completed_age_seconds": 0.02,
                "error": None,
            },
        },
    }


def _recorder() -> dict:
    return {
        "mode": "background",
        "health_allowed": True,
        "source_age_seconds": 0.2,
        "writer_drops": 0,
        "last_error": None,
        "retention": {
            "storage_pressure": False,
            "disk_free_bytes": 64 * 2**30,
        },
        "validation_audit_active": False,
        "validation_audit_interval_seconds": 360.0,
        "next_validation_audit_seconds": 300.0,
    }


def _recording() -> dict:
    return {
        "session": "example",
        "state": "complete",
        "paired_samples": 100,
        "target_fps": 15.0,
        "pairing_policy": "same_engine_dispatch_when_available",
        "passage": {
            "candidate_id": "candidate",
            "mode": "active_residual",
            "qualification_only": True,
            "model_sha256": "parent",
            "parent_model_sha256": "parent",
            "rolling_proposer_model_sha256": "proposer",
            "pair_scorer_sha256": "scorer",
        },
        "timing_quality": "source_indexed",
        "samples_index_exists": True,
        "media_file_count": 2,
        "recording_complete": True,
    }


def _evaluate(**overrides):
    payload = {
        "status": _status(),
        "recorder": _recorder(),
        "config_passage": {
            "candidate_id": "candidate",
            "mode": "active_residual",
            "qualification_only": True,
        },
        "expected": _expected(),
        "artifact_hashes": {
            "parent_model_sha256": "parent",
            "rolling_proposer_model_sha256": "proposer",
            "pair_scorer_sha256": "scorer",
        },
        "latest_recording": _recording(),
        "ordinary_window_seconds": 0.0,
    }
    payload.update(overrides)
    return MODULE.evaluate_preflight(**payload)


def test_pilot_preflight_accepts_matching_live_candidate_and_evidence() -> None:
    result = _evaluate()

    assert result["passed"] is True
    assert result["failures"] == []
    assert result["warnings"]


def test_pilot_preflight_rejects_worker_drop_and_recording_hash_mismatch() -> None:
    status = _status()
    status["passage"]["qualification_worker"]["dropped_batches"] = 1
    recording = _recording()
    recording["passage"]["pair_scorer_sha256"] = "wrong"

    result = _evaluate(status=status, latest_recording=recording)

    assert result["passed"] is False
    assert any("worker dropped 1" in failure for failure in result["failures"])
    assert any("latest completed recording" in failure for failure in result["failures"])


def test_pilot_preflight_can_require_an_ordinary_recording_window() -> None:
    result = _evaluate(ordinary_window_seconds=600.0)

    assert result["passed"] is False
    assert any(
        "next validation audit" in failure
        and "recorder-audit-policy drain-pause" in failure
        for failure in result["failures"]
    )


def test_pilot_preflight_rejects_unusable_inside_perception() -> None:
    status = _status()
    status["streams"]["A"]["detector_signal"]["usable"] = False

    result = _evaluate(status=status)

    assert result["passed"] is False
    assert any("inside perception is unavailable" in failure for failure in result["failures"])


def test_pilot_preflight_warns_when_inside_exposure_is_degraded_but_usable() -> None:
    status = _status()
    status["streams"]["A"]["exposure"] = {
        "adaptive_exposure_decision": "endpoint",
        "adaptive_exposure_measured_luma": 72.0,
        "adaptive_exposure_target_luma": 115.0,
    }

    result = _evaluate(status=status)

    assert result["passed"] is True
    assert any(
        "inside perception is degraded" in warning and "luma 72.0/115.0" in warning
        for warning in result["warnings"]
    )
