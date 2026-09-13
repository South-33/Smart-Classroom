from __future__ import annotations

import json

from jetson.services.read_passage_runtime_boundary import safe_runtime_boundary


def test_runtime_boundary_excludes_semantic_and_identity_state() -> None:
    status = {
        "published_at_monotonic_ns": 9_500_000_000,
        "state": "running",
        "error": None,
        "passage": {
            "enabled": True,
            "shadow_only": False,
            "mode": "v32_personvit",
            "candidate_id": "candidate-v32",
            "profile_sha256": "a" * 64,
            "personvit_schedule": {
                "schedule_id": "endpoint_demand_v1",
                "hot_refresh_ms": 100,
                "hot_hold_ms": 400,
                "cold_refresh_ms": 10000,
                "maximum_batch": 8,
            },
            "events": [{"actor": "Private Person", "direction": "entry"}],
            "occupancy": {"named": ["Private Person"]},
        },
        "streams": {
            "A": {
                "processed": {"current_2s": 29.8},
                "capture_health": {"capture": {"current_2s": 30.0}},
                "detector_signal": {
                    "enabled": True,
                    "usable": False,
                    "luma": 19.2,
                    "contrast": 10.5,
                },
                "tracks": [{"decision_label": "Private Person"}],
            },
            "B": {
                "processed": {"current_2s": 29.7},
                "capture_health": {"capture": {"current_2s": 30.1}},
                "detector_signal": {"enabled": False, "usable": True},
            },
        },
    }

    boundary = safe_runtime_boundary(
        status,
        monotonic_ns=10_000_000_000,
        expected_binding={
            "mode": "v32_personvit",
            "candidate_id": "candidate-v32",
            "profile_sha256": "a" * 64,
        },
    )
    serialized = json.dumps(boundary)

    assert "Private Person" not in serialized
    assert "events" not in serialized
    assert "occupancy" not in serialized
    assert "tracks" not in serialized
    assert boundary["status_age_seconds"] == 0.5
    assert boundary["passage"]["candidate_id"] == "candidate-v32"
    assert boundary["production_binding"]["matches"] is True
    assert boundary["passage"]["inference_schedule"] == {
        "schedule_id": "endpoint_demand_v1",
        "hot_refresh_ms": 100,
        "hold_ms": 400,
        "cold_refresh_ms": 10000,
        "max_batch_size": 8,
    }
    assert boundary["streams"]["A"]["detector_signal"] == {
        "enabled": True,
        "usable": False,
        "luma": 19.2,
        "contrast": 10.5,
    }


def test_runtime_boundary_handles_missing_optional_stream_fields() -> None:
    boundary = safe_runtime_boundary(
        {"state": "starting", "passage": {}, "streams": {}},
        monotonic_ns=1,
        expected_binding={"candidate_id": "expected"},
    )

    assert boundary["status_age_seconds"] is None
    assert boundary["passage"]["candidate_id"] is None
    assert boundary["production_binding"]["matches"] is False
    assert boundary["personvit_model_contract"]["live_status_confirms"] is None
    assert boundary["streams"]["A"]["detector_signal"]["usable"] is None
