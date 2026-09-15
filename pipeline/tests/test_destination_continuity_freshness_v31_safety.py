from __future__ import annotations

from types import SimpleNamespace

from pipeline.validation.experiments.passage_research.destination_continuity_freshness_v31_safety import (
    tracker_observations_to_trace_rows,
)


def _camera(slot_id: str, role: str) -> SimpleNamespace:
    return SimpleNamespace(slot_id=slot_id, role=role, width=1920, height=1080)


def test_tracker_observations_to_trace_rows_strips_private_scorer_fields() -> None:
    observations = [
        {
            "slot_id": "B",
            "camera_role": "outside",
            "track_id": 99,
            "raw_track_id": 7,
            "timestamp_ms": 100.0,
            "frame_index": 1,
            "bbox": [10, 20, 30, 80],
            "frame_size": [1920, 1080],
            "detection_confidence": 0.75,
            "association": {
                "stage": "high",
                "cost": 0.1,
                "margin": 0.4,
                "reciprocal": True,
            },
            "scorer_actor_id": "private-actor",
            "appearance_embedding": [1.0, 2.0],
        }
    ]
    rows = tracker_observations_to_trace_rows(
        observations,
        frame_count=3,
        fps=10.0,
        cameras={
            "inside": _camera("A", "inside"),
            "outside": _camera("B", "outside"),
        },
    )

    assert len(rows) == 3
    assert rows[0]["tracks"]["B"]["tracks"] == []
    track = rows[1]["tracks"]["B"]["tracks"][0]
    assert track["track_id"] == 7
    assert track["confidence"] == 0.75
    assert track["association_stage"] == "high"
    assert "scorer_actor_id" not in track
    assert "appearance_embedding" not in track
    assert rows[2]["tracks"]["A"]["tracks"] == []
