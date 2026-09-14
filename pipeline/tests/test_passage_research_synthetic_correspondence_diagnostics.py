from __future__ import annotations

import pytest

from pipeline.validation.experiments.passage_research.synthetic_correspondence_diagnostics import (
    analyze_correspondence_observability,
)
from pipeline.validation.experiments.passage_research.synthetic_scene_event_model import CacheData


def _runtime_observation(role: str, track_id: int, frame_index: int, timestamp_ms: float) -> dict:
    return {
        "slot_id": "A" if role == "inside" else "B",
        "camera_role": role,
        "local_track_id": track_id,
        "timestamp_ms": timestamp_ms,
        "frame_index": frame_index,
        "bbox": [10, 20, 30, 80],
        "frame_size": [1920, 1080],
        "detection_confidence": 0.9,
        "association": {"stage": "high", "cost": 0.1, "margin": 0.2, "reciprocal": True},
    }


def _track_label(
    role: str,
    track_id: int,
    frame_index: int,
    timestamp_ms: float,
    actor_id: str,
) -> dict:
    return {
        "slot_id": "A" if role == "inside" else "B",
        "camera_role": role,
        "local_track_id": track_id,
        "timestamp_ms": timestamp_ms,
        "frame_index": frame_index,
        "actor_id": actor_id,
    }


def test_correspondence_diagnostic_measures_lineage_impurity_and_oracle_ceiling() -> None:
    observations = [
        _runtime_observation("outside", 0, 0, 1000.0),
        _runtime_observation("outside", 0, 1, 1100.0),
        _runtime_observation("inside", 1, 2, 1600.0),
        _runtime_observation("inside", 1, 3, 1700.0),
        _runtime_observation("outside", 2, 4, 2200.0),
    ]
    labels = [
        _track_label("outside", 0, 0, 1000.0, "actor-a"),
        _track_label("outside", 0, 1, 1100.0, "actor-a"),
        _track_label("inside", 1, 2, 1600.0, "actor-a"),
        _track_label("inside", 1, 3, 1700.0, "actor-b"),
        _track_label("outside", 2, 4, 2200.0, "actor-b"),
    ]
    cache = CacheData(
        manifest={
            "schema_version": 3,
            "split": "diagnostic-unit",
            "label_boundary": {
                "track_observation_actor_labels": True,
                "track_assignment_method": "production_sfsort_adapter_matched_detector_row_index",
            },
            "files": {
                "runtime": {"content_sha256": "runtime"},
                "labels": {"content_sha256": "labels"},
            },
        },
        runtime_records=[
            {
                "sample_id": "world-1",
                "runtime": {"observations": observations},
            }
        ],
        label_records=[
            {
                "sample_id": "world-1",
                "diagnostics": {"family": "unit"},
                "labels": {
                    "track_observations": labels,
                    "events": [
                        {
                            "actor_id": "actor-a",
                            "transfer": "B_to_A",
                            "direction": "entry",
                            "timestamp_ms": 1500.0,
                            "occurrence": 0,
                        },
                        {
                            "actor_id": "actor-b",
                            "transfer": "A_to_B",
                            "direction": "exit",
                            "timestamp_ms": 1800.0,
                            "occurrence": 0,
                        },
                    ],
                },
            }
        ],
    )

    result = analyze_correspondence_observability(cache)

    assert result["observation_labels"]["coverage"] == 1.0
    lineages = result["local_tracker_lineages"]
    assert lineages["tracks"] == 3
    assert lineages["impure_tracks"] == 1
    assert lineages["perfect_purity_fraction"] == pytest.approx(2 / 3)
    assert lineages["actor_switch_transitions"] == 1
    truth = result["truth_observability"]
    assert truth["truth_events"] == 2
    assert truth["actor_observed_on_both_fraction"] == 1.0
    assert truth["source_before_and_destination_after_fraction"] == 1.0
    assert truth["by_family"]["unit"]["truth"] == 2


def test_correspondence_diagnostic_rejects_cache_without_track_actor_labels() -> None:
    cache = CacheData(
        manifest={"label_boundary": {}, "files": {}, "split": "old", "schema_version": 2},
        runtime_records=[],
        label_records=[],
    )

    with pytest.raises(RuntimeError, match="track observation actor supervision"):
        analyze_correspondence_observability(cache)
