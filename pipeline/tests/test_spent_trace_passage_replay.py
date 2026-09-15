from __future__ import annotations

import json
from pathlib import Path

from pipeline.validation.experiments.passage_research.spent_trace_passage_replay import (
    continuity_streams_from_trace_row,
    inspect_trace_contract,
    score_interval_events,
)


def test_archival_adapter_uses_freshest_capture_as_production_feature_clock() -> None:
    row = {
        "recorded_at_monotonic_ns": 5_000_000_000,
        "A": {"frame_index": 10, "captured_at_ns": 4_990_000_000},
        "B": {"frame_index": 11, "captured_at_ns": 4_995_000_000},
        "tracks": {
            "A": {
                "frame_index": 10,
                "frame_size": [1920, 1080],
                "tracks": [
                    {
                        "track_id": 1,
                        "timestamp_ms": 1_000.0,
                        "bbox": [10, 20, 100, 200],
                        "confidence": 0.9,
                    }
                ],
            },
            "B": {
                "frame_index": 11,
                "frame_size": [1920, 1080],
                "tracks": [],
            },
        },
    }

    decision_ms, streams = continuity_streams_from_trace_row(row)

    assert decision_ms == 4_995.0
    assert streams[0].timestamp_ms == 4_990.0
    assert streams[1].timestamp_ms == 4_995.0


def test_archival_adapter_uses_recorder_clock_only_when_capture_clock_is_absent() -> None:
    row = {
        "recorded_at_monotonic_ns": 5_000_000_000,
        "tracks": {
            "A": {"frame_index": 10, "frame_size": [1920, 1080], "tracks": []},
            "B": {"frame_index": 11, "frame_size": [1920, 1080], "tracks": []},
        },
    }

    decision_ms, streams = continuity_streams_from_trace_row(row)

    assert decision_ms == 5_000.0
    assert streams[0].timestamp_ms == 5_000.0
    assert streams[1].timestamp_ms == 5_000.0


def test_session4_adapter_keeps_relative_pair_timestamp_when_recorder_clock_is_absent() -> None:
    row = {
        "timestamp_ms": 1_234.5,
        "A": {"frame_index": 3, "tracks": []},
        "B": {"frame_index": 4, "tracks": []},
    }

    decision_ms, streams = continuity_streams_from_trace_row(row)

    assert decision_ms == 1_234.5
    assert streams[0].timestamp_ms == 1_234.5
    assert streams[1].timestamp_ms == 1_234.5


def test_trace_contract_distinguishes_missing_from_present_association_keys(
    tmp_path: Path,
) -> None:
    trace = tmp_path / "trace.jsonl"
    rows = [
        {
            "timestamp_ms": 0.0,
            "A": {
                "tracks": [
                    {"track_id": 1, "bbox": [0, 0, 10, 10], "confidence": 0.9}
                ]
            },
            "B": {"tracks": []},
        },
        {
            "timestamp_ms": 33.0,
            "A": {
                "tracks": [
                    {
                        "track_id": 1,
                        "bbox": [0, 0, 10, 10],
                        "confidence": 0.9,
                        "association_stage": "high",
                        "association_cost": 0.2,
                        "association_margin": 0.1,
                        "association_reciprocal": True,
                    }
                ]
            },
            "B": {"tracks": []},
        },
    ]
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    contract = inspect_trace_contract(trace)

    assert contract["rows"] == 2
    assert contract["track_rows"] == 2
    assert contract["track_rows_with_confidence"] == 2
    assert contract["confidence_feature_contract_complete"] is True
    assert contract["track_rows_with_association_keys"] == 1
    assert contract["association_key_coverage"] == 0.5
    assert contract["association_feature_contract_complete"] is False
    assert contract["feature_v2_tracker_contract_complete"] is False
    assert contract["production_feature_clock_replayable"] is True


def test_interval_scorer_uses_same_occurrence_tolerance_as_synthetic_gate() -> None:
    actual = [{"direction": "exit", "timestamp_ms": 4_300.0}]
    truth = {
        "events": [
            {
                "direction": "exit",
                "start_seconds": 5.2,
                "end_seconds": 6.2,
            }
        ]
    }

    score = score_interval_events(actual, truth)

    assert score["matched_events"] == 1
    assert score["false_events"] == []
    assert score["matching_tolerance_ms"] == 1_500.0
