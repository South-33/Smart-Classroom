from __future__ import annotations

import json

import pytest
import torch

from smartcampus.passage.scene_crossing import DECISION_DELAY_MS
from smartcampus.passage.training.installed_evaluation import (
    _boundary_predictions,
    _legacy_master_aligned_rows,
    _label_window,
    _require_complete_source_trace,
    _require_replay_report_binding,
    _score_settled_events,
    _scene_crossing_score_diagnostics,
    _score_windows,
    _window_feature_summary,
)
from smartcampus.passage.training.runtime_tape import LifecycleWindow, SettledEvent
from smartcampus.passage.track_sequence import PassageTrackGRU, TRACK_STEP_DIM


def _truth() -> dict:
    return {
        "source_videos": {
            "inside": {"frames": 1125, "fps": 30.0},
            "outside": {"frames": 1141, "fps": 30.0},
        },
        "events": [
            {"event_id": "exit-1", "direction": "exit", "start_seconds": 2.0, "end_seconds": 2.4},
        ],
        "hard_negative_intervals": [
            {"start_seconds": 4.0, "end_seconds": 5.0, "description": "retreat"},
        ],
    }


def _window(*, role: str, boundary: str, evidence_ms: float) -> LifecycleWindow:
    slot_id = "A" if role == "inside" else "B"
    return LifecycleWindow(
        slot_id=slot_id,
        camera_role=role,
        local_track_id=7,
        boundary=boundary,  # type: ignore[arg-type]
        evidence_timestamp_ms=evidence_ms,
        decision_timestamp_ms=evidence_ms + 500.0,
        evidence_frame_index=1,
        decision_frame_index=2,
        window_start_ms=evidence_ms - 100.0,
        features=torch.zeros((2, TRACK_STEP_DIM), dtype=torch.float32),
    )


def test_installed_truth_labels_only_matching_event_endpoint_as_positive() -> None:
    truth = _truth()
    source_end = _label_window(_window(role="inside", boundary="end", evidence_ms=2200.0), truth)
    wrong_boundary = _label_window(_window(role="inside", boundary="start", evidence_ms=2200.0), truth)

    assert source_end["label"] == 1
    assert source_end["positive_matches"] == [
        {"event_id": "exit-1", "direction": "exit", "endpoint": "source"}
    ]
    assert wrong_boundary["label"] is None
    assert wrong_boundary["status"] == "unlabelled"


def test_installed_truth_labels_reviewed_hard_negative_window_as_negative() -> None:
    row = _label_window(_window(role="inside", boundary="end", evidence_ms=4500.0), _truth())

    assert row["label"] == 0
    assert row["status"] == "not_crossing"
    assert row["negative_matches"][0]["description"] == "retreat"


def test_installed_scoring_uses_plain_argmax_with_boundary_context() -> None:
    model = PassageTrackGRU(hidden_size=4)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.head.bias[:] = torch.tensor([0.0, 1.0])
    rows = _score_windows(
        [_window(role="inside", boundary="end", evidence_ms=2200.0)],
        model=model,
    )

    assert rows[0]["prediction"] == 1
    assert rows[0]["prediction_name"] == "crossing"
    assert rows[0]["crossing_probability"] > 0.5
    assert rows[0]["feature_summary"]["sequence_steps"] == 2


def test_window_feature_summary_exposes_geometry_motion_and_pose_coverage() -> None:
    features = torch.zeros((3, TRACK_STEP_DIM), dtype=torch.float32)
    from smartcampus.passage.track_sequence import TRACK_STEP_FEATURES

    index = {name: i for i, name in enumerate(TRACK_STEP_FEATURES)}
    features[:, index["bbox_center_x"]] = torch.tensor([0.2, 0.4, 0.7])
    features[:, index["bbox_center_y"]] = torch.tensor([0.8, 0.7, 0.6])
    features[:, index["bbox_width"]] = torch.tensor([0.1, 0.2, 0.3])
    features[:, index["bbox_height"]] = torch.tensor([0.4, 0.5, 0.6])
    features[:, index["bbox_bottom"]] = torch.tensor([1.0, 0.95, 0.9])
    features[:, index["bbox_velocity_x"]] = torch.tensor([0.0, 1.0, 2.0])
    features[:, index["detection_confidence"]] = torch.tensor([0.8, 0.9, 1.0])
    features[:, index["delta_seconds"]] = torch.tensor([0.0, 0.1, 0.1])
    for point in (0, 1):
        features[1:, index[f"pose_{point}_present"]] = 1.0
        features[1:, index[f"pose_{point}_confidence"]] = 0.75

    summary = _window_feature_summary(features)

    assert summary["bbox_width"]["first"] == 0.1
    assert summary["bbox_width"]["last"] == 0.3
    assert summary["net_center_displacement"] == {"x": 0.5, "y": -0.2}
    assert summary["elapsed_seconds"] == 0.2
    assert summary["delta_seconds"]["max"] == 0.1
    assert summary["pose"]["steps_with_any_pose"] == 2
    assert summary["pose"]["mean_present_keypoint_confidence"] == 0.75


def test_settled_event_scoring_keeps_unreviewed_events_out_of_precision() -> None:
    truth = _truth()
    events = [
        SettledEvent(
            stream_id="session",
            direction="exit",
            emitted_at_ms=2500.0,
            evidence_ids=("a", "b"),
            evidence_timestamps_ms=(2200.0, 2300.0),
            settlement="paired",
        ),
        SettledEvent(
            stream_id="session",
            direction="entry",
            emitted_at_ms=4800.0,
            evidence_ids=("c",),
            evidence_timestamps_ms=(4500.0,),
            settlement="single",
        ),
        SettledEvent(
            stream_id="session",
            direction="exit",
            emitted_at_ms=7500.0,
            evidence_ids=("d",),
            evidence_timestamps_ms=(7000.0,),
            settlement="single",
        ),
    ]

    metrics = _score_settled_events(events, truth)

    assert metrics["tp"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 0
    assert metrics["unlabelled_emitted_events"] == 1
    assert metrics["precision_on_reviewed_event_coverage"] == 0.5


def test_settled_event_scoring_allows_one_review_frame_at_positive_edges() -> None:
    truth = _truth()
    event = SettledEvent(
        stream_id="session",
        direction="exit",
        emitted_at_ms=2050.0,
        evidence_ids=("a",),
        evidence_timestamps_ms=(1980.0,),
        settlement="single",
    )

    metrics = _score_settled_events([event], truth)

    assert metrics["tp"] == 1
    assert metrics["fn"] == 0
    assert metrics["review_edge_tolerance_ms"] == 33.333333


def test_settled_event_scoring_counts_duplicate_and_wrong_direction() -> None:
    truth = _truth()
    events = [
        SettledEvent(
            stream_id="session",
            direction="exit",
            emitted_at_ms=2500.0,
            evidence_ids=("a",),
            evidence_timestamps_ms=(2200.0,),
            settlement="single",
        ),
        SettledEvent(
            stream_id="session",
            direction="exit",
            emitted_at_ms=2600.0,
            evidence_ids=("b",),
            evidence_timestamps_ms=(2300.0,),
            settlement="single",
        ),
        SettledEvent(
            stream_id="session",
            direction="entry",
            emitted_at_ms=2550.0,
            evidence_ids=("c",),
            evidence_timestamps_ms=(2250.0,),
            settlement="single",
        ),
    ]

    metrics = _score_settled_events(events, truth)

    assert metrics["tp"] == 1
    assert metrics["fp"] == 2
    assert metrics["duplicates"] == 1
    assert metrics["wrong_direction"] == 1
    assert metrics["fn"] == 0


def test_boundary_predictions_can_map_legacy_outside_clock_to_master() -> None:
    truth = _truth()
    truth["timebase"] = {"mode": "legacy_normalized_position"}
    window = _window(role="outside", boundary="start", evidence_ms=2200.0)
    rows = [{"prediction": 1}]

    raw = _boundary_predictions(
        truth=truth,
        windows=[window],
        scored=rows,
        normalize_legacy_to_master=False,
    )[0]
    aligned = _boundary_predictions(
        truth=truth,
        windows=[window],
        scored=rows,
        normalize_legacy_to_master=True,
    )[0]

    assert raw.evidence_timestamp_ms == 2200.0
    assert aligned.evidence_timestamp_ms != raw.evidence_timestamp_ms


def test_legacy_joint_trace_resamples_source_frames_onto_master_clock() -> None:
    truth = {
        "source_videos": {
            "inside": {"frames": 3, "fps": 1.0},
            "outside": {"frames": 5, "fps": 1.0},
        },
        "timebase": {"mode": "legacy_normalized_position"},
    }
    rows = []
    for index in range(5):
        rows.append(
            {
                "sample_index": index,
                "recorded_at_monotonic_ns": index * 1_000_000_000,
                "source_marker": index,
                "B": {
                    "frame_index": index,
                    "captured_at_ns": index * 1_000_000_000,
                },
                "tracks": {
                    "B": {
                        "frame_index": index,
                        "tracks": [
                            {
                                "track_id": 7,
                                "frame_index": index,
                                "timestamp_ms": index * 1_000.0,
                            }
                        ],
                    }
                },
            }
        )

    aligned = _legacy_master_aligned_rows(
        rows,
        slot_id="B",
        role="outside",
        truth=truth,
    )

    assert [row["source_marker"] for row in aligned] == [0, 2, 4]
    assert [row["sample_index"] for row in aligned] == [0, 1, 2]
    assert [row["B"]["frame_index"] for row in aligned] == [0, 1, 2]
    assert [row["tracks"]["B"]["frame_index"] for row in aligned] == [0, 1, 2]
    assert [row["tracks"]["B"]["tracks"][0]["timestamp_ms"] for row in aligned] == [
        0.0,
        1_000.0,
        2_000.0,
    ]


def test_source_bound_trace_rejects_interrupted_replay(tmp_path) -> None:
    truth = {
        "source_videos": {
            "inside": {"frames": 3, "fps": 15.0},
            "outside": {"frames": 3, "fps": 15.0},
        }
    }
    rows = [
        {"sample_index": 0, "A": {"frame_index": 0}},
        {"sample_index": 1, "A": {"frame_index": 1}},
    ]

    with pytest.raises(ValueError, match="replay trace is incomplete"):
        _require_complete_source_trace(
            rows,
            truth=truth,
            slot_id="A",
            role="inside",
            trace_path=tmp_path / "camera_A.samples.jsonl.gz",
        )


def test_source_bound_trace_rejects_noncontiguous_frames(tmp_path) -> None:
    truth = {
        "source_videos": {
            "inside": {"frames": 3, "fps": 15.0},
            "outside": {"frames": 3, "fps": 15.0},
        }
    }
    rows = [
        {"sample_index": 0, "A": {"frame_index": 0}},
        {"sample_index": 1, "A": {"frame_index": 2}},
        {"sample_index": 2, "A": {"frame_index": 2}},
    ]

    with pytest.raises(ValueError, match="replay trace is not contiguous"):
        _require_complete_source_trace(
            rows,
            truth=truth,
            slot_id="A",
            role="inside",
            trace_path=tmp_path / "camera_A.samples.jsonl.gz",
        )


def test_replay_receipt_binds_frozen_source_hashes(tmp_path) -> None:
    truth = {
        "session_id": "session-1",
        "source_videos": {
            "inside": {"frames": 3, "fps": 15.0, "sha256": "inside-sha"},
            "outside": {"frames": 3, "fps": 15.0, "sha256": "outside-sha"},
        },
    }
    report = {
        "session_id": "session-1",
        "sources": {
            "inside": {"frames": 3, "fps": 15.0, "sha256": "inside-sha"},
            "outside": {"frames": 3, "fps": 15.0, "sha256": "outside-sha"},
        },
        "cameras": {
            "A": {"source_frames": 3, "trace_file": "camera_A.samples.jsonl.gz"},
            "B": {"source_frames": 3, "trace_file": "camera_B.samples.jsonl.gz"},
        },
    }
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")

    binding = _require_replay_report_binding(trace_dir=tmp_path, truth=truth)

    assert binding["path"] == str(report_path)
    assert len(binding["sha256"]) == 64


def test_replay_receipt_rejects_source_hash_mismatch(tmp_path) -> None:
    truth = {
        "session_id": "session-1",
        "source_videos": {
            "inside": {"frames": 3, "fps": 15.0, "sha256": "inside-sha"},
            "outside": {"frames": 3, "fps": 15.0, "sha256": "outside-sha"},
        },
    }
    report = {
        "session_id": "session-1",
        "sources": {
            "inside": {"frames": 3, "fps": 15.0, "sha256": "wrong"},
            "outside": {"frames": 3, "fps": 15.0, "sha256": "outside-sha"},
        },
        "cameras": {
            "A": {"source_frames": 3, "trace_file": "camera_A.samples.jsonl.gz"},
            "B": {"source_frames": 3, "trace_file": "camera_B.samples.jsonl.gz"},
        },
    }
    (tmp_path / "report.json").write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="source hash mismatch"):
        _require_replay_report_binding(trace_dir=tmp_path, truth=truth)


def test_scene_crossing_score_diagnostics_aligns_scores_to_evidence_delay() -> None:
    truth = _truth()
    scores = [
        {
            "timestamp_ms": 2_000.0 + DECISION_DELAY_MS,
            "entry_probability": 0.1,
            "exit_probability": 0.8,
            "entry_overflow_probability": 0.3,
            "exit_overflow_probability": 0.4,
            "inside_people": 1,
            "outside_people": 0,
        },
        {
            "timestamp_ms": 2_300.0 + DECISION_DELAY_MS,
            "entry_probability": 0.2,
            "exit_probability": 0.6,
            "entry_overflow_probability": 0.1,
            "exit_overflow_probability": 0.7,
            "inside_people": 0,
            "outside_people": 1,
        },
    ]

    diagnostics = _scene_crossing_score_diagnostics(
        scores,
        truth=truth,
        thresholds=((0.55, 0.35), (0.75, 0.65)),
    )

    peak = diagnostics["truth_events"][0]["peak"]
    assert peak["probability"] == 0.8
    assert peak["threshold"] == 0.35
    assert peak["evidence_timestamp_ms"] == 2_000.0
    assert peak["inside_people"] == 1
    assert peak["overflow_peak"]["probability"] == 0.7
    assert peak["overflow_peak"]["threshold"] == 0.65
    assert peak["overflow_peak"]["evidence_timestamp_ms"] == 2_300.0
