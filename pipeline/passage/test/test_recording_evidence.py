from __future__ import annotations

import gzip
import json
from pathlib import Path

from pipeline.passage.training.recording_evidence import inspect_session


def _sample(index: int, timestamp_ms: float) -> dict[str, object]:
    track = {
        "track_id": 4,
        "frame_index": index,
        "timestamp_ms": timestamp_ms,
        "bbox": [100, 120, 300, 900],
        "confidence": 0.91,
        "label": "private-name",
        "is_known": True,
        "track_association": {
            "stage": "high",
            "cost": 0.12,
            "reciprocal": True,
            "ambiguous": False,
        },
        "pose_keypoints": [[150.0, 200.0, 0.8] for _ in range(17)],
    }
    return {
        "sample_index": index,
        "recorded_at_monotonic_ns": int(timestamp_ms * 1_000_000.0),
        "capture_skew_ms": 7.0,
        "A": {
            "captured_at_ns": int(timestamp_ms * 1_000_000.0),
            "recording_available": True,
            "detector_signal": {"usable": True},
        },
        "B": {
            "captured_at_ns": int(timestamp_ms * 1_000_000.0) - 7_000_000,
            "recording_available": True,
        },
        "tracks": {
            "A": {"frame_index": index, "frame_size": [1920, 1080], "tracks": [track]},
            "B": {"frame_index": index, "frame_size": [1920, 1080], "tracks": []},
        },
    }


def test_recording_evidence_accepts_gzip_and_exports_no_identity(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    samples = session / "samples.jsonl.gz"
    with gzip.open(samples, "wt", encoding="utf-8") as handle:
        for row in (_sample(0, 1_000.0), _sample(1, 1_100.0)):
            handle.write(json.dumps(row) + "\n")
    (session / "manifest.json").write_text(
        json.dumps({"samples_file": samples.name}), encoding="utf-8"
    )

    report = inspect_session(session)
    serialized = json.dumps(report)

    assert report["samples_file"] == "samples.jsonl.gz"
    assert report["capture_skew_ms"]["p50"] == 7.0
    assert report["cameras"]["A"]["unique_local_tracks"] == 1
    assert report["cameras"]["A"]["pose_joint_fraction_at_least_0_50"] == 1.0
    clearances = report["cameras"]["A"]["edge_clearance_fraction"]
    assert clearances["left"]["p50"] == 0.052083
    assert clearances["bottom"]["p50"] == 0.166667
    camera = report["cameras"]["A"]
    assert camera["adjacent_track_bbox_pairs"] == 1
    assert camera["adjacent_track_bbox_iou"]["p50"] == 1.0
    assert camera["adjacent_track_abs_log_area_ratio"]["p50"] == 0.0
    assert camera["adjacent_track_abs_log_height_ratio"]["p50"] == 0.0
    assert report["runtime_tape"]["lifecycle_window_boundaries"] == {}
    assert report["runtime_tape"]["counters"]["censored_start"] == 1
    assert report["runtime_tape"]["terminal_boundary_kinds"] == {"censored": 1}
    assert "private-name" not in serialized


def test_recording_evidence_uses_sampled_tracker_retirement_without_identity(tmp_path: Path) -> None:
    session = tmp_path / "session-retirement"
    session.mkdir()
    rows = [_sample(index, 1_000.0 + 100.0 * index) for index in range(4)]
    for index, row in enumerate(rows):
        row["A"]["engine_run_id"] = "run-1"
        row["A"]["frame_index"] = index
        row["A"]["tracker_lifecycle"] = {
            "active_track_ids": [4] if index < 2 else [],
            "lost_track_ids": [4] if index == 2 else [],
        }
        if index >= 2:
            row["tracks"]["A"]["tracks"] = []
    samples = session / "samples.jsonl"
    samples.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (session / "manifest.json").write_text(
        json.dumps({"samples_file": samples.name}), encoding="utf-8"
    )

    report = inspect_session(session)

    assert report["cameras"]["A"]["tracker_lifecycle_sample_fraction"] == 1.0
    assert report["runtime_tape"]["terminal_boundary_kinds"] == {"retired": 1}
    assert report["runtime_tape"]["lifecycle_window_boundaries"] == {"end": 1}


def test_evidence_reports_capture_duration_not_write_burst(tmp_path: Path) -> None:
    rows = [_sample(i, 1000 + i * 100) for i in range(4)]
    for index, row in enumerate(rows):
        row["recorded_at_monotonic_ns"] = 9_000_000_000 + index * 5_000_000
    samples = tmp_path / "samples.jsonl"
    samples.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    report = inspect_session(tmp_path)
    assert report["duration_seconds"] == 0.3
    assert report["recorder_sample_gap_ms"]["p50"] == 5.0
    assert report["pair_source_gap_ms"]["p50"] == 100.0


def test_evidence_excludes_observations_from_unknown_camera_rows(tmp_path: Path) -> None:
    rows = [_sample(i, 1000 + i * 100) for i in range(4)]
    rows[1]["A"]["recording_available"] = False
    rows[2]["A"]["detector_signal"]["usable"] = False
    (tmp_path / "samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    report = inspect_session(tmp_path)
    assert report["cameras"]["A"]["track_rows"] == 2
    assert report["cameras"]["A"]["evidence_unavailable_samples"] == 2
    assert report["cameras"]["A"]["adjacent_track_bbox_pairs"] == 0
    assert report["cameras"]["B"]["evidence_unavailable_samples"] == 0


def test_legacy_absent_signal_flags_are_not_outages(tmp_path: Path) -> None:
    row = _sample(0, 1000)
    del row["A"]["recording_available"]
    (tmp_path / "samples.jsonl").write_text(json.dumps(row))
    camera = inspect_session(tmp_path)["cameras"]["A"]
    assert camera["recording_available_fraction"] is None
    assert camera["recording_status_samples"] == camera["evidence_unavailable_samples"] == 0
    assert camera["track_rows"] == 1
