from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.validation.video_agent_harness import (
    _cached_safe_plan,
    metadata_inspect,
    plan_from_safe_samples,
    plan_from_samples,
)


def _track(track_id: int) -> dict[str, object]:
    return {
        "track_id": track_id,
        "bbox": [20, 10, 50, 95],
        "confidence": 0.9,
        "timestamp_ms": 1_000.0,
        "pose_keypoints": [[25, 20, 0.9], [30, 30, 0.8], [35, 40, 0.8]],
    }


def _row(
    index: int,
    *,
    a_tracks: list[dict[str, object]] | None = None,
    b_tracks: list[dict[str, object]] | None = None,
    a_available: bool = True,
    b_available: bool = True,
) -> dict[str, object]:
    def camera(available: bool, luma: float) -> dict[str, object]:
        return {
            "recording_available": available,
            "detector_signal": {
                "usable": available,
                "luma": luma,
                "luma_percentile": 95,
                "reject_below": 36.0,
                "resume_above": 44.0,
                "consecutive_frames": 3,
            },
        }

    return {
        "sample_index": index,
        "recorded_at_monotonic_ns": 10_000_000_000 + index * 100_000_000,
        "capture_skew_ms": 2.0,
        "A": camera(a_available, 28.0 if not a_available else 70.0),
        "B": camera(b_available, 80.0),
        "tracks": {
            "A": {"frame_size": [100, 100], "tracks": list(a_tracks or [])},
            "B": {"frame_size": [100, 100], "tracks": list(b_tracks or [])},
        },
    }


def _write_samples(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _write_video(path: Path, *, frames: int = 12, fps: float = 10.0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (100, 100))
    assert writer.isOpened()
    try:
        for index in range(frames):
            frame = np.full((100, 100, 3), 20 + index, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def test_blackout_breaks_lifecycle_without_creating_transfer_cue(tmp_path: Path) -> None:
    samples = tmp_path / "samples.jsonl"
    rows = [
        _row(0, a_tracks=[_track(11)]),
        _row(1, a_tracks=[_track(11)]),
        # A becomes unavailable exactly when B appears. Missing A tracks are an
        # observation gap, not an A loss that may be paired with the B birth.
        _row(2, b_tracks=[_track(22)], a_available=False),
        _row(3, b_tracks=[_track(22)], a_available=False),
        # First recovered A sample establishes a new baseline; it is not a birth.
        _row(4, a_tracks=[_track(33)], b_tracks=[_track(22)]),
        _row(5, a_tracks=[_track(33)], b_tracks=[_track(22)]),
    ]
    _write_samples(samples, rows)

    plan = plan_from_safe_samples(samples, media_fps=10.0, timeline_bin_seconds=0.1)

    reasons = [reason for window in plan["windows"] for reason in window.get("reasons", [])]
    assert not any(reason.startswith("safe_transfer_like:") for reason in reasons)
    assert plan["summary"]["evidence_unavailable_samples"] == {"A": 2, "B": 0}
    assert plan["summary"]["evidence_unavailable_fraction"] == {"A": 0.333333, "B": 0.0}


def test_unavailable_sample_disqualifies_hard_negative_candidate(tmp_path: Path) -> None:
    samples = tmp_path / "samples.jsonl"
    rows = [
        _row(index, b_tracks=[_track(22)], a_available=index != 4)
        for index in range(10)
    ]
    _write_samples(samples, rows)

    plan = plan_from_safe_samples(samples, media_fps=10.0, timeline_bin_seconds=1.0)

    assert plan["contrast_candidates"] == []
    timeline = plan["timeline"][0]
    assert timeline["A_evidence_unavailable_samples"] == 1
    assert timeline["A_recording_unavailable_samples"] == 1
    assert timeline["A_signal_unusable_samples"] == 1
    assert timeline["A_luma_min"] == 28.0
    assert timeline["A_luma_max"] == 70.0


def test_metadata_inspect_marks_unavailable_tracks_untrusted(tmp_path: Path) -> None:
    session = tmp_path / "20261002_010203_abcd1234"
    session.mkdir()
    _write_video(session / "camera_a.mp4")
    _write_video(session / "camera_b.mp4")
    (session / "manifest.json").write_text(
        json.dumps({"session_id": session.name, "target_fps": 10.0}),
        encoding="utf-8",
    )
    samples = session / "samples.jsonl"
    _write_samples(
        samples,
        [
            _row(0, a_tracks=[_track(11)]),
            # Deliberately include a stale track in an unavailable row. The
            # harness must surface that it ignored the track rather than expose
            # it as valid evidence.
            _row(1, a_tracks=[_track(11)], a_available=False),
            _row(2, a_tracks=[_track(12)]),
        ],
    )

    result = metadata_inspect(
        session,
        mode="blind",
        start_seconds=0.0,
        end_seconds=0.3,
        timeline_bin_seconds=0.1,
    )

    unavailable = result["raw_samples"][1]["cameras"]["A"]
    assert unavailable["recording_available"] is False
    assert unavailable["evidence_available"] is False
    assert unavailable["tracks"] == []
    assert unavailable["ignored_track_count"] == 1
    assert unavailable["detector_signal"] == {
        "usable": False,
        "luma": 28.0,
        "luma_percentile": 95,
        "reject_below": 36.0,
        "resume_above": 44.0,
        "consecutive_frames": 3,
    }


def test_discovery_plan_does_not_turn_blackout_into_track_changes(tmp_path: Path) -> None:
    samples = tmp_path / "samples.jsonl"
    _write_samples(
        samples,
        [
            _row(0, a_tracks=[_track(11)]),
            _row(1, a_tracks=[_track(11)]),
            _row(2, a_tracks=[_track(11)], a_available=False),
            _row(3, a_tracks=[_track(12)]),
            _row(4, a_tracks=[_track(12)]),
        ],
    )

    plan = plan_from_samples(samples, signals=("track", "pose"), media_fps=10.0)

    reasons = [reason for window in plan["windows"] for reason in window.get("reasons", [])]
    assert reasons.count("track:A:change") == 1  # initial appearance only
    assert reasons.count("pose:A:appeared") == 1
    assert "pose:A:ended" not in reasons


def test_safe_plan_cache_invalidates_pre_availability_contract(tmp_path: Path) -> None:
    session = tmp_path / "20261002_010203_abcd1234"
    session.mkdir()
    samples = session / "samples.jsonl"
    _write_samples(samples, [_row(0), _row(1)])
    cache_root = tmp_path / "review_cache"
    cache_root.mkdir()
    stat = samples.stat()
    cache_path = cache_root / f"{session.name}.safe-plan.json"
    cache_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "input_signature": {
                    "path": str(samples.resolve()),
                    "bytes": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                },
                "parameters": {
                    "review_version": 11,
                    "media_fps": 10.0,
                    "max_windows": 6,
                    "max_contrast_windows": 2,
                },
                "plan": {"stale": True},
            }
        ),
        encoding="utf-8",
    )

    plan, cache_hit = _cached_safe_plan(
        session,
        samples,
        media_fps=10.0,
        cache_root=cache_root,
    )

    assert cache_hit is False
    assert "stale" not in plan
    rewritten = json.loads(cache_path.read_text(encoding="utf-8"))
    assert rewritten["parameters"]["availability_contract"] == 2
