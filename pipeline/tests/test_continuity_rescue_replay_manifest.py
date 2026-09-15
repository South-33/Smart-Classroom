from __future__ import annotations

import json
from pathlib import Path

from pipeline.validation.build_continuity_rescue_replay_manifest import build_manifest


def _session(
    root: Path,
    name: str,
    *,
    group: str,
    started_at: str,
    duration: float,
    reason: str = "doorway_person",
    known_count: int = 1,
    known_samples: int = 1,
    known_span_seconds: float = 0.0,
    peak_people: int = 1,
    saved_video_size: list[int] | None = None,
    source_frame_size: list[int] | None = None,
) -> Path:
    session = root / name
    session.mkdir(parents=True)
    (session / "camera_a.mp4").write_bytes(b"a")
    (session / "camera_b.mp4").write_bytes(b"b")
    (session / "manifest.json").write_text(
        json.dumps(
            {
                "state": "complete",
                "started_at": started_at,
                "duration_seconds": duration,
                "saved_video_size": saved_video_size,
                "source_frame_sizes": (
                    {}
                    if source_frame_size is None
                    else {"A": source_frame_size, "B": source_frame_size}
                ),
                "videos": {"A": "camera_a.mp4", "B": "camera_b.mp4"},
                "review_summary": {
                    "known_count": known_count,
                    "peak_people": peak_people,
                    "known_presence": (
                        []
                        if known_count <= 0
                        else [
                            {
                                "samples": known_samples,
                                "first_at_seconds": 0.0,
                                "last_at_seconds": known_span_seconds,
                            }
                        ]
                    ),
                },
                "metadata": {
                    "retention_class": "event",
                    "event_group_id": group,
                    "trigger_reasons": [reason],
                },
            }
        ),
        encoding="utf-8",
    )
    return session


def test_manifest_prefers_strong_face_coverage_from_distinct_groups(tmp_path: Path) -> None:
    _session(
        tmp_path,
        "old-long",
        group="g1",
        started_at="2026-09-15T10:00:00+00:00",
        duration=60,
        known_samples=30,
        known_span_seconds=3.0,
        peak_people=3,
    )
    _session(
        tmp_path,
        "old-latest-short",
        group="g1",
        started_at="2026-09-15T12:30:00+00:00",
        duration=10,
        known_samples=5,
        known_span_seconds=1.0,
    )
    _session(
        tmp_path,
        "new",
        group="g2",
        started_at="2026-09-15T12:00:00+00:00",
        duration=20,
        known_samples=10,
        known_span_seconds=2.0,
    )
    _session(
        tmp_path,
        "ignored",
        group="g3",
        started_at="2026-09-15T13:00:00+00:00",
        duration=90,
        reason="manual",
    )
    _session(
        tmp_path,
        "detector-only",
        group="g4",
        started_at="2026-09-15T14:00:00+00:00",
        duration=90,
        known_count=0,
        peak_people=5,
    )
    _session(
        tmp_path,
        "lossy-strong",
        group="g5",
        started_at="2026-09-15T15:00:00+00:00",
        duration=300,
        known_samples=5000,
        known_span_seconds=250.0,
        saved_video_size=[480, 270],
        source_frame_size=[960, 540],
    )

    manifest = build_manifest(tmp_path, max_groups=2)

    assert manifest["qualification_eligible"] is False
    assert manifest["decision_support"] == "coverage_diagnostic_only"
    assert manifest["promotion_gate_source"] == "live_continuity_harvest"
    assert manifest["mode"] == "current_tracker_continuity_rescue_archive_diagnostic"
    assert [row["source_session"] for row in manifest["workloads"]] == ["old-long", "new"]
    assert len({row["source_event_group_id"] for row in manifest["workloads"]}) == 2
    assert all(row["selection_historical_known_count"] > 0 for row in manifest["workloads"])
    assert manifest["workloads"][0]["selection_historical_known_samples"] == 30
    assert manifest["workloads"][0]["selection_historical_known_max_span_seconds"] == 3.0
    assert manifest["selection"]["strategy"] == "strongest_native_face_confirmed_distinct_event_groups"
    assert "lossy-strong" not in {
        row["source_session"] for row in manifest["workloads"]
    }
    assert "Lossy resized recorder clips are excluded" in manifest["selection"]["selection_only_note"]
    assert "saved track IDs are not replay evidence" in manifest["selection"]["selection_only_note"]

