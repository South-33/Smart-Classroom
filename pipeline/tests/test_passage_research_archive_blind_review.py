from __future__ import annotations

from pathlib import Path

from smartcampus.runtime.recording_sessions import (
    VALIDATION_AUDIT_COMPLETE_MARKER,
    VALIDATION_AUDIT_MARKER,
)

from pipeline.validation.experiments.passage_research.archive_blind_benchmark import (
    _file_sha256,
)
from pipeline.validation.experiments.passage_research.archive_blind_review import (
    _handoff_motion_summary,
    _motion_episodes,
    _review_boundary_summaries,
    _separated_centers,
    _unit_summary,
    motion_navigation_score,
    review_segments,
    verify_truth_media,
)


def _plan(tmp_path: Path) -> dict:
    session_id = "session-1"
    session_dir = tmp_path / session_id
    session_dir.mkdir(parents=True)
    files = {}
    for name in ("camera_a.mp4", "camera_b.mp4", "timing.jsonl"):
        path = session_dir / name
        path.write_bytes(name.encode("ascii"))
        files[name] = {"bytes": path.stat().st_size, "sha256": _file_sha256(path)}
    files["manifest.json"] = {"bytes": 999, "sha256": "not-needed-for-truth-review"}
    session = {
        "session_id": session_id,
        "started_at": "2026-09-01T00:00:00+00:00",
        "finished_at": "2026-09-01T00:05:00+00:00",
        "target_fps": 2.0,
        "paired_samples": 600,
        "media_bytes": 1,
    }
    return {
        "shards": {
            "chronological_coverage": {
                "windows": [
                    {
                        "window_id": "W001",
                        "started_at": "2026-09-01T00:01:00+00:00",
                        "finished_at": "2026-09-01T00:03:00+00:00",
                        "sessions": [session],
                    }
                ]
            },
            "high_cadence_enrichment": {
                "sessions": [
                    {
                        "session_sample_id": "H001",
                        "session_id": session_id,
                        "started_at": "2026-09-01T00:00:00+00:00",
                        "finished_at": "2026-09-01T00:05:00+00:00",
                        "target_fps": 15.0,
                    }
                ]
            },
        },
        "selected_media": [{"session_id": session_id, "files": files}],
    }


def test_truth_media_verification_does_not_require_manifest_copy(tmp_path: Path) -> None:
    plan = _plan(tmp_path)
    result = verify_truth_media(plan, tmp_path)
    assert result == {
        "session_count": 1,
        "required_file_count": 3,
        "verified_file_count": 3,
        "mismatches": [],
        "passed": True,
    }


def test_motion_navigation_score_keeps_archive_mean_change_scale() -> None:
    import numpy as np

    previous = np.zeros((90, 160), dtype=np.uint8)
    changed = previous.copy()
    changed[20:70, 60:100] = 255

    assert motion_navigation_score(None, previous) == 0.0
    assert motion_navigation_score(previous, previous) == 0.0
    expected = (50 * 40) / (90 * 160)
    assert abs(motion_navigation_score(previous, changed) - expected) < 1e-12


def test_truth_media_verification_binds_validation_audit_marker(tmp_path: Path) -> None:
    plan = _plan(tmp_path)
    session = tmp_path / "session-1"
    marker = session / VALIDATION_AUDIT_MARKER
    marker.touch()
    plan["selected_media"][0]["files"][VALIDATION_AUDIT_MARKER] = {
        "bytes": 0,
        "sha256": _file_sha256(marker),
    }

    assert verify_truth_media(plan, tmp_path)["passed"] is True
    marker.write_text("changed", encoding="utf-8")
    result = verify_truth_media(plan, tmp_path)
    assert result["passed"] is False
    assert result["required_file_count"] == 4
    assert result["mismatches"][0]["file"] == VALIDATION_AUDIT_MARKER


def test_truth_media_verification_binds_validation_audit_completion_marker(tmp_path: Path) -> None:
    plan = _plan(tmp_path)
    session = tmp_path / "session-1"
    for name in (VALIDATION_AUDIT_MARKER, VALIDATION_AUDIT_COMPLETE_MARKER):
        marker = session / name
        marker.touch()
        plan["selected_media"][0]["files"][name] = {
            "bytes": 0,
            "sha256": _file_sha256(marker),
        }

    result = verify_truth_media(plan, tmp_path)
    assert result["passed"] is True
    assert result["required_file_count"] == 5

    complete = session / VALIDATION_AUDIT_COMPLETE_MARKER
    complete.write_text("changed", encoding="utf-8")
    result = verify_truth_media(plan, tmp_path)
    assert result["passed"] is False
    assert result["mismatches"][0]["file"] == VALIDATION_AUDIT_COMPLETE_MARKER


def test_review_segments_follow_frozen_window_and_full_high_cadence_clip(
    tmp_path: Path,
) -> None:
    segments = review_segments(_plan(tmp_path))
    assert [(row.unit_id, row.shard) for row in segments] == [
        ("W001", "chronological_coverage"),
        ("H001", "high_cadence_enrichment"),
    ]
    assert segments[0].segment_started_at.isoformat() == "2026-09-01T00:01:00+00:00"
    assert segments[0].segment_finished_at.isoformat() == "2026-09-01T00:03:00+00:00"
    assert segments[1].segment_started_at.isoformat() == "2026-09-01T00:00:00+00:00"
    assert segments[1].segment_finished_at.isoformat() == "2026-09-01T00:05:00+00:00"
    assert segments[1].timing_origin_at is None
    assert segments[1].timing_mode == "legacy_observed_wall"


def test_review_segments_use_source_relative_timing_for_strict_media_holdout(
    tmp_path: Path,
) -> None:
    plan = _plan(tmp_path)
    high = plan["shards"]["high_cadence_enrichment"]["sessions"][0]
    high["started_at"] = "2026-09-01T00:00:00+00:00"
    high["finished_at"] = "2026-09-01T00:00:10+00:00"
    high["coordinate_system"] = "clip_source_relative_v1"

    strict = [row for row in review_segments(plan) if row.shard == "high_cadence_enrichment"][0]
    assert strict.segment_started_at.isoformat() == "2026-09-01T00:00:00+00:00"
    assert strict.segment_finished_at.isoformat() == "2026-09-01T00:00:10+00:00"
    assert strict.timing_origin_at is not None
    assert strict.timing_origin_at.isoformat() == "2026-09-01T00:00:00+00:00"
    assert strict.timing_mode == "source_relative"
    assert strict.coordinate_system == "clip_source_relative_v1"


def test_triage_centers_mix_motion_peaks_with_uniform_coverage() -> None:
    rows = [
        {
            "wall_time": f"2026-09-01T00:00:{second:02d}+00:00",
            "score": 1.0 if second in {3, 7} else 0.01,
        }
        for second in range(10)
    ]
    centers = _separated_centers(rows, peak_count=2, uniform_count=3)
    times = [row["wall_time"] for row in centers]
    assert "2026-09-01T00:00:03+00:00" in times
    assert "2026-09-01T00:00:07+00:00" in times
    assert "2026-09-01T00:00:00+00:00" in times
    assert "2026-09-01T00:00:09+00:00" in times


def test_motion_episodes_group_nearby_rows_without_crossing_units() -> None:
    rows = [
        {"unit_id": "W001", "wall_time": "2026-09-01T00:00:00+00:00", "score_a": 0.003},
        {"unit_id": "W001", "wall_time": "2026-09-01T00:00:01+00:00", "score_a": 0.004},
        {"unit_id": "W001", "wall_time": "2026-09-01T00:00:03+00:00", "score_a": 0.005},
        {"unit_id": "W002", "wall_time": "2026-09-01T00:00:03+00:00", "score_a": 0.006},
        {"unit_id": "W002", "wall_time": "2026-09-01T00:00:04+00:00", "score_a": 0.001},
    ]
    episodes = _motion_episodes(rows, score_field="score_a", threshold=0.00225)
    assert [[row["unit_id"] for row in episode] for episode in episodes] == [
        ["W001", "W001"],
        ["W001"],
        ["W002"],
    ]


def test_unit_summary_prioritizes_cross_camera_motion_handoff_without_model_input() -> None:
    rows = [
        {
            "unit_id": "H001",
            "shard": "high_cadence_enrichment",
            "wall_time": "2026-09-01T00:00:00+00:00",
            "score_a": 0.001,
            "score_b": 0.20,
        },
        {
            "unit_id": "H001",
            "shard": "high_cadence_enrichment",
            "wall_time": "2026-09-01T00:00:02+00:00",
            "score_a": 0.15,
            "score_b": 0.002,
        },
        {
            "unit_id": "H001",
            "shard": "high_cadence_enrichment",
            "wall_time": "2026-09-01T00:00:09+00:00",
            "score_a": 0.01,
            "score_b": 0.50,
        },
    ]

    summary = _unit_summary("H001", rows)

    assert summary["entry_handoff_motion_score"] == 0.03
    assert summary["entry_handoff_motion_from"] == "2026-09-01T00:00:00+00:00"
    assert summary["entry_handoff_motion_to"] == "2026-09-01T00:00:02+00:00"
    assert summary["exit_handoff_motion_score"] == 0.000002
    assert summary["handoff_motion_score"] == 0.03


def test_unit_summary_does_not_turn_one_camera_motion_into_handoff_score() -> None:
    rows = [
        {
            "unit_id": "H001",
            "shard": "high_cadence_enrichment",
            "wall_time": f"2026-09-01T00:00:0{index}+00:00",
            "score_a": 0.2 if index == 1 else 0.1,
            "score_b": 0.0,
        }
        for index in range(3)
    ]

    summary = _unit_summary("H001", rows)

    assert summary["entry_handoff_motion_score"] == 0.0
    assert summary["exit_handoff_motion_score"] == 0.0
    assert summary["handoff_motion_score"] == 0.0


def test_cross_unit_handoff_finds_motion_across_recorder_file_boundary() -> None:
    rows = [
        {
            "unit_id": "H001",
            "session_id": "session-before",
            "wall_time": "2026-09-01T00:00:04+00:00",
            "score_a": 0.001,
            "score_b": 0.20,
        },
        {
            "unit_id": "H002",
            "session_id": "session-after",
            "wall_time": "2026-09-01T00:00:05+00:00",
            "score_a": 0.15,
            "score_b": 0.001,
        },
    ]

    summary = _handoff_motion_summary(rows, different_units_only=True)

    assert summary["handoff_motion_score"] == 0.03
    assert summary["entry_handoff_motion_score"] == 0.03
    assert summary["entry_handoff_motion_from_unit"] == "H001"
    assert summary["entry_handoff_motion_to_unit"] == "H002"
    assert summary["entry_handoff_motion_from_session"] == "session-before"
    assert summary["entry_handoff_motion_to_session"] == "session-after"


def test_review_boundaries_pair_near_contiguous_units_without_chaining() -> None:
    rows = [
        {
            "unit_id": "H001",
            "session_id": "s1",
            "shard": "high_cadence_enrichment",
            "wall_time": "2026-09-01T00:00:04+00:00",
            "score_a": 0.001,
            "score_b": 0.20,
        },
        {
            "unit_id": "H002",
            "session_id": "s2",
            "shard": "high_cadence_enrichment",
            "wall_time": "2026-09-01T00:00:05+00:00",
            "score_a": 0.15,
            "score_b": 0.001,
        },
        {
            "unit_id": "H003",
            "session_id": "s3",
            "shard": "high_cadence_enrichment",
            "wall_time": "2026-09-01T00:00:10+00:00",
            "score_a": 0.01,
            "score_b": 0.01,
        },
    ]

    boundaries = _review_boundary_summaries(rows, maximum_gap_seconds=2.0)

    assert [boundary["unit_ids"] for boundary in boundaries] == [["H001", "H002"]]
    assert boundaries[0]["session_ids"] == ["s1", "s2"]
    assert boundaries[0]["gap_seconds"] == 1.0
    assert boundaries[0]["entry_handoff_motion_score"] == 0.03
    assert boundaries[0]["handoff_motion_score"] == 0.03
