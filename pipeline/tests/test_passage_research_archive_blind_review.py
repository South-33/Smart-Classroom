from __future__ import annotations

from pathlib import Path

from pipeline.validation.experiments.passage_research.archive_blind_benchmark import (
    _file_sha256,
)
from pipeline.validation.experiments.passage_research.archive_blind_review import (
    _motion_episodes,
    _separated_centers,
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
