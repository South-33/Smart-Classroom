from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline.validation.experiments.passage_research.archive_blind_benchmark import (
    PRE_TRUTH_MANIFEST_FIELDS,
    build_plan,
    inventory,
)


def _session(
    root: Path,
    session_id: str,
    *,
    started_at: str,
    duration_seconds: float,
    forbidden_marker: str,
    target_fps: float = 2.0,
) -> None:
    path = root / session_id
    path.mkdir(parents=True)
    manifest = {
        "started_at": started_at,
        "finished_at": None,
        "duration_seconds": duration_seconds,
        "target_fps": target_fps,
        "paired_samples": int(duration_seconds * target_fps),
        "metadata": {
            "trigger_reasons": [forbidden_marker],
            "linked_event_ids": [forbidden_marker],
            "event_group_id": forbidden_marker,
        },
        "passage": {"events": [{"event_id": forbidden_marker}]},
    }
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for name in ("camera_a.mp4", "camera_b.mp4", "timing.jsonl"):
        (path / name).write_bytes(b"x")


def test_inventory_is_unchanged_by_forbidden_manifest_metadata(tmp_path: Path) -> None:
    root_a = tmp_path / "a"
    root_b = tmp_path / "b"
    _session(
        root_a,
        "session-1",
        started_at="2026-09-01T00:00:00+00:00",
        duration_seconds=900.0,
        forbidden_marker="candidate-output-a",
    )
    _session(
        root_b,
        "session-1",
        started_at="2026-09-01T00:00:00+00:00",
        duration_seconds=900.0,
        forbidden_marker="candidate-output-b",
    )

    assert PRE_TRUTH_MANIFEST_FIELDS == (
        "started_at",
        "finished_at",
        "duration_seconds",
        "target_fps",
        "paired_samples",
    )
    assert inventory(root_a) == inventory(root_b)


def test_inventory_skips_in_progress_or_malformed_manifest(tmp_path: Path) -> None:
    broken = tmp_path / "broken"
    broken.mkdir(parents=True)
    (broken / "manifest.json").write_text("", encoding="utf-8")
    assert inventory(tmp_path) == []


def test_plan_is_deterministic_and_coverage_only(tmp_path: Path) -> None:
    root = tmp_path / "archive"
    for hour in range(24):
        _session(
            root,
            f"session-{hour:02d}",
            started_at=f"2026-09-01T{hour:02d}:00:00+00:00",
            duration_seconds=3600.0,
            forbidden_marker=f"passage-{23 - hour}",
            target_fps=15.0,
        )

    args = dict(
        recording_root=root,
        seed="fixed",
        window_minutes=15,
        windows_per_stratum=1,
        minimum_coverage_fraction=0.95,
        high_cadence_minimum_fps=10.0,
        high_cadence_sessions_per_stratum=1,
        exclusions=[],
    )
    first = build_plan(**args)
    second = build_plan(**args)

    assert first == second
    assert first["selection_policy"]["activity_used_for_selection"] is False
    assert first["selection_policy"]["candidate_or_production_passage_output_used_for_selection"] is False
    windows = first["shards"]["chronological_coverage"]["windows"]
    strata = {(window["date_band"], window["daypart"]) for window in windows}
    assert first["summary"]["chronological_window_count"] == len(strata)
    assert len(strata) >= 4
    assert all(window["coverage_fraction"] == 1.0 for window in windows)
    assert first["summary"]["high_cadence_session_count"] == len(strata)


def test_plan_can_explicitly_allow_chronological_only_selection(tmp_path: Path) -> None:
    root = tmp_path / "archive"
    _session(
        root,
        "session-low",
        started_at="2026-09-01T00:00:00+00:00",
        duration_seconds=1800.0,
        forbidden_marker="candidate-output",
        target_fps=2.0,
    )

    plan = build_plan(
        recording_root=root,
        seed="fixed",
        window_minutes=15,
        windows_per_stratum=1,
        minimum_coverage_fraction=0.95,
        high_cadence_minimum_fps=15.0,
        high_cadence_sessions_per_stratum=1,
        exclusions=[],
        allow_empty_high_cadence=True,
    )

    assert plan["summary"]["chronological_window_count"] == 1
    assert plan["summary"]["high_cadence_session_count"] == 0
    assert plan["source"]["eligible_high_cadence_session_count"] == 0
    assert plan["summary"]["selected_session_fps_distribution"] == {"2.0": 1}


def test_plan_still_requires_high_cadence_by_default(tmp_path: Path) -> None:
    root = tmp_path / "archive"
    _session(
        root,
        "session-low",
        started_at="2026-09-01T00:00:00+00:00",
        duration_seconds=1800.0,
        forbidden_marker="candidate-output",
        target_fps=2.0,
    )

    with pytest.raises(RuntimeError, match="no eligible high-cadence benchmark sessions"):
        build_plan(
            recording_root=root,
            seed="fixed",
            window_minutes=15,
            windows_per_stratum=1,
            minimum_coverage_fraction=0.95,
            high_cadence_minimum_fps=15.0,
            high_cadence_sessions_per_stratum=1,
            exclusions=[],
        )
