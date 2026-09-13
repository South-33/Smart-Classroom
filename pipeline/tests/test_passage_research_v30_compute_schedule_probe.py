from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from smartcampus.passage.logic import HandoffZone
from smartcampus.passage.v30_runtime import V30PassageRuntime

from pipeline.validation.experiments.passage_research.real_recording_candidate_replay import Session
from pipeline.validation.experiments.passage_research.v30_compute_schedule_probe import (
    ComputeSchedule,
    _assert_development_only,
    _selected_embedding_keys,
)


def _session(session_id: str) -> Session:
    now = datetime(2026, 9, 4, tzinfo=timezone.utc)
    return Session(
        session_id=session_id,
        path=Path(session_id),
        manifest={"target_fps": 15.0},
        group_id=session_id,
        started_at=now,
        finished_at=now,
        fps=15.0,
    )


def _runtime() -> V30PassageRuntime:
    zones = {
        "inside": HandoffZone(0.0, 1.0, 0.0, 1.05, 0.0),
        "outside": HandoffZone(0.0, 1.0, 0.0, 1.05, 0.0),
    }
    return V30PassageRuntime(zones=zones, shadow_only=True, run_id="compute-probe-test")


def _cycle(*, timestamp_ms: float, doorway_relevant: bool) -> SimpleNamespace:
    return SimpleNamespace(
        session_id="20260904_test",
        sample_index=int(timestamp_ms),
        row={
            "tracks": {
                "A": {
                    "matched": True,
                    "frame_size": [1920, 1080],
                    "tracks": [
                        {
                            "track_id": 7,
                            "timestamp_ms": timestamp_ms,
                            "bbox": [100, 100, 300, 500],
                            "doorway_recording_relevant": doorway_relevant,
                        }
                    ],
                },
                "B": {"matched": True, "frame_size": [1920, 1080], "tracks": []},
            }
        },
    )


def test_compute_probe_refuses_prospective_or_other_day_sessions() -> None:
    truth = {"truth_id": "sep04_real_pilot_v1_truth"}
    with pytest.raises(RuntimeError, match="refuses non-Sep-4 sessions"):
        _assert_development_only(
            media_root=Path("output/experiments/passage_research/sep04_real_pilot_v1_media"),
            truth=truth,
            sessions={"20260910_prospective": _session("20260910_prospective")},
        )


def test_compute_probe_refuses_nondevelopment_truth() -> None:
    with pytest.raises(RuntimeError, match="hard-bound to the spent Sep-4"):
        _assert_development_only(
            media_root=Path("output/experiments/passage_research/sep04_real_pilot_v1_media"),
            truth={"truth_id": "prospective_truth"},
            sessions={"20260904_ok": _session("20260904_ok")},
        )


def test_cold_refresh_skips_cold_track_but_keeps_hot_track() -> None:
    runtime = _runtime()
    runtime.raw_to_stable[("A", 7)] = 2_000_007
    runtime.last_embedding_ms[("A", 7)] = 1000.0
    schedule = ComputeSchedule("test", cold_refresh_ms=1000.0, hot_gate="recording")

    cold, cold_counts = _selected_embedding_keys(
        runtime,
        _cycle(timestamp_ms=1200.0, doorway_relevant=False),
        schedule,
        {},
    )
    assert cold == []
    assert cold_counts["cold_skipped"] == 1

    hot, hot_counts = _selected_embedding_keys(
        runtime,
        _cycle(timestamp_ms=1200.0, doorway_relevant=True),
        schedule,
        {},
    )
    assert len(hot) == 1
    assert hot_counts["hot_selected"] == 1


def test_cold_refresh_bootstraps_new_track_immediately() -> None:
    runtime = _runtime()
    schedule = ComputeSchedule("test", cold_refresh_ms=1000.0, hot_gate="recording")

    selected, counts = _selected_embedding_keys(
        runtime,
        _cycle(timestamp_ms=1000.0, doorway_relevant=False),
        schedule,
        {},
    )

    assert len(selected) == 1
    assert counts["bootstrap_selected"] == 1


def test_hot_hold_keeps_recent_endpoint_track_at_hot_cadence() -> None:
    runtime = _runtime()
    runtime.raw_to_stable[("A", 7)] = 2_000_007
    runtime.last_embedding_ms[("A", 7)] = 1000.0
    schedule = ComputeSchedule(
        "test",
        cold_refresh_ms=1000.0,
        hot_gate="recording",
        hot_hold_ms=400.0,
    )
    hot_until: dict[tuple[str, int], float] = {}

    selected, counts = _selected_embedding_keys(
        runtime,
        _cycle(timestamp_ms=1200.0, doorway_relevant=True),
        schedule,
        hot_until,
    )
    assert len(selected) == 1
    assert counts["hot_selected"] == 1

    runtime.last_embedding_ms[("A", 7)] = 1200.0
    held, held_counts = _selected_embedding_keys(
        runtime,
        _cycle(timestamp_ms=1400.0, doorway_relevant=False),
        schedule,
        hot_until,
    )
    assert len(held) == 1
    assert held_counts["hot_selected"] == 1

    runtime.last_embedding_ms[("A", 7)] = 1400.0
    cold, cold_counts = _selected_embedding_keys(
        runtime,
        _cycle(timestamp_ms=1700.0, doorway_relevant=False),
        schedule,
        hot_until,
    )
    assert cold == []
    assert cold_counts["cold_skipped"] == 1


def test_v30_appearance_relevance_covers_emergence_and_geometry_fallback() -> None:
    zones = {
        "inside": HandoffZone(0.90, 1.0, 0.75, 0.90, 0.15),
        "outside": HandoffZone(0.90, 1.0, 0.75, 0.90, 0.15),
    }
    runtime = V30PassageRuntime(zones=zones, shadow_only=True, run_id="gate-test")

    # Outside emergence has no center-x requirement, unlike outside approach.
    assert runtime.appearance_relevant(
        "outside",
        (50, 310, 350, 960),
        (1000, 1000),
    )
    # This misses every state-specific envelope but sits in the installed zone.
    assert runtime.appearance_relevant(
        "inside",
        (900, 600, 990, 820),
        (1000, 1000),
    )
    assert not runtime.appearance_relevant(
        "inside",
        (100, 100, 250, 400),
        (1000, 1000),
    )
