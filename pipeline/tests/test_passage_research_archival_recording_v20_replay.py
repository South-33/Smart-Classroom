from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from pipeline.validation.experiments.passage_research.archival_recording_v20_replay import (
    _apply_linkage_review,
    _event_review_clock_interval,
    _event_signature,
    _review_clock_points,
    _saved_track_replay_fidelity,
    _score_windows,
)
from pipeline.validation.experiments.passage_research.real_recording_candidate_replay import SavedCycle


UTC = timezone.utc


def _event(direction: str, start: str, end: str) -> dict[str, object]:
    return {
        "direction": direction,
        "wall_interval_utc": [start, end],
    }


def test_archival_window_score_is_one_to_one_and_counts_extras() -> None:
    truth = {
        "windows": [
            {
                "window_id": "w1",
                "crossings": [
                    {
                        "truth_id": "t1",
                        "direction": "exit",
                        "time_window_utc": [
                            "2026-09-04T09:42:36+00:00",
                            "2026-09-04T09:42:40+00:00",
                        ],
                    }
                ],
            }
        ]
    }
    reports = [
        {
            "unit": {"unit_id": "w1"},
            "confirmed_events": [
                _event("exit", "2026-09-04T09:42:37+00:00", "2026-09-04T09:42:38+00:00"),
                _event("exit", "2026-09-04T09:42:39+00:00", "2026-09-04T09:42:39.5+00:00"),
            ],
        }
    ]
    score = _score_windows(truth, reports)
    assert score["true_positive"] == 1
    assert score["false_positive"] == 1
    assert score["false_negative"] == 0
    assert score["precision"] == 0.5


def test_archival_window_score_marks_opposite_overlap_wrong_direction() -> None:
    truth = {
        "windows": [
            {
                "window_id": "w1",
                "crossings": [
                    {
                        "truth_id": "t1",
                        "direction": "entry",
                        "time_window_utc": [
                            "2026-09-04T09:42:49+00:00",
                            "2026-09-04T09:42:52+00:00",
                        ],
                    }
                ],
            }
        ]
    }
    reports = [
        {
            "unit": {"unit_id": "w1"},
            "confirmed_events": [
                _event("exit", "2026-09-04T09:42:50+00:00", "2026-09-04T09:42:51+00:00")
            ],
        }
    ]
    score = _score_windows(truth, reports)
    assert score["true_positive"] == 0
    assert score["false_positive"] == 1
    assert score["false_negative"] == 1
    assert score["wrong_direction_events"] == 1


def test_linkage_review_must_cover_exact_candidate_event_universe() -> None:
    event = _event("exit", "2026-09-04T09:42:37+00:00", "2026-09-04T09:42:38+00:00")
    event.update(
        {
            "source": {"slot_id": "A", "track_id": 10},
            "arrival": {"slot_id": "B", "track_id": 20},
        }
    )
    score = {
        "matches": [{"window_id": "w1", "event_index": 0, "event": event}],
        "false_events": [],
        "wrong_person_events": None,
        "wrong_person_review_required": True,
    }
    signature = _event_signature("w1", 0, event)
    review = {
        "bindings": {
            "truth_sha256": "truth",
            "candidate_sha256": "candidate",
            "embedding_cache_sha256": "cache",
        },
        "events": [
            {
                "window_id": "w1",
                "event_index": 0,
                "event_signature": signature,
                "same_physical_person": True,
            }
        ],
    }
    _apply_linkage_review(
        score,
        review,
        truth_sha256="truth",
        candidate_sha256="candidate",
        cache_sha256="cache",
    )
    assert score["wrong_person_events"] == 0
    assert score["wrong_person_review_required"] is False
    assert score["linkage_review_complete"] is True


def test_legacy_review_clock_preserves_video_frame_time_when_capture_cadence_drifts() -> None:
    cycles = [
        SavedCycle(
            session_id="s1",
            session_path=Path("s1"),
            sample_index=0,
            wall_time=datetime(2026, 8, 18, 5, 42, 52, tzinfo=UTC),
            cycle_monotonic_ms=1000.0,
            fps=10.0,
            row={
                "A": {"captured_at_ns": 1_000_000_000},
                "B": {"captured_at_ns": 1_010_000_000},
            },
        ),
        SavedCycle(
            session_id="s1",
            session_path=Path("s1"),
            sample_index=1,
            wall_time=datetime(2026, 8, 18, 5, 42, 52, 100000, tzinfo=UTC),
            cycle_monotonic_ms=1200.0,
            fps=10.0,
            row={
                "A": {"captured_at_ns": 1_200_000_000},
                "B": {"captured_at_ns": 1_210_000_000},
            },
        ),
    ]
    points = _review_clock_points(cycles)
    interval = _event_review_clock_interval(
        {
            "source": {"slot_id": "A", "timestamp_ms": 1100.0},
            "arrival": {"slot_id": "B", "timestamp_ms": 1160.0},
        },
        points,
    )
    assert interval == [
        "2026-08-18T05:42:52.050000+00:00",
        "2026-08-18T05:42:52.075000+00:00",
    ]


def test_saved_track_replay_requires_exact_metadata_for_every_saved_pair() -> None:
    cycles = [
        SavedCycle(
            session_id="s1",
            session_path=Path("s1"),
            sample_index=index,
            wall_time=datetime(2026, 9, 4, 9, 42, 38, index * 100000, tzinfo=UTC),
            cycle_monotonic_ms=1000.0 + index * 100.0,
            fps=10.0,
            row={
                "tracks": {
                    "A": {"matched": index != 1, "tracks": []},
                    "B": {"matched": True, "tracks": []},
                }
            },
        )
        for index in range(3)
    ]
    fidelity = _saved_track_replay_fidelity(cycles)
    assert fidelity["eligible"] is False
    assert fidelity["slots"]["A"]["exact_track_metadata_fraction"] == 2 / 3
    assert fidelity["slots"]["A"]["missing_exact_metadata_cycles"] == 1
    assert fidelity["slots"]["B"]["exact_track_metadata_fraction"] == 1.0


def test_saved_track_replay_accepts_exact_empty_track_lists() -> None:
    cycle = SavedCycle(
        session_id="s1",
        session_path=Path("s1"),
        sample_index=0,
        wall_time=datetime(2026, 9, 4, 9, 42, 38, tzinfo=UTC),
        cycle_monotonic_ms=1000.0,
        fps=15.0,
        row={
            "tracks": {
                "A": {"matched": True, "tracks": []},
                "B": {"matched": True, "tracks": []},
            }
        },
    )
    fidelity = _saved_track_replay_fidelity([cycle])
    assert fidelity["eligible"] is True
