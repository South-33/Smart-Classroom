from __future__ import annotations

import json
from pathlib import Path

from pipeline.validation.video_review_antigravity_eval import (
    _parse_events,
    _parse_review_text,
    _score_certified_truth,
    _trajectory,
)


def test_parse_review_text_accepts_fenced_and_wrapped_json() -> None:
    review = _parse_review_text(
        "Result follows:\n```json\n"
        '{"crossings":[],"hard_negatives":[],"notes":"ok","tooling_feedback":"none"}'
        "\n```\nDone."
    )

    assert review is not None
    assert review["notes"] == "ok"


def test_stream_parser_and_trajectory_distinguish_native_video_viewer() -> None:
    raw = "\n".join(
        [
            json.dumps({"event": "step_update", "step_update": {
                "step_index": 2,
                "state": "DONE",
                "step_type": "tool",
                "tool_name": "view_file",
                "duration_seconds": 0.02,
                "tool_info": {"parameters": {"AbsolutePath": "C:/tmp/review.mp4"}},
            }}),
            json.dumps({"event": "step_update", "step_update": {
                "step_index": 3,
                "state": "DONE",
                "step_type": "tool",
                "tool_name": "run_command",
                "duration_seconds": 0.5,
                "tool_info": {"parameters": {"CommandLine": "ffmpeg ..."}},
            }}),
            json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "{}"}}),
        ]
    )

    events, result = _parse_events(raw)
    trajectory = _trajectory(events)

    assert result is not None and result["status"] == "SUCCESS"
    assert trajectory["video_view_calls"] == 1
    assert trajectory["tool_call_count"] == 2
    assert [row["name"] for row in trajectory["forbidden_tool_calls"]] == ["run_command"]


def test_certified_scoring_does_not_treat_unreviewed_extra_as_false_positive(tmp_path: Path) -> None:
    truth = tmp_path / "truth.json"
    truth.write_text(
        json.dumps({
            "events": [{
                "event_id": "entry-1",
                "direction": "entry",
                "start_seconds": 4.0,
                "end_seconds": 5.0,
            }],
            "hard_negative_intervals": [{
                "start_seconds": 10.0,
                "end_seconds": 12.0,
            }],
        }),
        encoding="utf-8",
    )
    review = {
        "crossings": [
            {"direction": "entry", "start_seconds": 4.2, "end_seconds": 5.1},
            {"direction": "exit", "start_seconds": 20.0, "end_seconds": 21.0},
        ]
    }

    score = _score_certified_truth(review, truth, package=None)

    assert score["certified_event_recall"] == 1.0
    assert score["hard_negative_crossing_violation_count"] == 0
    assert score["unverified_extra_crossing_count"] == 1


def test_certified_scoring_flags_crossing_inside_hard_negative(tmp_path: Path) -> None:
    truth = tmp_path / "truth.json"
    truth.write_text(
        json.dumps({
            "events": [],
            "hard_negative_intervals": [{
                "start_seconds": 10.0,
                "end_seconds": 12.0,
            }],
        }),
        encoding="utf-8",
    )
    review = {
        "crossings": [{"direction": "entry", "start_seconds": 10.4, "end_seconds": 11.0}]
    }

    score = _score_certified_truth(review, truth, package=None)

    assert score["certified_event_recall"] == 1.0
    assert score["hard_negative_crossing_violation_count"] == 1


def test_certified_scoring_accepts_type_as_direction_alias(tmp_path: Path) -> None:
    truth = tmp_path / "truth.json"
    truth.write_text(
        json.dumps({
            "events": [{
                "event_id": "exit-1",
                "direction": "exit",
                "start_seconds": 4.0,
                "end_seconds": 5.0,
            }],
            "hard_negative_intervals": [],
        }),
        encoding="utf-8",
    )
    review = {
        "crossings": [{"type": "exit", "start": 4.2, "end": 5.1}]
    }

    score = _score_certified_truth(review, truth, package=None)

    assert score["certified_event_recall"] == 1.0
