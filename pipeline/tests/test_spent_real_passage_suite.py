from __future__ import annotations

import json
from pathlib import Path

from pipeline.validation.experiments.passage_research.spent_real_passage_suite import (
    ReviewedSource,
    aggregate_case_scores,
    discover_reviewed_cases,
)


def test_discover_reviewed_cases_requires_exhaustive_trace_backed_sessions(
    tmp_path: Path,
) -> None:
    media_root = tmp_path / "media"
    good = media_root / "session-good"
    missing = media_root / "session-missing"
    good.mkdir(parents=True)
    missing.mkdir(parents=True)
    (good / "samples.jsonl").write_text("{}\n", encoding="utf-8")
    (good / "manifest.json").write_text(
        json.dumps({"session_id": "session-good", "started_at": "2026-09-01T00:00:00+00:00"}),
        encoding="utf-8",
    )
    truth_path = tmp_path / "truth.json"
    truth_path.write_text(
        json.dumps(
            {
                "candidate_blind": True,
                "windows": [
                    {
                        "window_id": "good",
                        "anchor_session_id": "session-good",
                        "exhaustive": True,
                        "crossings": [],
                    },
                    {
                        "window_id": "not-exhaustive",
                        "anchor_session_id": "session-missing",
                        "exhaustive": False,
                        "crossings": [],
                    },
                    {
                        "window_id": "no-trace",
                        "anchor_session_id": "session-missing",
                        "exhaustive": True,
                        "crossings": [],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    cases = discover_reviewed_cases(ReviewedSource(truth_path, media_root))

    assert len(cases) == 1
    assert cases[0].session_id == "session-good"
    assert cases[0].window_id == "good"


def test_aggregate_case_scores_counts_false_events_and_negative_cleanliness() -> None:
    rows = [
        {
            "score": {
                "expected_events": 1,
                "matched_events": 1,
                "false_events": [{"direction": "entry"}],
                "missed_events": [],
            },
            "suppressed_startup_events": [{"direction": "exit"}],
        },
        {
            "score": {
                "expected_events": 0,
                "matched_events": 0,
                "false_events": [],
                "missed_events": [],
            },
            "suppressed_startup_events": [],
        },
    ]

    result = aggregate_case_scores(rows)

    assert result["truth_events"] == 1
    assert result["matched_events"] == 1
    assert result["false_events"] == 1
    assert result["suppressed_startup_events"] == 1
    assert result["precision"] == 0.5
    assert result["recall"] == 1.0
    assert result["negative_cases"] == 1
    assert result["negative_cases_with_zero_events"] == 1
