from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import pytest

from pipeline.validation.experiments.passage_research.controlled_real_acceptance import (
    _linkage_review_status,
    _match_reports,
    _validate_capture_rates,
    validate_frozen_inputs,
)
from pipeline.validation.experiments.passage_research.real_recording_candidate_replay import Session


def _event(event_id: str, direction: str, start: str, end: str) -> dict:
    return {
        "event_id": event_id,
        "direction": direction,
        "wall_interval_utc": [start, end],
        "source": {"slot_id": "B", "track_id": 10},
        "arrival": {"slot_id": "A", "track_id": 20},
    }


def test_controlled_score_counts_every_unmatched_event_as_false() -> None:
    truth = {
        "crossings": [
            {
                "truth_id": "t1",
                "direction": "entry",
                "time_window_local": "2026-09-06T10:00:00+07:00/2026-09-06T10:00:03+07:00",
                "slice": "easy_entry",
            }
        ]
    }
    reports = [
        {
            "unit": {"unit_id": "u1", "positive_truth_ids": ["t1"]},
            "confirmed_events": [
                _event("passage-0", "entry", "2026-09-06T03:00:01+00:00", "2026-09-06T03:00:02+00:00"),
                _event("passage-1", "exit", "2026-09-06T03:00:05+00:00", "2026-09-06T03:00:06+00:00"),
            ],
        }
    ]

    score = _match_reports(truth, reports)

    assert score["true_positive"] == 1
    assert score["false_positive"] == 1
    assert score["precision"] == 0.5
    assert score["recall"] == 1.0
    assert score["by_slice"]["easy_entry"]["recall"] == 1.0


def test_linkage_review_is_required_for_emitted_events(tmp_path: Path) -> None:
    reports = [
        {
            "unit": {"unit_id": "u1"},
            "confirmed_events": [
                _event("passage-0", "entry", "2026-09-06T03:00:01+00:00", "2026-09-06T03:00:02+00:00")
            ],
        }
    ]
    pending = _linkage_review_status(
        unit_reports=reports,
        truth_sha256="truth",
        candidate_sha256="candidate",
        linkage_review_path=None,
    )
    assert pending["complete"] is False
    assert pending["wrong_person_events"] is None

    path = tmp_path / "linkage.json"
    path.write_text(
        json.dumps(
            {
                "truth_sha256": "truth",
                "candidate_sha256": "candidate",
                "review_complete": True,
                "links": [
                    {"event_key": "u1::passage-0", "same_physical_person": False}
                ],
            }
        ),
        encoding="utf-8",
    )
    reviewed = _linkage_review_status(
        unit_reports=reports,
        truth_sha256="truth",
        candidate_sha256="candidate",
        linkage_review_path=path,
    )
    assert reviewed["complete"] is True
    assert reviewed["wrong_person_events"] == 1


def test_preflight_rejects_truth_without_all_planned_bouts(tmp_path: Path) -> None:
    candidate_path = tmp_path / "candidate.json"
    candidate_path.write_text(
        json.dumps(
            {
                "candidate_id": "v20",
                "do_not_tune_on_transfer": True,
                "production_changes_allowed": False,
            }
        ),
        encoding="utf-8",
    )
    import hashlib

    candidate_sha = hashlib.sha256(candidate_path.read_bytes()).hexdigest()
    plan_path = tmp_path / "plan.json"
    plan = {
        "plan_id": "controlled",
        "created_before_capture": True,
        "candidate": {
            "candidate_id": "v20",
            "sha256": candidate_sha,
            "frozen": True,
            "no_tuning_from_this_capture": True,
        },
        "production_constraints": {"production_passage_behavior_unchanged": True},
        "script": [{"bout": 1}, {"bout": 2}],
        "acceptance": {
            "minimum_true_crossings": 1,
            "minimum_crowded_noncrossing_bouts": 1,
            "easy_entries_required": True,
            "crowded_cases_required": True,
        },
    }
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    plan_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    replay_path = tmp_path / "replay.json"
    replay_path.write_text(json.dumps({"geometry": {}, "replay_scoring": {}}), encoding="utf-8")
    truth_path = tmp_path / "truth.json"
    truth_path.write_text(
        json.dumps(
            {
                "frozen_before_candidate_replay": True,
                "acceptance_plan_id": "controlled",
                "acceptance_plan_sha256": plan_sha,
                "candidate_blind_review": True,
                "review_passes_completed": 2,
                "exhaustive_within_scored_units": True,
                "completed_bouts": [1],
                "crossings": [],
                "noncrossing_targets": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="bouts incomplete"):
        validate_frozen_inputs(
            acceptance_plan_path=plan_path,
            replay_plan_path=replay_path,
            candidate_path=candidate_path,
            truth_path=truth_path,
        )


def test_controlled_capture_rejects_low_rate_truth_anchor(tmp_path: Path) -> None:
    manifest = {"target_fps": 2.0}
    session = Session(
        session_id="s1",
        path=tmp_path / "s1",
        manifest=manifest,
        group_id="g1",
        started_at=datetime(2026, 9, 6, tzinfo=timezone.utc),
        finished_at=datetime(2026, 9, 6, 0, 1, tzinfo=timezone.utc),
        fps=2.0,
    )
    plan = {"capture_precondition": {"minimum_saved_fps": 15.0}}
    truth = {
        "crossings": [{"anchor_session_id": "s1"}],
        "noncrossing_targets": [],
    }
    with pytest.raises(RuntimeError, match="below 15 FPS"):
        _validate_capture_rates(acceptance_plan=plan, truth=truth, sessions={"s1": session})
