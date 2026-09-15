from __future__ import annotations

import json
from pathlib import Path

import pipeline.validation.run_continuity_rescue_evidence as evidence


def test_checked_in_fixture_hashes_match_plan() -> None:
    plan_path = evidence.ROOT / evidence.DEFAULT_PLAN
    plan = evidence.load_plan(plan_path)
    fixture_dir = evidence.ROOT / "pipeline/validation/fixtures/continuity_rescue"

    checked_in = {path.resolve() for path in fixture_dir.rglob("*") if path.is_file()}
    bound: dict[Path, str] = {}
    for replay in plan["current_tracker_replays"]:
        path = (evidence.ROOT / str(replay["detections"])).resolve()
        expected = str(replay["detections_sha256"]).lower()
        if path in bound:
            assert bound[path] == expected
        else:
            bound[path] = expected

    assert set(bound) == checked_in
    for path, expected in bound.items():
        assert evidence.sha256(path) == expected


def test_historical_saved_tracks_never_open_promotion_gate() -> None:
    rows = evidence.promotion_eligible_residuals(
        [
            {
                "tracker_lineage": "historical_saved_track_ids",
                "geometry_eligible": True,
                "cpu_appearance_outcome": "abstained",
                "truth_source": "independent_later_face",
            }
        ]
    )
    assert rows == []


def test_current_residual_requires_all_safety_fields() -> None:
    valid = {
        "tracker_lineage": "current_production_tracker",
        "geometry_eligible": True,
        "cpu_appearance_outcome": "abstained",
        "truth_source": "independent_later_face",
    }
    assert evidence.promotion_eligible_residuals([valid]) == [valid]
    for key, value in (
        ("geometry_eligible", False),
        ("cpu_appearance_outcome", "linked"),
        ("truth_source", "manual_guess"),
    ):
        row = dict(valid)
        row[key] = value
        assert evidence.promotion_eligible_residuals([row]) == []


def test_checked_in_plan_keeps_learned_rescue_closed() -> None:
    result = evidence.run_evidence(evidence.DEFAULT_PLAN)
    summary = result["summary"]
    assert summary["tracker_regressions_pass"] is True
    assert summary["promotion_eligible_current_tracker_residuals"] == 0
    assert summary["promotion_gate_ready"] is False
    assert summary["learned_candidate_should_run"] is False
    assert summary["decision"] == "keep_learned_continuity_rescue_disabled"

    replay = {row["name"]: row for row in result["current_tracker_replays"]}
    duplicate = replay["session4_duplicate_spawn_regression"]
    assert duplicate["observed_unique_track_ids"] == 1
    assert set(duplicate["observed_active_track_counts"]) == {1}
    overlap = replay["session4_two_person_overlap_guard"]
    assert overlap["observed_unique_track_ids"] == 2
    assert set(overlap["observed_active_track_counts"]) == {2}


def test_report_contains_no_identity_labels() -> None:
    result = evidence.run_evidence(evidence.DEFAULT_PLAN)
    text = json.dumps(result)
    assert "Phanith" not in text
    assert "Raksmey" not in text
