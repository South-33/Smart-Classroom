from __future__ import annotations

import json
from pathlib import Path

import pipeline.validation.run_continuity_rescue_evidence as evidence
import pipeline.validation.run_continuity_rescue_harvest as harvest


def _accepted(track_id: int, timestamp_ms: float, label: str) -> dict:
    return {
        "track_id": track_id,
        "timestamp_ms": timestamp_ms,
        "bbox": [10, 10, 100, 200],
        "decision_status": "accepted",
        "decision_label": label,
        "is_known": True,
    }


def _candidate(track_id: int, timestamp_ms: float, sources: list[int]) -> dict:
    return {
        "track_id": track_id,
        "timestamp_ms": timestamp_ms,
        "bbox": [12, 12, 102, 202],
        "decision_status": "unknown",
        "decision_label": None,
        "is_known": False,
        "appearance_recovery_candidate": {"source_track_ids": sources},
        "appearance_identity": None,
    }


def _row(*tracks: dict) -> dict:
    return {"tracks": {"A": {"tracks": list(tracks)}, "B": {"tracks": []}}}


def _frozen_harvest(tmp_path: Path, rows: list[dict]) -> Path:
    recording_root = tmp_path / "recordings"
    session = recording_root / "session-1"
    session.mkdir(parents=True)
    manifest = {
        "state": "complete",
        "started_at": "session-1",
        "samples_file": "samples.jsonl",
        "metadata": {
            "engine_run_id": "run-current",
            "event_group_id": "group-1",
            "retention_class": "event",
            "trigger_reasons": [harvest.TRIGGER_REASON],
        },
    }
    (session / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (session / "samples.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    (session / "camera_a.mp4").write_bytes(b"frozen-evidence")
    report = harvest.harvest(recording_root, freeze_root=tmp_path / "frozen")
    path = tmp_path / "harvest.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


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


def test_frozen_harvest_can_open_only_the_challenger_evaluation_gate(tmp_path) -> None:
    harvest_path = _frozen_harvest(
        tmp_path,
        [
            _row(_accepted(7, 100.0, "Alice"), _accepted(20, 100.0, "Bob")),
            _row(_candidate(8, 150.0, [7]), _candidate(21, 150.0, [20])),
            _row(_accepted(8, 300.0, "Alice"), _accepted(21, 300.0, "Carol")),
        ],
    )

    result = evidence.run_evidence(evidence.DEFAULT_PLAN, harvest_path=harvest_path)
    summary = result["summary"]
    assert summary["evidence_source"] == "frozen_harvest"
    assert summary["promotion_eligible_current_tracker_residuals"] == 1
    assert summary["hard_negative_manifests"] == 1
    assert summary["promotion_gate_ready"] is True
    assert summary["learned_candidate_should_run"] is True
    assert summary["decision"] == "evaluate_one_event_triggered_learned_candidate"
    assert result["next_required_evidence"] == []


def test_empty_frozen_harvest_keeps_gate_closed(tmp_path) -> None:
    harvest_path = tmp_path / "harvest.json"
    harvest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "mode": evidence.HARVEST_MODE,
                "qualification_eligible": False,
                "groups": [],
                "summary": {},
            }
        ),
        encoding="utf-8",
    )

    result = evidence.run_evidence(evidence.DEFAULT_PLAN, harvest_path=harvest_path)
    summary = result["summary"]
    assert summary["evidence_source"] == "frozen_harvest"
    assert summary["promotion_eligible_current_tracker_residuals"] == 0
    assert summary["hard_negative_manifests"] == 0
    assert summary["promotion_gate_ready"] is False
    assert summary["decision"] == "keep_learned_continuity_rescue_disabled"


def test_frozen_harvest_fails_closed_if_bound_media_changes(tmp_path) -> None:
    harvest_path = _frozen_harvest(
        tmp_path,
        [
            _row(_accepted(7, 100.0, "Alice")),
            _row(_candidate(8, 150.0, [7])),
            _row(_accepted(8, 300.0, "Alice")),
        ],
    )
    artifact = tmp_path / "frozen" / "group-1" / "session-1" / "camera_a.mp4"
    artifact.write_bytes(b"tampered")

    try:
        evidence.run_evidence(evidence.DEFAULT_PLAN, harvest_path=harvest_path)
    except ValueError as exc:
        assert "hash mismatch" in str(exc)
    else:
        raise AssertionError("tampered frozen continuity evidence must fail closed")


def test_frozen_harvest_ignores_tampered_report_truth(tmp_path) -> None:
    harvest_path = _frozen_harvest(
        tmp_path,
        [
            _row(_accepted(7, 100.0, "Alice")),
            _row(_candidate(8, 150.0, [7])),
            _row(_accepted(8, 300.0, "Alice")),
        ],
    )
    payload = json.loads(harvest_path.read_text(encoding="utf-8"))
    payload["groups"][0]["events"].append(
        {
            "truth_source": "independent_later_face",
            "truth_class": "different_person",
            "cpu_appearance_outcome": "abstained",
        }
    )
    harvest_path.write_text(json.dumps(payload), encoding="utf-8")

    result = evidence.run_evidence(evidence.DEFAULT_PLAN, harvest_path=harvest_path)
    summary = result["summary"]
    assert summary["promotion_eligible_current_tracker_residuals"] == 1
    assert summary["hard_negative_manifests"] == 0
    assert summary["promotion_gate_ready"] is False


def test_report_contains_no_identity_labels() -> None:
    result = evidence.run_evidence(evidence.DEFAULT_PLAN)
    text = json.dumps(result)
    assert "Phanith" not in text
    assert "Raksmey" not in text
