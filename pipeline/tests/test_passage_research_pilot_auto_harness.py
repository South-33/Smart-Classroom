from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from smartcampus.runtime.recording_sessions import (
    RECORDING_COMPLETE_MARKER,
    VALIDATION_AUDIT_COMPLETE_MARKER,
    VALIDATION_AUDIT_MARKER,
)

import pipeline.validation.experiments.passage_research.pilot_auto_passage_harness as harness
from pipeline.validation.experiments.passage_research.pilot_auto_passage_harness import (
    _exhaustive_for_physical_crossings,
    _motion_activity_score,
    _positive_review_mark_action,
    _review_bookmark_crossings,
    _review_assist_bucket,
    _saved_media_supports_exhaustive_physical_truth,
    _session_live_events,
    _wilson,
    acceptance_error_budget,
    audit_schedule_projection,
    audit_preservation_plan,
    audit_policy_capacity,
    audit_opportunity_status,
    audit_review_plan,
    audit_storage_observation,
    audit_status,
    build_exhaustive_review,
    build_prospective_linkage_review_packet,
    build_review_bundles,
    build_positive_review_player_plan,
    build_review_player_plan,
    build_truth_template,
    build_truth_upgrade_template,
    prepare_exhaustive_truth_annotations,
    freeze_media_selection,
    freeze_missing_audit_media_fault,
    freeze_negative_truth,
    freeze_confirmed_positive_truth,
    freeze_prospective_linkage_review,
    freeze_positive_salvage_selection,
    freeze_anonymous_pilot_prospective_policy,
    freeze_successor_production_rejection,
    freeze_successor_prospective_policy,
    freeze_reviewed_truth,
    freeze_truth,
    media_census,
    positive_salvage_plan,
    prospective_acceptance_status,
    prospective_audit_status,
    prospective_close_plan,
    prospective_idle_cleanup_plan,
    prospective_runtime_retirement_plan,
    prospective_score_plan,
    prospective_supersession_plan,
    recall_evidence_target,
    recording_discovery_plan,
    review_progress,
    _update_review_bookmarks,
    run_positive_review_player,
    score_events,
    score_live,
)


def test_audit_schedule_projection_finds_first_monday_v3_deadline() -> None:
    projection = audit_schedule_projection(
        observed_at_utc="2026-09-11T21:50:20.605+00:00",
        next_deadline_seconds=49.916,
        interval_seconds=301.0,
        duration_seconds=300.0,
        jitter_seconds=0.0,
        local_utc_offset_minutes=420,
        iso_weekdays=(1, 2, 3, 4, 5),
        local_time_windows=("08:00-11:00", "14:00-17:00"),
    )

    assert projection["skipped_out_of_scope_deadline_count"] == 612
    assert projection["state"] == "scheduled"
    assert projection["projected_start_local"] == "2026-09-14T08:01:22.521000+07:00"
    assert projection["projected_end_local"] == "2026-09-14T08:06:22.521000+07:00"
    assert projection["exact_under_current_phase"] is True
    assert projection["candidate_output_consulted"] is False
    assert projection["changes_frozen_schedule"] is False


def test_audit_schedule_projection_refuses_nonzero_jitter() -> None:
    with pytest.raises(ValueError, match="requires zero jitter"):
        audit_schedule_projection(
            observed_at_utc="2026-09-11T21:50:20.605+00:00",
            next_deadline_seconds=49.916,
            interval_seconds=301.0,
            duration_seconds=300.0,
            jitter_seconds=1.0,
            local_utc_offset_minutes=420,
            iso_weekdays=(1, 2, 3, 4, 5),
            local_time_windows=("08:00-11:00", "14:00-17:00"),
        )


def test_acceptance_error_budget_makes_small_cohort_zero_error_requirement_explicit() -> None:
    acceptance = {
        "minimum_truth_crossings": 16,
        "minimum_recall": 0.8,
        "minimum_recall_wilson_lower95": 0.8,
        "minimum_precision": 0.98,
        "maximum_wrong_person_events": 0,
        "maximum_wrong_direction_events": 0,
        "maximum_unclassified_events": 0,
    }

    at_target = acceptance_error_budget(16, acceptance)
    assert at_target["required_true_positive_for_recall_gates"] == 16
    assert at_target["maximum_false_negative"] == 0
    assert at_target["best_case_maximum_false_positive"] == 0
    assert at_target["zero_error_result_required"] is True
    assert at_target["candidate_output_consulted"] is False
    assert at_target["changes_frozen_stopping_rule"] is False

    one_miss_tolerable = acceptance_error_budget(25, acceptance)
    assert one_miss_tolerable["required_true_positive_for_recall_gates"] == 24
    assert one_miss_tolerable["maximum_false_negative"] == 1
    assert one_miss_tolerable["zero_error_result_required"] is False

    one_false_positive_tolerable = acceptance_error_budget(49, acceptance)
    assert one_false_positive_tolerable["best_case_maximum_false_positive"] == 1

    below_denominator = acceptance_error_budget(15, acceptance)
    assert below_denominator["denominator_gate_met"] is False
    assert below_denominator["maximum_false_negative"] is None
    assert below_denominator["best_case_maximum_false_positive"] is None
    assert below_denominator["zero_error_result_required"] is False


def _write_opportunity_snapshot(path: Path, *, rows: list[dict], counters: dict[str, int]) -> None:
    state = {
        "boot_id": "boot-a",
        "next_monotonic_seconds": 999.0,
        "reset_count": 0,
        **counters,
    }
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "record_type": "validation_audit_opportunity_boundary",
                "collector": {
                    "pid": 42,
                    "mode": "background",
                    "require_passage_input_usable": True,
                    "schedule_persisted": True,
                    **state,
                },
                "persisted_schedule": state,
                "ledger": {
                    "present": bool(rows),
                    "bytes": 1 if rows else 0,
                    "sha256": "a" * 64,
                    "row_count": len(rows),
                    "rows": rows,
                },
            }
        ),
        encoding="utf-8",
    )


def _opportunity_row(opportunity_id: str, disposition: str, *, usable: bool | None, session_id: str | None = None) -> dict:
    row = {
        "schema_version": 1,
        "opportunity_id": opportunity_id,
        "observed_at_utc": "2026-09-10T23:00:00+00:00",
        "boot_id": "boot-a",
        "scheduled_monotonic_seconds": 100.0 + len(opportunity_id),
        "lateness_seconds": 0.1,
        "disposition": disposition,
        "input": {
            "camera": "A",
            "signal_gate_enabled": True if usable is not None else None,
            "usable": usable,
            "luma": 50.0 if usable is not None else None,
            "contrast": 20.0 if usable is not None else None,
        },
        "runtime_binding": {
            "mode": "v32_personvit",
            "candidate_id": "candidate-v32",
            "profile_sha256": "b" * 64,
        },
    }
    if session_id is not None:
        row["session_id"] = session_id
    return row


def test_audit_opportunity_status_verifies_two_denominators_and_lifecycle(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot.json"
    policy = tmp_path / "policy.json"
    eligible = _opportunity_row("boot-a:101", "recording_eligible", usable=True)
    started = dict(eligible, disposition="recording_started", session_id="20260911_060000_abcd")
    unavailable = _opportunity_row("boot-a:102", "input_unavailable", usable=False)
    recorder_down = _opportunity_row("boot-a:103", "recorder_unavailable", usable=None)
    rows = [eligible, started, unavailable, recorder_down]
    _write_opportunity_snapshot(
        snapshot,
        rows=rows,
        counters={
            "opportunity_count": 3,
            "input_usable_count": 1,
            "input_unavailable_count": 1,
            "input_unknown_count": 0,
            "operational_missed_count": 1,
            "missed_count": 1,
        },
    )
    policy.write_text(
        json.dumps(
            {
                "runtime_contract": {
                    "expected_binding": {
                        "mode": "v32_personvit",
                        "candidate_id": "candidate-v32",
                        "profile_sha256": "b" * 64,
                    }
                },
                "opportunity_boundary": {
                    "opportunity_count": 0,
                    "input_usable_count": 0,
                    "input_unavailable_count": 0,
                    "input_unknown_count": 0,
                    "operational_missed_count": 0,
                    "missed_count": 0,
                    "ledger_row_count": 0,
                },
            }
        ),
        encoding="utf-8",
    )

    result = audit_opportunity_status(snapshot, policy_path=policy)

    assert result["valid"] is True
    assert result["errors"] == []
    assert result["summary"]["scheduled_opportunity_count"] == 3
    assert result["summary"]["input_usable_count"] == 1
    assert result["summary"]["input_unavailable_count"] == 1
    assert result["summary"]["pre_signal_operational_missed_count"] == 1
    assert result["summary"]["recording_started_count"] == 1
    assert result["summary"]["opportunity_population_scope"] == "all_clock"
    assert result["summary"]["decision_capable_fraction"] == pytest.approx(1 / 3, abs=1e-6)
    assert result["summary"]["decision_capable_fraction_all_clock"] == pytest.approx(1 / 3, abs=1e-6)
    assert result["summary"]["decision_capable_fraction_in_scope"] is None
    assert result["started_session_ids"] == ["20260911_060000_abcd"]


def test_audit_opportunity_status_labels_predeclared_clock_scope(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot.json"
    policy = tmp_path / "policy.json"
    eligible = _opportunity_row("boot-a:101", "recording_eligible", usable=True)
    started = dict(eligible, disposition="recording_started", session_id="20260911_080000_abcd")
    _write_opportunity_snapshot(
        snapshot,
        rows=[eligible, started],
        counters={
            "opportunity_count": 1,
            "input_usable_count": 1,
            "input_unavailable_count": 0,
            "input_unknown_count": 0,
            "operational_missed_count": 0,
            "missed_count": 0,
        },
    )
    policy.write_text(
        json.dumps(
            {
                "runtime_contract": {
                    "expected_binding": {
                        "mode": "v32_personvit",
                        "candidate_id": "candidate-v32",
                        "profile_sha256": "b" * 64,
                    }
                },
                "opportunity_boundary": {
                    "opportunity_count": 0,
                    "input_usable_count": 0,
                    "input_unavailable_count": 0,
                    "input_unknown_count": 0,
                    "operational_missed_count": 0,
                    "missed_count": 0,
                    "ledger_row_count": 0,
                },
                "population_scope": {"type": "predeclared_local_clock_stratum"},
            }
        ),
        encoding="utf-8",
    )

    result = audit_opportunity_status(snapshot, policy_path=policy)

    assert result["valid"] is True
    assert "in-scope audit opportunity denominator" in result["purpose"]
    assert result["summary"]["opportunity_population_scope"] == "predeclared_local_clock_stratum"
    assert result["summary"]["decision_capable_fraction"] == 1.0
    assert result["summary"]["decision_capable_fraction_all_clock"] is None
    assert result["summary"]["decision_capable_fraction_in_scope"] == 1.0


def test_audit_opportunity_status_exposes_durable_ledger_gap(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot.json"
    _write_opportunity_snapshot(
        snapshot,
        rows=[],
        counters={
            "opportunity_count": 1,
            "input_usable_count": 0,
            "input_unavailable_count": 0,
            "input_unknown_count": 0,
            "operational_missed_count": 1,
            "missed_count": 1,
        },
    )

    result = audit_opportunity_status(snapshot)

    assert result["valid"] is True
    assert result["summary"]["ledger_gap_count"] == 1
    assert result["summary"]["operational_missed_count"] == 1


def test_audit_opportunity_status_rejects_dangling_eligible_and_runtime_drift(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot.json"
    policy = tmp_path / "policy.json"
    eligible = _opportunity_row("boot-a:101", "recording_eligible", usable=True)
    _write_opportunity_snapshot(
        snapshot,
        rows=[eligible],
        counters={
            "opportunity_count": 1,
            "input_usable_count": 1,
            "input_unavailable_count": 0,
            "input_unknown_count": 0,
            "operational_missed_count": 0,
            "missed_count": 0,
        },
    )
    policy.write_text(
        json.dumps(
            {
                "runtime_contract": {
                    "expected_binding": {
                        "mode": "v32_personvit",
                        "candidate_id": "different-candidate",
                        "profile_sha256": "b" * 64,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    result = audit_opportunity_status(snapshot, policy_path=policy)

    assert result["valid"] is False
    assert any("different-candidate" in error for error in result["errors"])
    assert any("no recording start outcome" in error for error in result["errors"])


def test_doorway_motion_candidates_pair_sides_and_never_claim_absence() -> None:
    trace = []
    for step in range(151):
        t = step * 0.2
        a = 0.01
        b = 0.01
        # B then A: entry-like transition around 10 s.
        if abs(t - 9.4) < 0.11:
            b = 0.75
        if abs(t - 10.2) < 0.11:
            a = 0.70
        # A then B: exit-like transition around 20 s.
        if abs(t - 19.6) < 0.11:
            a = 0.80
        if abs(t - 20.4) < 0.11:
            b = 0.78
        # Strong one-camera motion must not become a crossing candidate.
        if abs(t - 26.0) < 0.11:
            a = 0.90
        trace.append((t, a, b))

    result = harness._doorway_motion_candidates(trace)

    assert [row["direction_hint"] for row in result["candidates"]] == ["entry", "exit"]
    assert result["candidates"][0]["window_seconds"][0] < 9.4
    assert result["candidates"][0]["window_seconds"][1] > 10.2
    assert any(row["side"] == "A" and abs(row["time_seconds"] - 26.0) < 0.3 for row in result["single_side_attention"])
    # The helper is a locator only. Empty output is never interpreted here as
    # absence truth; that invariant lives in build_positive_mine's payload.
    empty = harness._doorway_motion_candidates([(0.0, 0.0, 0.0), (0.2, 0.0, 0.0)])
    assert empty["candidates"] == []


def test_opposite_motion_near_attention_rejects_one_camera_passerby() -> None:
    trace = [
        (9.0, 0.01, 0.01),
        (9.8, 0.02, 0.55),
        (10.0, 0.03, 0.80),
        (10.2, 0.06, 0.40),
        (11.0, 0.01, 0.01),
        (20.0, 0.01, 0.62),
        (20.2, 0.01, 0.85),
        (20.4, 0.01, 0.30),
    ]

    passage_like = harness._opposite_motion_near_attention(
        trace,
        side="B",
        time_seconds=10.0,
        radius_seconds=1.0,
    )
    passerby = harness._opposite_motion_near_attention(
        trace,
        side="B",
        time_seconds=20.2,
        radius_seconds=1.0,
    )

    assert passage_like == {"side": "A", "strength": 0.06, "time_seconds": 10.2}
    assert float(passage_like["strength"]) >= 0.04
    assert passerby == {"side": "A", "strength": 0.01, "time_seconds": 20.0}
    assert float(passerby["strength"]) < 0.04
    with pytest.raises(ValueError, match="attention side"):
        harness._opposite_motion_near_attention(
            trace,
            side="C",
            time_seconds=10.0,
            radius_seconds=1.0,
        )


def test_bilateral_pose_fallback_requires_people_on_both_cameras() -> None:
    attention = {
        "side": "B",
        "time_seconds": 20.2,
        "strength": 0.85,
        "opposite_motion_side": "A",
        "opposite_motion_strength": 0.01,
        "opposite_motion_seconds": 20.0,
    }

    assert harness._bilateral_pose_fallback_candidate(
        attention,
        attention_pose_confidence=0.91,
        attention_pose_seconds=20.2,
        opposite_pose_confidence=0.0,
        opposite_pose_seconds=None,
        pose_review_confidence=0.15,
        pair_lag_seconds=3.0,
    ) is None

    promoted = harness._bilateral_pose_fallback_candidate(
        attention,
        attention_pose_confidence=0.91,
        attention_pose_seconds=20.2,
        opposite_pose_confidence=0.62,
        opposite_pose_seconds=21.4,
        pose_review_confidence=0.15,
        pair_lag_seconds=3.0,
    )

    assert promoted is not None
    assert promoted["candidate_type"] == "bilateral_pose_on_single_side_motion"
    assert promoted["direction_hint"] == "unknown"
    assert promoted["window_seconds"] == [17.2, 23.2]
    assert promoted["attention_pose_person_confidence"] == 0.91
    assert promoted["opposite_pose_person_confidence"] == 0.62
    # Weak opposite-side motion remains useful ranking metadata but no longer
    # blocks a real two-camera pose transition.
    assert promoted["opposite_motion_strength"] == 0.01


def test_bilateral_pose_transition_scan_finds_transfer_without_motion_and_censors_edges() -> None:
    transfer = harness._bilateral_pose_transition_candidates(
        [(69.5, 0.66), (70.0, 0.72), (70.5, 0.61), (71.0, 0.55), (71.5, 0.48)],
        [(74.5, 0.58), (75.0, 0.71), (75.5, 0.63)],
        minimum_confidence=0.15,
        sample_rate_hz=2.0,
        pair_lag_seconds=3.0,
        clip_duration_seconds=300.0,
    )

    assert len(transfer["candidates"]) == 1
    candidate = transfer["candidates"][0]
    assert candidate["candidate_type"] == "bilateral_pose_transition_scan"
    assert candidate["direction_hint"] == "unknown"
    assert candidate["center_seconds"] == 73.0
    assert candidate["window_seconds"] == [70.0, 76.0]
    assert candidate["transition_gap_seconds"] == 3.0

    # A person remaining visible on A while a different person appears on B is
    # concurrent presence, not a camera-to-camera transition.
    concurrent = harness._bilateral_pose_transition_candidates(
        [(seconds, 0.8) for seconds in (20.0, 20.5, 21.0, 21.5, 22.0, 22.5, 23.0, 23.5, 24.0, 24.5, 25.0, 25.5, 26.0, 26.5, 27.0, 27.5, 28.0, 28.5, 29.0, 29.5, 30.0)],
        [(25.0, 0.7), (25.5, 0.7), (26.0, 0.7)],
        minimum_confidence=0.15,
        sample_rate_hz=2.0,
        pair_lag_seconds=3.0,
        clip_duration_seconds=300.0,
    )
    assert concurrent["candidates"] == []

    # The installed negative audit produced exactly this kind of 297 s edge
    # coincidence. It cannot support a complete +/-3 s visual review window.
    edge = harness._bilateral_pose_transition_candidates(
        [(296.0, 0.4), (296.5, 0.5), (297.0, 0.59)],
        [(297.0, 0.70)],
        minimum_confidence=0.15,
        sample_rate_hz=2.0,
        pair_lag_seconds=3.0,
        clip_duration_seconds=300.0,
    )
    assert edge["candidates"] == []


def test_review_assist_bucket_prioritizes_disagreement_and_uncertainty() -> None:
    thresholds = {
        "detector_confidence": 0.03,
        "person_review_confidence": 0.15,
        "motion_review_threshold": 0.04,
        "motion_disagreement_threshold": 0.08,
    }

    assert _review_assist_bucket(max_person_confidence=0.0, max_motion_score=0.01, **thresholds) == "quiet"
    assert _review_assist_bucket(max_person_confidence=0.08, max_motion_score=0.01, **thresholds) == "quiet"
    assert _review_assist_bucket(max_person_confidence=0.08, max_motion_score=0.025, **thresholds) == "uncertain"
    assert _review_assist_bucket(max_person_confidence=0.5, max_motion_score=0.01, **thresholds) == "quiet"
    assert (
        _review_assist_bucket(
            max_person_confidence=0.5,
            max_motion_score=0.01,
            max_person_box_change=0.12,
            **thresholds,
        )
        == "review"
    )
    assert (
        _review_assist_bucket(
            max_person_confidence=0.5,
            max_motion_score=0.01,
            presence_transition_count=1,
            **thresholds,
        )
        == "review"
    )
    assert _review_assist_bucket(max_person_confidence=0.0, max_motion_score=0.05, **thresholds) == "review"
    assert _review_assist_bucket(max_person_confidence=0.0, max_motion_score=0.12, **thresholds) == "disagreement"


def test_review_assist_accepts_compact_exact_source_units(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selection = tmp_path / "selection.json"
    selection.write_text("{}", encoding="utf-8")
    review_index = tmp_path / "index.json"
    review_index.write_text(
        json.dumps(
            {
                "evidence_representation": "frozen_exact_source_media_v1",
                "segments": [
                    {
                        "segment_id": "R0001",
                        "session_id": "session",
                        "review_units": [
                            {"first_frame": 0, "last_frame": 3, "frames": 4},
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"fake-model")
    output_path = tmp_path / "assist.json"
    media_root = tmp_path / "media"
    (media_root / "session").mkdir(parents=True)

    monkeypatch.setattr(
        harness,
        "_verify_exhaustive_review_evidence",
        lambda *args, **kwargs: {
            "reviewed_segment_count": 1,
            "verified_page_count": 0,
            "verified_review_unit_count": 1,
            "verified_frame_count": 4,
        },
    )

    class FakeCapture:
        def __init__(self, path: str) -> None:
            self.position = 0
            self.frames = [np.full((32, 32, 3), value, dtype=np.uint8) for value in (20, 21, 22, 23)]

        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == harness.cv2.CAP_PROP_FPS:
                return 15.0
            if prop == harness.cv2.CAP_PROP_FRAME_COUNT:
                return float(len(self.frames))
            return 0.0

        def set(self, prop: int, value: float) -> bool:
            if prop == harness.cv2.CAP_PROP_POS_FRAMES:
                self.position = int(value)
            return True

        def read(self) -> tuple[bool, np.ndarray | None]:
            if self.position >= len(self.frames):
                return False, None
            frame = self.frames[self.position]
            self.position += 1
            return True, frame.copy()

        def release(self) -> None:
            pass

    class FakeYOLO:
        def __init__(self, path: str) -> None:
            assert Path(path) == model_path.resolve()

        def predict(self, frames: list[np.ndarray], **kwargs: object) -> list[SimpleNamespace]:
            assert len(frames) == 2
            return [SimpleNamespace(boxes=None), SimpleNamespace(boxes=None)]

    monkeypatch.setattr(harness.cv2, "VideoCapture", FakeCapture)
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=FakeYOLO))

    result = harness.build_review_assist(
        selection,
        review_index,
        media_root,
        output_path,
        model_path=model_path,
        detector_stride=2,
    )

    assert result["summary"]["review_unit_count"] == 1
    assert result["verified_exhaustive_review"]["verified_page_count"] == 0
    assert result["verified_exhaustive_review"]["verified_review_unit_count"] == 1
    assert result["pages"][0]["representation"] == "exact_source"
    assert result["pages"][0]["path"] is None
    assert result["recommended_review_unit_order"] == ["R0001:page_001"]
    assert result["agent_review_blocks"][0]["review_unit_ids"] == ["R0001:page_001"]


def test_motion_activity_score_responds_to_local_change() -> None:
    import numpy as np

    previous = np.zeros((90, 160), dtype=np.uint8)
    quiet = previous.copy()
    changed = previous.copy()
    changed[20:70, 60:100] = 255

    assert _motion_activity_score(None, quiet) == 0.0
    assert _motion_activity_score(previous, quiet) == 0.0
    assert _motion_activity_score(previous, changed) > 0.1


def test_positive_scout_can_scan_preserved_unselected_without_spending_selection_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    media = tmp_path / "media"
    session_id = "20260911_170000_deadbeef"
    (media / session_id).mkdir(parents=True)
    preservation = frozen / "preservation.json"
    preservation.write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "queue_role": "preservation_only",
                    "preservation_only": True,
                },
                "selected_media": [{"session_id": session_id, "files": {}}],
                "shards": {"high_cadence_enrichment": {"sessions": [{"session_id": session_id}]}},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        harness,
        "audit_status",
        lambda frozen_dir: {"review_backlog_sessions": [{"session_id": session_id}]},
    )
    monkeypatch.setattr(
        harness,
        "verify_truth_media",
        lambda selection, media_root: {"passed": True, "mismatches": []},
    )

    class FakeCapture:
        def __init__(self, path: str) -> None:
            self.frames = [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(4)]
            self.position = 0

        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == harness.cv2.CAP_PROP_FPS:
                return 15.0
            if prop == harness.cv2.CAP_PROP_FRAME_COUNT:
                return float(len(self.frames))
            return 0.0

        def read(self):
            if self.position >= len(self.frames):
                return False, None
            frame = self.frames[self.position]
            self.position += 1
            return True, frame.copy()

        def release(self) -> None:
            return None

    monkeypatch.setattr(harness.cv2, "VideoCapture", FakeCapture)

    result = harness.build_positive_mine(
        preservation,
        media,
        tmp_path / "scout",
        session_ids=[session_id],
        allow_preservation_scout=True,
    )

    assert result["source_artifact_role"] == "preservation_only"
    assert result["changes_prospective_selection_state"] is False
    assert result["candidate_output_opened"] is False
    assert result["authoritative_for_crossing_absence"] is False
    assert result["summary"] == {"session_count": 1, "candidate_window_count": 0}


def test_positive_scout_reuses_cached_superset_when_preservation_backlog_shrinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    media = tmp_path / "media"
    first = "20260911_170000_deadbeef"
    second = "20260911_170501_cafebabe"
    for session_id in (first, second):
        (media / session_id).mkdir(parents=True)
    preservation = frozen / "preservation.json"
    preservation.write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "queue_role": "preservation_only",
                    "preservation_only": True,
                },
                "selected_media": [
                    {"session_id": first, "files": {}},
                    {"session_id": second, "files": {}},
                ],
            }
        ),
        encoding="utf-8",
    )
    backlog = [first, second]
    monkeypatch.setattr(
        harness,
        "audit_status",
        lambda frozen_dir: {
            "review_backlog_sessions": [{"session_id": session_id} for session_id in backlog]
        },
    )
    monkeypatch.setattr(
        harness,
        "verify_truth_media",
        lambda selection, media_root: {"passed": True, "mismatches": []},
    )

    opened: list[str] = []

    class FakeCapture:
        def __init__(self, path: str) -> None:
            opened.append(path)
            self.frames = [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(4)]
            self.position = 0

        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == harness.cv2.CAP_PROP_FPS:
                return 15.0
            if prop == harness.cv2.CAP_PROP_FRAME_COUNT:
                return float(len(self.frames))
            return 0.0

        def read(self):
            if self.position >= len(self.frames):
                return False, None
            frame = self.frames[self.position]
            self.position += 1
            return True, frame.copy()

        def release(self) -> None:
            return None

    monkeypatch.setattr(harness.cv2, "VideoCapture", FakeCapture)
    output_dir = tmp_path / "scout"
    initial = harness.build_positive_mine(
        preservation,
        media,
        output_dir,
        session_ids=[first, second],
        allow_preservation_scout=True,
    )
    opened_after_initial = len(opened)
    assert initial["reused"] is False
    assert initial["summary"] == {"session_count": 2, "candidate_window_count": 0}

    backlog[:] = [second]
    reused = harness.build_positive_mine(
        preservation,
        media,
        output_dir,
        session_ids=[second],
        allow_preservation_scout=True,
    )

    assert reused["reused"] is True
    assert reused["cache_session_count"] == 2
    assert reused["summary"] == {"session_count": 1, "candidate_window_count": 0}
    assert [row["session_id"] for row in reused["sessions"]] == [second]
    assert len(opened) == opened_after_initial


def test_positive_scout_refuses_preservation_session_that_is_no_longer_unselected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    session_id = "20260911_170000_deadbeef"
    preservation = frozen / "preservation.json"
    preservation.write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "queue_role": "preservation_only",
                    "preservation_only": True,
                },
                "selected_media": [{"session_id": session_id, "files": {}}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(harness, "audit_status", lambda frozen_dir: {"review_backlog_sessions": []})

    with pytest.raises(RuntimeError, match="still globally preserved-unselected"):
        harness.build_positive_mine(
            preservation,
            tmp_path / "media",
            tmp_path / "scout",
            session_ids=[session_id],
            allow_preservation_scout=True,
        )


def test_review_pair_tile_has_explicit_camera_seam_and_labels() -> None:
    frame_a = np.zeros((90, 160, 3), dtype=np.uint8)
    frame_b = np.zeros((90, 160, 3), dtype=np.uint8)

    tile = harness._render_review_pair_tile(
        frame_a,
        frame_b,
        header_lines=["R0001 f=1 t=0.100s"],
    )

    assert tile.shape == (204, 640, 3)
    assert np.all(tile[60:180, 319:322] == 255)
    # Labels are painted onto both camera halves rather than living only in a
    # shared header, so a person touching the seam cannot be assigned by guess.
    assert int(tile[28:47, 5:96].sum()) > 0
    assert int(tile[28:47, 325:416].sum()) > 0


def test_positive_mine_review_sheet_clamps_navigation_past_clip_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = "20260914_094643_838290eb"
    media = tmp_path / "media" / session_id
    media.mkdir(parents=True)
    output = tmp_path / "review.jpg"

    class FakeCapture:
        def __init__(self, path: str) -> None:
            self.frames = [
                np.full((32, 32, 3), index, dtype=np.uint8)
                for index in range(4)
            ]
            self.position = 0

        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == harness.cv2.CAP_PROP_FPS:
                return 2.0
            if prop == harness.cv2.CAP_PROP_FRAME_COUNT:
                return float(len(self.frames))
            return 0.0

        def set(self, prop: int, value: float) -> bool:
            assert prop == harness.cv2.CAP_PROP_POS_FRAMES
            self.position = int(value)
            return True

        def read(self):
            if self.position >= len(self.frames):
                return False, None
            frame = self.frames[self.position]
            self.position += 1
            return True, frame.copy()

        def release(self) -> None:
            return None

    monkeypatch.setattr(harness.cv2, "VideoCapture", FakeCapture)

    harness._render_positive_mine_sheet(
        tmp_path / "media",
        session_id,
        {
            "candidate_id": "C001",
            "window_seconds": [1.0, 3.0],
            "direction_hint": "entry",
        },
        output,
        sample_count=3,
        columns=3,
    )

    assert output.is_file()
    rendered = harness.cv2.imread(str(output))
    assert rendered is not None
    assert rendered.shape == (204, 1920, 3)


def test_positive_mine_recovers_only_harness_marked_incomplete_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    media = tmp_path / "media"
    session_id = "20260911_170000_deadbeef"
    (media / session_id).mkdir(parents=True)
    preservation = frozen / "preservation.json"
    preservation.write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "queue_role": "preservation_only",
                    "preservation_only": True,
                },
                "selected_media": [{"session_id": session_id, "files": {}}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        harness,
        "audit_status",
        lambda frozen_dir: {"review_backlog_sessions": [{"session_id": session_id}]},
    )
    monkeypatch.setattr(
        harness,
        "verify_truth_media",
        lambda selection, media_root: {"passed": True, "mismatches": []},
    )

    class FakeCapture:
        def __init__(self, path: str) -> None:
            self.frames = [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(4)]
            self.position = 0

        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == harness.cv2.CAP_PROP_FPS:
                return 15.0
            if prop == harness.cv2.CAP_PROP_FRAME_COUNT:
                return float(len(self.frames))
            return 0.0

        def read(self):
            if self.position >= len(self.frames):
                return False, None
            frame = self.frames[self.position]
            self.position += 1
            return True, frame.copy()

        def release(self) -> None:
            return None

    monkeypatch.setattr(harness.cv2, "VideoCapture", FakeCapture)

    output_dir = tmp_path / "scout"
    output_dir.mkdir()
    (output_dir / ".positive_mine_incomplete").write_text("interrupted\n", encoding="utf-8")
    stale = output_dir / session_id / "C001.jpg"
    stale.parent.mkdir()
    stale.write_bytes(b"partial")

    result = harness.build_positive_mine(
        preservation,
        media,
        output_dir,
        session_ids=[session_id],
        allow_preservation_scout=True,
    )

    assert result["reused"] is False
    assert result["summary"] == {"session_count": 1, "candidate_window_count": 0}
    assert (output_dir / "index.json").is_file()
    assert not (output_dir / ".positive_mine_incomplete").exists()
    assert not stale.exists()


def test_playback_companion_requires_every_frame_review(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="restricted to every-frame review packets"):
        build_exhaustive_review(
            tmp_path / "selection.json",
            tmp_path / "media",
            tmp_path / "review",
            segment_ids=(),
            every_frame=False,
            interval_seconds=0.25,
            tiles_per_page=10,
            columns=5,
            playback_companion=True,
        )


def test_review_progress_is_sha_bound_resumable_and_non_authoritative(tmp_path: Path) -> None:
    review_index = tmp_path / "index.json"
    review_index.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "segment_id": "R0001",
                        "pages": [
                            {"first_frame": 0, "last_frame": 99, "sha256": "a" * 64, "path": "page_001.jpg", "first_clip_time_seconds": 0.0, "last_clip_time_seconds": 6.6},
                            {"first_frame": 100, "last_frame": 199, "sha256": "b" * 64, "path": "page_002.jpg", "first_clip_time_seconds": 6.7, "last_clip_time_seconds": 13.3},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    progress_path = tmp_path / "progress.json"

    first = review_progress(review_index, progress_path, ["R0001:page_001"])
    assert first["authoritative_for_truth"] is False
    assert first["changed"] is True
    assert first["reviewed_page_count"] == 1
    assert first["pending_page_ids"] == ["R0001:page_002"]
    assert first["next_review_unit"]["path"] == "page_002.jpg"
    assert first["next_review_unit"]["first_clip_time_seconds"] == 6.7
    assert "validate video zoom" in first["reviewer_guidance"]

    resumed = review_progress(review_index, progress_path, ["R0001:page_002"])
    assert resumed["changed"] is True
    assert resumed["complete"] is True
    assert resumed["reviewed_page_count"] == 2
    assert resumed["next_review_unit"] is None

    unchanged = review_progress(review_index, progress_path)
    assert unchanged["changed"] is False
    assert unchanged["reviewed_page_count"] == 2

    review_index.write_text('{"segments": []}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="no pages|no exhaustive review units|different review index SHA"):
        review_progress(review_index, progress_path)


def test_review_progress_supports_compact_exact_source_units(tmp_path: Path) -> None:
    review_index = tmp_path / "index.json"
    review_index.write_text(
        json.dumps(
            {
                "evidence_representation": "frozen_exact_source_media_v1",
                "segments": [
                    {
                        "segment_id": "R0001",
                        "review_units": [
                            {"first_frame": 0, "last_frame": 29, "frames": 30},
                            {"first_frame": 30, "last_frame": 44, "frames": 15},
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    progress_path = tmp_path / "progress.json"

    first = review_progress(review_index, progress_path, ["R0001:page_001"])
    assert first["review_unit_count"] == 2
    assert first["reviewed_review_unit_count"] == 1
    assert first["pending_review_unit_ids"] == ["R0001:page_002"]
    assert first["pages"][0]["representation"] == "exact_source"

    resumed = review_progress(review_index, progress_path, mark_segments=["R0001"])
    assert resumed["complete"] is True
    assert resumed["reviewed_review_unit_count"] == 2


def test_review_progress_separates_display_from_visual_review_and_migrates_v1(tmp_path: Path) -> None:
    review_index = tmp_path / "index.json"
    review_index.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "segment_id": "R0001",
                        "pages": [
                            {"first_frame": 0, "last_frame": 29, "sha256": "a" * 64, "path": "page_001.jpg"},
                            {"first_frame": 30, "last_frame": 59, "sha256": "b" * 64, "path": "page_002.jpg"},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    progress_path = tmp_path / "progress.json"
    index_sha = harness._sha256_text(review_index)
    progress_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "review_index_sha256": index_sha,
                "reviewed_page_ids": ["R0001:page_001", "R0001:page_002"],
            }
        ),
        encoding="utf-8",
    )

    migrated = review_progress(review_index, progress_path)

    assert migrated["schema_version"] == 2
    assert migrated["display_complete"] is True
    assert migrated["displayed_page_count"] == 2
    assert migrated["visual_review_complete"] is False
    assert migrated["reviewed_page_count"] == 0
    assert migrated["next_review_unit"]["page_id"] == "R0001:page_001"

    first = review_progress(review_index, progress_path, ["R0001:page_001"])
    assert first["reviewed_page_count"] == 1
    assert first["displayed_page_count"] == 2
    assert first["visual_review_complete"] is False

    done = review_progress(review_index, progress_path, ["R0001:page_002"])
    assert done["visual_review_complete"] is True
    assert done["complete"] is True


def test_review_progress_can_checkpoint_a_whole_reviewed_segment(tmp_path: Path) -> None:
    review_index = tmp_path / "index.json"
    review_index.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "segment_id": "R0001",
                        "pages": [
                            {"first_frame": 0, "last_frame": 99, "sha256": "a" * 64},
                            {"first_frame": 100, "last_frame": 199, "sha256": "b" * 64},
                        ],
                    },
                    {
                        "segment_id": "R0002",
                        "pages": [
                            {"first_frame": 0, "last_frame": 99, "sha256": "c" * 64},
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    progress_path = tmp_path / "progress.json"

    result = review_progress(review_index, progress_path, mark_segments=["R0001"])

    assert result["authoritative_for_truth"] is False
    assert result["reviewed_page_count"] == 2
    assert result["pending_page_ids"] == ["R0002:page_001"]
    with pytest.raises(RuntimeError, match="unknown review segment ids"):
        review_progress(review_index, progress_path, mark_segments=["R9999"])


def test_review_player_plan_resumes_at_first_pending_exact_frame(tmp_path: Path) -> None:
    review_index = tmp_path / "index.json"
    review_index.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "segment_id": "R0001",
                        "session_id": "20260918_101035_6e12a401",
                        "saved_fps": 15.0,
                        "pages": [
                            {"first_frame": 0, "last_frame": 29, "sha256": "a" * 64},
                            {"first_frame": 30, "last_frame": 59, "sha256": "b" * 64},
                            {"first_frame": 60, "last_frame": 89, "sha256": "c" * 64},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    progress_path = tmp_path / "progress.json"
    review_progress(review_index, progress_path, ["R0001:page_001"])

    plan = build_review_player_plan(review_index, progress_path)

    assert plan["authoritative_for_truth"] is False
    assert plan["session_id"] == "20260918_101035_6e12a401"
    assert plan["saved_fps"] == 15.0
    assert plan["reviewed_page_count"] == 1
    assert plan["pending_page_count"] == 2
    assert plan["start_page_id"] == "R0001:page_002"
    assert plan["start_frame"] == 30
    assert plan["end_frame_inclusive"] == 89
    assert plan["total_source_frame_count"] == 90
    assert plan["remaining_source_frame_count"] == 60
    assert plan["total_playback_seconds"] == 6.0
    assert plan["remaining_playback_seconds"] == 4.0
    assert plan["complete"] is False

    review_progress(review_index, progress_path, ["R0001:page_002", "R0001:page_003"])
    complete = build_review_player_plan(review_index, progress_path)
    assert complete["complete"] is True
    assert complete["start_frame"] is None
    assert complete["pending_page_count"] == 0
    assert complete["remaining_playback_seconds"] == 0.0


def test_review_player_plan_requires_segment_for_multi_segment_packet(tmp_path: Path) -> None:
    review_index = tmp_path / "index.json"
    review_index.write_text(
        json.dumps(
            {
                "segments": [
                    {"segment_id": "R0001", "session_id": "s1", "saved_fps": 15.0, "pages": [{"first_frame": 0, "last_frame": 29, "sha256": "a" * 64}]},
                    {"segment_id": "R0002", "session_id": "s2", "saved_fps": 15.0, "pages": [{"first_frame": 0, "last_frame": 29, "sha256": "b" * 64}]},
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="requires --segment-id"):
        build_review_player_plan(review_index, tmp_path / "progress.json")


def test_positive_review_player_plan_binds_selection_and_keeps_navigation_clock_explicit(
    tmp_path: Path,
) -> None:
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"schema_version": 3}), encoding="utf-8")
    selection_sha = harness._sha256_text(selection)
    positive_index = tmp_path / "positive.json"
    positive_index.write_text(
        json.dumps(
            {
                "selection": {"path": str(selection), "sha256": selection_sha},
                "candidate_output_opened": False,
                "authoritative_for_crossing_absence": False,
                "changes_prospective_selection_state": False,
                "positive_crossing_may_be_labeled_from_visible_media": True,
                "sessions": [
                    {
                        "session_id": "20260918_155835_a7f87033",
                        "saved_fps": 15.0,
                        "candidates": [
                            {
                                "candidate_id": "C001",
                                "candidate_type": "paired_motion",
                                "direction_hint": "exit",
                                "window_seconds": [16.4, 22.2],
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    plan = build_positive_review_player_plan(
        selection,
        positive_index,
        session_id="20260918_155835_a7f87033",
    )

    assert plan["authoritative_for_truth"] is False
    assert plan["authoritative_for_crossing_absence"] is False
    assert plan["candidate_output_opened"] is False
    assert plan["candidate_window_count"] == 1
    assert plan["windows"][0]["candidate_id"] == "C001"
    assert plan["windows"][0]["navigation_window_seconds"] == [16.4, 22.2]
    assert plan["windows"][0]["first_frame"] == 246
    assert plan["windows"][0]["last_frame_inclusive"] == 333
    assert "timing.jsonl" in plan["clock_rule"]


def test_positive_review_marks_build_exact_crossing_and_refuse_cross_candidate_close() -> None:
    state = {
        "authoritative_for_truth": False,
        "candidate_output_opened": False,
        "crossings": [],
        "open_crossing": None,
    }
    state = _positive_review_mark_action(
        state,
        action="exit",
        source_seconds=10.2,
        frame_index=153,
        candidate_id="C001",
    )
    refused = _positive_review_mark_action(
        state,
        action="exit",
        source_seconds=11.0,
        frame_index=165,
        candidate_id="C002",
    )
    assert refused["last_action"] == "ignored_cross_candidate_close"
    assert refused["open_crossing"]["candidate_id"] == "C001"

    completed = _positive_review_mark_action(
        refused,
        action="exit",
        source_seconds=11.4,
        frame_index=171,
        candidate_id="C001",
    )
    assert completed["open_crossing"] is None
    assert completed["crossings"] == [
        {
            "mark_id": "P001",
            "candidate_id": "C001",
            "direction": "exit",
            "clip_window_seconds": [10.2, 11.4],
            "frame_window": [153, 171],
        }
    ]
    assert completed["authoritative_for_truth"] is False


def test_positive_review_progress_is_hash_bound_navigation_only_and_persists_marks(
    tmp_path: Path,
) -> None:
    plan = {
        "selection_sha256": "a" * 64,
        "positive_review_index_sha256": "b" * 64,
        "session_id": "20260918_155835_a7f87033",
        "windows": [
            {"candidate_id": "C001"},
            {"candidate_id": "C002"},
        ],
    }
    progress_path = tmp_path / "progress" / "session.json"
    first = harness._mark_positive_review_progress(
        progress_path,
        plan,
        candidate_id="C001",
        crossings=[
            {
                "mark_id": "P001",
                "candidate_id": "C001",
                "direction": "exit",
                "clip_window_seconds": [10.2, 11.4],
                "frame_window": [153, 171],
            }
        ],
    )

    assert first["authoritative_for_truth"] is False
    assert first["authoritative_for_crossing_absence"] is False
    assert first["changes_prospective_selection_state"] is False
    assert first["reviewed_candidate_ids"] == ["C001"]
    assert first["crossings"][0]["direction"] == "exit"

    resumed = harness._mark_positive_review_progress(
        progress_path,
        plan,
        candidate_id="C002",
        crossings=[],
    )
    assert resumed["reviewed_candidate_ids"] == ["C001", "C002"]
    assert len(resumed["crossings"]) == 1

    wrong_plan = {**plan, "positive_review_index_sha256": "c" * 64}
    with pytest.raises(RuntimeError, match="different positive_review_index_sha256"):
        harness._load_positive_review_progress(progress_path, wrong_plan)


def test_positive_review_plan_can_include_high_recall_attention_window(tmp_path: Path) -> None:
    selection = tmp_path / "selection.json"
    selection.write_text("{}", encoding="utf-8")
    import hashlib

    selection_sha = hashlib.sha256(selection.read_bytes()).hexdigest()
    positive_index = tmp_path / "positive.json"
    positive_index.write_text(
        json.dumps(
            {
                "selection": {"path": str(selection), "sha256": selection_sha},
                "candidate_output_opened": False,
                "authoritative_for_crossing_absence": False,
                "changes_prospective_selection_state": False,
                "positive_crossing_may_be_labeled_from_visible_media": True,
                "parameters": {
                    "pose_review_confidence": 0.15,
                    "pair_lag_seconds": 3.0,
                },
                "sessions": [
                    {
                        "session_id": "20260918_104035_bb147d73",
                        "saved_fps": 15.0,
                        "candidates": [],
                        "single_side_attention": [
                            {
                                "side": "B",
                                "time_seconds": 144.6,
                                "strength": 0.55,
                                "pose_person_confidence": 0.82,
                                "opposite_pose_person_confidence": 0.0,
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    plan = build_positive_review_player_plan(
        selection,
        positive_index,
        session_id="20260918_104035_bb147d73",
        include_attention_review=True,
    )

    assert plan["primary_candidate_window_count"] == 0
    assert plan["attention_review_window_count"] == 1
    assert plan["candidate_window_count"] == 1
    assert plan["windows"][0]["candidate_id"] == "A001"
    assert plan["windows"][0]["candidate_type"] == "single_side_person_motion_attention"
    assert plan["windows"][0]["navigation_window_seconds"] == [141.6, 147.6]
    assert plan["windows"][0]["direction_hint"] == "unknown"


def test_positive_review_player_plan_refuses_wrong_selection_binding(tmp_path: Path) -> None:
    selection = tmp_path / "selection.json"
    selection.write_text("{}", encoding="utf-8")
    positive_index = tmp_path / "positive.json"
    positive_index.write_text(
        json.dumps(
            {
                "selection": {"sha256": "0" * 64},
                "candidate_output_opened": False,
                "authoritative_for_crossing_absence": False,
                "changes_prospective_selection_state": False,
                "positive_crossing_may_be_labeled_from_visible_media": True,
                "sessions": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="different frozen selection"):
        build_positive_review_player_plan(selection, positive_index)


def test_positive_review_player_plan_only_rehashes_media_before_playback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"schema_version": 3}), encoding="utf-8")
    selection_sha = harness._sha256_text(selection)
    positive_index = tmp_path / "positive.json"
    positive_index.write_text(
        json.dumps(
            {
                "selection": {"sha256": selection_sha},
                "candidate_output_opened": False,
                "authoritative_for_crossing_absence": False,
                "changes_prospective_selection_state": False,
                "positive_crossing_may_be_labeled_from_visible_media": True,
                "sessions": [
                    {
                        "session_id": "s1",
                        "saved_fps": 15.0,
                        "candidates": [{"candidate_id": "C001", "window_seconds": [1.0, 2.0]}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    calls: list[tuple[dict, Path]] = []

    def fake_verify(selection_payload, media_root):
        calls.append((selection_payload, media_root))
        return {"passed": True, "mismatches": []}

    monkeypatch.setattr(harness, "verify_truth_media", fake_verify)
    result = run_positive_review_player(
        selection,
        positive_index,
        tmp_path / "media",
        session_id="s1",
        plan_only=True,
    )

    assert result["plan_only"] is True
    assert result["media_verification"]["passed"] is True
    assert len(calls) == 1


def test_review_bundles_are_hash_bound_non_authoritative_and_idempotent(tmp_path: Path) -> None:
    page_dir = tmp_path / "R0001"
    page_dir.mkdir()
    pages = []
    for page_number in range(1, 6):
        path = page_dir / f"page_{page_number:03d}.jpg"
        image = np.full((20, 30, 3), page_number * 30, dtype=np.uint8)
        assert harness.cv2.imwrite(str(path), image)
        pages.append(
            {
                "path": str(path),
                "sha256": harness._file_sha256(path),
                "first_frame": (page_number - 1) * 30,
                "last_frame": page_number * 30 - 1,
                "tiles": 30,
            }
        )
    review_index = tmp_path / "index.json"
    review_index.write_text(
        json.dumps({"segments": [{"segment_id": "R0001", "pages": pages}]}),
        encoding="utf-8",
    )
    output_dir = tmp_path / "review_bundles"

    built = build_review_bundles(review_index, output_dir)
    assert built["authoritative_for_truth"] is False
    assert built["reused"] is False
    assert built["source_page_count"] == 5
    assert built["bundle_count"] == 2
    assert built["segments"][0]["bundles"][0]["source_page_ids"] == [
        "R0001:page_001",
        "R0001:page_002",
        "R0001:page_003",
        "R0001:page_004",
    ]
    first_bundle = Path(built["segments"][0]["bundles"][0]["path"])
    assert first_bundle.is_file()
    assert harness.cv2.imread(str(first_bundle)).shape[:2] == (40, 60)

    reused = build_review_bundles(review_index, output_dir)
    assert reused["reused"] is True
    assert reused["bundle_count"] == 2

    partial_dir = tmp_path / "review_bundles_partial"
    partial_segment = partial_dir / "R0001"
    partial_segment.mkdir(parents=True)
    (partial_segment / "pages_001_004.jpg").write_bytes(b"interrupted")
    recovered = build_review_bundles(review_index, partial_dir)
    assert recovered["reused"] is False
    assert recovered["recovered_partial_output"] is True
    assert Path(recovered["segments"][0]["bundles"][0]["path"]).is_file()
    assert (partial_segment / "pages_001_004.jpg").read_bytes() != b"interrupted"

    filtered_dir = tmp_path / "review_bundles_filtered"
    filtered = build_review_bundles(
        review_index,
        filtered_dir,
        pages_per_bundle=4,
        columns=2,
        include_page_ids=["R0001:page_001", "R0001:page_002", "R0001:page_005"],
    )
    assert filtered["source_page_count"] == 3
    assert filtered["bundle_count"] == 2
    assert filtered["segments"][0]["bundles"][0]["source_page_ids"] == [
        "R0001:page_001",
        "R0001:page_002",
    ]
    assert filtered["segments"][0]["bundles"][1]["source_page_ids"] == [
        "R0001:page_005"
    ]
    with pytest.raises(RuntimeError, match="unknown review page ids"):
        build_review_bundles(
            review_index,
            tmp_path / "review_bundles_unknown",
            include_page_ids=["R0001:page_999"],
        )

    # Convenience sheets must never hide a mutation in the authoritative page
    # ledger. Source SHA verification happens before any bundle can be reused.
    changed = np.zeros((20, 30, 3), dtype=np.uint8)
    assert harness.cv2.imwrite(str(page_dir / "page_003.jpg"), changed)
    with pytest.raises(RuntimeError, match="source page changed"):
        build_review_bundles(review_index, output_dir)


def test_review_bundles_fail_clearly_for_compact_exact_source(tmp_path: Path) -> None:
    review_index = tmp_path / "index.json"
    review_index.write_text(
        json.dumps(
            {
                "evidence_representation": "frozen_exact_source_media_v1",
                "segments": [
                    {
                        "segment_id": "R0001",
                        "review_units": [{"first_frame": 0, "last_frame": 29, "frames": 30}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="compact exact-source review uses review-player"):
        build_review_bundles(review_index, tmp_path / "bundles")


def test_prospective_close_plan_uses_first_truth_cutoff_and_preserves_later_audits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = tmp_path / "policy.json"
    policy.write_text("{}", encoding="utf-8")
    cutoff = "20260911_080000_abcd"
    later = "20260911_081500_efgh"
    prospective = {
        "summary": {
            "chain_error_count": 0,
            "stopping_contract_error_count": 0,
            "candidate_score_artifact_count": 0,
            "truth_target_reached": True,
            "truth_cutoff_chronology_complete": True,
            "unresolved_truth_cutoff_session_ids": [],
            "truth_cutoff_session_id": cutoff,
            "frozen_truth_crossings": 16,
            "truth_crossing_target": 16,
        },
        "collection_closure": None,
        "audits": [
            {
                "path": "selection.json",
                "sha256": "1" * 64,
                "session_ids": [cutoff],
                "unspent_session_ids": [],
                "truth_artifacts": [
                    {
                        "path": "truth.json",
                        "sha256": "2" * 64,
                        "reviewed_session_ids": [cutoff],
                    }
                ],
            }
        ],
        "stopping_contract_errors": [],
    }
    status = {
        "preservations": [
            {"path": "preserve-cutoff.json", "sha256": "3" * 64, "session_ids": [cutoff]},
            {"path": "preserve-later.json", "sha256": "4" * 64, "session_ids": [later]},
        ]
    }
    monkeypatch.setattr(harness, "prospective_audit_status", lambda *_args, **_kwargs: prospective)
    monkeypatch.setattr(harness, "audit_status", lambda *_args, **_kwargs: status)

    result = prospective_close_plan(tmp_path, policy)
    assert result["ready_to_pause_and_close"] is True
    assert result["truth"]["cutoff_session_id"] == cutoff
    assert result["cutoff_preservation"]["path"] == "preserve-cutoff.json"
    assert result["later_preserved_session_ids"] == [later]
    assert result["cutoff_safe_selection_coverage"]["missing_session_ids"] == []

    prospective["summary"]["candidate_score_artifact_count"] = 1
    refused = prospective_close_plan(tmp_path, policy)
    assert refused["ready_to_pause_and_close"] is False
    assert any("score output was opened" in error for error in refused["errors"])



def test_prospective_idle_cleanup_plan_uses_earliest_unresolved_known_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = tmp_path / "policy.json"
    policy.write_text("{}", encoding="utf-8")
    resolved = "20260914_080000_aaaa"
    terminal_fault = "20260914_080501_bbbb"
    earliest_unresolved = "20260914_081002_cccc"
    sampled_later = "20260914_081503_dddd"
    salvage_later = "20260914_082004_eeee"
    prospective = {
        "summary": {
            "chain_error_count": 0,
            "stopping_contract_error_count": 0,
            "candidate_score_artifact_count": 0,
            "truth_target_reached": False,
            "frozen_truth_session_counts": {sampled_later: 1},
        },
        "stopping_contract_errors": [],
        "audits": [
            {
                "session_ids": [resolved],
                "truth_artifacts": [
                    {
                        "reviewed_segments": [
                            {
                                "session_id": resolved,
                                "exhaustive_for_physical_crossings": True,
                            }
                        ]
                    }
                ],
                "valid_qualification_artifacts": [],
                "unspent_session_ids": [],
            },
            {
                "session_ids": [terminal_fault],
                "truth_artifacts": [],
                "valid_qualification_artifacts": [{"qualification_basis": "missing_required_audit_media"}],
                "unspent_session_ids": [],
            },
            {
                "session_ids": [sampled_later],
                "truth_artifacts": [{"reviewed_segments": []}],
                "valid_qualification_artifacts": [],
                "unspent_session_ids": [],
            },
            {
                "session_ids": [salvage_later],
                "truth_artifacts": [],
                "valid_qualification_artifacts": [{"qualification_basis": "source_timing_discontinuity"}],
                "unspent_session_ids": [],
            },
        ],
        "positive_salvage_candidates": [
            {"session_id": salvage_later, "next_action": "freeze_positive_salvage_selection"}
        ],
        "preserved_unselected_sessions": [
            {
                "session_id": earliest_unresolved,
                "directory_local_started_at": "2026-09-14T08:10:02+07:00",
                "duration_seconds": 299.9,
                "paired_samples": 4450,
                "target_fps": 15.0,
                "source_timing_continuous": True,
                "max_source_gap_ms": 130.0,
                "source_gap_limit_ms": 150.0,
            }
        ],
    }
    monkeypatch.setattr(harness, "prospective_audit_status", lambda *_args, **_kwargs: prospective)

    plan = prospective_idle_cleanup_plan(tmp_path, policy)

    assert plan["active"] is True
    assert plan["strategy"] == "strict_chronological_earliest_unresolved_first"
    assert plan["candidate_count"] == 3
    assert plan["action_counts"] == {
        "prepare_or_finalize_positive_salvage": 1,
        "start_exhaustive_review": 1,
        "upgrade_sampled_positive_to_exhaustive_truth": 1,
    }
    assert [row["session_id"] for row in plan["items"]] == [
        earliest_unresolved,
        sampled_later,
        salvage_later,
    ]
    assert plan["items"][0]["preflight"] == {
        "duration_seconds": 299.9,
        "paired_samples": 4450,
        "target_fps": 15.0,
        "source_timing_continuous": True,
        "max_source_gap_ms": 130.0,
        "source_gap_limit_ms": 150.0,
    }
    assert plan["next_item"]["session_id"] == earliest_unresolved
    assert plan["next_item"]["action"] == "start_exhaustive_review"
    assert plan["next_item"]["command"].endswith(f"-SessionId {earliest_unresolved}")
    assert "cannot become wasted cutoff work" in plan["next_item"]["guarantee"]


def test_prospective_idle_cleanup_plan_prioritizes_salvage_and_sampled_truth_actions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = tmp_path / "policy.json"
    policy.write_text("{}", encoding="utf-8")
    salvage = "20260914_080000_aaaa"
    sampled = "20260914_080501_bbbb"
    prospective = {
        "summary": {
            "chain_error_count": 0,
            "stopping_contract_error_count": 0,
            "candidate_score_artifact_count": 0,
            "truth_target_reached": False,
            "frozen_truth_session_counts": {sampled: 1},
        },
        "stopping_contract_errors": [],
        "audits": [
            {
                "session_ids": [salvage],
                "truth_artifacts": [],
                "valid_qualification_artifacts": [{"qualification_basis": "source_timing_discontinuity"}],
                "unspent_session_ids": [],
            },
            {
                "session_ids": [sampled],
                "truth_artifacts": [{"reviewed_segments": []}],
                "valid_qualification_artifacts": [],
                "unspent_session_ids": [],
            },
        ],
        "positive_salvage_candidates": [{"session_id": salvage}],
        "preserved_unselected_sessions": [],
    }
    monkeypatch.setattr(harness, "prospective_audit_status", lambda *_args, **_kwargs: prospective)

    salvage_plan = prospective_idle_cleanup_plan(tmp_path, policy)
    assert salvage_plan["next_item"]["action"] == "prepare_or_finalize_positive_salvage"
    assert salvage_plan["next_item"]["command"].endswith(f"freeze-salvage -SessionId {salvage}")

    prospective["positive_salvage_candidates"] = []
    prospective["audits"] = [prospective["audits"][1]]
    sampled_plan = prospective_idle_cleanup_plan(tmp_path, policy)
    assert sampled_plan["next_item"]["action"] == "upgrade_sampled_positive_to_exhaustive_truth"
    assert sampled_plan["next_item"]["command"].endswith(f"-UpgradeSessionId {sampled}")


def test_prospective_idle_cleanup_plan_stops_when_truth_target_is_reached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = tmp_path / "policy.json"
    policy.write_text("{}", encoding="utf-8")
    session_id = "20260914_080000_aaaa"
    prospective = {
        "summary": {
            "chain_error_count": 0,
            "stopping_contract_error_count": 0,
            "candidate_score_artifact_count": 0,
            "truth_target_reached": True,
            "frozen_truth_session_counts": {},
        },
        "stopping_contract_errors": [],
        "audits": [],
        "positive_salvage_candidates": [],
        "preserved_unselected_sessions": [{"session_id": session_id}],
    }
    monkeypatch.setattr(harness, "prospective_audit_status", lambda *_args, **_kwargs: prospective)

    plan = prospective_idle_cleanup_plan(tmp_path, policy)

    assert plan["active"] is False
    assert plan["next_item"] is None
    assert plan["next_action"] == "defer_to_truth_target_close_plan"


def test_prospective_close_plan_forces_earliest_unresolved_cleanup_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = tmp_path / "policy.json"
    policy.write_text("{}", encoding="utf-8")
    earliest = "20260914_080000_aaaa"
    middle = "20260914_080501_bbbb"
    latest = "20260914_081002_cccc"
    prospective = {
        "summary": {
            "chain_error_count": 0,
            "stopping_contract_error_count": 0,
            "candidate_score_artifact_count": 0,
            "truth_target_reached": True,
            "truth_cutoff_chronology_complete": False,
            # Deliberately scrambled to prove close planning owns the ordering
            # contract instead of trusting an upstream incidental list order.
            "unresolved_truth_cutoff_session_ids": [latest, earliest, middle],
            "truth_cutoff_candidate_session_id": latest,
            "truth_cutoff_session_id": None,
            "frozen_truth_crossings": 16,
            "truth_crossing_target": 16,
            "frozen_truth_session_counts": {},
        },
        "collection_closure": None,
        "audits": [],
        "stopping_contract_errors": [],
        "positive_salvage_candidates": [],
    }
    monkeypatch.setattr(harness, "prospective_audit_status", lambda *_args, **_kwargs: prospective)
    monkeypatch.setattr(harness, "audit_status", lambda *_args, **_kwargs: {"preservations": []})

    plan = prospective_close_plan(tmp_path, policy)

    cleanup = plan["truth_cleanup"]
    assert cleanup["strategy"] == "strict_chronological_earliest_unresolved_first"
    assert cleanup["unresolved_session_ids"] == [earliest, middle, latest]
    assert [row["session_id"] for row in cleanup["items"]] == [earliest, middle, latest]
    assert cleanup["next_item"]["session_id"] == earliest
    assert cleanup["next_item"]["command"].endswith(f"-SessionId {earliest}")


def test_prospective_close_plan_refuses_unresolved_chronology_and_straddling_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = tmp_path / "policy.json"
    policy.write_text("{}", encoding="utf-8")
    first = "20260911_075500_aaaa"
    cutoff = "20260911_080000_bbbb"
    later = "20260911_080500_cccc"
    prospective = {
        "summary": {
            "chain_error_count": 0,
            "stopping_contract_error_count": 0,
            "candidate_score_artifact_count": 0,
            "truth_target_reached": True,
            "truth_cutoff_chronology_complete": False,
            "unresolved_truth_cutoff_session_ids": [first],
            "truth_cutoff_candidate_session_id": cutoff,
            "truth_cutoff_session_id": None,
            "frozen_truth_crossings": 16,
            "truth_crossing_target": 16,
        },
        "collection_closure": None,
        "audits": [],
        "stopping_contract_errors": [],
    }
    monkeypatch.setattr(harness, "prospective_audit_status", lambda *_args, **_kwargs: prospective)
    monkeypatch.setattr(harness, "audit_status", lambda *_args, **_kwargs: {"preservations": []})

    unresolved = prospective_close_plan(tmp_path, policy)
    assert unresolved["ready_to_pause_for_truth_cleanup"] is True
    assert unresolved["ready_to_pause_and_close"] is False
    assert unresolved["pause_errors"] == []
    assert unresolved["truth"]["candidate_cutoff_session_id"] == cutoff
    assert unresolved["truth_cleanup"]["required"] is True
    assert unresolved["truth_cleanup"]["unresolved_session_ids"] == [first]
    assert unresolved["truth_cleanup"]["items"] == [
        {
            "session_id": first,
            "action": "start_exhaustive_review",
            "frozen_positive_count": 0,
            "command": (
                ".\\dev.ps1 validate pilot-passage prospective-review "
                f"-SessionId {first}"
            ),
        }
    ]
    assert any("chronological review is still incomplete" in error for error in unresolved["errors"])

    prospective["summary"]["frozen_truth_session_counts"] = {first: 1, cutoff: 15}
    prospective["audits"] = [
        {
            "path": "sampled-positive.json",
            "session_ids": [first],
            "truth_artifacts": [],
        }
    ]
    sampled_positive = prospective_close_plan(tmp_path, policy)
    assert sampled_positive["truth_cleanup"]["items"][0]["action"] == (
        "upgrade_sampled_positive_to_exhaustive_truth"
    )
    assert sampled_positive["truth_cleanup"]["items"][0]["command"].endswith(
        f"-UpgradeSessionId {first}"
    )

    prospective["summary"].update(
        {
            "truth_cutoff_chronology_complete": True,
            "unresolved_truth_cutoff_session_ids": [],
            "truth_cutoff_session_id": cutoff,
            "frozen_truth_session_counts": {},
        }
    )
    prospective["audits"] = [
        {
            "path": "straddling-selection.json",
            "sha256": "1" * 64,
            "session_ids": [first, cutoff, later],
            "unspent_session_ids": [later],
            "truth_artifacts": [
                {
                    "path": "truth.json",
                    "sha256": "2" * 64,
                    "reviewed_session_ids": [first, cutoff],
                }
            ],
        }
    ]
    monkeypatch.setattr(
        harness,
        "audit_status",
        lambda *_args, **_kwargs: {
            "preservations": [
                {"path": "preserve.json", "sha256": "3" * 64, "session_ids": [cutoff]}
            ]
        },
    )
    straddling = prospective_close_plan(tmp_path, policy)
    assert straddling["ready_to_pause_and_close"] is False
    assert straddling["cutoff_safe_selection_coverage"]["missing_session_ids"] == [first, cutoff]
    assert any("multi-session selection" in error for error in straddling["errors"])


def test_prospective_supersession_plan_closes_at_latest_preserved_audit_before_truth_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = tmp_path / "policy.json"
    policy.write_text(
        json.dumps(
            {"prospective_boundary": {"last_pre_policy_session_id": "20260911_080000_base"}}
        ),
        encoding="utf-8",
    )
    prospective = {
        "summary": {
            "chain_error_count": 0,
            "stopping_contract_error_count": 0,
            "candidate_score_artifact_count": 0,
            "truth_target_reached": False,
            "frozen_truth_crossings": 3,
            "truth_crossing_target": 16,
        },
        "collection_closure": None,
        "stopping_contract_errors": [],
    }
    status = {
        "preservations": [
            {
                "path": "preserve-1.json",
                "sha256": "1" * 64,
                "session_ids": ["20260911_081000_aaaa"],
            },
            {
                "path": "preserve-2.json",
                "sha256": "2" * 64,
                "session_ids": ["20260911_082000_bbbb"],
            },
        ]
    }
    monkeypatch.setattr(harness, "prospective_audit_status", lambda *_args, **_kwargs: prospective)
    monkeypatch.setattr(harness, "audit_status", lambda *_args, **_kwargs: status)

    result = prospective_supersession_plan(tmp_path, policy)
    assert result["ready_to_pause_and_close"] is True
    assert result["last_included_session_id"] == "20260911_082000_bbbb"
    assert result["final_preservation"]["path"] == "preserve-2.json"
    assert result["truth"] == {"frozen_crossings": 3, "target": 16, "target_reached": False}

    prospective["summary"]["truth_target_reached"] = True
    refused = prospective_supersession_plan(tmp_path, policy)
    assert refused["ready_to_pause_and_close"] is False
    assert any("truth-target close" in error for error in refused["errors"])


def test_prospective_supersession_plan_allows_zero_exposure_cohort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    boundary = "20260911_202119_base"
    policy = tmp_path / "policy.json"
    policy.write_text(
        json.dumps({"prospective_boundary": {"last_pre_policy_session_id": boundary}}),
        encoding="utf-8",
    )
    prospective = {
        "summary": {
            "chain_error_count": 0,
            "stopping_contract_error_count": 0,
            "candidate_score_artifact_count": 0,
            "truth_target_reached": False,
            "frozen_truth_crossings": 0,
            "truth_crossing_target": 16,
        },
        "collection_closure": None,
        "stopping_contract_errors": [],
    }
    monkeypatch.setattr(harness, "prospective_audit_status", lambda *_args, **_kwargs: prospective)
    monkeypatch.setattr(harness, "audit_status", lambda *_args, **_kwargs: {"preservations": []})

    result = prospective_supersession_plan(tmp_path, policy)

    assert result["ready_to_pause_and_close"] is True
    assert result["empty_cohort"] is True
    assert result["last_included_session_id"] == boundary
    assert result["final_preservation"] is None


def test_empty_prospective_collection_closure_binds_policy_boundary(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    boundary = "20260911_202119_base"
    policy = frozen / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "prospective_boundary": {"last_pre_policy_session_id": boundary},
                "inclusion_rule": {
                    "include_every_later_completed_audit": True,
                    "motion_or_activity_used_for_inclusion": False,
                    "candidate_output_used_for_inclusion": False,
                },
            }
        ),
        encoding="utf-8",
    )
    output = frozen / "empty-closure.json"

    frozen_result = harness.freeze_prospective_collection_closure(
        policy,
        None,
        boundary,
        output,
        reason="acquisition_policy_superseded_before_truth_target",
        empty_cohort=True,
    )

    assert frozen_result["empty_cohort"] is True
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["final_preservation"] is None
    assert payload["cohort_boundary"]["empty_cohort"] is True
    assert payload["cohort_boundary"]["last_included_session_id"] is None
    assert payload["cohort_boundary"]["effective_upper_boundary_session_id"] == boundary


def test_runtime_retirement_plan_uses_latest_completed_fully_covered_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    boundary = "20260911_080000_base"
    first = "20260911_081000_aaaa"
    latest = "20260911_082000_bbbb"
    policy = tmp_path / "policy.json"
    policy.write_text(
        json.dumps({"prospective_boundary": {"last_pre_policy_session_id": boundary}}),
        encoding="utf-8",
    )
    prospective = {
        "summary": {
            "chain_error_count": 0,
            "stopping_contract_error_count": 0,
            "candidate_score_artifact_count": 0,
            "truth_target_reached": True,
            "frozen_truth_crossings": 16,
            "truth_crossing_target": 16,
        },
        "collection_closure": None,
        "stopping_contract_errors": [],
    }
    preservation = {
        "path": str(tmp_path / "preservation.json"),
        "sha256": "a" * 64,
        "session_ids": [latest],
    }
    monkeypatch.setattr(harness, "prospective_audit_status", lambda *_args, **_kwargs: prospective)
    monkeypatch.setattr(
        harness,
        "audit_status",
        lambda *_args, **_kwargs: {
            "audits": [{"session_ids": [first]}],
            "preservations": [preservation],
        },
    )
    inbox = {
        "mode": "inbox",
        "sessions": [
            {"session_id": first, "completed_for_disposition": True},
            {"session_id": latest, "completed_for_disposition": True},
        ],
    }

    plan = prospective_runtime_retirement_plan(tmp_path, policy, inbox)

    assert plan["ready_to_pause_and_retire"] is True
    assert plan["remote_complete_after_boundary_count"] == 2
    assert plan["uncovered_remote_session_ids"] == []
    assert plan["last_included_session_id"] == latest
    assert plan["final_preservation"]["path"] == preservation["path"]


def test_runtime_retirement_plan_fails_closed_on_uncovered_remote_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    boundary = "20260911_080000_base"
    missing = "20260911_081000_aaaa"
    policy = tmp_path / "policy.json"
    policy.write_text(
        json.dumps({"prospective_boundary": {"last_pre_policy_session_id": boundary}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        harness,
        "prospective_audit_status",
        lambda *_args, **_kwargs: {
            "summary": {
                "chain_error_count": 0,
                "stopping_contract_error_count": 0,
                "candidate_score_artifact_count": 0,
                "truth_target_reached": True,
                "frozen_truth_crossings": 16,
                "truth_crossing_target": 16,
            },
            "collection_closure": None,
            "stopping_contract_errors": [],
        },
    )
    monkeypatch.setattr(harness, "audit_status", lambda *_args, **_kwargs: {"audits": [], "preservations": []})

    plan = prospective_runtime_retirement_plan(
        tmp_path,
        policy,
        {"mode": "inbox", "sessions": [{"session_id": missing, "completed_for_disposition": True}]},
    )

    assert plan["ready_to_pause_and_retire"] is False
    assert plan["uncovered_remote_session_ids"] == [missing]
    assert any("not frozen locally" in error for error in plan["errors"])


def test_qualification_ineligible_collection_closure_is_explicit_and_fail_closed(
    tmp_path: Path,
) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    boundary = "20260911_080000_base"
    session_id = "20260911_081000_aaaa"
    policy = frozen / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "prospective_boundary": {"last_pre_policy_session_id": boundary},
                "inclusion_rule": {
                    "include_every_later_completed_audit": True,
                    "motion_or_activity_used_for_inclusion": False,
                    "candidate_output_used_for_inclusion": False,
                },
            }
        ),
        encoding="utf-8",
    )
    preservation = frozen / "preservation.json"
    preservation.write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "queue_role": "preservation_only",
                },
                "selected_media": [{"session_id": session_id, "files": {}}],
            }
        ),
        encoding="utf-8",
    )
    closure = frozen / "retired.json"

    result = harness.freeze_prospective_collection_closure(
        policy,
        preservation,
        session_id,
        closure,
        reason="runtime_contract_superseded",
        qualification_eligible=False,
        qualification_ineligibility_reason="production passage was intentionally disabled",
    )

    assert result["qualification_eligible"] is False
    derived = harness._prospective_collection_closure(frozen, policy)
    assert derived is not None
    assert derived["qualification_eligible"] is False
    assert derived["qualification_ineligibility_reason"] == "production passage was intentionally disabled"

    with pytest.raises(RuntimeError, match="requires an explicit ineligibility reason"):
        harness.freeze_prospective_collection_closure(
            policy,
            preservation,
            session_id,
            frozen / "invalid-retired.json",
            qualification_eligible=False,
        )


def _successor_rejection_inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path]:
    repo_root = Path(__file__).resolve().parents[2]
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    policy = tmp_path / "policy.json"
    policy.write_text('{"policy_id":"retired-test"}\n', encoding="utf-8")
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "passage": {
                    "enabled": False,
                    "shadow_only": True,
                    "handoff_zones": {
                        "inside": [0.0, 0.45, 0.8, 1.05, 0.55],
                        "outside": [0.62, 1.0, 0.8, 1.05, 0.5],
                    },
                },
                "body_reid": {"enabled": False},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    frozen_plan = (
        repo_root
        / "pipeline/validation/experiments/passage_research/frozen/"
        "destination_border_clearance_v1_candidate_blind_plan.json"
    )
    frozen_correction = (
        repo_root
        / "pipeline/validation/experiments/passage_research/frozen/"
        "destination_border_clearance_v1_candidate_blind_plan_correction_v1.json"
    )
    # These are unit tests for the rejection workflow, not a replay of the
    # historical Windows line-ending provenance.  The checked-in plan is the
    # Git-normalized LF form, while the immutable correction receipt records
    # the pre-normalization local-file digest.  Copy both into the test sandbox
    # and bind the temporary receipt to the exact temporary plan bytes so later
    # gates in freeze_successor_production_rejection are actually exercised.
    plan = tmp_path / "candidate_plan.json"
    plan.write_bytes(frozen_plan.read_bytes())
    correction_payload = json.loads(frozen_correction.read_text(encoding="utf-8-sig"))
    correction_payload["original_plan"]["path"] = str(plan)
    correction_payload["original_plan"]["sha256"] = harness._sha256_text(plan)
    correction = tmp_path / "candidate_plan_correction.json"
    correction.write_text(json.dumps(correction_payload) + "\n", encoding="utf-8")
    return frozen, policy, plan, correction, config


def test_repository_successor_correction_fails_closed_on_git_normalized_plan(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    plan = (
        repo_root
        / "pipeline/validation/experiments/passage_research/frozen/"
        "destination_border_clearance_v1_candidate_blind_plan.json"
    )
    correction = (
        repo_root
        / "pipeline/validation/experiments/passage_research/frozen/"
        "destination_border_clearance_v1_candidate_blind_plan_correction_v1.json"
    )
    correction_payload = json.loads(correction.read_text(encoding="utf-8-sig"))

    assert harness._sha256_text(plan) == "3975c7f180371cbacee066780fa2d9943dd7c8f470cae60e5655ee6251cce056"
    assert correction_payload["original_plan"]["sha256"] == (
        "4002e50a92560359715a7abe1d6d74a5bd5eaa1db72b2b4761ab86276cc23af4"
    )
    assert correction_payload["original_plan"]["sha256"] != harness._sha256_text(plan)

    frozen = tmp_path / "frozen"
    frozen.mkdir()
    policy = tmp_path / "policy.json"
    policy.write_text("{}\n", encoding="utf-8")
    config = tmp_path / "config.json"
    config.write_text("{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="correction receipt does not bind"):
        freeze_successor_production_rejection(
            frozen,
            policy,
            plan,
            correction,
            config,
            tmp_path / "rejection.json",
        )


def _retired_successor_status(*, score_count: int = 0) -> dict[str, object]:
    return {
        "summary": {
            "chain_error_count": 0,
            "candidate_score_artifact_count": score_count,
            "candidate_blind_truth_ready_for_scoring": False,
            "truth_target_reached": True,
            "frozen_truth_crossings": 16,
            "missing_exhaustive_truth_session_ids": ["20260914_140735_6d8f4c9b"],
        },
        "collection_closure": {
            "path": "frozen/retired.json",
            "sha256": "retired-sha",
            "qualification_eligible": False,
            "qualification_ineligibility_reason": "runtime_contract_superseded_before_valid_truth_target_close",
        },
    }


def test_successor_production_rejection_freezes_narrow_contract_without_scoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frozen, policy, plan, correction, config = _successor_rejection_inputs(tmp_path)
    monkeypatch.setattr(
        harness,
        "prospective_audit_status",
        lambda *_args, **_kwargs: _retired_successor_status(),
    )
    output = tmp_path / "rejection.json"

    result = freeze_successor_production_rejection(
        frozen,
        policy,
        plan,
        correction,
        config,
        output,
    )

    assert result["decision"] == "rejected_for_production_qualification_without_scoring"
    assert result["performance_failure_claimed"] is False
    assert result["candidate_output_generated_or_opened"] is False
    contract = result["narrow_successor_runtime_contract"]
    assert contract["whole_root_config_hash_bound"] is False
    assert contract["production_profile_bound"] is False
    assert contract["learned_model_required"] is False
    assert contract["tracker_input"]["missing_frame_size_fails_closed"] is True
    assert contract["endpoint_detector"] == {"missing_after_ms": 220.0}
    assert contract["passage_pairing"] == {
        "minimum_transition_ms": 0.0,
        "maximum_transition_ms": 2600.0,
        "maximum_lateral_delta": 0.35,
        "minimum_confidence": 0.7,
        "pending_ttl_ms": 4000.0,
    }
    assert "config_sha256" not in json.dumps(result)
    assert output.is_file()


def test_successor_production_rejection_refuses_opened_candidate_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frozen, policy, plan, correction, config = _successor_rejection_inputs(tmp_path)
    monkeypatch.setattr(
        harness,
        "prospective_audit_status",
        lambda *_args, **_kwargs: _retired_successor_status(score_count=1),
    )

    with pytest.raises(RuntimeError, match="candidate score output was already opened"):
        freeze_successor_production_rejection(
            frozen,
            policy,
            plan,
            correction,
            config,
            tmp_path / "rejection.json",
        )


def test_successor_production_rejection_requires_passage_and_body_reid_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frozen, policy, plan, correction, config = _successor_rejection_inputs(tmp_path)
    monkeypatch.setattr(
        harness,
        "prospective_audit_status",
        lambda *_args, **_kwargs: _retired_successor_status(),
    )
    payload = json.loads(config.read_text(encoding="utf-8"))
    payload["passage"]["enabled"] = True
    config.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="production passage must remain disabled"):
        freeze_successor_production_rejection(
            frozen,
            policy,
            plan,
            correction,
            config,
            tmp_path / "rejection.json",
        )


def test_freeze_successor_policy_binds_paused_collector_schedule_and_saved_geometry(
    tmp_path: Path,
) -> None:
    predecessor = tmp_path / "predecessor.json"
    predecessor.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "policy_id": "old",
                "frozen_candidate": "V32",
                "candidate": {
                    "candidate_id": "passage_v32_appearance_conditioned_occurrence_v1",
                    "candidate_tuned_after_transfer": False,
                },
                "candidate_tuning_allowed": False,
                "runtime_contract": {
                    "expected_binding": {
                        "mode": "v32_personvit",
                        "candidate_id": "passage_v32_appearance_conditioned_occurrence_v1",
                        "profile_sha256": "f" * 64,
                    },
                    "personvit_expected_sha256": "p" * 64,
                },
                "collector_contract": {"implementation_path": "old.py"},
                "capture_contract": {"expected_duration_seconds": 300.0},
                "collection_schedule": {
                    "audit_interval_seconds": 900.0,
                    "audit_jitter_seconds": 300.0,
                    "require_passage_input_usable": True,
                },
                "inclusion_rule": {"include_every_later_completed_audit": True},
                "truth_contract": {"candidate_output_hidden_until_truth_frozen": True},
                "stopping_contract": {"minimum_reviewed_truth_crossings": 16},
                "acceptance": {"minimum_truth_crossings": 16},
            }
        ),
        encoding="utf-8",
    )
    closure = tmp_path / "closure.json"
    closure.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "evidence_class": "prospective validation-audit collection closure",
                "prospective_policy": {
                    "path": str(predecessor),
                    "sha256": harness._sha256_text(predecessor),
                },
                "cohort_boundary": {
                    "last_included_session_id": "20260911_091500_abcd",
                },
                "candidate_output_opened_for_closure": False,
                "candidate_performance_used_for_closure": False,
            }
        ),
        encoding="utf-8",
    )
    collector_impl = tmp_path / "automatic_recording.py"
    collector_impl.write_text("# successor collector\n", encoding="utf-8")
    counters = {
        "opportunity_count": 12,
        "input_usable_count": 12,
        "input_unavailable_count": 0,
        "input_unknown_count": 0,
        "operational_missed_count": 0,
        "missed_count": 0,
        "reset_count": 1,
    }
    snapshot = tmp_path / "opportunities.json"
    snapshot.write_text(
        json.dumps(
            {
                "record_type": "validation_audit_opportunity_boundary",
                "collector": {
                    "boot_id": "boot-a",
                    "implementation_sha256": harness._sha256_text(collector_impl),
                    "interval_seconds": 0.0,
                    "validation_audit_active": False,
                    "schedule_persisted": True,
                    **counters,
                },
                "persisted_schedule": {"boot_id": "boot-a", **counters},
                "ledger": {"row_count": 2, "sha256": "a" * 64, "rows": [{}, {}]},
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "successor.json"

    frozen = freeze_successor_prospective_policy(
        predecessor,
        closure,
        snapshot,
        collector_impl,
        output,
        policy_id="successor-v1",
        duration_seconds=300.0,
        interval_seconds=301.0,
        jitter_seconds=0.0,
        output_width=480,
        output_height=270,
        local_utc_offset_minutes=420,
        iso_weekdays=(1, 2, 3, 4, 5),
        local_time_windows=("08:00-11:00", "14:00-17:00"),
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert frozen["saved_video_size"] == [480, 270]
    assert payload["schema_version"] == 2
    assert payload["prospective_boundary"]["last_pre_policy_session_id"] == "20260911_091500_abcd"
    assert payload["capture_contract"]["saved_video_size"] == [480, 270]
    assert payload["capture_contract"]["sample_coordinate_space"] == "source_frame_pixels"
    assert payload["collection_schedule"]["audit_interval_seconds"] == 301.0
    assert payload["collection_schedule"]["audit_jitter_seconds"] == 0.0
    assert payload["collection_schedule"]["local_utc_offset_minutes"] == 420
    assert payload["collection_schedule"]["iso_weekdays"] == [1, 2, 3, 4, 5]
    assert payload["collection_schedule"]["local_time_windows"] == [
        "08:00-11:00",
        "14:00-17:00",
    ]
    assert payload["collection_schedule"]["all_clock_opportunities_remain_in_availability_denominator"] is False
    assert payload["collection_schedule"]["in_scope_opportunities_remain_in_availability_denominator"] is True
    assert "discard deadlines outside" in payload["collector_contract"]["sampling_semantics"]
    assert payload["population_scope"] == {
        "type": "predeclared_local_clock_stratum",
        "local_utc_offset_minutes": 420,
        "iso_weekdays": [1, 2, 3, 4, 5],
        "local_time_windows": ["08:00-11:00", "14:00-17:00"],
        "claim": "performance conditional on the frozen weekday/classroom operating-hours population",
        "selection_basis": "predeclared classroom schedule fixed before successor candidate outcomes are opened",
        "motion_or_activity_used_for_scope": False,
        "candidate_output_used_for_scope": False,
    }
    assert payload["inclusion_rule"]["population"].startswith("every in-scope recording_started")
    assert payload["inclusion_rule"]["population_scope_predeclared_before_outcomes"] is True
    assert payload["inclusion_rule"]["exclude_out_of_scope_scheduler_deadlines"] is True
    assert payload["availability_reporting"]["report_all_clock_input_usable_unavailable_unknown_and_operational_miss_counts"] is False
    assert payload["availability_reporting"]["report_in_scope_input_usable_unavailable_unknown_and_operational_miss_counts"] is True
    assert payload["collector_contract"]["implementation_sha256"] == harness._sha256_text(
        collector_impl
    )
    assert payload["opportunity_boundary"]["captured_while_audits_paused"] is True

    with pytest.raises(RuntimeError, match="saved-video dimensions"):
        freeze_successor_prospective_policy(
            predecessor,
            closure,
            snapshot,
            collector_impl,
            tmp_path / "bad.json",
            policy_id="bad",
            duration_seconds=300.0,
            interval_seconds=301.0,
            jitter_seconds=0.0,
            output_width=480,
            output_height=0,
        )

    with pytest.raises(RuntimeError, match="local-time scope requires"):
        freeze_successor_prospective_policy(
            predecessor,
            closure,
            snapshot,
            collector_impl,
            tmp_path / "bad-scope.json",
            policy_id="bad-scope",
            duration_seconds=300.0,
            interval_seconds=301.0,
            jitter_seconds=0.0,
            output_width=480,
            output_height=270,
            iso_weekdays=(1, 2, 3, 4, 5),
            local_time_windows=("14:00-17:00",),
        )


def test_freeze_anonymous_pilot_policy_is_v32_independent_and_binds_live_self_hash(
    tmp_path: Path,
) -> None:
    retired_policy_sha = "1" * 64
    closure = tmp_path / "retired-closure.json"
    closure.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "evidence_class": "prospective validation-audit collection closure",
                "prospective_policy": {
                    "path": "frozen/retired-v32.json",
                    "sha256": retired_policy_sha,
                },
                "cohort_boundary": {
                    "last_included_session_id": "20260915_165255_abcd",
                },
                "collection_after_boundary": {
                    "validation_audits_enabled": False,
                    "resume_requires_new_prospective_policy": True,
                },
                "candidate_output_opened_for_closure": False,
                "candidate_performance_used_for_closure": False,
                "qualification": {"eligible_for_original_policy_scoring": False},
            }
        ),
        encoding="utf-8",
    )

    model = tmp_path / "passage_current.pt"
    model.write_bytes(b"anonymous-pilot-checkpoint")
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "body_reid": {"enabled": False},
                "passage": {
                    "enabled": True,
                    "mode": "pilot",
                    "candidate_id": "pilot-film-current",
                    "model_path": model.name,
                },
            }
        ),
        encoding="utf-8",
    )
    model_sha = harness._sha256_text(model)
    runtime = tmp_path / "runtime.json"
    runtime.write_text(
        json.dumps(
            {
                "record_type": "passage_runtime_boundary",
                "engine": {"state": "running"},
                "passage": {
                    "enabled": True,
                    "mode": "pilot",
                    "candidate_id": "pilot-film-current",
                    "model_sha256": model_sha,
                    "profile_sha256": None,
                },
            }
        ),
        encoding="utf-8",
    )
    counters = {
        "opportunity_count": 258,
        "input_usable_count": 255,
        "input_unavailable_count": 0,
        "input_unknown_count": 0,
        "operational_missed_count": 3,
        "missed_count": 4,
        "reset_count": 2,
    }
    collector_sha = "a" * 64
    snapshot = tmp_path / "opportunities.json"
    snapshot.write_text(
        json.dumps(
            {
                "record_type": "validation_audit_opportunity_boundary",
                "collector": {
                    "boot_id": "boot-current",
                    "implementation_sha256": collector_sha,
                    "source_file_sha256": collector_sha,
                    "validation_audit_active": False,
                    "interval_seconds": 0.0,
                    "schedule_persisted": True,
                    **counters,
                },
                "persisted_schedule": {"boot_id": "boot-current", **counters},
                "ledger": {
                    "row_count": 1,
                    "sha256": "b" * 64,
                    "rows": [{}],
                },
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "anonymous-policy.json"

    result = freeze_anonymous_pilot_prospective_policy(
        closure,
        snapshot,
        runtime,
        config,
        output,
        policy_id="sep18-anonymous-pilot-v1",
        duration_seconds=300.0,
        interval_seconds=360.0,
        jitter_seconds=0.0,
        output_width=480,
        output_height=270,
        minimum_reviewed_truth_crossings=30,
        local_utc_offset_minutes=420,
        iso_weekdays=(1, 2, 3, 4, 5),
        local_time_windows=("08:00-11:00", "14:00-17:00"),
    )
    payload = json.loads(output.read_text(encoding="utf-8"))

    assert payload["schema_version"] == 3
    assert payload["policy_family"] == "anonymous_track_sequence_pilot_v1"
    assert "frozen_candidate" not in payload
    assert "authorization" not in payload
    assert "personvit_expected_sha256" not in payload["runtime_contract"]
    assert payload["candidate"] == {
        "candidate_id": "pilot-film-current",
        "path": "passage_current.pt",
        "sha256": model_sha,
        "fixed_before_capture": True,
        "candidate_tuned_after_cohort_start": False,
    }
    assert payload["runtime_contract"]["expected_live_binding"]["model_sha256"] == model_sha
    assert payload["runtime_contract"]["opportunity_binding"] == {
        "mode": "pilot",
        "candidate_id": "pilot-film-current",
        "profile_sha256": None,
    }
    assert payload["collector_contract"]["implementation_sha256"] == collector_sha
    assert payload["collector_contract"]["source_file_sha256"] == collector_sha
    assert payload["collector_contract"]["local_source_bytes_required_to_match"] is False
    assert payload["stopping_contract"]["minimum_reviewed_truth_crossings"] == 30
    assert payload["collection_schedule"]["minimum_recovery_gap_seconds"] == 30.0
    assert payload["collection_schedule"]["recovery_gap_seconds"] == 60.0
    assert payload["acceptance"]["minimum_precision"] == 0.90
    assert payload["reporting_contract"]["large_camera_b_destination_birth"][
        "used_for_inclusion_or_stopping"
    ] is False
    assert result["acceptance_error_budget_at_target"]["maximum_false_negative"] == 1
    assert result["acceptance_error_budget_at_target"]["best_case_maximum_false_positive"] == 3


def test_freeze_anonymous_pilot_policy_rejects_near_continuous_schedule(tmp_path: Path) -> None:
    closure = tmp_path / "retired-closure.json"
    closure.write_text(
        json.dumps(
            {
                "evidence_class": "prospective validation-audit collection closure",
                "prospective_policy": {"path": "old.json", "sha256": "1" * 64},
                "cohort_boundary": {"last_included_session_id": "20260915_165255_abcd"},
                "collection_after_boundary": {
                    "validation_audits_enabled": False,
                    "resume_requires_new_prospective_policy": True,
                },
                "candidate_output_opened_for_closure": False,
                "candidate_performance_used_for_closure": False,
                "qualification": {"eligible_for_original_policy_scoring": False},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="insufficient recorder recovery gap"):
        freeze_anonymous_pilot_prospective_policy(
            closure,
            tmp_path / "unused-opportunities.json",
            tmp_path / "unused-runtime.json",
            tmp_path / "unused-config.json",
            tmp_path / "unused-policy.json",
            policy_id="bad-near-continuous",
            duration_seconds=300.0,
            interval_seconds=301.0,
            jitter_seconds=0.0,
            output_width=480,
            output_height=270,
            minimum_recovery_gap_seconds=30.0,
        )


def test_prospective_acceptance_requires_exact_actor_linkage_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = "20260911_080000_abcd"
    policy = tmp_path / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "candidate": {"candidate_id": "candidate-v32", "sha256": "c" * 64},
                "acceptance": {
                    "minimum_truth_crossings": 1,
                    "minimum_recall": 1.0,
                    "minimum_recall_wilson_lower95": 0.0,
                    "minimum_precision": 1.0,
                    "maximum_wrong_person_events": 0,
                    "maximum_wrong_direction_events": 0,
                    "maximum_unclassified_events": 0,
                },
            }
        ),
        encoding="utf-8",
    )
    score_path = tmp_path / "score.json"
    score_path.write_text(
        json.dumps(
            {
                "score": {
                    "matches": [
                        {
                            "truth_id": "T001",
                            "session_id": session_id,
                            "event": {
                                "event_id": "E001",
                                "direction": "entry",
                                "clip_interval_seconds": [10.0, 11.0],
                                "source": {"slot_id": "B", "track_id": 7},
                                "arrival": {"slot_id": "A", "track_id": 9},
                            },
                        }
                    ],
                    "unmatched_events": [],
                    "unclassified_events": [],
                    "wrong_direction_events": [],
                    "duplicate_events": [],
                }
            }
        ),
        encoding="utf-8",
    )
    score_sha = harness._file_sha256(score_path)
    prospective = {
        "summary": {
            "chain_error_count": 0,
            "truth_cutoff_session_id": session_id,
            "candidate_blind_truth_ready_for_scoring": True,
        },
        "stopping_contract_errors": [],
        "collection_closure": {"last_included_session_id": session_id},
        "capture_contract_violations": {"selected_sessions": {}},
        "audits": [
            {
                "path": "selection.json",
                "session_ids": [session_id],
                "valid_qualification_artifacts": [],
                "truth_artifacts": [
                    {
                        "sha256": "t" * 64,
                        "crossings": [{"truth_id": "T001", "session_id": session_id}],
                    }
                ],
                "valid_score_artifacts": [
                    {
                        "path": str(score_path),
                        "sha256": score_sha,
                        "selection_sha256": "s" * 64,
                        "scored_session_ids": [session_id],
                    }
                ],
            }
        ],
    }
    monkeypatch.setattr(harness, "prospective_audit_status", lambda *_args, **_kwargs: prospective)

    pending = prospective_acceptance_status(tmp_path, policy)
    assert pending["score"]["true_positive"] == 1
    assert pending["score"]["precision"] == 1.0
    assert pending["linkage_review"]["complete"] is False
    assert pending["acceptance_checks"]["maximum_wrong_person_events"] is None
    assert pending["acceptance_complete"] is False

    compact = prospective_acceptance_status(tmp_path, policy, compact=True)
    assert compact["mode"] == "prospective-acceptance-status-compact"
    assert compact["truth"]["crossings"] == 1
    assert compact["truth"]["minimum_crossings"] == 1
    assert compact["truth"]["remaining_crossings"] == 0
    assert compact["scoring"]["candidate_output_opened"] is True
    assert compact["scoring"]["coverage_complete"] is True
    assert compact["scoring"]["required_session_count"] == 1
    assert compact["scoring"]["missing_session_count"] == 0
    assert compact["next_action"] == "complete_actor_linkage_review"
    assert "score_coverage" not in compact
    assert "linkage_review" not in compact

    linkage = pending["linkage_review"]["template"]
    linkage["review_complete"] = True
    linkage["links"][0]["same_physical_person"] = True
    linkage_path = tmp_path / "linkage.json"
    linkage_path.write_text(json.dumps(linkage), encoding="utf-8")
    accepted = prospective_acceptance_status(tmp_path, policy, linkage_review_path=linkage_path)
    assert accepted["linkage_review"]["complete"] is True
    assert accepted["linkage_review"]["wrong_person_events"] == 0
    assert accepted["acceptance_complete"] is True
    assert accepted["pass"] is True

    linkage["links"][0]["same_physical_person"] = False
    linkage_path.write_text(json.dumps(linkage), encoding="utf-8")
    rejected = prospective_acceptance_status(tmp_path, policy, linkage_review_path=linkage_path)
    assert rejected["acceptance_complete"] is True
    assert rejected["acceptance_checks"]["maximum_wrong_person_events"] is False
    assert rejected["pass"] is False


def test_prospective_linkage_review_packet_renders_verified_camera_context_without_deciding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = "20260914_080000_abcd"
    event_key = f"{session_id}:passage:event-1"
    policy = tmp_path / "policy.json"
    policy.write_text("{}", encoding="utf-8")
    selection = tmp_path / "selection.json"
    selection.write_text(
        json.dumps(
            {
                "selected_media": [
                    {
                        "session_id": session_id,
                        "files": {
                            "camera_a.mp4": {"bytes": 1, "sha256": "a" * 64},
                            "camera_b.mp4": {"bytes": 1, "sha256": "b" * 64},
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    media = tmp_path / "media"
    (media / session_id).mkdir(parents=True)

    acceptance = {
        "acceptance_checks": {"score_coverage_complete": True},
        "linkage_review": {
            "template": {
                "schema_version": 1,
                "prospective_policy_sha256": "p" * 64,
                "candidate_sha256": "c" * 64,
                "truth_sha256s": ["t" * 64],
                "score_artifact_sha256s": ["s" * 64],
                "review_complete": False,
                "links": [
                    {
                        "event_key": event_key,
                        "session_id": session_id,
                        "event_id": "passage:event-1",
                        "direction": "entry",
                        "clip_interval_seconds": [1.0, 1.2],
                        "source": {"slot_id": "B", "track_id": 7},
                        "arrival": {"slot_id": "A", "track_id": 9},
                        "same_physical_person": None,
                        "review_note": "",
                    }
                ],
            }
        },
    }
    monkeypatch.setattr(harness, "prospective_acceptance_status", lambda *_a, **_k: acceptance)
    monkeypatch.setattr(
        harness,
        "prospective_audit_status",
        lambda *_a, **_k: {"audits": [{"path": str(selection)}]},
    )
    monkeypatch.setattr(
        harness,
        "verify_truth_media",
        lambda *_a, **_k: {"passed": True, "mismatches": []},
    )

    opened: list[str] = []

    class FakeCapture:
        def __init__(self, path: str) -> None:
            opened.append(path)
            self.frames = [np.full((32, 32, 3), index, dtype=np.uint8) for index in range(60)]
            self.position = 0

        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == harness.cv2.CAP_PROP_FPS:
                return 15.0
            if prop == harness.cv2.CAP_PROP_FRAME_COUNT:
                return float(len(self.frames))
            return 0.0

        def set(self, prop: int, value: float) -> bool:
            if prop == harness.cv2.CAP_PROP_POS_FRAMES:
                self.position = int(value)
            return True

        def read(self):
            if self.position < 0 or self.position >= len(self.frames):
                return False, None
            frame = self.frames[self.position].copy()
            self.position += 1
            return True, frame

        def release(self) -> None:
            return None

    monkeypatch.setattr(harness.cv2, "VideoCapture", FakeCapture)
    output_dir = tmp_path / "linkage_packet"

    packet = build_prospective_linkage_review_packet(
        tmp_path,
        policy,
        media,
        output_dir,
        context_seconds=0.5,
    )

    assert packet["event_count"] == 1
    assert packet["authoritative_for_actor_linkage"] is False
    assert packet["reviewer_decision_required"] is True
    assert len(opened) == 2
    row = packet["review_queue"][0]
    assert row["event_key"] == event_key
    assert Path(row["review_sheet_path"]).is_file()
    assert "same_physical_person" not in row
    assert "-SamePersonEventKey" in row["same_person_argument"]
    assert "-WrongPersonEventKey" in row["wrong_person_argument"]

    reused = build_prospective_linkage_review_packet(
        tmp_path,
        policy,
        media,
        output_dir,
        context_seconds=0.5,
    )
    assert reused["reused"] is True
    assert len(opened) == 2


def test_prospective_linkage_review_packet_refuses_before_score_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        harness,
        "prospective_acceptance_status",
        lambda *_a, **_k: {
            "acceptance_checks": {"score_coverage_complete": False},
            "linkage_review": {"template": {"links": []}},
        },
    )
    with pytest.raises(RuntimeError, match="complete prospective score coverage"):
        build_prospective_linkage_review_packet(
            tmp_path,
            tmp_path / "policy.json",
            tmp_path / "media",
            tmp_path / "packet",
        )


def test_prospective_acceptance_does_not_turn_unopened_candidate_output_into_misses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = "20260911_080000_abcd"
    policy = tmp_path / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "candidate": {"candidate_id": "candidate-v32", "sha256": "c" * 64},
                "acceptance": {
                    "minimum_truth_crossings": 1,
                    "minimum_recall": 0.8,
                    "minimum_recall_wilson_lower95": 0.0,
                    "minimum_precision": 0.98,
                    "maximum_wrong_person_events": 0,
                    "maximum_wrong_direction_events": 0,
                    "maximum_unclassified_events": 0,
                },
            }
        ),
        encoding="utf-8",
    )
    prospective = {
        "summary": {
            "chain_error_count": 0,
            "truth_cutoff_session_id": None,
            "candidate_blind_truth_ready_for_scoring": False,
        },
        "stopping_contract_errors": [],
        "collection_closure": None,
        "capture_contract_violations": {"selected_sessions": {}},
        "audits": [
            {
                "path": "selection.json",
                "session_ids": [session_id],
                "valid_qualification_artifacts": [],
                "truth_artifacts": [
                    {
                        "sha256": "t" * 64,
                        "crossings": [{"truth_id": "T001", "session_id": session_id}],
                    }
                ],
                "valid_score_artifacts": [],
            }
        ],
    }
    monkeypatch.setattr(harness, "prospective_audit_status", lambda *_args, **_kwargs: prospective)

    pending = prospective_acceptance_status(tmp_path, policy)

    assert pending["score_coverage"]["missing_session_ids"] == [session_id]
    assert pending["acceptance_checks"]["score_coverage_complete"] is False
    assert pending["score"]["truth_crossings"] == 1
    assert pending["score"]["true_positive"] is None
    assert pending["score"]["false_positive"] is None
    assert pending["score"]["false_negative"] is None
    assert pending["score"]["recall"] is None
    assert pending["score"]["precision"] is None
    assert pending["acceptance_checks"]["minimum_truth_crossings"] is True
    assert pending["acceptance_checks"]["minimum_recall"] is None
    assert pending["acceptance_checks"]["minimum_precision"] is None
    assert pending["acceptance_checks"]["maximum_wrong_direction_events"] is None
    assert pending["acceptance_checks"]["maximum_unclassified_events"] is None
    assert pending["acceptance_checks"]["maximum_wrong_person_events"] is None
    assert pending["linkage_review"]["complete"] is False
    assert pending["acceptance_complete"] is False
    assert pending["pass"] is None

    compact = prospective_acceptance_status(tmp_path, policy, compact=True)
    assert compact["truth"]["crossings"] == 1
    assert compact["scoring"]["candidate_output_opened"] is False
    assert compact["scoring"]["coverage_complete"] is False
    assert compact["scoring"]["required_session_count"] == 1
    assert compact["scoring"]["missing_session_count"] == 1
    assert compact["next_action"] == "continue_candidate_blind_collection_and_review"


def test_prospective_score_plan_refuses_before_closed_truth_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"candidate": {"sha256": "c" * 64}}), encoding="utf-8")
    monkeypatch.setattr(
        harness,
        "prospective_audit_status",
        lambda *_args, **_kwargs: {
            "summary": {
                "chain_error_count": 0,
                "truth_cutoff_session_id": "",
                "candidate_blind_truth_ready_for_scoring": False,
            },
            "stopping_contract_errors": [],
            "collection_closure": None,
            "audits": [],
        },
    )

    plan = prospective_score_plan(tmp_path, policy)

    assert plan["eligible"] is False
    assert plan["pending_score_selection_count"] == 0
    assert "prospective collection is not closed at the truth target" in plan["errors"]
    assert "candidate-blind truth is not ready for scoring" in plan["errors"]


def test_prospective_score_plan_chooses_terminal_exhaustive_upgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"candidate": {"sha256": "c" * 64}}), encoding="utf-8")
    session_id = "20260914_080000_abcd"
    selection = tmp_path / "selection.json"
    selection.write_text("{}", encoding="utf-8")
    sampled_truth = tmp_path / "sampled_truth.json"
    sampled_truth.write_text("{}", encoding="utf-8")
    exhaustive_truth = tmp_path / "exhaustive_truth.json"
    exhaustive_truth.write_text("{}", encoding="utf-8")
    sampled_row = {
        "path": str(sampled_truth),
        "sha256": "1" * 64,
        "reviewed_session_ids": [session_id],
        "reviewed_segments": [
            {"session_id": session_id, "exhaustive_for_physical_crossings": False}
        ],
        "crossings": [{"truth_id": "truth-1", "session_id": session_id}],
    }
    exhaustive_row = {
        "path": str(exhaustive_truth),
        "sha256": "2" * 64,
        "reviewed_session_ids": [session_id],
        "reviewed_segments": [
            {"session_id": session_id, "exhaustive_for_physical_crossings": True}
        ],
        "crossings": [{"truth_id": "truth-1", "session_id": session_id}],
    }
    monkeypatch.setattr(
        harness,
        "prospective_audit_status",
        lambda *_args, **_kwargs: {
            "summary": {
                "chain_error_count": 0,
                "truth_cutoff_session_id": session_id,
                "candidate_blind_truth_ready_for_scoring": True,
            },
            "stopping_contract_errors": [],
            "collection_closure": {"last_included_session_id": session_id},
            "audits": [
                {
                    "path": str(selection),
                    "sha256": "a" * 64,
                    "truth_artifacts": [sampled_row, exhaustive_row],
                    "valid_score_artifacts": [],
                    "valid_qualification_artifacts": [],
                }
            ],
        },
    )

    plan = prospective_score_plan(tmp_path, policy)

    assert plan["eligible"] is True
    assert plan["pending_score_selection_count"] == 1
    assert plan["tasks"][0]["truth"]["path"] == str(exhaustive_truth)
    assert plan["tasks"][0]["session_ids"] == [session_id]
    assert plan["tasks"][0]["score_output"].endswith(
        f"prospective_live_score_{session_id}_{'a' * 12}_v1.json"
    )


def test_prospective_score_plan_skips_faults_and_already_scored_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"candidate": {"sha256": "c" * 64}}), encoding="utf-8")
    cutoff = "20260914_090000_abcd"
    monkeypatch.setattr(
        harness,
        "prospective_audit_status",
        lambda *_args, **_kwargs: {
            "summary": {
                "chain_error_count": 0,
                "truth_cutoff_session_id": cutoff,
                "candidate_blind_truth_ready_for_scoring": True,
            },
            "stopping_contract_errors": [],
            "collection_closure": {"last_included_session_id": cutoff},
            "audits": [
                {
                    "path": "fault-selection.json",
                    "truth_artifacts": [],
                    "valid_score_artifacts": [],
                    "valid_qualification_artifacts": [{"path": "fault.json"}],
                },
                {
                    "path": "scored-selection.json",
                    "truth_artifacts": [],
                    "valid_score_artifacts": [{"path": "score.json"}],
                    "valid_qualification_artifacts": [],
                },
            ],
        },
    )

    plan = prospective_score_plan(tmp_path, policy)

    assert plan["eligible"] is True
    assert plan["pending_score_selection_count"] == 0
    assert plan["pure_acquisition_fault_selection_count"] == 1
    assert plan["already_scored_selection_count"] == 1


def test_freeze_prospective_linkage_review_requires_exact_event_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = tmp_path / "policy.json"
    policy.write_text("{}", encoding="utf-8")
    event_a = "20260914_080000_abcd:event-a"
    event_b = "20260914_081000_efgh:event-b"
    pending = {
        "acceptance_checks": {"score_coverage_complete": True},
        "linkage_review": {
            "complete": False,
            "artifact": None,
            "template": {
                "schema_version": 1,
                "evidence_class": "post-score prospective passage actor-linkage review",
                "prospective_policy_sha256": "p" * 64,
                "candidate_sha256": "c" * 64,
                "truth_sha256s": ["t" * 64],
                "score_artifact_sha256s": ["s" * 64],
                "review_complete": False,
                "links": [
                    {"event_key": event_a, "same_physical_person": None, "review_note": ""},
                    {"event_key": event_b, "same_physical_person": None, "review_note": ""},
                ],
            },
        },
    }

    def fake_acceptance(*_args, linkage_review_path=None, **_kwargs):
        if linkage_review_path is not None:
            frozen = json.loads(Path(linkage_review_path).read_text(encoding="utf-8"))
            assert frozen["review_complete"] is True
        return pending

    monkeypatch.setattr(harness, "prospective_acceptance_status", fake_acceptance)
    output = tmp_path / "linkage.json"

    with pytest.raises(RuntimeError, match="missing"):
        freeze_prospective_linkage_review(
            tmp_path,
            policy,
            output,
            same_person_event_keys=[event_a],
            wrong_person_event_keys=[],
            confirm_reviewed_all_events=True,
        )

    review = freeze_prospective_linkage_review(
        tmp_path,
        policy,
        output,
        same_person_event_keys=[event_a],
        wrong_person_event_keys=[event_b],
        confirm_reviewed_all_events=True,
    )

    assert review["reused"] is False
    rows = {row["event_key"]: row for row in review["links"]}
    assert rows[event_a]["same_physical_person"] is True
    assert rows[event_b]["same_physical_person"] is False


def test_score_live_reuses_exact_existing_artifact_without_rescoring(tmp_path: Path) -> None:
    selection = tmp_path / "selection.json"
    selection.write_text("{}", encoding="utf-8")
    selection_sha = harness._sha256_text(selection)
    truth = tmp_path / "truth.json"
    truth.write_text(
        json.dumps({"selection": {"sha256": selection_sha}, "reviewed_segments": []}),
        encoding="utf-8",
    )
    output = tmp_path / "score.json"
    existing = {
        "schema_version": 1,
        "evidence_class": "post-truth actual saved live passage pilot score",
        "selection": {"path": str(selection), "sha256": selection_sha},
        "truth": {"path": str(truth), "sha256": harness._sha256_text(truth)},
        "score": {"truth_crossings": 1},
    }
    output.write_text(json.dumps(existing), encoding="utf-8")

    result = score_live(selection, truth, tmp_path / "missing-media-is-never-opened", output)

    assert result["reused"] is True
    assert result["score"]["truth_crossings"] == 1

    different_truth = tmp_path / "different_truth.json"
    different_truth.write_text(
        json.dumps(
            {
                "selection": {"sha256": selection_sha},
                "reviewed_segments": [],
                "note": "different frozen truth",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="refusing to rewrite existing live score artifact"):
        score_live(
            selection,
            different_truth,
            tmp_path / "missing-media-is-never-opened",
            output,
        )


def _event(event_id: str, direction: str, start: str, finish: str) -> dict:
    return {
        "event_id": event_id,
        "direction": direction,
        "status": "confirmed",
        "wall_interval_utc": [start, finish],
        "source": {"slot_id": "B" if direction == "entry" else "A", "track_id": 1},
        "arrival": {"slot_id": "A" if direction == "entry" else "B", "track_id": 2},
    }


def _clip_event(
    event_id: str,
    direction: str,
    start: float,
    finish: float,
    *,
    source_clip: float | None = None,
    arrival_clip: float | None = None,
) -> dict:
    return {
        "event_id": event_id,
        "direction": direction,
        "status": "confirmed",
        "clip_interval_seconds": [start, finish],
        "source_clip_seconds": start if source_clip is None else source_clip,
        "arrival_clip_seconds": finish if arrival_clip is None else arrival_clip,
        "source": {"slot_id": "B" if direction == "entry" else "A", "track_id": 1},
        "arrival": {"slot_id": "A" if direction == "entry" else "B", "track_id": 2},
    }


def test_score_events_matches_and_counts_negative_false_event() -> None:
    segments = [
        {
            "segment_id": "R0001",
            "session_id": "s1",
            "review_window_utc": "2026-09-08T00:00:00+00:00/2026-09-08T00:01:00+00:00",
            "target_fps": 15.0,
            "review_mode": "every_saved_frame",
            "exhaustive_for_physical_crossings": True,
        },
        {
            "segment_id": "R0002",
            "session_id": "s2",
            "review_window_utc": "2026-09-08T01:00:00+00:00/2026-09-08T01:01:00+00:00",
            "target_fps": 15.0,
            "review_mode": "every_saved_frame",
            "exhaustive_for_physical_crossings": True,
        },
    ]
    crossings = [
        {
            "truth_id": "t1",
            "session_id": "s1",
            "direction": "entry",
            "time_window_utc": "2026-09-08T00:00:20+00:00/2026-09-08T00:00:25+00:00",
        }
    ]
    events = {
        "s1": [_event("e1", "entry", "2026-09-08T00:00:21+00:00", "2026-09-08T00:00:24+00:00")],
        "s2": [_event("e2", "exit", "2026-09-08T01:00:30+00:00", "2026-09-08T01:00:31+00:00")],
    }
    score = score_events(crossings, segments, events)
    assert score["true_positive"] == 1
    assert score["false_positive"] == 1
    assert score["false_negative"] == 0
    assert score["precision"] == pytest.approx(0.5)
    assert score["recall"] == pytest.approx(1.0)
    by_session = {row["session_id"]: row for row in score["session_scores"]}
    assert by_session["s1"]["truth_crossings"] == 1
    assert by_session["s1"]["true_positive"] == 1
    assert by_session["s1"]["false_positive"] == 0
    assert by_session["s2"]["truth_crossings"] == 0
    assert by_session["s2"]["false_positive"] == 1


def test_score_events_counts_one_logical_event_once_across_recorder_rotations() -> None:
    segments = [
        {
            "segment_id": "R0001",
            "session_id": "s1",
            "coordinate_system": "clip_source_relative_v1",
            "clip_window_seconds": [0.0, 10.0],
            "target_fps": 15.0,
            "review_mode": "every_saved_frame",
        },
        {
            "segment_id": "R0002",
            "session_id": "s2",
            "coordinate_system": "clip_source_relative_v1",
            "clip_window_seconds": [0.0, 10.0],
            "target_fps": 15.0,
            "review_mode": "every_saved_frame",
        },
    ]
    crossings = [
        {
            "truth_id": "t1",
            "session_id": "s1",
            "coordinate_system": "clip_source_relative_v1",
            "direction": "entry",
            "clip_window_seconds": [4.0, 5.5],
        }
    ]
    events = {
        "s1": [_clip_event("passage:run-a:7", "entry", 4.2, 5.0)],
        # The same confirmed event is copied into the next physical recorder
        # segment after a file rotation. Its clip coordinate is local to s2.
        "s2": [_clip_event("passage:run-a:7", "entry", -0.4, 0.4)],
    }

    score = score_events(crossings, segments, events)

    assert score["observed_emitted_events"] == 1
    assert score["true_positive"] == 1
    assert score["false_positive"] == 0
    assert score["unclassified_event_count"] == 0
    assert score["precision"] == pytest.approx(1.0)
    assert score["matches"][0]["observed_sessions"] == ["s1", "s2"]
    by_session = {row["session_id"]: row for row in score["session_scores"]}
    assert by_session["s1"]["observed_event_ids"] == ["passage:run-a:7"]
    assert by_session["s2"]["observed_event_ids"] == ["passage:run-a:7"]
    assert by_session["s1"]["true_positive"] == 1
    assert by_session["s2"]["true_positive"] == 0


def test_score_events_reports_wrong_direction() -> None:
    segments = [
        {
            "segment_id": "R0001",
            "session_id": "s1",
            "review_window_utc": "2026-09-08T00:00:00+00:00/2026-09-08T00:01:00+00:00",
        }
    ]
    crossings = [
        {
            "truth_id": "t1",
            "session_id": "s1",
            "direction": "entry",
            "time_window_utc": "2026-09-08T00:00:20+00:00/2026-09-08T00:00:25+00:00",
        }
    ]
    events = {"s1": [_event("e1", "exit", "2026-09-08T00:00:21+00:00", "2026-09-08T00:00:24+00:00")]}
    score = score_events(crossings, segments, events)
    assert score["true_positive"] == 0
    assert score["false_positive"] == 1
    assert score["false_negative"] == 1
    assert len(score["wrong_direction_events"]) == 1


def test_zero_false_wilson_needs_73_events_for_five_percent_upper_bound() -> None:
    assert _wilson(0, 72)[1] > 0.05
    assert _wilson(0, 73)[1] <= 0.05


def test_recall_evidence_target_reports_minimum_perfect_detection_denominator() -> None:
    target = recall_evidence_target(0.8)
    assert target["minimum_truth_crossings"] > 1
    assert target["minimum_true_positive"] == target["minimum_truth_crossings"]
    assert target["recall_wilson_lower95"] >= 0.8
    previous_lower = _wilson(
        target["minimum_truth_crossings"] - 1,
        target["minimum_truth_crossings"] - 1,
    )[0]
    assert previous_lower < 0.8


@pytest.mark.parametrize("value", [0.0, 1.0, -0.1, 1.1])
def test_recall_evidence_target_rejects_invalid_bounds(value: float) -> None:
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        recall_evidence_target(value)


def test_score_events_does_not_invent_perfect_rates_without_denominators() -> None:
    segments = [{
        "segment_id": "R0001",
        "session_id": "s1",
        "review_window_utc": "2026-09-08T00:00:00+00:00/2026-09-08T00:01:00+00:00",
        "exhaustive_for_physical_crossings": True,
    }]
    score = score_events([], segments, {"s1": []})
    assert score["precision"] is None
    assert score["recall"] is None
    assert score["precision_wilson_lower95"] is None
    assert score["recall_wilson_lower95"] is None
    assert score["false_event_wilson_upper95"] is None


def test_legacy_exhaustive_flag_without_every_frame_review_fails_closed() -> None:
    segments = [{
        "segment_id": "R0001",
        "session_id": "s1",
        "review_window_utc": "2026-09-08T00:00:00+00:00/2026-09-08T00:01:00+00:00",
        "target_fps": 15.0,
        # Legacy artifacts may carry this old boolean without review_mode.
        "exhaustive_for_physical_crossings": True,
    }]
    events = {
        "s1": [_event("e1", "exit", "2026-09-08T00:00:20+00:00", "2026-09-08T00:00:21+00:00")]
    }

    score = score_events([], segments, events)

    assert score["false_positive"] == 0
    assert score["unclassified_event_count"] == 1
    assert score["precision"] is None
    assert score["false_event_wilson_upper95"] is None


def test_nonexhaustive_segment_does_not_turn_unmatched_event_into_false_positive() -> None:
    segments = [{
        "segment_id": "R0001",
        "session_id": "s1",
        "review_window_utc": "2026-09-08T00:00:00+00:00/2026-09-08T00:01:00+00:00",
        "exhaustive_for_physical_crossings": False,
    }]
    events = {
        "s1": [_event("e1", "entry", "2026-09-08T00:00:20+00:00", "2026-09-08T00:00:24+00:00")]
    }

    score = score_events([], segments, events)

    assert score["false_positive"] == 0
    assert score["observed_emitted_events"] == 1
    assert score["emitted_events"] == 0
    assert score["unclassified_event_count"] == 1
    assert len(score["unclassified_events"]) == 1
    assert score["precision"] is None
    assert score["false_event_wilson_upper95"] is None


def test_physical_crossing_exhaustiveness_requires_high_rate_and_every_frame_review() -> None:
    assert _saved_media_supports_exhaustive_physical_truth({"target_fps": 15.0}) is True
    assert _saved_media_supports_exhaustive_physical_truth({"target_fps": 30.0}) is True
    assert _saved_media_supports_exhaustive_physical_truth({"target_fps": 2.0}) is False
    assert _exhaustive_for_physical_crossings({"target_fps": 15.0, "review_mode": "every_saved_frame"}) is True
    assert _exhaustive_for_physical_crossings({"target_fps": 30.0, "review_mode": "every_saved_frame"}) is True
    assert _exhaustive_for_physical_crossings({"target_fps": 15.0, "review_mode": "sampled"}) is False
    assert _exhaustive_for_physical_crossings({"target_fps": 2.0, "review_mode": "every_saved_frame"}) is False
    assert _exhaustive_for_physical_crossings({}) is False



def _write_selection(path: Path, *, target_fps: float) -> None:
    session = {
        "session_id": "s1",
        "started_at": "2026-09-08T00:00:00+00:00",
        "finished_at": "2026-09-08T00:01:00+00:00",
        "target_fps": target_fps,
    }
    path.write_text(
        json.dumps(
            {
                "shards": {
                    "chronological_coverage": {
                        "windows": [
                            {
                                "window_id": "W001",
                                "started_at": session["started_at"],
                                "finished_at": session["finished_at"],
                                "sessions": [session],
                            }
                        ]
                    },
                    "high_cadence_enrichment": {"sessions": []},
                }
            }
        ),
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("target_fps", "review_mode", "expected_exhaustive", "expected_release_evidence"),
    [
        (2.0, "every_saved_frame", False, False),
        (15.0, "sampled", False, False),
        (15.0, "every_saved_frame", True, True),
    ],
)
def test_freeze_truth_binds_exhaustiveness_to_saved_cadence_and_review_mode(
    tmp_path: Path,
    target_fps: float,
    review_mode: str,
    expected_exhaustive: bool,
    expected_release_evidence: bool,
) -> None:
    selection = tmp_path / "selection.json"
    annotations = tmp_path / "annotations.json"
    truth_path = tmp_path / "truth.json"
    _write_selection(selection, target_fps=target_fps)

    payload = build_truth_template(selection, annotations)
    payload["review_complete"] = True
    payload["segments"][0]["reviewed"] = True
    payload["segments"][0]["review_mode"] = review_mode
    annotations.write_text(json.dumps(payload), encoding="utf-8")

    truth = freeze_truth(selection, annotations, truth_path)

    assert truth["reviewed_segments"][0]["exhaustive_for_physical_crossings"] is expected_exhaustive
    assert truth["summary"]["exhaustive_reviewed_segments"] == int(expected_exhaustive)
    assert truth["summary"]["nonexhaustive_reviewed_segments"] == int(not expected_exhaustive)
    assert truth["claims"]["pilot_release_evidence_supported"] is expected_release_evidence


def test_truth_template_defaults_to_sampled_nonexhaustive_review(tmp_path: Path) -> None:
    selection = tmp_path / "selection.json"
    annotations = tmp_path / "annotations.json"
    _write_selection(selection, target_fps=15.0)

    payload = build_truth_template(selection, annotations)
    segment = payload["segments"][0]

    assert segment["review_mode"] == "sampled"
    assert segment["saved_media_supports_exhaustive_physical_truth"] is True
    assert segment["exhaustive_for_physical_crossings"] is False


def test_score_live_explains_missing_post_truth_files(tmp_path: Path) -> None:
    selection = tmp_path / "selection.json"
    truth = tmp_path / "truth.json"
    _write_selection(selection, target_fps=15.0)
    selection_sha = harness._sha256_text(selection)
    truth.write_text(
        json.dumps(
            {
                "selection": {"sha256": selection_sha},
                "reviewed_segments": [
                    {
                        "segment_id": "R0001",
                        "session_id": "s1",
                        "review_window_utc": "2026-09-08T00:00:00+00:00/2026-09-08T00:01:00+00:00",
                        "target_fps": 15.0,
                        "review_mode": "every_saved_frame",
                    }
                ],
                "crossings": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="post-truth live output is missing") as exc:
        score_live(selection, truth, tmp_path / "media", tmp_path / "score.json")

    message = str(exc.value)
    assert "s1/manifest.json" in message
    assert "pilot-passage fetch-live" in message


def test_score_live_names_missing_manifest_declared_compressed_sidecar(tmp_path: Path) -> None:
    selection = tmp_path / "selection.json"
    truth = tmp_path / "truth.json"
    _write_selection(selection, target_fps=15.0)
    selection_sha = harness._sha256_text(selection)
    truth.write_text(
        json.dumps(
            {
                "selection": {"sha256": selection_sha},
                "reviewed_segments": [
                    {
                        "segment_id": "R0001",
                        "session_id": "s1",
                        "review_window_utc": "2026-09-08T00:00:00+00:00/2026-09-08T00:01:00+00:00",
                        "target_fps": 15.0,
                        "review_mode": "every_saved_frame",
                    }
                ],
                "crossings": [],
            }
        ),
        encoding="utf-8",
    )
    session = tmp_path / "media" / "s1"
    session.mkdir(parents=True)
    (session / "manifest.json").write_text(
        json.dumps({"samples_file": "samples.jsonl.gz"}), encoding="utf-8"
    )

    with pytest.raises(RuntimeError, match="post-truth live output is missing") as exc:
        score_live(selection, truth, tmp_path / "media", tmp_path / "score.json")

    assert "s1/samples.jsonl.gz" in str(exc.value)


def test_score_live_reverifies_frozen_truth_media_before_candidate_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit = _make_media_only_session(tmp_path / "media", "20260909_001000_deadbeef")
    (audit / VALIDATION_AUDIT_MARKER).touch()
    monkeypatch.setattr(
        harness,
        "_probe_video_file",
        lambda path: {
            "ok": True,
            "fps": 15.0,
            "frames": 150,
            "duration_seconds": 10.0,
            "bytes": path.stat().st_size,
        },
    )
    selection = tmp_path / "selection.json"
    freeze_media_selection(
        recording_root=audit.parent,
        output_path=selection,
        seed="score-media-reverify-v1",
        start=None,
        finish=None,
        minimum_fps=15.0,
        audit_only=True,
        session_ids=[audit.name],
    )
    truth = tmp_path / "truth.json"
    truth.write_text(
        json.dumps(
            {
                "selection": {"sha256": harness._sha256_text(selection)},
                "reviewed_segments": [
                    {
                        "segment_id": "R0001",
                        "session_id": audit.name,
                        "coordinate_system": "clip_source_relative_v1",
                        "clip_window_seconds": [0.0, 10.0],
                        "target_fps": 15.0,
                        "review_mode": "every_saved_frame",
                    }
                ],
                "crossings": [],
            }
        ),
        encoding="utf-8",
    )
    (audit / "manifest.json").write_text("{}", encoding="utf-8")
    (audit / "samples.jsonl").write_text("\n", encoding="utf-8")
    (audit / "timing.jsonl").write_text("tampered\n", encoding="utf-8")
    called = False

    def fake_live_events(*_args, **_kwargs):
        nonlocal called
        called = True
        return [], {}

    monkeypatch.setattr(harness, "_session_live_events", fake_live_events)
    with pytest.raises(RuntimeError, match="frozen truth media verification failed"):
        score_live(selection, truth, audit.parent, tmp_path / "score.json")
    assert called is False


def test_boundary_straddling_event_is_unclassified_not_false_positive() -> None:
    segments = [
        {
            "segment_id": "R0001",
            "session_id": "s1",
            "review_window_utc": "2026-09-08T00:00:00+00:00/2026-09-08T00:01:00+00:00",
            "exhaustive_for_physical_crossings": True,
        }
    ]
    events = {
        "s1": [
            _event(
                "e1",
                "exit",
                "2026-09-07T23:59:59+00:00",
                "2026-09-08T00:00:01+00:00",
            )
        ]
    }

    score = score_events([], segments, events)

    assert score["observed_emitted_events"] == 1
    assert score["false_positive"] == 0
    assert score["emitted_events"] == 0
    assert score["unclassified_event_count"] == 1
    assert score["precision"] is None
    assert score["false_event_wilson_upper95"] is None
    assert "not fully contained" in score["unclassified_events"][0]["unclassified_reason"]


def test_fully_contained_event_remains_classifiable_false_positive() -> None:
    segments = [
        {
            "segment_id": "R0001",
            "session_id": "s1",
            "review_window_utc": "2026-09-08T00:00:00+00:00/2026-09-08T00:01:00+00:00",
            "target_fps": 15.0,
            "review_mode": "every_saved_frame",
            "exhaustive_for_physical_crossings": True,
        }
    ]
    events = {
        "s1": [_event("e1", "exit", "2026-09-08T00:00:20+00:00", "2026-09-08T00:00:21+00:00")]
    }

    score = score_events([], segments, events)

    assert score["false_positive"] == 1
    assert score["unclassified_event_count"] == 0


def test_clip_relative_scoring_preserves_boundary_and_false_positive_rules() -> None:
    segments = [
        {
            "segment_id": "R0001",
            "session_id": "s1",
            "coordinate_system": "clip_source_relative_v1",
            "clip_window_seconds": [0.0, 10.0],
            "review_window_utc": "2026-09-08T00:00:00+00:00/2026-09-08T00:00:10+00:00",
            "target_fps": 15.0,
            "review_mode": "every_saved_frame",
        }
    ]
    crossings = [
        {
            "truth_id": "t1",
            "session_id": "s1",
            "coordinate_system": "clip_source_relative_v1",
            "direction": "entry",
            "clip_window_seconds": [4.0, 5.0],
        }
    ]
    events = {
        "s1": [
            _clip_event("hit", "entry", 4.1, 4.8),
            _clip_event("false", "exit", 7.0, 8.0),
            _clip_event("boundary", "exit", -0.25, 0.25),
        ]
    }

    score = score_events(crossings, segments, events)

    assert score["true_positive"] == 1
    assert score["false_positive"] == 1
    assert score["unclassified_event_count"] == 1
    assert score["observed_emitted_events"] == 3
    assert score["precision"] is None



def _make_media_only_session(root: Path, session_id: str) -> Path:
    session = root / session_id
    session.mkdir(parents=True)
    (session / "camera_a.mp4").write_bytes(b"camera-a")
    (session / "camera_b.mp4").write_bytes(b"camera-b")
    timing_rows = []
    for index in range(150):
        source_offset_ms = 120.0 + index * (1000.0 / 15.0)
        timing_rows.append(
            json.dumps(
                {
                    "sample_index": index,
                    "video_index": index,
                    "anchor_wall_time": "2026-09-08T17:10:00.250+00:00",
                    "pair_source_offset_ms": source_offset_ms,
                    "observed_wall_offset_ms": source_offset_ms + 5.0,
                    "wall_clock_error_ms": 2.0,
                    "encoded_at_seconds": index / 15.0,
                }
            )
        )
    (session / "timing.jsonl").write_text("\n".join(timing_rows) + "\n", encoding="utf-8")
    # A strict pre-truth path must not depend on this file being readable or valid.
    (session / "manifest.json").write_text("{definitely-not-json", encoding="utf-8")
    (session / "samples.jsonl").write_text("candidate-derived-data-must-not-be-read\n", encoding="utf-8")
    return session


def test_media_census_uses_only_session_names_and_paired_media_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    high = _make_media_only_session(tmp_path, "20260909_001000_deadbeef")
    low = _make_media_only_session(tmp_path, "20260909_001500_feedface")
    incomplete = _make_media_only_session(tmp_path, "20260909_002000_1234abcd")

    def fake_probe(path: Path) -> dict:
        if path.parent == incomplete and path.name == "camera_b.mp4":
            return {"ok": False, "error": "unreadable_or_unfinalized"}
        fps = 15.0 if path.parent == high else 2.0
        frames = 150 if fps == 15.0 else 20
        return {
            "ok": True,
            "fps": fps,
            "frames": frames,
            "duration_seconds": frames / fps,
            "bytes": path.stat().st_size,
        }

    monkeypatch.setattr(harness, "_probe_video_file", fake_probe)
    census = media_census(tmp_path, minimum_fps=15.0)

    assert census["summary"] == {
        "session_count": 3,
        "complete_session_count": 2,
        "high_cadence_session_count": 1,
        "validation_audit_session_count": 0,
        "validation_audit_completed_session_count": 0,
        "complete_session_fps_distribution": {"2.0": 1, "15.0": 1},
    }
    rows = {row["session_id"]: row for row in census["sessions"]}
    assert rows[high.name]["high_cadence_eligible"] is True
    assert rows[low.name]["high_cadence_eligible"] is False
    assert rows[incomplete.name]["complete_for_blind_review"] is False
    assert rows[high.name]["local_started_at"].startswith("2026-09-09T00:10:00+07:00")


def test_freeze_media_selection_is_review_compatible_and_omits_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    high = _make_media_only_session(tmp_path, "20260909_001000_deadbeef")
    _make_media_only_session(tmp_path, "20260909_001500_feedface")
    selection_path = tmp_path / "selection.json"

    def fake_probe(path: Path) -> dict:
        fps = 15.0 if path.parent == high else 2.0
        frames = 150 if fps == 15.0 else 20
        return {
            "ok": True,
            "fps": fps,
            "frames": frames,
            "duration_seconds": frames / fps,
            "bytes": path.stat().st_size,
        }

    monkeypatch.setattr(harness, "_probe_video_file", fake_probe)
    result = freeze_media_selection(
        recording_root=tmp_path,
        output_path=selection_path,
        seed="strict-media-test-v1",
        start=None,
        finish=None,
        minimum_fps=15.0,
        session_count=8,
    )

    plan = json.loads(selection_path.read_text(encoding="utf-8"))
    assert result["summary"]["high_cadence_session_count"] == 1
    assert plan["selection_policy"]["manifest_opened_for_selection"] is False
    assert plan["selection_policy"]["samples_opened_for_selection"] is False
    assert plan["selection_policy"]["directory_timestamp_used_as_exact_review_clock"] is False
    assert plan["shards"]["chronological_coverage"]["windows"] == []
    selected = plan["shards"]["high_cadence_enrichment"]["sessions"][0]
    assert selected["session_id"] == high.name
    assert selected["coordinate_system"] == "clip_source_relative_v1"
    assert selected["clip_window_seconds"] == [0.0, 10.0]
    assert selected["frame_window"] == [0, 150]
    assert selected["source_origin_ms"] == 120.0
    assert selected["started_at"] == "2026-09-08T17:10:00.000+00:00"
    assert selected["finished_at"] == "2026-09-08T17:10:10.000+00:00"
    assert selected["source_timing_continuous"] is True
    assert set(plan["selected_media"][0]["files"]) == {"camera_a.mp4", "camera_b.mp4", "timing.jsonl"}

    annotations_path = tmp_path / "annotations.json"
    annotations = build_truth_template(selection_path, annotations_path)
    assert len(annotations["segments"]) == 1
    assert annotations["segments"][0]["target_fps"] == 15.0
    assert annotations["segments"][0]["coordinate_system"] == "clip_source_relative_v1"
    assert annotations["segments"][0]["clip_window_seconds"] == [0.0, 10.0]
    assert selected["pre_truth_provenance"] == "legacy_or_unknown_completion"
    assert selected["truth_scope"] == "positive_discovery_only"
    assert annotations["segments"][0]["saved_media_supports_exhaustive_physical_truth"] is False


def test_freeze_media_selection_binds_generic_zero_content_completion_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = _make_media_only_session(tmp_path, "20260909_001000_deadbeef")
    (session / RECORDING_COMPLETE_MARKER).touch()
    monkeypatch.setattr(
        harness,
        "_probe_video_file",
        lambda path: {
            "ok": True,
            "fps": 2.0,
            "frames": 150,
            "duration_seconds": 75.0,
            "bytes": path.stat().st_size,
        },
    )
    selection_path = tmp_path / "selection.json"

    freeze_media_selection(
        recording_root=tmp_path,
        output_path=selection_path,
        seed="generic-complete-v1",
        start=None,
        finish=None,
        minimum_fps=2.0,
        session_ids=[session.name],
    )

    plan = json.loads(selection_path.read_text(encoding="utf-8"))
    selected = plan["shards"]["high_cadence_enrichment"]["sessions"][0]
    files = plan["selected_media"][0]["files"]
    assert selected["truth_scope"] == "positive_discovery_only"
    assert selected["pre_truth_provenance"] == "completed_automatic_recording"
    assert files[RECORDING_COMPLETE_MARKER]["bytes"] == 0
    assert RECORDING_COMPLETE_MARKER in files


def test_low_rate_positive_discovery_keeps_but_marks_source_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = _make_media_only_session(tmp_path, "20260909_001000_deadbeef")
    (session / RECORDING_COMPLETE_MARKER).touch()
    rows = [json.loads(line) for line in (session / "timing.jsonl").read_text(encoding="utf-8").splitlines()]
    for index in range(75, len(rows)):
        rows[index]["pair_source_offset_ms"] += 4000.0
    (session / "timing.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(
        harness,
        "_probe_video_file",
        lambda path: {
            "ok": True,
            "fps": 2.0,
            "frames": 150,
            "duration_seconds": 75.0,
            "bytes": path.stat().st_size,
        },
    )
    selection_path = tmp_path / "selection.json"

    freeze_media_selection(
        recording_root=tmp_path,
        output_path=selection_path,
        seed="generic-complete-gap-positive-v1",
        start=None,
        finish=None,
        minimum_fps=2.0,
        session_ids=[session.name],
    )

    plan = json.loads(selection_path.read_text(encoding="utf-8"))
    selected = plan["shards"]["high_cadence_enrichment"]["sessions"][0]
    assert selected["source_timing_continuous"] is False
    assert selected["max_source_gap_ms"] > selected["source_gap_limit_ms"]
    assert selected["truth_scope"] == "positive_discovery_only"
    assert plan["summary"]["negative_capable_session_count"] == 0
    assert plan["summary"]["positive_discovery_only_session_count"] == 1
    assert plan["summary"]["actual_15plus_fps_session_count"] == 0
    assert plan["summary"]["all_selected_sessions_negative_capable"] is False


def test_high_rate_ordinary_recording_stays_positive_discovery_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = _make_media_only_session(tmp_path, "20260909_001000_deadbeef")
    (session / RECORDING_COMPLETE_MARKER).touch()
    monkeypatch.setattr(
        harness,
        "_probe_video_file",
        lambda path: {
            "ok": True,
            "fps": 15.0,
            "frames": 150,
            "duration_seconds": 10.0,
            "bytes": path.stat().st_size,
        },
    )
    selection_path = tmp_path / "selection.json"

    freeze_media_selection(
        recording_root=tmp_path,
        output_path=selection_path,
        seed="generic-complete-high-rate-v1",
        start=None,
        finish=None,
        minimum_fps=2.0,
        session_ids=[session.name],
    )

    plan = json.loads(selection_path.read_text(encoding="utf-8"))
    selected = plan["shards"]["high_cadence_enrichment"]["sessions"][0]
    assert selected["target_fps"] == 15.0
    assert selected["source_timing_continuous"] is True
    assert selected["pre_truth_provenance"] == "completed_automatic_recording"
    assert selected["truth_scope"] == "positive_discovery_only"
    assert plan["summary"]["negative_capable_session_count"] == 0
    assert plan["summary"]["positive_discovery_only_session_count"] == 1
    assert plan["summary"]["actual_15plus_fps_session_count"] == 1

    annotations = build_truth_template(selection_path, tmp_path / "annotations.json")
    segment = annotations["segments"][0]
    assert segment["pre_truth_provenance"] == "completed_automatic_recording"
    assert segment["saved_media_supports_exhaustive_physical_truth"] is False
    assert segment["exhaustive_for_physical_crossings"] is False


def test_freeze_media_selection_rejects_nonempty_generic_completion_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = _make_media_only_session(tmp_path, "20260909_001000_deadbeef")
    (session / RECORDING_COMPLETE_MARKER).write_text("not-empty", encoding="utf-8")
    monkeypatch.setattr(
        harness,
        "_probe_video_file",
        lambda path: {
            "ok": True,
            "fps": 2.0,
            "frames": 20,
            "duration_seconds": 10.0,
            "bytes": path.stat().st_size,
        },
    )

    with pytest.raises(RuntimeError, match="requested media-only sessions are missing"):
        freeze_media_selection(
            recording_root=tmp_path,
            output_path=tmp_path / "selection.json",
            seed="bad-generic-complete-v1",
            start=None,
            finish=None,
            minimum_fps=2.0,
            session_ids=[session.name],
        )


def test_audit_only_freeze_uses_zero_content_marker_without_opening_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit = _make_media_only_session(tmp_path, "20260909_001000_deadbeef")
    ordinary = _make_media_only_session(tmp_path, "20260909_001500_feedface")
    (audit / VALIDATION_AUDIT_MARKER).touch()

    probed: list[Path] = []

    def fake_probe(path: Path) -> dict:
        probed.append(path)
        return {
            "ok": True,
            "fps": 15.0,
            "frames": 150,
            "duration_seconds": 10.0,
            "bytes": path.stat().st_size,
        }

    monkeypatch.setattr(harness, "_probe_video_file", fake_probe)
    selection_path = tmp_path / "audit-selection.json"
    result = freeze_media_selection(
        recording_root=tmp_path,
        output_path=selection_path,
        seed="audit-only-v1",
        start=None,
        finish=None,
        minimum_fps=15.0,
        session_count=8,
        audit_only=True,
    )

    plan = json.loads(selection_path.read_text(encoding="utf-8"))
    selected = plan["shards"]["high_cadence_enrichment"]["sessions"]
    assert result["summary"]["high_cadence_session_count"] == 1
    assert [row["session_id"] for row in selected] == [audit.name]
    assert ordinary.name not in {row["session_id"] for row in selected}
    assert {path.parent for path in probed} == {audit}
    assert len(probed) == 2
    assert plan["source"]["census_summary"]["session_count"] == 1
    assert selected[0]["pre_truth_provenance"] == "independent_validation_audit"
    assert plan["selection_policy"]["validation_audit_only"] is True
    assert plan["selection_policy"]["manifest_opened_for_selection"] is False
    assert set(plan["selected_media"][0]["files"]) == {
        "camera_a.mp4",
        "camera_b.mp4",
        "timing.jsonl",
        VALIDATION_AUDIT_MARKER,
    }


def test_audit_only_freeze_binds_optional_writer_completion_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit = _make_media_only_session(tmp_path, "20260909_001000_deadbeef")
    (audit / VALIDATION_AUDIT_MARKER).touch()
    (audit / VALIDATION_AUDIT_COMPLETE_MARKER).touch()

    monkeypatch.setattr(
        harness,
        "_probe_video_file",
        lambda path: {
            "ok": True,
            "fps": 15.0,
            "frames": 150,
            "duration_seconds": 10.0,
            "bytes": path.stat().st_size,
        },
    )
    selection_path = tmp_path / "completed-audit-selection.json"
    freeze_media_selection(
        recording_root=tmp_path,
        output_path=selection_path,
        seed="completed-audit-v1",
        start=None,
        finish=None,
        minimum_fps=15.0,
        audit_only=True,
        session_ids=[audit.name],
    )

    plan = json.loads(selection_path.read_text(encoding="utf-8"))
    assert plan["source"]["census_summary"]["validation_audit_completed_session_count"] == 1
    files = plan["selected_media"][0]["files"]
    assert set(files) == {
        "camera_a.mp4",
        "camera_b.mp4",
        "timing.jsonl",
        VALIDATION_AUDIT_MARKER,
        VALIDATION_AUDIT_COMPLETE_MARKER,
    }
    assert files[VALIDATION_AUDIT_MARKER]["bytes"] == 0
    assert files[VALIDATION_AUDIT_COMPLETE_MARKER]["bytes"] == 0


def test_acquisition_qualification_selection_can_bind_continuous_completed_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit = _make_media_only_session(tmp_path, "20260910_031702_deadbeef")
    (audit / VALIDATION_AUDIT_MARKER).touch()
    (audit / VALIDATION_AUDIT_COMPLETE_MARKER).touch()
    monkeypatch.setattr(
        harness,
        "_probe_video_file",
        lambda path: {
            "ok": True,
            "fps": 15.0,
            "frames": 150,
            "duration_seconds": 10.0,
            "bytes": path.stat().st_size,
        },
    )

    selection_path = tmp_path / "acquisition-selection.json"
    freeze_media_selection(
        recording_root=tmp_path,
        output_path=selection_path,
        seed="capture-contract-qualification-v1",
        start=None,
        finish=None,
        minimum_fps=15.0,
        audit_only=True,
        session_ids=[audit.name],
        acquisition_qualification_only=True,
    )

    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    detail = selection["shards"]["high_cadence_enrichment"]["sessions"][0]
    assert detail["source_timing_continuous"] is True
    assert selection["selection_policy"]["acquisition_qualification_only"] is True
    with pytest.raises(
        RuntimeError,
        match="acquisition-qualification-only media artifact cannot be used as truth",
    ):
        build_truth_template(selection_path, tmp_path / "truth.json")


@pytest.mark.parametrize(
    "bad_marker",
    [VALIDATION_AUDIT_MARKER, VALIDATION_AUDIT_COMPLETE_MARKER],
)
def test_audit_only_freeze_rejects_nonempty_provenance_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_marker: str
) -> None:
    audit = _make_media_only_session(tmp_path, "20260909_001000_deadbeef")
    (audit / VALIDATION_AUDIT_MARKER).touch()
    if bad_marker == VALIDATION_AUDIT_COMPLETE_MARKER:
        (audit / VALIDATION_AUDIT_COMPLETE_MARKER).write_text("not-empty", encoding="utf-8")
    else:
        (audit / VALIDATION_AUDIT_MARKER).write_text("not-empty", encoding="utf-8")

    monkeypatch.setattr(
        harness,
        "_probe_video_file",
        lambda path: {
            "ok": True,
            "fps": 15.0,
            "frames": 150,
            "duration_seconds": 10.0,
            "bytes": path.stat().st_size,
        },
    )

    with pytest.raises(RuntimeError, match="requested media-only sessions are missing"):
        freeze_media_selection(
            recording_root=tmp_path,
            output_path=tmp_path / "selection.json",
            seed="bad-marker-v1",
            start=None,
            finish=None,
            minimum_fps=15.0,
            audit_only=True,
            session_ids=[audit.name],
        )


def test_explicit_session_freeze_selects_only_requested_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _make_media_only_session(tmp_path, "20260909_001000_deadbeef")
    requested = _make_media_only_session(tmp_path, "20260909_001500_feedface")
    (first / VALIDATION_AUDIT_MARKER).touch()
    (requested / VALIDATION_AUDIT_MARKER).touch()
    probed: list[Path] = []

    def fake_probe(path: Path) -> dict:
        probed.append(path)
        return {
            "ok": True,
            "fps": 15.0,
            "frames": 150,
            "duration_seconds": 10.0,
            "bytes": path.stat().st_size,
        }

    monkeypatch.setattr(harness, "_probe_video_file", fake_probe)
    selection_path = tmp_path / "explicit-audit-selection.json"
    freeze_media_selection(
        recording_root=tmp_path,
        output_path=selection_path,
        seed="explicit-audit-v1",
        start=None,
        finish=None,
        minimum_fps=15.0,
        audit_only=True,
        session_ids=[requested.name],
    )

    plan = json.loads(selection_path.read_text(encoding="utf-8"))
    selected = plan["shards"]["high_cadence_enrichment"]["sessions"]
    assert [row["session_id"] for row in selected] == [requested.name]
    assert {path.parent for path in probed} == {requested}
    assert plan["selection_policy"]["requested_session_ids"] == [requested.name]
    assert plan["source"]["requested_session_ids"] == [requested.name]
    assert "explicit candidate-blind recorder session IDs" in plan["selection_policy"]["selection_basis"]


def test_explicit_session_freeze_fails_when_requested_audit_is_missing(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="requested media-only sessions are missing"):
        freeze_media_selection(
            recording_root=tmp_path,
            output_path=tmp_path / "selection.json",
            seed="missing-explicit-v1",
            start=None,
            finish=None,
            minimum_fps=15.0,
            audit_only=True,
            session_ids=["20260909_001000_deadbeef"],
        )


def test_preservation_only_freeze_requires_explicit_audit_sessions(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires --audit-only and explicit --session-id"):
        freeze_media_selection(
            recording_root=tmp_path,
            output_path=tmp_path / "selection.json",
            seed="preservation-v1",
            start=None,
            finish=None,
            minimum_fps=15.0,
            preservation_only=True,
        )


def test_preservation_only_freeze_is_not_truth_review_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit = _make_media_only_session(tmp_path, "20260909_001000_deadbeef")
    (audit / VALIDATION_AUDIT_MARKER).touch()
    (audit / VALIDATION_AUDIT_COMPLETE_MARKER).touch()
    (audit / "timing.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "sample_index": index,
                    "video_index": index,
                    "pair_source_offset_ms": index * (1000.0 / 15.0),
                }
            )
            for index in range(150)
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        harness,
        "_probe_video_file",
        lambda path: {
            "ok": True,
            "fps": 15.0,
            "frames": 150,
            "duration_seconds": 10.0,
            "bytes": path.stat().st_size,
        },
    )
    selection = tmp_path / "preservation.json"
    freeze_media_selection(
        recording_root=tmp_path,
        output_path=selection,
        seed="preservation-v1",
        start=None,
        finish=None,
        minimum_fps=15.0,
        audit_only=True,
        session_ids=[audit.name],
        preservation_only=True,
    )

    payload = json.loads(selection.read_text(encoding="utf-8"))
    assert payload["selection_policy"]["queue_role"] == "preservation_only"
    assert payload["selection_policy"]["preservation_only"] is True
    with pytest.raises(RuntimeError, match="preservation-only media artifact cannot be used as truth"):
        harness.build_truth_template(selection, tmp_path / "truth-template.json")


def test_preservation_only_freeze_keeps_discontinuous_completed_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit = _make_media_only_session(tmp_path, "20260909_205523_fedc766c")
    (audit / VALIDATION_AUDIT_MARKER).touch()
    (audit / VALIDATION_AUDIT_COMPLETE_MARKER).touch()
    rows = [json.loads(line) for line in (audit / "timing.jsonl").read_text(encoding="utf-8").splitlines()]
    for index in range(75, len(rows)):
        rows[index]["pair_source_offset_ms"] += 250.0
    (audit / "timing.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(
        harness,
        "_probe_video_file",
        lambda path: {
            "ok": True,
            "fps": 15.0,
            "frames": 150,
            "duration_seconds": 10.0,
            "bytes": path.stat().st_size,
        },
    )
    preservation = tmp_path / "preservation.json"

    freeze_media_selection(
        recording_root=tmp_path,
        output_path=preservation,
        seed="discontinuous-preservation-v1",
        start=None,
        finish=None,
        minimum_fps=15.0,
        audit_only=True,
        session_ids=[audit.name],
        preservation_only=True,
    )

    payload = json.loads(preservation.read_text(encoding="utf-8"))
    selected = payload["shards"]["high_cadence_enrichment"]["sessions"][0]
    assert selected["source_timing_continuous"] is False
    assert selected["max_source_gap_ms"] > selected["source_gap_limit_ms"]
    assert selected["truth_scope"] == "positive_discovery_only"
    assert payload["summary"]["negative_capable_session_count"] == 0
    assert payload["source"]["continuity_required_for_this_artifact"] is False
    assert VALIDATION_AUDIT_COMPLETE_MARKER in payload["selected_media"][0]["files"]

    with pytest.raises(RuntimeError, match="source timing"):
        freeze_media_selection(
            recording_root=tmp_path,
            output_path=tmp_path / "review-selection.json",
            seed="discontinuous-review-v1",
            start=None,
            finish=None,
            minimum_fps=15.0,
            audit_only=True,
            session_ids=[audit.name],
        )
    with pytest.raises(RuntimeError, match="preservation-only media artifact cannot be used as truth"):
        build_truth_template(preservation, tmp_path / "truth-template.json")


def test_preservation_only_requires_writer_completion_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit = _make_media_only_session(tmp_path, "20260909_205523_fedc766c")
    (audit / VALIDATION_AUDIT_MARKER).touch()
    monkeypatch.setattr(
        harness,
        "_probe_video_file",
        lambda path: {
            "ok": True,
            "fps": 15.0,
            "frames": 150,
            "duration_seconds": 10.0,
            "bytes": path.stat().st_size,
        },
    )

    with pytest.raises(RuntimeError, match="fail audit provenance"):
        freeze_media_selection(
            recording_root=tmp_path,
            output_path=tmp_path / "preservation.json",
            seed="incomplete-preservation-v1",
            start=None,
            finish=None,
            minimum_fps=15.0,
            audit_only=True,
            session_ids=[audit.name],
            preservation_only=True,
        )


def _write_every_frame_review_index(selection_path: Path, review_dir: Path, session_id: str) -> Path:
    segment_dir = review_dir / "R0001"
    segment_dir.mkdir(parents=True)
    page = segment_dir / "page_001.jpg"
    page.write_bytes(b"review-page")
    index = review_dir / "index.json"
    index.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "selection_sha256": harness._sha256_text(selection_path),
                "media_verification": {"passed": True},
                "visual_observability_policy": {
                    "policy_id": "test_resume_signal_v1",
                    "minimum_luma": 24.0,
                    "minimum_contrast": 16.0,
                    "maximum_consecutive_insufficient_frames": 2,
                    "required_cameras": ["A", "B"],
                },
                "segments": [
                    {
                        "segment_id": "R0001",
                        "session_id": session_id,
                        "review_sampling": "every saved frame",
                        "decode_strategy": "sequential",
                        "frames_rendered": 150,
                        "visual_observability": {
                            "measured_every_saved_frame": True,
                            "required_cameras_observable_for_absence": True,
                            "cameras": {
                                "A": {"absence_observable": True},
                                "B": {"absence_observable": True},
                            },
                        },
                        "pages": [
                            {
                                "path": str(page),
                                "sha256": harness._file_sha256(page),
                                "first_frame": 0,
                                "last_frame": 149,
                                "tiles": 150,
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return index


def test_review_navigation_may_verify_subset_without_weakening_truth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = tmp_path / "media"
    first = _make_media_only_session(media, "20260909_001000_deadbeef")
    second = _make_media_only_session(media, "20260909_001500_feedface")
    (first / RECORDING_COMPLETE_MARKER).touch()
    (second / RECORDING_COMPLETE_MARKER).touch()
    monkeypatch.setattr(
        harness,
        "_probe_video_file",
        lambda path: {
            "ok": True,
            "fps": 15.0,
            "frames": 150,
            "duration_seconds": 10.0,
            "bytes": path.stat().st_size,
        },
    )
    selection = tmp_path / "selection.json"
    freeze_media_selection(
        recording_root=media,
        output_path=selection,
        seed="ordinary-review-subset-v1",
        start=None,
        finish=None,
        minimum_fps=2.0,
        session_count=2,
        session_ids=[first.name, second.name],
    )
    review_index = _write_every_frame_review_index(selection, tmp_path / "review", first.name)

    with pytest.raises(RuntimeError, match="every selected review segment exactly once"):
        harness._verify_exhaustive_review_evidence(selection, review_index)

    with pytest.raises(RuntimeError, match="saved media cannot support exhaustive truth"):
        harness._verify_exhaustive_review_evidence(
            selection,
            review_index,
            allow_segment_subset=True,
        )

    navigation = harness._verify_exhaustive_review_evidence(
        selection,
        review_index,
        allow_segment_subset=True,
        require_exhaustive_truth_capability=False,
    )
    assert navigation["reviewed_segment_count"] == 1
    assert navigation["segments"][0]["session_id"] == first.name


def test_review_navigation_accepts_acquisition_only_media_without_making_it_truth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = tmp_path / "media"
    audit = _make_media_only_session(media, "20260909_001000_deadbeef")
    (audit / VALIDATION_AUDIT_MARKER).touch()
    (audit / VALIDATION_AUDIT_COMPLETE_MARKER).touch()
    monkeypatch.setattr(
        harness,
        "_probe_video_file",
        lambda path: {
            "ok": True,
            "fps": 15.0,
            "frames": 150,
            "duration_seconds": 10.0,
            "bytes": path.stat().st_size,
        },
    )
    selection = tmp_path / "selection.json"
    freeze_media_selection(
        recording_root=media,
        output_path=selection,
        seed="acquisition-navigation-v1",
        start=None,
        finish=None,
        minimum_fps=15.0,
        audit_only=True,
        session_ids=[audit.name],
        acquisition_qualification_only=True,
    )
    review_index = _write_every_frame_review_index(selection, tmp_path / "review", audit.name)

    with pytest.raises(RuntimeError, match="acquisition-qualification-only media artifact"):
        harness._verify_exhaustive_review_evidence(selection, review_index)

    navigation = harness._verify_exhaustive_review_evidence(
        selection,
        review_index,
        require_exhaustive_truth_capability=False,
    )
    assert navigation["reviewed_segment_count"] == 1
    assert navigation["segments"][0]["session_id"] == audit.name


def _make_audit_selection_for_negative_freeze(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    audit = _make_media_only_session(tmp_path / "media", "20260909_001000_deadbeef")
    (audit / VALIDATION_AUDIT_MARKER).touch()
    monkeypatch.setattr(
        harness,
        "_probe_video_file",
        lambda path: {
            "ok": True,
            "fps": 15.0,
            "frames": 150,
            "duration_seconds": 10.0,
            "bytes": path.stat().st_size,
        },
    )
    selection = tmp_path / "selection.json"
    freeze_media_selection(
        recording_root=audit.parent,
        output_path=selection,
        seed="negative-freeze-test-v1",
        start=None,
        finish=None,
        minimum_fps=15.0,
        session_count=1,
        audit_only=True,
    )
    return selection, audit


def test_compact_exact_source_review_verification_is_selection_hash_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selection_path, audit = _make_audit_selection_for_negative_freeze(tmp_path, monkeypatch)
    media_root = audit.parent
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    session_id = str(selection["shards"]["high_cadence_enrichment"]["sessions"][0]["session_id"])
    frame_window = selection["shards"]["high_cadence_enrichment"]["sessions"][0]["frame_window"]
    frame_count = int(frame_window[1]) - int(frame_window[0])
    source_binding = next(
        row["files"] for row in selection["selected_media"] if row["session_id"] == session_id
    )
    review_index = tmp_path / "compact-review" / "index.json"
    review_index.parent.mkdir()
    payload = {
        "schema_version": 3,
        "evidence_representation": "frozen_exact_source_media_v1",
        "selection_sha256": harness._sha256_text(selection_path),
        "media_verification": {"passed": True},
        "visual_observability_policy": {
            "policy_id": "test_compact_exact_source_v1",
            "required_cameras": ["A", "B"],
        },
        "segments": [
            {
                "segment_id": "R0001",
                "session_id": session_id,
                "review_sampling": "every saved frame",
                "decode_strategy": "sequential",
                "frames_rendered": frame_count,
                "pages": [],
                "review_units": [
                    {
                        "first_frame": int(frame_window[0]),
                        "last_frame": int(frame_window[1]) - 1,
                        "frames": frame_count,
                    }
                ],
                "source_media_binding": source_binding,
                "visual_observability": {
                    "measured_every_saved_frame": True,
                    "required_cameras_observable_for_absence": True,
                    "cameras": {
                        "A": {"absence_observable": True},
                        "B": {"absence_observable": True},
                    },
                },
            }
        ],
    }
    review_index.write_text(json.dumps(payload), encoding="utf-8")

    verified = harness._verify_exhaustive_review_evidence(
        selection_path,
        review_index,
        media_root=media_root,
        require_visual_observability=True,
    )
    assert verified["evidence_representation"] == "frozen_exact_source_media_v1"
    assert verified["verified_page_count"] == 0
    assert verified["verified_review_unit_count"] == 1
    assert verified["verified_frame_count"] == frame_count

    payload["segments"][0]["source_media_binding"] = json.loads(json.dumps(source_binding))
    payload["segments"][0]["source_media_binding"]["camera_a.mp4"]["sha256"] = "0" * 64
    review_index.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="source-media binding changed"):
        harness._verify_exhaustive_review_evidence(
            selection_path,
            review_index,
            media_root=media_root,
            require_visual_observability=True,
        )

    payload["segments"][0]["source_media_binding"] = source_binding
    review_index.write_text(json.dumps(payload), encoding="utf-8")
    (audit / "camera_a.mp4").write_bytes(b"mutated-after-review-index")
    with pytest.raises(RuntimeError, match="compact exact-source media verification failed"):
        harness._verify_exhaustive_review_evidence(
            selection_path,
            review_index,
            media_root=media_root,
            require_visual_observability=True,
        )


def _make_review_unobservable(review_index: Path) -> None:
    payload = json.loads(review_index.read_text(encoding="utf-8"))
    visual = payload["segments"][0]["visual_observability"]
    visual["required_cameras_observable_for_absence"] = False
    visual["cameras"]["A"] = {
        "absence_observable": False,
        "longest_consecutive_insufficient_frames": 150,
    }
    review_index.write_text(json.dumps(payload), encoding="utf-8")


def test_saved_media_observability_fails_closed_without_preclip_hysteresis_state() -> None:
    policy = {
        "minimum_luma": 24.0,
        "minimum_contrast": 16.0,
        "maximum_consecutive_insufficient_frames": 2,
    }
    dark = np.full((32, 32, 3), 22, dtype=np.uint8)
    bright = np.full((32, 32, 3), 25, dtype=np.uint8)

    failed = harness._new_visual_observability_state()
    for _ in range(3):
        harness._observe_visual_signal(failed, dark, policy)
    failed_result = harness._finish_visual_observability(
        failed, policy, measured_every_saved_frame=True
    )
    assert failed_result["longest_consecutive_insufficient_frames"] == 3
    assert failed_result["absence_observable"] is False

    recovered = harness._new_visual_observability_state()
    for frame in (dark, dark, bright):
        harness._observe_visual_signal(recovered, frame, policy)
    recovered_result = harness._finish_visual_observability(
        recovered, policy, measured_every_saved_frame=True
    )
    assert recovered_result["longest_consecutive_insufficient_frames"] == 2
    assert recovered_result["absence_observable"] is True


def _install_fake_visual_qualification_media(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    camera_a_values: list[int],
    camera_b_values: list[int],
) -> tuple[Path, Path]:
    session_id = "20260909_001000_deadbeef"
    media_root = tmp_path / "media"
    session_dir = media_root / session_id
    session_dir.mkdir(parents=True)
    (session_dir / "timing.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "sample_index": index,
                    "pair_source_offset_ms": round(index * (1000.0 / 15.0), 6),
                }
            )
            + "\n"
            for index in range(len(camera_a_values))
        ),
        encoding="utf-8",
    )
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "preservation_only": False,
                    "acquisition_qualification_only": False,
                },
                "selected_media": [],
                "shards": {
                    "chronological_coverage": {"windows": []},
                    "high_cadence_enrichment": {
                        "sessions": [
                            {
                                "session_id": session_id,
                                "frame_window": [0, len(camera_a_values)],
                            }
                        ]
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        harness,
        "verify_truth_media",
        lambda selection, media: {"passed": True, "mismatches": []},
    )
    monkeypatch.setattr(
        harness,
        "consolidated_review_segments",
        lambda selection: [
            {
                "segment_id": "R0001",
                "session_id": session_id,
                "session_started_at": "2026-09-09T00:10:00.000+00:00",
                "target_fps": 15.0,
                "coordinate_system": "clip_source_relative_v1",
                "clip_window_seconds": [0.0, len(camera_a_values) / 15.0],
                "source_timing_continuous": True,
                "pre_truth_provenance": "independent_validation_audit",
            }
        ],
    )
    monkeypatch.setattr(
        harness,
        "_visual_observability_policy",
        lambda: {
            "policy_id": "test_visual_scan_v1",
            "minimum_luma": 24.0,
            "minimum_contrast": 16.0,
            "maximum_consecutive_insufficient_frames": 2,
            "required_cameras": ["A", "B"],
            "rule": "test",
        },
    )

    class FakeCapture:
        def __init__(self, path: str) -> None:
            values = camera_a_values if Path(path).name == "camera_a.mp4" else camera_b_values
            self.frames = [np.full((32, 32, 3), value, dtype=np.uint8) for value in values]
            self.position = 0

        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == harness.cv2.CAP_PROP_FPS:
                return 15.0
            if prop == harness.cv2.CAP_PROP_FRAME_COUNT:
                return float(len(self.frames))
            return 0.0

        def set(self, prop: int, value: float) -> bool:
            if prop == harness.cv2.CAP_PROP_POS_FRAMES:
                self.position = int(value)
            return True

        def read(self) -> tuple[bool, np.ndarray | None]:
            if self.position >= len(self.frames):
                return False, None
            frame = self.frames[self.position]
            self.position += 1
            return True, frame

        def release(self) -> None:
            pass

    monkeypatch.setattr(harness.cv2, "VideoCapture", FakeCapture)
    return selection_path, media_root


def test_visual_acquisition_qualification_scans_every_saved_frame_and_freezes_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selection, media = _install_fake_visual_qualification_media(
        tmp_path,
        monkeypatch,
        camera_a_values=[22, 22, 22, 22],
        camera_b_values=[50, 50, 50, 50],
    )

    scan = harness.scan_audit_visual_observability(selection, media)
    assert scan["candidate_output_opened"] is False
    assert scan["authoritative_for_crossing_truth"] is False
    assert scan["summary"]["frames_checked"] == 4
    visual = scan["segments"][0]["visual_observability"]
    assert visual["cameras"]["A"]["frame_count"] == 4
    assert visual["cameras"]["A"]["absence_observable"] is False
    assert visual["cameras"]["B"]["absence_observable"] is True

    fault_path = tmp_path / "fault.json"
    result = harness.qualify_audit_visual_acquisition(selection, media, fault_path)
    assert result["qualification"] == "unscorable_acquisition_fault"
    assert result["qualification_basis"] == "saved_media_visual_observability"
    assert result["artifact_written"] is True
    assert result["review"] is None
    assert result["summary"]["frames_checked"] == 3
    witness = result["segments"][0]["visual_observability"]["irreversible_failure_witnesses"]
    assert [row["camera_id"] for row in witness] == ["A"]
    assert [row["frame_index"] for row in witness[0]["frames"]] == [0, 1, 2]
    assert result["segments"][0]["visual_observability"]["cameras"]["A"][
        "absence_observable"
    ] is False
    assert result["segments"][0]["visual_observability"]["cameras"]["B"][
        "absence_observable"
    ] is None
    assert fault_path.is_file()


def test_visual_acquisition_qualification_leaves_reviewable_audit_unfrozen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selection, media = _install_fake_visual_qualification_media(
        tmp_path,
        monkeypatch,
        camera_a_values=[50, 50, 50, 50],
        camera_b_values=[50, 50, 50, 50],
    )
    fault_path = tmp_path / "fault.json"

    result = harness.qualify_audit_visual_acquisition(selection, media, fault_path)

    assert result["qualification"] == "reviewable"
    assert result["artifact_written"] is False
    assert result["summary"]["observable_segment_count"] == 1
    assert not fault_path.exists()


def test_positive_search_packet_is_full_rate_bound_and_never_negative_authority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selection, media = _install_fake_visual_qualification_media(
        tmp_path,
        monkeypatch,
        camera_a_values=[22, 22, 30, 22],
        camera_b_values=[50, 50, 50, 50],
    )

    class FakeWriter:
        def __init__(self, path: str, *args: object, **kwargs: object) -> None:
            self.path = Path(path)
            self.frames = 0
            self.closed = False

        def isOpened(self) -> bool:
            return True

        def write(self, frame: np.ndarray) -> None:
            assert frame.shape == (392, 1280, 3)
            self.frames += 1

        def release(self) -> None:
            if self.closed:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_bytes(f"fake-playback-{self.frames}".encode())
            self.closed = True

    monkeypatch.setattr(harness.cv2, "VideoWriter", FakeWriter)
    monkeypatch.setattr(harness.cv2, "VideoWriter_fourcc", lambda *args: 0)

    output_dir = tmp_path / "positive_search"
    packet = harness.build_positive_search_packet(
        selection,
        media,
        output_dir,
        render_agent_pages=True,
        tiles_per_page=30,
        columns=3,
    )

    assert packet["candidate_output_opened"] is False
    assert packet["authoritative_for_crossing_absence"] is False
    assert packet["positive_crossing_may_be_labeled_from_visible_media"] is True
    assert packet["agent_review_pages"] is True
    assert packet["segments"][0]["frames_rendered"] == 4
    assert packet["segments"][0]["playback"]["frames"] == 4
    assert packet["segments"][0]["agent_review"]["frame_count"] == 4
    assert len(packet["segments"][0]["pages"]) == 1
    assert packet["segments"][0]["pages"][0]["tiles"] == 4
    assert packet["segments"][0]["pages"][0]["max_motion_score"] > 0.0
    assert packet["reused"] is False
    assert (output_dir / "R0001" / "playback.mp4").is_file()
    assert (output_dir / "R0001" / "page_001.jpg").is_file()

    reused = harness.build_positive_search_packet(
        selection,
        media,
        output_dir,
        render_agent_pages=True,
        tiles_per_page=30,
        columns=3,
    )
    assert reused["reused"] is True
    assert reused["selection_sha256"] == packet["selection_sha256"]


def _write_bound_positive_search_stub(selection: Path, output_dir: Path) -> Path:
    playback = output_dir / "R0001" / "playback.mp4"
    playback.parent.mkdir(parents=True, exist_ok=True)
    playback.write_bytes(b"candidate-blind-positive-playback")
    index = output_dir / "index.json"
    index.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "purpose": "candidate-output-blind full-rate positive-crossing discovery only",
                "selection_sha256": harness._sha256_text(selection),
                "candidate_output_opened": False,
                "authoritative_for_crossing_absence": False,
                "positive_crossing_may_be_labeled_from_visible_media": True,
                "segments": [
                    {
                        "segment_id": "R0001",
                        "playback": {
                            "path": "R0001/playback.mp4",
                            "sha256": harness._file_sha256(playback),
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return index


def test_positive_search_fault_requires_confirmation_and_never_becomes_negative_truth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selection, media = _install_fake_visual_qualification_media(
        tmp_path,
        monkeypatch,
        camera_a_values=[22, 22, 22, 22],
        camera_b_values=[50, 50, 50, 50],
    )
    index = _write_bound_positive_search_stub(selection, tmp_path / "positive_search")
    fault_path = tmp_path / "fault.json"

    with pytest.raises(RuntimeError, match="explicit confirmation"):
        harness.freeze_positive_search_acquisition_fault(
            selection,
            index,
            media,
            fault_path,
            confirm_no_visible_crossing=False,
        )

    fault = harness.freeze_positive_search_acquisition_fault(
        selection,
        index,
        media,
        fault_path,
        confirm_no_visible_crossing=True,
    )
    assert fault["qualification_basis"] == "saved_media_visual_observability"
    assert fault["candidate_output_opened"] is False
    assert fault["candidate_performance_denominator"] is False
    assert fault["positive_search"]["review_complete"] is True
    assert fault["positive_search"]["visible_crossing_found"] is False
    assert fault["positive_search"]["authoritative_for_crossing_absence"] is False


def test_positive_search_fault_can_close_after_all_visible_positive_truth_is_frozen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selection, media = _install_fake_visual_qualification_media(
        tmp_path,
        monkeypatch,
        camera_a_values=[22, 22, 22, 22],
        camera_b_values=[50, 50, 50, 50],
    )
    index = _write_bound_positive_search_stub(selection, tmp_path / "positive_search")
    selection_payload = json.loads(selection.read_text(encoding="utf-8"))
    session_id = selection_payload["shards"]["high_cadence_enrichment"]["sessions"][0]["session_id"]
    truth_path = tmp_path / "visible_positive_truth.json"
    truth_path.write_text(
        json.dumps(
            {
                "truth_frozen_before_live_output_review": True,
                "selection": {"sha256": harness._sha256_text(selection)},
                "summary": {"truth_crossings": 1},
                "crossings": [
                    {
                        "truth_id": "visible-positive-1",
                        "session_id": session_id,
                        "direction": "entry",
                    }
                ],
                "reviewed_segments": [
                    {
                        "session_id": session_id,
                        "review_mode": "sampled",
                        "exhaustive_for_physical_crossings": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="requires both"):
        harness.freeze_positive_search_acquisition_fault(
            selection,
            index,
            media,
            tmp_path / "missing-confirmation.json",
            confirm_no_visible_crossing=False,
            visible_positive_truth_path=truth_path,
        )

    completion = harness.freeze_positive_search_acquisition_fault(
        selection,
        index,
        media,
        tmp_path / "positive-completion.json",
        confirm_no_visible_crossing=False,
        visible_positive_truth_path=truth_path,
        confirm_all_visible_crossings_frozen=True,
    )

    assert completion["qualification"] == "unscorable_acquisition_fault"
    assert completion["candidate_output_opened"] is False
    assert completion["candidate_performance_denominator"] is False
    assert completion["positive_search"]["review_complete"] is True
    assert completion["positive_search"]["visible_crossing_found"] is True
    assert completion["positive_search"]["authoritative_for_crossing_absence"] is False
    assert completion["visible_positive_truth"] == {
        "path": str(truth_path),
        "sha256": harness._sha256_text(truth_path),
        "truth_crossings": 1,
        "truth_ids": ["visible-positive-1"],
        "all_visible_crossings_frozen_confirmed": True,
    }
    assert completion["summary"]["visible_positive_crossing_count"] == 1
    assert "positive truth only" in completion["reason"]


def test_positive_salvage_selection_is_append_only_positive_only_and_hash_bound(tmp_path: Path) -> None:
    session_id = "20260910_033103_e5d99b3f"
    source_selection = tmp_path / "source_selection.json"
    source_payload = {
        "schema_version": 3,
        "purpose": "candidate-blind audit review selection",
        "selection_policy": {
            "queue_role": "review_queue",
            "preservation_only": False,
            "acquisition_qualification_only": False,
            "positive_discovery_allowed": False,
            "validation_audit_only": True,
            "seed": "visual-fault-source-v1",
            "manifest_opened_for_selection": False,
            "samples_opened_for_selection": False,
            "candidate_or_production_passage_output_used_for_selection": False,
        },
        "source": {"continuity_required_for_this_artifact": True},
        "summary": {
            "negative_capable_session_count": 1,
            "positive_discovery_only_session_count": 0,
            "all_selected_sessions_negative_capable": True,
        },
        "shards": {
            "chronological_coverage": {"windows": []},
            "high_cadence_enrichment": {
                "sessions": [
                    {
                        "session_id": session_id,
                        "truth_scope": "negative_capable_after_every_saved_frame_review",
                    }
                ]
            },
        },
        "selected_media": [
            {
                "session_id": session_id,
                "files": {
                    "camera_a.mp4": {"bytes": 11, "sha256": "a" * 64},
                    "camera_b.mp4": {"bytes": 12, "sha256": "b" * 64},
                    "timing.jsonl": {"bytes": 13, "sha256": "c" * 64},
                },
            }
        ],
    }
    source_selection.write_text(json.dumps(source_payload), encoding="utf-8")
    source_before = source_selection.read_bytes()
    source_sha = harness._sha256_text(source_selection)

    fault = tmp_path / "fault.json"
    fault.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "evidence_class": "candidate-blind audit acquisition qualification",
                "qualification": "unscorable_acquisition_fault",
                "qualification_basis": "saved_media_visual_observability",
                "selection": {"path": str(source_selection), "sha256": source_sha},
                "candidate_output_opened": False,
                "candidate_performance_denominator": False,
                "session_ids": [session_id],
            }
        ),
        encoding="utf-8",
    )
    fault_before = fault.read_bytes()
    output = tmp_path / "positive_salvage.json"

    result = freeze_positive_salvage_selection(source_selection, fault, output)
    derived = json.loads(output.read_text(encoding="utf-8"))

    assert source_selection.read_bytes() == source_before
    assert fault.read_bytes() == fault_before
    assert result["session_ids"] == [session_id]
    assert result["source_selection_sha256"] == source_sha
    assert result["qualification_basis"] == "saved_media_visual_observability"
    assert derived["selected_media"] == source_payload["selected_media"]
    assert derived["selection_policy"]["acquisition_qualification_only"] is True
    assert derived["selection_policy"]["positive_discovery_allowed"] is True
    assert derived["selection_policy"]["validation_audit_only"] is True
    assert derived["selection_policy"]["manifest_opened_for_selection"] is False
    assert derived["selection_policy"]["samples_opened_for_selection"] is False
    assert derived["source"]["continuity_required_for_this_artifact"] is False
    assert derived["summary"]["negative_capable_session_count"] == 0
    assert derived["summary"]["positive_discovery_only_session_count"] == 1
    assert derived["shards"]["high_cadence_enrichment"]["sessions"][0]["truth_scope"] == "positive_discovery_only"
    assert derived["salvage_source"]["source_selection"]["sha256"] == source_sha
    assert derived["salvage_source"]["acquisition_fault"]["sha256"] == harness._sha256_text(fault)


def test_positive_salvage_selection_rejects_non_salvageable_duration_fault(tmp_path: Path) -> None:
    session_id = "20260910_031702_06f672d8"
    source_selection = tmp_path / "source_selection.json"
    source_selection.write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "preservation_only": False,
                    "positive_discovery_allowed": False,
                },
                "selected_media": [{"session_id": session_id, "files": {}}],
                "shards": {"high_cadence_enrichment": {"sessions": [{"session_id": session_id}]}},
            }
        ),
        encoding="utf-8",
    )
    fault = tmp_path / "fault.json"
    fault.write_text(
        json.dumps(
            {
                "evidence_class": "candidate-blind audit acquisition qualification",
                "qualification": "unscorable_acquisition_fault",
                "qualification_basis": "completed_media_duration_contract",
                "selection": {
                    "path": str(source_selection),
                    "sha256": harness._sha256_text(source_selection),
                },
                "candidate_output_opened": False,
                "candidate_performance_denominator": False,
                "session_ids": [session_id],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="not positive-salvageable"):
        freeze_positive_salvage_selection(source_selection, fault, tmp_path / "salvage.json")


def test_timing_fault_selection_allows_positive_truth_but_rejects_zero_crossing_truth(
    tmp_path: Path,
) -> None:
    selection = tmp_path / "selection.json"
    selection.write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "preservation_only": False,
                    "acquisition_qualification_only": True,
                    "positive_discovery_allowed": True,
                },
                "selected_media": [],
                "shards": {
                    "chronological_coverage": {"windows": []},
                    "high_cadence_enrichment": {
                        "sessions": [
                            {
                                "session_sample_id": "H001",
                                "session_id": "20260910_041835_6f04582f",
                                "coordinate_system": "clip_source_relative_v1",
                                "clip_window_seconds": [0.0, 300.0],
                                "frame_window": [0, 4387],
                                "started_at": "2026-09-09T21:18:35+00:00",
                                "finished_at": "2026-09-09T21:23:35+00:00",
                                "directory_started_at": "2026-09-09T21:18:35+00:00",
                                "directory_local_started_at": "2026-09-10T04:18:35+07:00",
                                "duration_seconds": 300.0,
                                "target_fps": 15.0,
                                "paired_samples": 4387,
                                "source_timing_continuous": False,
                                "max_source_gap_ms": 7633.972,
                                "source_gap_limit_ms": 150.0,
                                "truth_scope": "positive_discovery_only",
                                "pre_truth_provenance": "independent_validation_audit",
                            }
                        ]
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    annotations_path = tmp_path / "annotations.json"
    annotations = build_truth_template(selection, annotations_path)
    assert annotations["segments"][0]["truth_scope"] == "positive_discovery_only"
    annotations["review_complete"] = True
    annotations["segments"][0]["reviewed"] = True
    annotations["segments"][0]["review_mode"] = "sampled"
    annotations_path.write_text(json.dumps(annotations), encoding="utf-8")
    with pytest.raises(RuntimeError, match="cannot freeze zero-crossing truth"):
        freeze_truth(selection, annotations_path, tmp_path / "zero_truth.json")

    annotations["segments"][0]["crossings"] = [
        {
            "truth_id": "visible-entry",
            "direction": "entry",
            "clip_window_seconds": [120.0, 122.0],
        }
    ]
    annotations_path.write_text(json.dumps(annotations), encoding="utf-8")
    truth = freeze_truth(selection, annotations_path, tmp_path / "positive_truth.json")
    assert truth["summary"]["truth_crossings"] == 1
    assert truth["summary"]["exhaustive_reviewed_segments"] == 0
    assert truth["reviewed_segments"][0]["exhaustive_for_physical_crossings"] is False


def test_timing_positive_search_fault_closure_preserves_positive_only_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = tmp_path / "media"
    media.mkdir()
    selection = tmp_path / "selection.json"
    session_id = "20260910_041835_6f04582f"
    selection.write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "acquisition_qualification_only": True,
                    "positive_discovery_allowed": True,
                },
                "selected_media": [],
                "shards": {
                    "high_cadence_enrichment": {
                        "sessions": [
                            {
                                "session_id": session_id,
                                "target_fps": 15.0,
                                "source_timing_continuous": False,
                                "max_source_gap_ms": 7633.972,
                                "source_gap_limit_ms": 150.0,
                            }
                        ]
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        harness,
        "verify_truth_media",
        lambda selection, media: {"passed": True, "mismatches": []},
    )
    index = _write_bound_positive_search_stub(selection, tmp_path / "positive_search")
    fault = harness.freeze_positive_search_acquisition_fault(
        selection,
        index,
        media,
        tmp_path / "fault.json",
        confirm_no_visible_crossing=True,
    )
    assert fault["qualification_basis"] == "source_timing_discontinuity"
    assert fault["segments"][0]["max_source_gap_ms"] == pytest.approx(7633.972)
    assert "not zero-crossing truth" in fault["reason"]


def test_negative_truth_rejects_unobservable_saved_camera(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selection, audit = _make_audit_selection_for_negative_freeze(tmp_path, monkeypatch)
    review_index = _write_every_frame_review_index(selection, tmp_path / "review", audit.name)
    _make_review_unobservable(review_index)

    with pytest.raises(RuntimeError, match="not visually observable enough"):
        freeze_negative_truth(
            selection,
            review_index,
            tmp_path / "annotations.json",
            tmp_path / "truth.json",
            confirm_no_crossings=True,
            review_note="",
        )


def test_positive_truth_survives_blind_interval_but_cannot_claim_absence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selection, audit = _make_audit_selection_for_negative_freeze(tmp_path, monkeypatch)
    review_index = _write_every_frame_review_index(selection, tmp_path / "review", audit.name)
    _make_review_unobservable(review_index)
    annotations_path = tmp_path / "annotations.json"
    annotations = build_truth_template(selection, annotations_path)
    annotations["review_complete"] = True
    annotations["segments"][0]["reviewed"] = True
    annotations["segments"][0]["review_mode"] = "every_saved_frame"
    annotations["segments"][0]["crossings"] = [
        {
            "truth_id": "visible-entry",
            "direction": "entry",
            "clip_window_seconds": [2.0, 3.0],
        }
    ]
    annotations_path.write_text(json.dumps(annotations), encoding="utf-8")

    truth = freeze_reviewed_truth(
        selection,
        review_index,
        annotations_path,
        tmp_path / "truth.json",
        confirm_reviewed_every_frame=True,
    )

    assert truth["summary"]["truth_crossings"] == 1
    assert truth["summary"]["exhaustive_reviewed_segments"] == 0
    assert truth["reviewed_segments"][0]["visual_observability_for_absence"] is False


def test_freeze_confirmed_positive_truth_removes_manual_annotation_bookkeeping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selection, audit = _make_audit_selection_for_negative_freeze(tmp_path, monkeypatch)
    annotations = tmp_path / "positive_annotations.json"
    truth_path = tmp_path / "positive_truth.json"

    truth = freeze_confirmed_positive_truth(
        selection,
        annotations,
        truth_path,
        session_id=audit.name,
        crossings=[("entry", 2.0, 3.0)],
        confirm_visible_crossing=True,
        review_note="Visible B-to-A transfer checked in candidate-blind pixels.",
    )

    assert truth["reused"] is False
    assert truth["summary"]["truth_crossings"] == 1
    assert truth["summary"]["exhaustive_reviewed_segments"] == 0
    assert truth["crossings"][0]["direction"] == "entry"
    assert truth["crossings"][0]["clip_window_seconds"] == [2.0, 3.0]
    frozen_annotations = json.loads(annotations.read_text(encoding="utf-8"))
    assert frozen_annotations["review_complete"] is True
    assert frozen_annotations["segments"][0]["reviewed"] is True
    assert frozen_annotations["segments"][0]["review_mode"] == "sampled"

    reused = freeze_confirmed_positive_truth(
        selection,
        annotations,
        truth_path,
        session_id=audit.name,
        crossings=[("entry", 2.0, 3.0)],
        confirm_visible_crossing=True,
    )
    assert reused["reused"] is True

    with pytest.raises(RuntimeError, match="confirm-visible-crossing"):
        freeze_confirmed_positive_truth(
            selection,
            tmp_path / "unconfirmed_annotations.json",
            tmp_path / "unconfirmed_truth.json",
            session_id=audit.name,
            crossings=[("entry", 2.0, 3.0)],
            confirm_visible_crossing=False,
        )


def test_freeze_confirmed_positive_truth_binds_motion_review_priority_without_changing_cohort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selection, audit = _make_audit_selection_for_negative_freeze(tmp_path, monkeypatch)
    annotations = tmp_path / "positive_annotations.json"
    truth_path = tmp_path / "positive_truth.json"
    review_dir = tmp_path / "positive_mine"
    review_dir.mkdir()
    sheet = review_dir / "C001.jpg"
    sheet.write_bytes(b"camera-only-review-sheet")
    review_index = review_dir / "index.json"
    review_index.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "purpose": "candidate-blind cheap doorway-motion positive-crossing locator",
                "selection": {
                    "path": str(selection),
                    "sha256": harness._sha256_text(selection),
                },
                "source_artifact_role": "review_or_positive_discovery_selection",
                "changes_prospective_selection_state": False,
                "candidate_output_opened": False,
                "authoritative_for_crossing_absence": False,
                "positive_crossing_may_be_labeled_from_visible_media": True,
                "sessions": [
                    {
                        "session_id": audit.name,
                        "candidates": [
                            {
                                "candidate_id": "C001",
                                "window_seconds": [1.0, 4.0],
                                "review_sheet": {
                                    "path": str(sheet),
                                    "sha256": harness._file_sha256(sheet),
                                },
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    truth = freeze_confirmed_positive_truth(
        selection,
        annotations,
        truth_path,
        session_id=audit.name,
        crossings=[("exit", 2.0, 3.0)],
        confirm_visible_crossing=True,
        review_evidence_path=review_index,
    )

    assert truth["review_evidence"]["candidate_ids"] == ["C001"]
    assert truth["review_evidence"]["candidate_output_opened"] is False
    assert truth["review_evidence"]["activity_used_for_review_priority"] is True
    assert truth["review_evidence"]["activity_used_for_cohort_inclusion"] is False
    assert truth["review_evidence"]["authoritative_for_crossing_absence"] is False
    frozen_annotations = json.loads(annotations.read_text(encoding="utf-8"))
    assert frozen_annotations["review_evidence"] == truth["review_evidence"]
    frozen_selection = json.loads(selection.read_text(encoding="utf-8"))
    assert frozen_selection["selection_policy"]["activity_used_for_selection"] is False

    wrong_review = tmp_path / "wrong_review.json"
    wrong_payload = json.loads(review_index.read_text(encoding="utf-8"))
    wrong_payload["selection"]["sha256"] = "0" * 64
    wrong_review.write_text(json.dumps(wrong_payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="different frozen selection"):
        freeze_confirmed_positive_truth(
            selection,
            tmp_path / "wrong_annotations.json",
            tmp_path / "wrong_truth.json",
            session_id=audit.name,
            crossings=[("exit", 2.0, 3.0)],
            confirm_visible_crossing=True,
            review_evidence_path=wrong_review,
        )


def test_audit_acquisition_fault_closes_queue_without_entering_denominator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selection, audit = _make_audit_selection_for_negative_freeze(tmp_path, monkeypatch)
    review_index = _write_every_frame_review_index(selection, tmp_path / "review", audit.name)
    _make_review_unobservable(review_index)
    fault_path = tmp_path / "fault.json"

    fault = harness.freeze_audit_acquisition_fault(selection, review_index, fault_path)
    assert fault["candidate_output_opened"] is False
    assert fault["candidate_performance_denominator"] is False
    assert fault["summary"]["acquisition_fault_session_count"] == 1

    status = audit_status(tmp_path)
    assert status["audits"][0]["status"] == "acquisition_fault"
    assert status["summary"]["acquisition_fault_session_count"] == 1
    assert status["summary"]["unspent_session_count"] == 0
    assert status["summary"]["scored_media_seconds"] == 0.0


def test_freeze_negative_truth_binds_verified_every_frame_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selection, audit = _make_audit_selection_for_negative_freeze(tmp_path, monkeypatch)
    review_index = _write_every_frame_review_index(selection, tmp_path / "review", audit.name)
    annotations = tmp_path / "annotations.json"
    truth_path = tmp_path / "truth.json"

    truth = freeze_negative_truth(
        selection,
        review_index,
        annotations,
        truth_path,
        confirm_no_crossings=True,
        review_note="Checked all saved pairs; no crossing.",
    )

    assert truth["summary"]["truth_crossings"] == 0
    assert truth["summary"]["exhaustive_reviewed_segments"] == 1
    assert truth["review_evidence"]["verified_frame_count"] == 150
    assert truth["review_evidence"]["verified_page_count"] == 1
    assert truth["review_evidence"]["explicit_no_crossings_confirmed"] is True
    ledger = truth["review_evidence"]["segments"][0]
    assert ledger["segment_id"] == "R0001"
    assert ledger["session_id"] == audit.name
    assert ledger["frame_window"] == [0, 150]
    assert ledger["frames_rendered"] == 150
    assert ledger["pages"] == [
        {
            "first_frame": 0,
            "last_frame": 149,
            "tiles": 150,
            "sha256": harness._file_sha256(tmp_path / "review" / "R0001" / "page_001.jpg"),
        }
    ]
    assert truth["reviewed_segments"][0]["review_note"] == "Checked all saved pairs; no crossing."


def test_freeze_negative_truth_can_close_explicit_segments_from_larger_review_packet(
    tmp_path: Path,
) -> None:
    sessions = ["20260911_143210_a85d77b1", "20260911_143711_1de78124"]
    selection = tmp_path / "selection.json"
    selection.write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "preservation_only": False,
                    "acquisition_qualification_only": False,
                },
                "selected_media": [{"session_id": session_id, "files": {}} for session_id in sessions],
                "shards": {
                    "chronological_coverage": {"windows": []},
                    "high_cadence_enrichment": {
                        "sessions": [
                            {
                                "session_sample_id": f"H{index:03d}",
                                "session_id": session_id,
                                "coordinate_system": "clip_source_relative_v1",
                                "clip_window_seconds": [0.0, 10.0],
                                "frame_window": [0, 150],
                                "started_at": f"2026-09-11T07:{31 + index * 5:02d}:00+00:00",
                                "finished_at": f"2026-09-11T07:{31 + index * 5:02d}:10+00:00",
                                "directory_started_at": f"2026-09-11T07:{31 + index * 5:02d}:00+00:00",
                                "directory_local_started_at": f"2026-09-11T14:{31 + index * 5:02d}:00+07:00",
                                "duration_seconds": 10.0,
                                "target_fps": 15.0,
                                "paired_samples": 150,
                                "source_timing_continuous": True,
                                "max_source_gap_ms": 100.0,
                                "source_gap_limit_ms": 150.0,
                                "truth_scope": "negative_capable_after_every_saved_frame_review",
                                "pre_truth_provenance": "independent_validation_audit",
                            }
                            for index, session_id in enumerate(sessions)
                        ]
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    review_dir = tmp_path / "review"
    review_rows = []
    for index, session_id in enumerate(sessions, start=1):
        segment_id = f"R{index:04d}"
        segment_dir = review_dir / segment_id
        segment_dir.mkdir(parents=True)
        page = segment_dir / "page_001.jpg"
        page.write_bytes(f"review-page-{segment_id}".encode())
        review_rows.append(
            {
                "segment_id": segment_id,
                "session_id": session_id,
                "review_sampling": "every saved frame",
                "decode_strategy": "sequential",
                "frames_rendered": 150,
                "visual_observability": {
                    "measured_every_saved_frame": True,
                    "required_cameras_observable_for_absence": True,
                    "cameras": {
                        "A": {"absence_observable": True},
                        "B": {"absence_observable": True},
                    },
                },
                "pages": [
                    {
                        "path": str(page),
                        "sha256": harness._file_sha256(page),
                        "first_frame": 0,
                        "last_frame": 149,
                        "tiles": 150,
                    }
                ],
            }
        )
    review_index = review_dir / "index.json"
    review_index.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "selection_sha256": harness._sha256_text(selection),
                "media_verification": {"passed": True},
                "visual_observability_policy": {
                    "policy_id": "test_resume_signal_v1",
                    "required_cameras": ["A", "B"],
                },
                "segments": review_rows,
            }
        ),
        encoding="utf-8",
    )

    annotations = tmp_path / "annotations.json"
    truth = freeze_negative_truth(
        selection,
        review_index,
        annotations,
        tmp_path / "truth.json",
        confirm_no_crossings=True,
        review_note="Reviewed every saved pair; no crossing.",
        segment_ids=["R0001"],
    )

    assert [row["segment_id"] for row in truth["reviewed_segments"]] == ["R0001"]
    assert truth["review_evidence"]["reviewed_segment_count"] == 1
    assert truth["review_evidence"]["verified_frame_count"] == 150
    assert truth["summary"]["truth_crossings"] == 0
    assert truth["summary"]["exhaustive_reviewed_segments"] == 1
    frozen_annotations = json.loads(annotations.read_text(encoding="utf-8"))
    assert frozen_annotations["segments"][0]["reviewed"] is True
    assert frozen_annotations["segments"][1]["reviewed"] is False

    with pytest.raises(RuntimeError, match="unknown exhaustive-review segment ids"):
        freeze_negative_truth(
            selection,
            review_index,
            tmp_path / "bad_annotations.json",
            tmp_path / "bad_truth.json",
            confirm_no_crossings=True,
            review_note="",
            segment_ids=["R9999"],
        )


def test_freeze_reviewed_truth_binds_positive_annotations_to_every_frame_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selection, audit = _make_audit_selection_for_negative_freeze(tmp_path, monkeypatch)
    review_index = _write_every_frame_review_index(selection, tmp_path / "review", audit.name)
    annotations_path = tmp_path / "annotations.json"
    annotations = build_truth_template(selection, annotations_path)
    annotations["review_complete"] = True
    annotations["segments"][0]["reviewed"] = True
    annotations["segments"][0]["review_mode"] = "every_saved_frame"
    annotations["segments"][0]["review_note"] = "Reviewed every saved pair; one entry."
    annotations["segments"][0]["crossings"] = [
        {
            "truth_id": "entry-1",
            "direction": "entry",
            "clip_window_seconds": [2.0, 3.0],
            "actor": "person",
        }
    ]
    annotations_path.write_text(json.dumps(annotations), encoding="utf-8")
    truth_path = tmp_path / "truth.json"

    truth = freeze_reviewed_truth(
        selection,
        review_index,
        annotations_path,
        truth_path,
        confirm_reviewed_every_frame=True,
    )

    assert truth["summary"]["truth_crossings"] == 1
    assert truth["summary"]["entries"] == 1
    assert truth["summary"]["exhaustive_reviewed_segments"] == 1
    assert truth["review_evidence"]["verified_frame_count"] == 150
    assert truth["review_evidence"]["explicit_every_frame_review_confirmed"] is True


def test_exhaustive_upgrade_preserves_prior_sampled_positive_truth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selection, audit = _make_audit_selection_for_negative_freeze(tmp_path, monkeypatch)
    review_index = _write_every_frame_review_index(selection, tmp_path / "review", audit.name)

    sampled_annotations_path = tmp_path / "sampled_annotations.json"
    sampled_annotations = build_truth_template(selection, sampled_annotations_path)
    sampled_annotations["review_complete"] = True
    sampled_annotations["segments"][0]["reviewed"] = True
    sampled_annotations["segments"][0]["review_mode"] = "sampled"
    sampled_annotations["segments"][0]["crossings"] = [
        {
            "truth_id": "entry-1",
            "direction": "entry",
            "clip_window_seconds": [2.0, 3.0],
            "actor": "person",
        }
    ]
    sampled_annotations_path.write_text(json.dumps(sampled_annotations), encoding="utf-8")
    prior_truth_path = tmp_path / "sampled_truth.json"
    prior_truth = freeze_truth(selection, sampled_annotations_path, prior_truth_path)
    assert prior_truth["summary"]["nonexhaustive_reviewed_segments"] == 1

    upgrade_annotations_path = tmp_path / "upgrade_annotations.json"
    upgrade_annotations = build_truth_upgrade_template(
        selection,
        [prior_truth_path],
        upgrade_annotations_path,
    )
    assert upgrade_annotations["segments"][0]["review_mode"] == "every_saved_frame"
    assert upgrade_annotations["segments"][0]["crossings"][0]["truth_id"] == "entry-1"
    assert upgrade_annotations["prior_truth_evidence"][0]["sha256"] == harness._sha256_text(
        prior_truth_path
    )

    upgrade_annotations["review_complete"] = True
    upgrade_annotations["segments"][0]["reviewed"] = True
    upgrade_annotations_path.write_text(json.dumps(upgrade_annotations), encoding="utf-8")
    upgraded_truth = freeze_reviewed_truth(
        selection,
        review_index,
        upgrade_annotations_path,
        tmp_path / "upgraded_truth.json",
        confirm_reviewed_every_frame=True,
        prior_truth_paths=[prior_truth_path],
    )
    assert upgraded_truth["summary"]["truth_crossings"] == 1
    assert upgraded_truth["summary"]["exhaustive_reviewed_segments"] == 1
    assert upgraded_truth["prior_truth_evidence"][0]["sha256"] == harness._sha256_text(
        prior_truth_path
    )

    changed_annotations_path = tmp_path / "changed_upgrade_annotations.json"
    changed = build_truth_upgrade_template(
        selection,
        [prior_truth_path],
        changed_annotations_path,
    )
    changed["review_complete"] = True
    changed["segments"][0]["reviewed"] = True
    changed["segments"][0]["crossings"][0]["direction"] = "exit"
    changed_annotations_path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed prior frozen crossing semantics"):
        freeze_reviewed_truth(
            selection,
            review_index,
            changed_annotations_path,
            tmp_path / "bad_upgraded_truth.json",
            confirm_reviewed_every_frame=True,
            prior_truth_paths=[prior_truth_path],
        )


def test_prepare_exhaustive_truth_annotations_handles_new_mixed_truth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selection, audit = _make_audit_selection_for_negative_freeze(tmp_path, monkeypatch)
    review_index = _write_every_frame_review_index(selection, tmp_path / "review", audit.name)
    annotations_path = tmp_path / "exhaustive_annotations.json"

    annotations = prepare_exhaustive_truth_annotations(
        selection,
        annotations_path,
        session_id=audit.name,
        crossings=[("exit", 4.0, 5.0)],
        confirm_reviewed_every_frame=True,
        review_note="Reviewed all saved pairs; one exit.",
    )

    assert annotations["review_complete"] is True
    assert annotations["segments"][0]["reviewed"] is True
    assert annotations["segments"][0]["review_mode"] == "every_saved_frame"
    assert annotations["segments"][0]["crossings"][0]["direction"] == "exit"
    truth = freeze_reviewed_truth(
        selection,
        review_index,
        annotations_path,
        tmp_path / "mixed_truth.json",
        confirm_reviewed_every_frame=True,
    )
    assert truth["summary"]["truth_crossings"] == 1
    assert truth["summary"]["exhaustive_reviewed_segments"] == 1


def test_prepare_exhaustive_truth_annotations_preserves_sampled_positive_and_adds_new_crossing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selection, audit = _make_audit_selection_for_negative_freeze(tmp_path, monkeypatch)
    review_index = _write_every_frame_review_index(selection, tmp_path / "review", audit.name)
    sampled_annotations_path = tmp_path / "sampled_annotations.json"
    sampled_annotations = build_truth_template(selection, sampled_annotations_path)
    sampled_annotations["review_complete"] = True
    sampled_annotations["segments"][0]["reviewed"] = True
    sampled_annotations["segments"][0]["crossings"] = [
        {
            "truth_id": "entry-1",
            "direction": "entry",
            "clip_window_seconds": [2.0, 3.0],
        }
    ]
    sampled_annotations_path.write_text(json.dumps(sampled_annotations), encoding="utf-8")
    prior_truth_path = tmp_path / "sampled_truth.json"
    freeze_truth(selection, sampled_annotations_path, prior_truth_path)

    upgrade_annotations_path = tmp_path / "upgrade_annotations.json"
    annotations = prepare_exhaustive_truth_annotations(
        selection,
        upgrade_annotations_path,
        session_id=audit.name,
        crossings=[("exit", 6.0, 7.0)],
        prior_truth_paths=[prior_truth_path],
        confirm_reviewed_every_frame=True,
    )
    assert annotations["review_complete"] is True
    assert {row["direction"] for row in annotations["segments"][0]["crossings"]} == {
        "entry",
        "exit",
    }
    upgraded = freeze_reviewed_truth(
        selection,
        review_index,
        upgrade_annotations_path,
        tmp_path / "upgraded_mixed_truth.json",
        confirm_reviewed_every_frame=True,
        prior_truth_paths=[prior_truth_path],
    )
    assert upgraded["summary"]["truth_crossings"] == 2
    assert upgraded["summary"]["exhaustive_reviewed_segments"] == 1


def test_review_bookmarks_toggle_and_import_into_exhaustive_annotations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selection, audit = _make_audit_selection_for_negative_freeze(tmp_path, monkeypatch)
    review_index = _write_every_frame_review_index(selection, tmp_path / "review", audit.name)
    review_payload = json.loads(review_index.read_text(encoding="utf-8"))
    segment_id = str(review_payload["segments"][0]["segment_id"])
    bookmark_path = tmp_path / "review" / "review_bookmarks.json"

    started = _update_review_bookmarks(
        bookmark_path,
        selection_path=selection,
        review_index_path=review_index,
        session_id=audit.name,
        segment_id=segment_id,
        action="exit",
        source_seconds=4.0,
        frame_index=60,
    )
    assert started["open_crossing"]["direction"] == "exit"

    completed = _update_review_bookmarks(
        bookmark_path,
        selection_path=selection,
        review_index_path=review_index,
        session_id=audit.name,
        segment_id=segment_id,
        action="exit",
        source_seconds=5.0,
        frame_index=75,
    )
    assert completed["open_crossing"] is None
    assert completed["crossings"][0]["clip_window_seconds"] == [4.0, 5.0]
    assert _review_bookmark_crossings(
        bookmark_path,
        selection_path=selection,
        review_index_path=review_index,
        session_id=audit.name,
    ) == [("exit", 4.0, 5.0)]

    annotations = prepare_exhaustive_truth_annotations(
        selection,
        tmp_path / "bookmarked_annotations.json",
        session_id=audit.name,
        review_bookmarks_path=bookmark_path,
        review_index_path=review_index,
        confirm_reviewed_every_frame=True,
    )

    assert annotations["segments"][0]["crossings"][0]["direction"] == "exit"
    assert annotations["review_bookmarks"]["authoritative_for_truth"] is False
    assert annotations["review_bookmarks"]["imported_crossing_count"] == 1


def test_review_bookmarks_fail_closed_on_wrong_review_index_or_unfinished_crossing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selection, audit = _make_audit_selection_for_negative_freeze(tmp_path, monkeypatch)
    review_index = _write_every_frame_review_index(selection, tmp_path / "review", audit.name)
    review_payload = json.loads(review_index.read_text(encoding="utf-8"))
    segment_id = str(review_payload["segments"][0]["segment_id"])
    bookmark_path = tmp_path / "review" / "review_bookmarks.json"

    _update_review_bookmarks(
        bookmark_path,
        selection_path=selection,
        review_index_path=review_index,
        session_id=audit.name,
        segment_id=segment_id,
        action="entry",
        source_seconds=2.0,
        frame_index=30,
    )
    with pytest.raises(RuntimeError, match="unfinished crossing"):
        _review_bookmark_crossings(
            bookmark_path,
            selection_path=selection,
            review_index_path=review_index,
            session_id=audit.name,
        )

    _update_review_bookmarks(
        bookmark_path,
        selection_path=selection,
        review_index_path=review_index,
        session_id=audit.name,
        segment_id=segment_id,
        action="undo",
        source_seconds=2.1,
        frame_index=31,
    )
    other_index = tmp_path / "review" / "other_index.json"
    other_index.write_text(review_index.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="different review index"):
        _review_bookmark_crossings(
            bookmark_path,
            selection_path=selection,
            review_index_path=other_index,
            session_id=audit.name,
        )


def test_freeze_reviewed_truth_rejects_unreviewed_or_sampled_annotations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selection, audit = _make_audit_selection_for_negative_freeze(tmp_path, monkeypatch)
    review_index = _write_every_frame_review_index(selection, tmp_path / "review", audit.name)
    annotations_path = tmp_path / "annotations.json"
    annotations = build_truth_template(selection, annotations_path)
    annotations["review_complete"] = True
    annotations_path.write_text(json.dumps(annotations), encoding="utf-8")

    with pytest.raises(RuntimeError, match="every selected review segment"):
        freeze_reviewed_truth(
            selection,
            review_index,
            annotations_path,
            tmp_path / "truth.json",
            confirm_reviewed_every_frame=True,
        )

    annotations["segments"][0]["reviewed"] = True
    annotations_path.write_text(json.dumps(annotations), encoding="utf-8")
    with pytest.raises(RuntimeError, match="review_mode=every_saved_frame"):
        freeze_reviewed_truth(
            selection,
            review_index,
            annotations_path,
            tmp_path / "truth.json",
            confirm_reviewed_every_frame=True,
        )


def test_freeze_negative_truth_rejects_missing_confirmation_and_incomplete_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selection, audit = _make_audit_selection_for_negative_freeze(tmp_path, monkeypatch)
    review_index = _write_every_frame_review_index(selection, tmp_path / "review", audit.name)

    with pytest.raises(RuntimeError, match="confirm-no-crossings"):
        freeze_negative_truth(
            selection,
            review_index,
            tmp_path / "annotations.json",
            tmp_path / "truth.json",
            confirm_no_crossings=False,
            review_note="",
        )

    payload = json.loads(review_index.read_text(encoding="utf-8"))
    payload["segments"][0]["frames_rendered"] = 149
    review_index.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="review count mismatch"):
        freeze_negative_truth(
            selection,
            review_index,
            tmp_path / "annotations.json",
            tmp_path / "truth.json",
            confirm_no_crossings=True,
            review_note="Checked all saved pairs; no crossing.",
        )


def test_freeze_media_selection_accepts_legacy_timing_without_absolute_anchor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    high = _make_media_only_session(tmp_path, "20260909_001000_deadbeef")
    (high / "timing.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "sample_index": index,
                    "video_index": index,
                    "pair_source_offset_ms": index * (1000.0 / 15.0),
                    "observed_wall_offset_ms": index * (1000.0 / 15.0),
                    "wall_clock_error_ms": 0.0,
                }
            )
            for index in range(150)
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        harness,
        "_probe_video_file",
        lambda path: {
            "ok": True,
            "fps": 15.0,
            "frames": 150,
            "duration_seconds": 10.0,
            "bytes": path.stat().st_size,
        },
    )
    result = freeze_media_selection(
        recording_root=tmp_path,
        output_path=tmp_path / "selection.json",
        seed="legacy-compatible-v1",
        start=None,
        finish=None,
        minimum_fps=15.0,
        session_count=1,
    )
    assert result["summary"]["high_cadence_session_count"] == 1


def test_clip_relative_truth_freezes_without_fake_utc_crossing_window(tmp_path: Path) -> None:
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "shards": {
                    "chronological_coverage": {"windows": []},
                    "high_cadence_enrichment": {
                        "sessions": [
                            {
                                "session_sample_id": "H001",
                                "session_id": "s1",
                                "coordinate_system": "clip_source_relative_v1",
                                "clip_window_seconds": [0.0, 10.0],
                                "started_at": "2026-09-08T00:00:00+00:00",
                                "finished_at": "2026-09-08T00:00:10+00:00",
                                "target_fps": 15.0,
                            }
                        ]
                    },
                },
                "selected_media": [],
            }
        ),
        encoding="utf-8",
    )
    annotations_path = tmp_path / "annotations.json"
    annotations = build_truth_template(selection_path, annotations_path)
    assert "review_window_utc" not in annotations["segments"][0]
    assert annotations["segments"][0]["clip_window_seconds"] == [0.0, 10.0]
    annotations["review_complete"] = True
    annotations["segments"][0]["reviewed"] = True
    annotations["segments"][0]["review_mode"] = "every_saved_frame"
    annotations["segments"][0]["crossings"] = [
        {
            "truth_id": "t1",
            "direction": "entry",
            "clip_window_seconds": [4.0, 4.8],
            "actor": "person in light shirt",
        }
    ]
    annotations_path.write_text(json.dumps(annotations), encoding="utf-8")

    truth = freeze_truth(selection_path, annotations_path, tmp_path / "truth.json")

    assert truth["crossings"][0]["clip_window_seconds"] == [4.0, 4.8]
    assert "time_window_utc" not in truth["crossings"][0]
    assert truth["reviewed_segments"][0]["exhaustive_for_physical_crossings"] is True


def test_freeze_media_selection_rejects_source_timing_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    high = _make_media_only_session(tmp_path, "20260909_001000_deadbeef")
    rows = [json.loads(line) for line in (high / "timing.jsonl").read_text(encoding="utf-8").splitlines()]
    for index in range(75, len(rows)):
        rows[index]["pair_source_offset_ms"] += 250.0
    (high / "timing.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(
        harness,
        "_probe_video_file",
        lambda path: {
            "ok": True,
            "fps": 15.0,
            "frames": 150,
            "duration_seconds": 10.0,
            "bytes": path.stat().st_size,
        },
    )
    with pytest.raises(RuntimeError, match="saved source timing gap"):
        freeze_media_selection(
            recording_root=tmp_path,
            output_path=tmp_path / "selection.json",
            seed="gap-rejection-v1",
            start=None,
            finish=None,
            minimum_fps=15.0,
            session_count=1,
        )


def test_strict_timing_accepts_installed_camera_high_rate_jitter(tmp_path: Path) -> None:
    session = _make_media_only_session(tmp_path, "20260909_001000_deadbeef")
    rows = [json.loads(line) for line in (session / "timing.jsonl").read_text(encoding="utf-8").splitlines()]
    # One 140 ms interval is above the old cadence-derived cutoff but still
    # inside the installed-camera p99.9 jitter envelope plus the frozen margin.
    extra_ms = 140.0 - (1000.0 / 15.0)
    for index in range(75, len(rows)):
        rows[index]["pair_source_offset_ms"] += extra_ms
    (session / "timing.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )

    summary = harness._strict_timing_summary(
        session / "timing.jsonl",
        expected_samples=150,
        fps=15.0,
    )

    assert summary["source_timing_continuous"] is True
    assert summary["max_source_gap_ms"] == pytest.approx(140.0, abs=0.01)
    assert summary["source_gap_limit_ms"] == 150.0


def test_live_event_maps_to_clip_source_time_without_absolute_clock(tmp_path: Path) -> None:
    session = tmp_path / "session-1"
    session.mkdir()
    (session / "manifest.json").write_text(
        json.dumps({"started_at": "2026-09-08T00:00:00+00:00", "target_fps": 15.0}),
        encoding="utf-8",
    )
    timing_rows = [
        {"sample_index": 0, "video_index": 0, "pair_source_offset_ms": 100.0},
        {"sample_index": 1, "video_index": 1, "pair_source_offset_ms": 166.667},
    ]
    (session / "timing.jsonl").write_text(
        "\n".join(json.dumps(row) for row in timing_rows) + "\n", encoding="utf-8"
    )
    event = {
        "event_id": "e1",
        "revision": 1,
        "status": "confirmed",
        "direction": "exit",
        "source": {"timestamp_ms": 1002.0, "slot_id": "A", "track_id": 1},
        "arrival": {"timestamp_ms": 1050.0, "slot_id": "B", "track_id": 2},
    }
    sample_rows = []
    for index, captured_ms in enumerate((1002.0, 1068.667)):
        sample_rows.append(
            {
                "sample_index": index,
                "A": {"captured_at_ns": int((captured_ms - 1.0) * 1_000_000)},
                "B": {"captured_at_ns": int(captured_ms * 1_000_000)},
                "tracks": {"passage": {"events": [event]}},
            }
        )
    (session / "samples.jsonl").write_text(
        "\n".join(json.dumps(row) for row in sample_rows) + "\n", encoding="utf-8"
    )

    events, metadata = _session_live_events(session, require_wall_clock=False)

    assert len(events) == 1
    assert events[0]["clip_interval_seconds"] == [0.0, 0.048]
    assert metadata["clip_clock_mapping_span_ms"] < 0.001


def test_audit_status_derives_queue_and_verifies_score_truth_chain(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()

    def write_selection(path: Path, session_id: str, local_start: str) -> str:
        path.write_text(
            json.dumps(
                {
                    "selection_policy": {"validation_audit_only": True},
                    "selected_media": [{"session_id": session_id, "files": {}}],
                    "shards": {
                        "high_cadence_enrichment": {
                            "sessions": [
                                    {
                                        "session_id": session_id,
                                        "directory_local_started_at": local_start,
                                        "duration_seconds": 10.0,
                                        "target_fps": 15.0,
                                        "paired_samples": 150,
                                        "source_timing_continuous": True,
                                    }
                            ]
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        return harness._sha256_text(path)

    scored_selection = frozen / "scored_selection.json"
    scored_selection_sha = write_selection(
        scored_selection, "20260909_010000_aaaa", "2026-09-09T01:00:00+07:00"
    )
    truth_path = frozen / "scored_truth.json"
    truth_path.write_text(
        json.dumps(
            {
                "truth_frozen_before_live_output_review": True,
                "selection": {"sha256": scored_selection_sha},
                "summary": {"truth_crossings": 0},
                "reviewed_segments": [],
            }
        ),
        encoding="utf-8",
    )
    truth_sha = harness._sha256_text(truth_path)
    (frozen / "scored_score.json").write_text(
        json.dumps(
            {
                "evidence_class": "post-truth actual saved live V30 pilot score",
                "selection": {"sha256": scored_selection_sha},
                "truth": {"sha256": truth_sha},
                "score": {
                    "truth_crossings": 0,
                    "observed_emitted_events": 0,
                    "false_positive": 0,
                    "false_negative": 0,
                },
            }
        ),
        encoding="utf-8",
    )

    pending_selection = frozen / "pending_selection.json"
    write_selection(pending_selection, "20260909_020000_bbbb", "2026-09-09T02:00:00+07:00")

    result = audit_status(frozen)

    assert result["summary"] == {
        "selection_count": 2,
        "session_count": 2,
        "scored_selection_count": 1,
        "truth_frozen_unscored_selection_count": 0,
        "acquisition_fault_selection_count": 0,
        "acquisition_fault_session_count": 0,
        "unspent_selection_count": 1,
        "unspent_session_count": 1,
        "chain_error_count": 0,
        "unreadable_artifact_count": 0,
            "invalidation_count": 0,
            "valid_invalidation_count": 0,
            "invalidated_artifact_count": 0,
            "preservation_artifact_count": 0,
            "preserved_session_count": 0,
            "preserved_unselected_session_count": 0,
            "scored_session_count": 1,
            "scored_media_seconds": 10.0,
            "scored_media_hours": 0.0028,
            "scored_truth_crossings": 0,
            "scored_true_positive": 0,
            "scored_false_positive": 0,
            "scored_false_negative": 0,
            "scored_observed_emitted_events": 0,
            "scored_unclassified_event_count": 0,
            "scored_recall_identifiable": False,
            "scored_recall": None,
            "scored_recall_wilson_lower95": None,
            "scored_recall_wilson_upper95": None,
        }
    by_session = {row["session_ids"][0]: row for row in result["audits"]}
    assert by_session["20260909_010000_aaaa"]["status"] == "scored"
    assert by_session["20260909_010000_aaaa"]["chain_errors"] == []
    assert by_session["20260909_020000_bbbb"]["status"] == "unspent"


def test_audit_status_excludes_hash_bound_invalidated_truth_and_score(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    selection = frozen / "selection.json"
    selection.write_text(
        json.dumps(
            {
                "selection_policy": {"validation_audit_only": True},
                "selected_media": [{"session_id": "20260909_010000_aaaa", "files": {}}],
                "shards": {
                    "high_cadence_enrichment": {
                        "sessions": [
                            {
                                "session_id": "20260909_010000_aaaa",
                                "directory_local_started_at": "2026-09-09T01:00:00+07:00",
                                "duration_seconds": 60.0,
                                "target_fps": 15.0,
                                "paired_samples": 900,
                                "source_timing_continuous": True,
                            }
                        ]
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    selection_sha = harness._sha256_text(selection)
    truth = frozen / "truth.json"
    truth.write_text(
        json.dumps(
            {
                "truth_frozen_before_live_output_review": True,
                "selection": {"sha256": selection_sha},
                "summary": {"truth_crossings": 1},
            }
        ),
        encoding="utf-8",
    )
    truth_sha = harness._sha256_text(truth)
    score = frozen / "score.json"
    score.write_text(
        json.dumps(
            {
                "evidence_class": "post-truth actual saved live V30 pilot score",
                "selection": {"sha256": selection_sha},
                "truth": {"sha256": truth_sha},
                "score": {
                    "truth_crossings": 1,
                    "true_positive": 0,
                    "false_positive": 0,
                    "false_negative": 1,
                    "observed_emitted_events": 0,
                    "unclassified_event_count": 0,
                },
            }
        ),
        encoding="utf-8",
    )
    score_sha = harness._sha256_text(score)
    invalidation = frozen / "correction.json"
    invalidation.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "evidence_class": "frozen evidence invalidation",
                "reason": "candidate-blind re-review disproved the crossing label",
                "invalidates": [
                    {"path": str(truth), "sha256": truth_sha},
                    {"path": str(score), "sha256": score_sha},
                ],
            }
        ),
        encoding="utf-8",
    )

    result = audit_status(frozen)

    assert result["summary"]["chain_error_count"] == 0
    assert result["summary"]["invalidation_count"] == 1
    assert result["summary"]["valid_invalidation_count"] == 1
    assert result["summary"]["invalidated_artifact_count"] == 2
    assert result["audits"][0]["status"] == "unspent"
    assert result["audits"][0]["truth_artifacts"] == []
    assert result["audits"][0]["score_artifacts"] == []
    assert result["invalidations"][0]["valid"] is True
    assert result["invalidation_errors"] == []


def test_audit_status_fails_closed_on_broken_invalidation_reference(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    invalidation = frozen / "correction.json"
    invalidation.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "evidence_class": "frozen evidence invalidation",
                "reason": "test bad correction",
                "invalidates": [{"path": "missing.json", "sha256": "a" * 64}],
            }
        ),
        encoding="utf-8",
    )

    result = audit_status(frozen)

    assert result["summary"]["chain_error_count"] == 1
    assert result["summary"]["invalidation_count"] == 1
    assert result["summary"]["valid_invalidation_count"] == 0
    assert result["summary"]["invalidated_artifact_count"] == 0
    assert "unknown artifact SHA" in result["invalidation_errors"][0]


def test_audit_status_reports_but_does_not_queue_preservation_artifacts(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    preservation = frozen / "preservation.json"
    preservation.write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "queue_role": "preservation_only",
                    "preservation_only": True,
                },
                "selected_media": [
                    {"session_id": "20260909_030000_cccc", "files": {}},
                    {"session_id": "20260909_030010_dddd", "files": {}},
                ],
                "shards": {"high_cadence_enrichment": {"sessions": []}},
            }
        ),
        encoding="utf-8",
    )

    result = audit_status(frozen)

    assert result["summary"]["selection_count"] == 0
    assert result["summary"]["session_count"] == 0
    assert result["summary"]["unspent_session_count"] == 0
    assert result["summary"]["preservation_artifact_count"] == 1
    assert result["summary"]["preserved_session_count"] == 2
    assert result["summary"]["preserved_unselected_session_count"] == 2
    assert result["audits"] == []
    assert result["review_backlog"] == [
        {
            "path": str(preservation),
            "sha256": harness._sha256_text(preservation),
            "session_ids": ["20260909_030000_cccc", "20260909_030010_dddd"],
            "local_starts": [],
        }
    ]
    assert [row["session_id"] for row in result["review_backlog_sessions"]] == [
        "20260909_030000_cccc",
        "20260909_030010_dddd",
    ]
    assert result["preservations"][0]["session_ids"] == [
        "20260909_030000_cccc",
        "20260909_030010_dddd",
    ]


def test_discontinuous_preserved_audit_stays_visible_and_closes_as_candidate_blind_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = tmp_path / "media"
    media.mkdir()
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    audit = _make_media_only_session(media, "20260909_205523_fedc766c")
    (audit / VALIDATION_AUDIT_MARKER).touch()
    (audit / VALIDATION_AUDIT_COMPLETE_MARKER).touch()
    rows = [json.loads(line) for line in (audit / "timing.jsonl").read_text(encoding="utf-8").splitlines()]
    for index in range(75, len(rows)):
        rows[index]["pair_source_offset_ms"] += 250.0
    (audit / "timing.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(
        harness,
        "_probe_video_file",
        lambda path: {
            "ok": True,
            "fps": 15.0,
            "frames": 150,
            "duration_seconds": 10.0,
            "bytes": path.stat().st_size,
        },
    )
    preservation = frozen / "audit_preservation_205523.json"
    freeze_media_selection(
        recording_root=media,
        output_path=preservation,
        seed="preserve-205523-v1",
        start=None,
        finish=None,
        minimum_fps=15.0,
        audit_only=True,
        session_ids=[audit.name],
        preservation_only=True,
    )
    policy = frozen / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "prospective_boundary": {
                    "last_pre_policy_session_id": "20260909_162039_4afbee8c"
                },
                "inclusion_rule": {
                    "include_every_later_completed_audit": True,
                    "motion_or_activity_used_for_inclusion": False,
                    "candidate_output_used_for_inclusion": False,
                },
            }
        ),
        encoding="utf-8",
    )

    status_before = audit_status(frozen)
    assert status_before["summary"]["preserved_unselected_session_count"] == 1
    backlog = status_before["review_backlog_sessions"][0]
    assert backlog["session_id"] == audit.name
    assert backlog["source_timing_continuous"] is False
    assert backlog["max_source_gap_ms"] > backlog["source_gap_limit_ms"]
    prospective_before = prospective_audit_status(frozen, policy)
    assert prospective_before["summary"]["preserved_unselected_session_count"] == 1

    plan = audit_review_plan(
        frozen,
        after_session_id="20260909_162039_4afbee8c",
        batch_size=4,
    )
    assert plan["selected_session_ids"] == [audit.name]
    assert plan["selected_disposition"] == "timing_acquisition_fault"
    assert plan["selected_sessions"][0]["strict_negative_capable_pre_review"] is False

    qualification_selection = frozen / "prospective_audit_review_205523_v1.json"
    freeze_media_selection(
        recording_root=media,
        output_path=qualification_selection,
        seed="qualify-205523-v1",
        start=None,
        finish=None,
        minimum_fps=15.0,
        audit_only=True,
        session_ids=[audit.name],
        acquisition_qualification_only=True,
    )
    with pytest.raises(RuntimeError, match="acquisition-qualification-only media artifact cannot be used as truth"):
        build_truth_template(qualification_selection, tmp_path / "qualification-truth.json")

    fault_path = frozen / "prospective_audit_review_205523_acquisition_fault_v1.json"
    fault = harness.freeze_audit_acquisition_fault(
        qualification_selection,
        None,
        fault_path,
    )
    assert fault["qualification"] == "unscorable_acquisition_fault"
    assert fault["qualification_basis"] == "source_timing_discontinuity"
    assert fault["candidate_output_opened"] is False
    assert fault["candidate_performance_denominator"] is False

    status_after = audit_status(frozen)
    assert status_after["summary"]["acquisition_fault_selection_count"] == 1
    assert status_after["summary"]["acquisition_fault_session_count"] == 1
    assert status_after["summary"]["preserved_unselected_session_count"] == 0
    assert status_after["summary"]["unspent_session_count"] == 0
    assert status_after["summary"]["chain_error_count"] == 0
    prospective_after = prospective_audit_status(frozen, policy)
    assert prospective_after["summary"]["acquisition_fault_selection_count"] == 1
    assert prospective_after["summary"]["acquisition_fault_session_count"] == 1
    assert prospective_after["summary"]["preserved_unselected_session_count"] == 0
    assert prospective_after["summary"]["unspent_session_count"] == 0
    next_plan = audit_review_plan(
        frozen,
        after_session_id="20260909_162039_4afbee8c",
        batch_size=4,
    )
    assert next_plan["recovery_selection"] is None
    assert next_plan["selected_session_ids"] == []


def test_prospective_audit_status_excludes_pre_boundary_engineering_evidence(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    boundary = "20260909_162039_4afbee8c"
    policy_path = frozen / "policy.json"
    policy_path.write_text(
        json.dumps(
            {
                "frozen_candidate": "V30",
                "prospective_boundary": {"last_pre_policy_session_id": boundary},
                "inclusion_rule": {
                    "include_every_later_completed_audit": True,
                    "motion_or_activity_used_for_inclusion": False,
                    "candidate_output_used_for_inclusion": False,
                },
            }
        ),
        encoding="utf-8",
    )

    def write_scored(prefix: str, session_id: str, seconds: float, truth_crossings: int) -> None:
        selection = frozen / f"{prefix}_selection.json"
        selection.write_text(
            json.dumps(
                {
                    "selection_policy": {"validation_audit_only": True},
                    "selected_media": [{"session_id": session_id, "files": {}}],
                    "shards": {
                        "high_cadence_enrichment": {
                            "sessions": [
                                {
                                    "session_id": session_id,
                                    "directory_local_started_at": "2026-09-09T16:30:00+07:00",
                                    "duration_seconds": seconds,
                                    "target_fps": 15.0,
                                    "paired_samples": int(seconds * 15),
                                    "source_timing_continuous": True,
                                }
                            ]
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        selection_sha = harness._sha256_text(selection)
        truth = frozen / f"{prefix}_truth.json"
        truth.write_text(
            json.dumps(
                {
                    "truth_frozen_before_live_output_review": True,
                    "selection": {"sha256": selection_sha},
                    "summary": {"truth_crossings": truth_crossings},
                }
            ),
            encoding="utf-8",
        )
        truth_sha = harness._sha256_text(truth)
        (frozen / f"{prefix}_score.json").write_text(
            json.dumps(
                {
                    "evidence_class": "post-truth actual saved live V30 pilot score",
                    "selection": {"sha256": selection_sha},
                    "truth": {"sha256": truth_sha},
                    "score": {
                        "truth_crossings": truth_crossings,
                        "true_positive": truth_crossings,
                        "false_positive": 0,
                        "false_negative": 0,
                        "observed_emitted_events": truth_crossings,
                        "unclassified_event_count": 0,
                    },
                }
            ),
            encoding="utf-8",
        )

    write_scored("old", "20260909_160518_be95ff83", 60.0, 1)
    write_scored("new", "20260909_163000_bbbb", 60.0, 0)

    result = prospective_audit_status(frozen, policy_path)

    assert result["summary"] == {
        "selected_selection_count": 1,
        "selected_session_count": 1,
        "scored_selection_count": 1,
        "scored_session_count": 1,
        "acquisition_fault_selection_count": 0,
        "acquisition_fault_session_count": 0,
        "acquisition_fault_session_fraction": 0.0,
        "acquisition_fault_free_session_count": 1,
        "acquisition_fault_free_session_fraction": 1.0,
        "acquisition_fault_basis_session_counts": {},
        "acquisition_fault_camera_session_counts": {},
        "positive_salvage_candidate_session_count": 0,
        "unspent_selection_count": 0,
        "unspent_session_count": 0,
        "scored_media_seconds": 60.0,
        "scored_media_hours": 0.0167,
        "truth_crossings": 0,
        "true_positive": 0,
        "false_positive": 0,
        "false_negative": 0,
        "observed_emitted_events": 0,
        "unclassified_event_count": 0,
        "recall_identifiable": False,
        "recall": None,
        "recall_wilson_lower95": None,
        "recall_wilson_upper95": None,
        "recall_evidence_state": "candidate_score_has_no_positive_truth",
        "preserved_unselected_session_count": 0,
        "chain_error_count": 0,
    }
    assert result["audits"][0]["session_ids"] == ["20260909_163000_bbbb"]
    assert result["local_hour_counts"]["selected_sessions"] == {"16": 1}
    assert result["local_hour_counts"]["scored_sessions"] == {"16": 1}
    assert result["local_hour_counts"]["acquisition_fault_sessions"] == {}
    assert result["local_hour_counts"]["acquisition_fault_free_sessions"] == {"16": 1}
    assert result["local_hour_counts"]["positive_salvage_candidate_sessions"] == {}
    assert result["local_hour_counts"]["unspent_sessions"] == {}


def test_prospective_truth_stopping_progress_is_candidate_blind(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    policy = frozen / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "frozen_candidate": "V32",
                "prospective_boundary": {
                    "last_pre_policy_session_id": "20260909_160000_aaaa",
                },
                "inclusion_rule": {
                    "include_every_later_completed_audit": True,
                    "motion_or_activity_used_for_inclusion": False,
                    "candidate_output_used_for_inclusion": False,
                },
                "stopping_contract": {
                    "minimum_reviewed_truth_crossings": 3,
                },
            }
        ),
        encoding="utf-8",
    )

    def write_truth(
        prefix: str,
        session_id: str,
        truth_ids: list[str],
        *,
        exhaustive: bool,
    ) -> tuple[Path, Path]:
        selection = frozen / f"{prefix}_selection.json"
        selection.write_text(
            json.dumps(
                {
                    "selection_policy": {"validation_audit_only": True},
                    "selected_media": [{"session_id": session_id, "files": {}}],
                    "shards": {
                        "high_cadence_enrichment": {
                            "sessions": [
                                {
                                    "session_id": session_id,
                                    "directory_local_started_at": "2026-09-09T16:30:00+07:00",
                                    "duration_seconds": 300.0,
                                    "target_fps": 15.0,
                                    "paired_samples": 4500,
                                    "source_timing_continuous": True,
                                }
                            ]
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        truth = frozen / f"{prefix}_truth.json"
        truth.write_text(
            json.dumps(
                {
                    "truth_frozen_before_live_output_review": True,
                    "selection": {"sha256": harness._sha256_text(selection)},
                    "summary": {"truth_crossings": len(truth_ids)},
                    "crossings": [
                        {
                            "truth_id": truth_id,
                            "session_id": session_id,
                            "direction": "entry" if index % 2 == 0 else "exit",
                        }
                        for index, truth_id in enumerate(truth_ids)
                    ],
                    "reviewed_segments": [
                        {
                            "session_id": session_id,
                            "review_mode": "every_saved_frame" if exhaustive else "sampled",
                            "exhaustive_for_physical_crossings": exhaustive,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        return selection, truth

    write_truth("first", "20260909_163000_bbbb", ["T001"], exhaustive=True)
    second_selection, _ = write_truth(
        "second_sampled",
        "20260909_164000_cccc",
        ["T002", "T003"],
        exhaustive=False,
    )
    # An exhaustive re-review is allowed to repeat the same frozen truth IDs.
    # The stop counter must count physical truths once, not artifact rows.
    (frozen / "second_exhaustive_truth.json").write_text(
        json.dumps(
            {
                "truth_frozen_before_live_output_review": True,
                "selection": {"sha256": harness._sha256_text(second_selection)},
                "summary": {"truth_crossings": 2},
                "crossings": [
                    {
                        "truth_id": "T002",
                        "session_id": "20260909_164000_cccc",
                        "direction": "entry",
                    },
                    {
                        "truth_id": "T003",
                        "session_id": "20260909_164000_cccc",
                        "direction": "exit",
                    },
                ],
                "reviewed_segments": [
                    {
                        "session_id": "20260909_164000_cccc",
                        "review_mode": "every_saved_frame",
                        "exhaustive_for_physical_crossings": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    result = prospective_audit_status(frozen, policy)

    assert result["summary"]["frozen_truth_crossings"] == 3
    assert result["summary"]["truth_crossing_target"] == 3
    assert result["summary"]["truth_crossings_remaining"] == 0
    assert result["summary"]["truth_target_reached"] is True
    assert result["summary"]["truth_cutoff_candidate_session_id"] == "20260909_164000_cccc"
    assert result["summary"]["truth_cutoff_session_id"] == "20260909_164000_cccc"
    assert result["summary"]["truth_cutoff_chronology_complete"] is True
    assert result["summary"]["unresolved_truth_cutoff_session_ids"] == []
    assert result["summary"]["frozen_truth_session_counts"] == {
        "20260909_163000_bbbb": 1,
        "20260909_164000_cccc": 2,
    }
    assert result["summary"]["candidate_score_artifact_count"] == 0
    assert result["summary"]["truth_crossings"] is None
    assert result["summary"]["true_positive"] is None
    assert result["summary"]["false_positive"] is None
    assert result["summary"]["false_negative"] is None
    assert result["summary"]["recall"] is None
    assert result["summary"]["recall_evidence_state"] == "candidate_score_not_opened"
    assert result["summary"]["stopping_contract_error_count"] == 0
    assert result["summary"]["exhaustive_truth_session_count"] == 2
    assert result["summary"]["missing_exhaustive_truth_session_ids"] == []
    # Reaching the truth count is not enough. The cohort must be closed before
    # candidate output can be opened.
    assert result["summary"]["candidate_blind_truth_ready_for_scoring"] is False


def test_prospective_truth_target_does_not_resolve_cutoff_ahead_of_chronology(
    tmp_path: Path,
) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    policy = frozen / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "frozen_candidate": "V32",
                "prospective_boundary": {"last_pre_policy_session_id": "20260909_160000_base"},
                "inclusion_rule": {
                    "include_every_later_completed_audit": True,
                    "motion_or_activity_used_for_inclusion": False,
                    "candidate_output_used_for_inclusion": False,
                },
                "stopping_contract": {"minimum_reviewed_truth_crossings": 1},
            }
        ),
        encoding="utf-8",
    )
    first = "20260909_163000_aaaa"
    second = "20260909_164000_bbbb"
    selection = frozen / "selection.json"
    selection.write_text(
        json.dumps(
            {
                "selection_policy": {"validation_audit_only": True},
                "selected_media": [
                    {"session_id": first, "files": {}},
                    {"session_id": second, "files": {}},
                ],
                "shards": {
                    "high_cadence_enrichment": {
                        "sessions": [
                            {
                                "session_id": first,
                                "directory_local_started_at": "2026-09-09T16:30:00+07:00",
                                "duration_seconds": 300.0,
                                "target_fps": 15.0,
                                "paired_samples": 4500,
                                "source_timing_continuous": True,
                            },
                            {
                                "session_id": second,
                                "directory_local_started_at": "2026-09-09T16:40:00+07:00",
                                "duration_seconds": 300.0,
                                "target_fps": 15.0,
                                "paired_samples": 4500,
                                "source_timing_continuous": True,
                            },
                        ]
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    selection_sha = harness._sha256_text(selection)
    sampled = frozen / "sampled_truth.json"
    sampled.write_text(
        json.dumps(
            {
                "truth_frozen_before_live_output_review": True,
                "selection": {"sha256": selection_sha},
                "summary": {"truth_crossings": 1},
                "crossings": [
                    {"truth_id": "T-second", "session_id": second, "direction": "entry"}
                ],
                "reviewed_segments": [
                    {
                        "session_id": second,
                        "review_mode": "sampled",
                        "exhaustive_for_physical_crossings": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    pending = prospective_audit_status(frozen, policy)
    assert pending["summary"]["truth_target_reached"] is True
    assert pending["summary"]["truth_cutoff_candidate_session_id"] == second
    assert pending["summary"]["truth_cutoff_session_id"] is None
    assert pending["summary"]["truth_cutoff_chronology_complete"] is False
    assert pending["summary"]["unresolved_truth_cutoff_session_ids"] == [first, second]

    exhaustive = frozen / "exhaustive_truth.json"
    exhaustive.write_text(
        json.dumps(
            {
                "truth_frozen_before_live_output_review": True,
                "selection": {"sha256": selection_sha},
                "summary": {"truth_crossings": 1},
                "crossings": [
                    {"truth_id": "T-second", "session_id": second, "direction": "entry"}
                ],
                "reviewed_segments": [
                    {
                        "session_id": first,
                        "review_mode": "every_saved_frame",
                        "exhaustive_for_physical_crossings": True,
                    },
                    {
                        "session_id": second,
                        "review_mode": "every_saved_frame",
                        "exhaustive_for_physical_crossings": True,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    complete = prospective_audit_status(frozen, policy)
    assert complete["summary"]["truth_cutoff_chronology_complete"] is True
    assert complete["summary"]["unresolved_truth_cutoff_session_ids"] == []
    assert complete["summary"]["truth_cutoff_session_id"] == second


def test_prospective_score_before_truth_target_is_chain_error(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    policy = frozen / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "frozen_candidate": "V32",
                "prospective_boundary": {
                    "last_pre_policy_session_id": "20260909_160000_aaaa",
                },
                "inclusion_rule": {
                    "include_every_later_completed_audit": True,
                    "motion_or_activity_used_for_inclusion": False,
                    "candidate_output_used_for_inclusion": False,
                },
                "stopping_contract": {
                    "minimum_reviewed_truth_crossings": 2,
                },
            }
        ),
        encoding="utf-8",
    )
    session_id = "20260909_163000_bbbb"
    selection = frozen / "selection.json"
    selection.write_text(
        json.dumps(
            {
                "selection_policy": {"validation_audit_only": True},
                "selected_media": [{"session_id": session_id, "files": {}}],
                "shards": {
                    "high_cadence_enrichment": {
                        "sessions": [
                            {
                                "session_id": session_id,
                                "directory_local_started_at": "2026-09-09T16:30:00+07:00",
                                "duration_seconds": 300.0,
                                "target_fps": 15.0,
                                "paired_samples": 4500,
                                "source_timing_continuous": True,
                            }
                        ]
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    selection_sha = harness._sha256_text(selection)
    truth = frozen / "truth.json"
    truth.write_text(
        json.dumps(
            {
                "truth_frozen_before_live_output_review": True,
                "selection": {"sha256": selection_sha},
                "summary": {"truth_crossings": 1},
                "crossings": [
                    {
                        "truth_id": "T001",
                        "session_id": session_id,
                        "direction": "entry",
                    }
                ],
                "reviewed_segments": [
                    {
                        "session_id": session_id,
                        "review_mode": "every_saved_frame",
                        "exhaustive_for_physical_crossings": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (frozen / "score.json").write_text(
        json.dumps(
            {
                "evidence_class": "post-truth actual saved live passage pilot score",
                "selection": {"sha256": selection_sha},
                "truth": {"sha256": harness._sha256_text(truth)},
                "score": {
                    "truth_crossings": 1,
                    "true_positive": 1,
                    "false_positive": 0,
                    "false_negative": 0,
                    "observed_emitted_events": 1,
                    "unclassified_event_count": 0,
                },
            }
        ),
        encoding="utf-8",
    )

    result = prospective_audit_status(frozen, policy)

    assert result["summary"]["truth_target_reached"] is False
    assert result["summary"]["candidate_score_artifact_count"] == 1
    assert result["summary"]["stopping_contract_error_count"] >= 2
    assert result["summary"]["chain_error_count"] >= 2
    assert any(
        "before the candidate-blind truth stopping target" in error
        for error in result["stopping_contract_errors"]
    )
    assert any(
        "before a candidate-blind collection closure" in error
        for error in result["stopping_contract_errors"]
    )


def test_prospective_collection_closure_caps_status_and_review_plan(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    policy = frozen / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "frozen_candidate": "V30",
                "prospective_boundary": {
                    "last_pre_policy_session_id": "20260909_160000_aaaa",
                },
                "inclusion_rule": {
                    "include_every_later_completed_audit": True,
                    "motion_or_activity_used_for_inclusion": False,
                    "candidate_output_used_for_inclusion": False,
                },
            }
        ),
        encoding="utf-8",
    )

    def write_preservation(path: Path, session_id: str, started_at: str) -> None:
        path.write_text(
            json.dumps(
                {
                    "selection_policy": {
                        "validation_audit_only": True,
                        "queue_role": "preservation_only",
                        "preservation_only": True,
                    },
                    "selected_media": [{"session_id": session_id, "files": {}}],
                    "shards": {
                        "high_cadence_enrichment": {
                            "sessions": [
                                {
                                    "session_id": session_id,
                                    "directory_local_started_at": started_at,
                                    "duration_seconds": 300.0,
                                    "target_fps": 15.0,
                                    "paired_samples": 4500,
                                    "source_timing_continuous": True,
                                }
                            ]
                        }
                    },
                }
            ),
            encoding="utf-8",
        )

    included = frozen / "preservation_included.json"
    write_preservation(included, "20260909_163000_bbbb", "2026-09-09T16:30:00+07:00")
    write_preservation(
        frozen / "preservation_future.json",
        "20260909_170000_cccc",
        "2026-09-09T17:00:00+07:00",
    )

    closure_path = frozen / "prospective_collection_closure_test.json"
    frozen_result = harness.freeze_prospective_collection_closure(
        policy,
        included,
        "20260909_163000_bbbb",
        closure_path,
    )
    assert frozen_result["last_included_session_id"] == "20260909_163000_bbbb"

    status = prospective_audit_status(frozen, policy)
    assert status["collection_closure"]["last_included_session_id"] == "20260909_163000_bbbb"
    assert status["summary"]["preserved_unselected_session_count"] == 1

    plan = audit_review_plan(frozen, policy_path=policy, batch_size=4)
    assert plan["collection_closure"]["last_included_session_id"] == "20260909_163000_bbbb"
    assert plan["summary"]["later_preserved_unselected_session_count"] == 1
    assert plan["selected_session_ids"] == ["20260909_163000_bbbb"]


def test_prospective_collection_closure_requires_last_session_in_preservation(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    policy = frozen / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "prospective_boundary": {"last_pre_policy_session_id": "20260909_160000_aaaa"},
                "inclusion_rule": {
                    "include_every_later_completed_audit": True,
                    "motion_or_activity_used_for_inclusion": False,
                    "candidate_output_used_for_inclusion": False,
                },
            }
        ),
        encoding="utf-8",
    )
    preservation = frozen / "preservation.json"
    preservation.write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "queue_role": "preservation_only",
                    "preservation_only": True,
                },
                "selected_media": [{"session_id": "20260909_163000_bbbb", "files": {}}],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="not bound by final preservation"):
        harness.freeze_prospective_collection_closure(
            policy,
            preservation,
            "20260909_170000_cccc",
            frozen / "prospective_collection_closure_bad.json",
        )


def test_300s_capture_contract_fails_short_audit_closed_before_review(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    boundary = "20260910_025801_4634a7b6"
    session_id = "20260910_031500_abcd1234"
    policy_path = frozen / "policy.json"
    policy_path.write_text(
        json.dumps(
            {
                "frozen_candidate": "V30",
                "prospective_boundary": {"last_pre_policy_session_id": boundary},
                "capture_contract": {
                    "expected_duration_seconds": 300.0,
                    "completed_media_duration_tolerance_seconds": 2.0,
                    "accepted_duration_seconds": {"minimum": 298.0, "maximum": 302.0},
                },
                "inclusion_rule": {
                    "include_every_later_completed_audit": True,
                    "motion_or_activity_used_for_inclusion": False,
                    "candidate_output_used_for_inclusion": False,
                },
            }
        ),
        encoding="utf-8",
    )
    preservation = frozen / "preservation.json"
    preservation.write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "queue_role": "preservation_only",
                    "preservation_only": True,
                },
                "selected_media": [{"session_id": session_id, "files": {}}],
                "shards": {
                    "high_cadence_enrichment": {
                        "sessions": [
                            {
                                "session_id": session_id,
                                "directory_local_started_at": "2026-09-10T03:15:00+07:00",
                                "duration_seconds": 60.0,
                                "target_fps": 15.0,
                                "paired_samples": 900,
                                "source_timing_continuous": True,
                                "max_source_gap_ms": 100.0,
                                "source_gap_limit_ms": 150.0,
                            }
                        ]
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    status = prospective_audit_status(frozen, policy_path)
    assert status["summary"]["capture_contract_violation_session_count"] == 1
    assert status["summary"]["preserved_unselected_capture_contract_violation_session_count"] == 1
    assert status["capture_contract_violations"]["preserved_unselected_sessions"][session_id][
        "observed_duration_seconds"
    ] == 60.0

    plan = audit_review_plan(frozen, policy_path=policy_path, batch_size=4)
    assert plan["selected_session_ids"] == [session_id]
    assert plan["selected_disposition"] == "capture_contract_acquisition_fault"
    assert plan["selected_sessions"][0]["capture_contract"]["compliant"] is False
    assert plan["selected_sessions"][0]["strict_negative_capable_pre_review"] is False

    selection = frozen / "prospective_selection.json"
    selection.write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "queue_role": "acquisition_qualification",
                    "acquisition_qualification_only": True,
                },
                "selected_media": [{"session_id": session_id, "files": {}}],
                "shards": {
                    "high_cadence_enrichment": {
                        "sessions": [
                            {
                                "session_id": session_id,
                                "directory_local_started_at": "2026-09-10T03:15:00+07:00",
                                "duration_seconds": 60.0,
                                "target_fps": 15.0,
                                "paired_samples": 900,
                                "source_timing_continuous": True,
                                "max_source_gap_ms": 100.0,
                                "source_gap_limit_ms": 150.0,
                            }
                        ]
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    fault_path = frozen / "capture_fault.json"
    fault = harness.freeze_audit_acquisition_fault(
        selection,
        None,
        fault_path,
        prospective_policy_path=policy_path,
    )
    assert fault["qualification"] == "unscorable_acquisition_fault"
    assert fault["qualification_basis"] == "completed_media_duration_contract"
    assert fault["candidate_output_opened"] is False
    assert fault["candidate_performance_denominator"] is False
    assert fault["segments"][0]["observed_duration_seconds"] == 60.0
    assert fault["prospective_policy"]["sha256"] == harness._sha256_text(policy_path)

    status_after = prospective_audit_status(frozen, policy_path)
    assert status_after["summary"]["acquisition_fault_session_count"] == 1
    assert status_after["summary"]["acquisition_fault_free_session_count"] == 0
    assert status_after["summary"]["acquisition_fault_basis_session_counts"] == {
        "completed_media_duration_contract": 1
    }
    assert status_after["summary"]["positive_salvage_candidate_session_count"] == 0


def test_300s_capture_contract_accepts_completed_media_within_tolerance(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    boundary = "20260910_025801_4634a7b6"
    session_id = "20260910_031500_abcd1234"
    policy_path = frozen / "policy.json"
    policy_path.write_text(
        json.dumps(
            {
                "prospective_boundary": {"last_pre_policy_session_id": boundary},
                "capture_contract": {
                    "expected_duration_seconds": 300.0,
                    "completed_media_duration_tolerance_seconds": 2.0,
                },
                "inclusion_rule": {
                    "include_every_later_completed_audit": True,
                    "motion_or_activity_used_for_inclusion": False,
                    "candidate_output_used_for_inclusion": False,
                },
            }
        ),
        encoding="utf-8",
    )
    (frozen / "preservation.json").write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "queue_role": "preservation_only",
                    "preservation_only": True,
                },
                "selected_media": [{"session_id": session_id, "files": {}}],
                "shards": {
                    "high_cadence_enrichment": {
                        "sessions": [
                            {
                                "session_id": session_id,
                                "directory_local_started_at": "2026-09-10T03:15:00+07:00",
                                "duration_seconds": 299.25,
                                "target_fps": 15.0,
                                "paired_samples": 4489,
                                "source_timing_continuous": True,
                                "max_source_gap_ms": 100.0,
                                "source_gap_limit_ms": 150.0,
                            }
                        ]
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    plan = audit_review_plan(frozen, policy_path=policy_path, batch_size=1)
    assert plan["selected_disposition"] == "review"
    assert plan["selected_session_ids"] == [session_id]
    assert plan["selected_sessions"][0]["capture_contract"]["compliant"] is True
    assert plan["selected_sessions"][0]["strict_negative_capable_pre_review"] is True


def test_prospective_status_derives_legacy_visual_fault_basis_without_rewriting(
    tmp_path: Path,
) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    policy_path = frozen / "policy.json"
    boundary = "20260909_162039_4afbee8c"
    policy_path.write_text(
        json.dumps(
            {
                "frozen_candidate": "V30",
                "prospective_boundary": {"last_pre_policy_session_id": boundary},
                "inclusion_rule": {
                    "include_every_later_completed_audit": True,
                    "motion_or_activity_used_for_inclusion": False,
                    "candidate_output_used_for_inclusion": False,
                },
            }
        ),
        encoding="utf-8",
    )
    session_id = "20260909_194728_5abcfcd0"
    selection = frozen / "selection.json"
    selection.write_text(
        json.dumps(
            {
                "selection_policy": {"validation_audit_only": True},
                "selected_media": [{"session_id": session_id, "files": {}}],
                "shards": {
                    "high_cadence_enrichment": {
                        "sessions": [
                            {
                                "session_id": session_id,
                                "directory_local_started_at": "2026-09-09T19:47:28+07:00",
                                "duration_seconds": 60.0,
                                "target_fps": 15.0,
                                "paired_samples": 900,
                                "source_timing_continuous": True,
                            }
                        ]
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    selection_sha = harness._sha256_text(selection)
    fault = frozen / "legacy_visual_fault.json"
    original = {
        "evidence_class": "candidate-blind audit acquisition qualification",
        "qualification": "unscorable_acquisition_fault",
        "selection": {"sha256": selection_sha},
        "review": {"path": "review/index.json", "sha256": "deadbeef"},
        "candidate_output_opened": False,
        "candidate_performance_denominator": False,
        "session_ids": [session_id],
        "reason": "required saved camera signal was not continuously observable enough to support physical-crossing absence",
        "visual_observability_policy": {"policy_id": "saved_media_resume_signal_v1"},
        "segments": [
            {
                "session_id": session_id,
                "visual_observability": {
                    "cameras": {
                        "A": {"absence_observable": False},
                        "B": {"absence_observable": True},
                    }
                },
            }
        ],
    }
    fault.write_text(json.dumps(original), encoding="utf-8")
    before = fault.read_bytes()

    result = prospective_audit_status(frozen, policy_path)

    assert result["summary"]["acquisition_fault_basis_session_counts"] == {
        "saved_media_visual_observability": 1
    }
    assert result["summary"]["acquisition_fault_camera_session_counts"] == {"A": 1}
    assert result["summary"]["positive_salvage_candidate_session_count"] == 1
    assert result["local_hour_counts"]["positive_salvage_candidate_sessions"] == {"19": 1}
    assert result["positive_salvage_candidates"] == [
        {
            "session_id": session_id,
            "directory_local_started_at": "2026-09-09T19:47:28+07:00",
            "duration_seconds": 60.0,
            "qualification_basis": "saved_media_visual_observability",
            "failed_cameras": ["A"],
            "source_selection": {
                "path": str(selection),
                "sha256": selection_sha,
            },
            "qualification_artifacts": [
                {"path": str(fault), "sha256": harness._sha256_text(fault)}
            ],
            "positive_search_selection": None,
            "positive_truth_already_frozen": False,
            "next_action": "freeze_positive_salvage_selection",
        }
    ]
    plan = positive_salvage_plan(frozen, policy_path)
    assert plan["summary"] == {"unresolved_candidate_count": 1, "selected_candidate_count": 1}
    assert plan["selected_candidates"] == result["positive_salvage_candidates"]
    assert fault.read_bytes() == before

    completed_search = frozen / "legacy_visual_fault_positive_search_complete.json"
    completed_search.write_text(
        json.dumps(
            {
                **original,
                "qualification_basis": "saved_media_visual_observability",
                "positive_search": {
                    "path": "positive_search/index.json",
                    "sha256": "f" * 64,
                    "review_complete": True,
                    "visible_crossing_found": False,
                    "authoritative_for_crossing_absence": False,
                },
            }
        ),
        encoding="utf-8",
    )
    closed = prospective_audit_status(frozen, policy_path)
    assert closed["summary"]["positive_salvage_candidate_session_count"] == 0
    assert closed["positive_salvage_candidates"] == []
    assert positive_salvage_plan(frozen, policy_path)["summary"] == {
        "unresolved_candidate_count": 0,
        "selected_candidate_count": 0,
    }


def test_positive_salvage_visible_truth_stays_blocking_until_full_search_completion(
    tmp_path: Path,
) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    session_id = "20260914_080000_deadbeef"
    policy = frozen / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "frozen_candidate": "V32",
                "prospective_boundary": {"last_pre_policy_session_id": "20260911_170000_base"},
                "inclusion_rule": {
                    "include_every_later_completed_audit": True,
                    "motion_or_activity_used_for_inclusion": False,
                    "candidate_output_used_for_inclusion": False,
                },
                "stopping_contract": {"minimum_reviewed_truth_crossings": 1},
            }
        ),
        encoding="utf-8",
    )
    source_selection = frozen / "source_selection.json"
    source_selection.write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "queue_role": "review_queue",
                    "preservation_only": False,
                    "acquisition_qualification_only": False,
                    "positive_discovery_allowed": False,
                    "seed": "source",
                },
                "selected_media": [{"session_id": session_id, "files": {}}],
                "shards": {
                    "high_cadence_enrichment": {
                        "sessions": [
                            {
                                "session_id": session_id,
                                "directory_local_started_at": "2026-09-14T08:00:00+07:00",
                                "duration_seconds": 300.0,
                                "target_fps": 15.0,
                                "paired_samples": 4500,
                                "source_timing_continuous": True,
                                "truth_scope": "exhaustive_physical_truth_capable",
                            }
                        ]
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    source_sha = harness._sha256_text(source_selection)
    source_fault = frozen / "source_fault.json"
    source_fault.write_text(
        json.dumps(
            {
                "evidence_class": "candidate-blind audit acquisition qualification",
                "qualification": "unscorable_acquisition_fault",
                "qualification_basis": "saved_media_visual_observability",
                "selection": {"path": str(source_selection), "sha256": source_sha},
                "candidate_output_opened": False,
                "candidate_performance_denominator": False,
                "session_ids": [session_id],
                "visual_observability_policy": {"policy_id": "saved_media_resume_signal_v1"},
                "segments": [
                    {
                        "session_id": session_id,
                        "visual_observability": {
                            "cameras": {
                                "A": {"absence_observable": False},
                                "B": {"absence_observable": True},
                            }
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    salvage_selection = frozen / "salvage_selection.json"
    freeze_positive_salvage_selection(source_selection, source_fault, salvage_selection)
    salvage_sha = harness._sha256_text(salvage_selection)
    positive_truth = frozen / "salvage_positive_truth.json"
    positive_truth.write_text(
        json.dumps(
            {
                "truth_frozen_before_live_output_review": True,
                "selection": {"path": str(salvage_selection), "sha256": salvage_sha},
                "summary": {"truth_crossings": 1},
                "crossings": [
                    {
                        "truth_id": "salvage-visible-1",
                        "session_id": session_id,
                        "direction": "entry",
                    }
                ],
                "reviewed_segments": [
                    {
                        "session_id": session_id,
                        "review_mode": "sampled",
                        "exhaustive_for_physical_crossings": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    pending = prospective_audit_status(frozen, policy)
    assert pending["summary"]["frozen_truth_crossings"] == 1
    assert pending["summary"]["truth_target_reached"] is True
    assert pending["summary"]["truth_cutoff_chronology_complete"] is False
    assert pending["summary"]["unresolved_truth_cutoff_session_ids"] == [session_id]
    assert pending["summary"]["positive_salvage_candidate_session_count"] == 1
    assert pending["positive_salvage_candidates"][0]["session_id"] == session_id
    assert pending["positive_salvage_candidates"][0]["positive_truth_already_frozen"] is True
    assert (
        pending["positive_salvage_candidates"][0]["next_action"]
        == "freeze_positive_search_completion_after_visible_truth"
    )

    completion = frozen / "salvage_positive_search_complete.json"
    completion.write_text(
        json.dumps(
            {
                "evidence_class": "candidate-blind audit acquisition qualification",
                "qualification": "unscorable_acquisition_fault",
                "qualification_basis": "saved_media_visual_observability",
                "selection": {"path": str(salvage_selection), "sha256": salvage_sha},
                "positive_search": {
                    "path": "positive_search/index.json",
                    "sha256": "f" * 64,
                    "review_complete": True,
                    "visible_crossing_found": True,
                    "authoritative_for_crossing_absence": False,
                },
                "visible_positive_truth": {
                    "path": str(positive_truth),
                    "sha256": harness._sha256_text(positive_truth),
                    "truth_crossings": 1,
                    "truth_ids": ["salvage-visible-1"],
                    "all_visible_crossings_frozen_confirmed": True,
                },
                "candidate_output_opened": False,
                "candidate_performance_denominator": False,
                "session_ids": [session_id],
                "segments": [{"session_id": session_id}],
            }
        ),
        encoding="utf-8",
    )

    complete = prospective_audit_status(frozen, policy)
    assert complete["summary"]["positive_salvage_candidate_session_count"] == 0
    assert complete["positive_salvage_candidates"] == []
    assert complete["summary"]["truth_target_reached"] is True
    assert complete["summary"]["truth_cutoff_chronology_complete"] is True
    assert complete["summary"]["unresolved_truth_cutoff_session_ids"] == []
    assert complete["summary"]["truth_cutoff_session_id"] == session_id


def test_audit_policy_capacity_compares_collection_and_review_cost() -> None:
    current = audit_policy_capacity(
        duration_seconds=60,
        interval_seconds=900,
        jitter_seconds=300,
        media_mib_per_minute=13.2,
    )
    candidate = audit_policy_capacity(
        duration_seconds=60,
        interval_seconds=300,
        jitter_seconds=60,
        media_mib_per_minute=13.2,
    )

    assert current["schedule"]["nominal_high_rate_duty_cycle"] == pytest.approx(1 / 15)
    assert current["review"]["pages_per_audit"] == 9
    assert current["review"]["nominal_pages_per_hour"] == 36.0
    assert candidate["schedule"]["nominal_high_rate_duty_cycle"] == pytest.approx(0.2)
    assert candidate["schedule"]["minimum_start_gap_seconds"] == 240.0
    assert candidate["schedule"]["maximum_start_gap_seconds"] == 360.0
    assert candidate["review"]["pages_per_audit"] == 9
    assert candidate["review"]["nominal_pages_per_hour"] == 108.0
    assert candidate["review"]["nominal_pages_per_day"] == 2592.0
    assert candidate["storage_estimate"]["basis"] == "explicit"
    assert candidate["storage_estimate"]["nominal_media_gib_per_day"] == pytest.approx(3.712)


def test_audit_storage_observation_uses_newest_unique_frozen_audits(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()

    def write_preservation(path: Path, sessions: list[dict[str, object]]) -> None:
        path.write_text(
            json.dumps(
                {
                    "selection_policy": {
                        "validation_audit_only": True,
                        "queue_role": "preservation_only",
                        "preservation_only": True,
                    },
                    "shards": {"high_cadence_enrichment": {"sessions": sessions}},
                }
            ),
            encoding="utf-8",
        )

    mib = 1024 * 1024
    row1 = {
        "session_id": "20260910_100000_aaaa",
        "duration_seconds": 300.0,
        "media_bytes": 100 * mib,
        "target_fps": 15.0,
    }
    row2 = {
        "session_id": "20260910_110000_bbbb",
        "duration_seconds": 300.0,
        "media_bytes": 200 * mib,
        "target_fps": 15.0,
    }
    row3 = {
        "session_id": "20260910_120000_cccc",
        "duration_seconds": 300.0,
        "media_bytes": 300 * mib,
        "target_fps": 15.0,
    }
    write_preservation(frozen / "a.json", [row1, row2])
    # A later artifact may repeat an already-frozen session while extending
    # coverage.  It must not double-weight the observed rate.
    write_preservation(frozen / "b.json", [row2, row3])

    result = audit_storage_observation(frozen, recent_limit=2)

    assert result["selection"]["session_ids"] == [
        "20260910_110000_bbbb",
        "20260910_120000_cccc",
    ]
    assert result["observation"]["total_media_bytes"] == 500 * mib
    assert result["observation"]["observed_mib_per_high_rate_minute"] == pytest.approx(50.0)
    assert result["observation"]["mean_media_mib_per_audit"] == pytest.approx(250.0)


def test_audit_storage_observation_rejects_conflicting_duplicate_evidence(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    base = {
        "selection_policy": {
            "validation_audit_only": True,
            "queue_role": "preservation_only",
            "preservation_only": True,
        },
        "shards": {
            "high_cadence_enrichment": {
                "sessions": [
                    {
                        "session_id": "20260910_100000_aaaa",
                        "duration_seconds": 300.0,
                        "media_bytes": 100,
                        "target_fps": 15.0,
                    }
                ]
            }
        },
    }
    (frozen / "a.json").write_text(json.dumps(base), encoding="utf-8")
    conflict = json.loads(json.dumps(base))
    conflict["shards"]["high_cadence_enrichment"]["sessions"][0]["media_bytes"] = 101
    (frozen / "b.json").write_text(json.dumps(conflict), encoding="utf-8")

    with pytest.raises(RuntimeError, match="conflicting frozen storage observations"):
        audit_storage_observation(frozen)


def test_audit_status_review_backlog_excludes_sessions_already_selected(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    preservation = frozen / "preservation.json"
    preservation.write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "queue_role": "preservation_only",
                    "preservation_only": True,
                },
                "selected_media": [
                    {"session_id": "20260909_030000_cccc", "files": {}},
                    {"session_id": "20260909_030010_dddd", "files": {}},
                ],
                "shards": {"high_cadence_enrichment": {"sessions": []}},
            }
        ),
        encoding="utf-8",
    )
    selection = frozen / "selection.json"
    selection.write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "queue_role": "review_queue",
                    "preservation_only": False,
                },
                "selected_media": [{"session_id": "20260909_030000_cccc", "files": {}}],
                "shards": {"high_cadence_enrichment": {"sessions": []}},
            }
        ),
        encoding="utf-8",
    )

    result = audit_status(frozen)

    assert result["summary"]["preserved_session_count"] == 2
    assert result["summary"]["preserved_unselected_session_count"] == 1
    assert result["review_backlog"][0]["session_ids"] == ["20260909_030010_dddd"]
    assert result["review_backlog_sessions"][0]["session_id"] == "20260909_030010_dddd"


def test_audit_preservation_plan_lists_only_completed_uncovered_sessions(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    (frozen / "preservation.json").write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "queue_role": "preservation_only",
                    "preservation_only": True,
                },
                "selected_media": [{"session_id": "20260909_140000_aaaa", "files": {}}],
                "shards": {"high_cadence_enrichment": {"sessions": []}},
            }
        ),
        encoding="utf-8",
    )
    (frozen / "review_selection.json").write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "queue_role": "review_queue",
                    "preservation_only": False,
                },
                "selected_media": [{"session_id": "20260909_140500_bbbb", "files": {}}],
                "shards": {
                    "high_cadence_enrichment": {
                        "sessions": [
                            {"directory_local_started_at": "2026-09-09T14:05:00+07:00"}
                        ]
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    inbox = {
        "mode": "inbox",
        "sessions": [
            {
                "session_id": "20260909_140000_aaaa",
                "complete_for_fetch": True,
                "provenance_invalid": False,
            },
            {
                "session_id": "20260909_140500_bbbb",
                "complete_for_fetch": True,
                "provenance_invalid": False,
            },
            {
                "session_id": "20260909_140510_cccc",
                "complete_for_fetch": True,
                "provenance_invalid": False,
            },
            {
                "session_id": "20260909_141500_dddd",
                "complete_for_fetch": False,
                "provenance_invalid": False,
            },
        ],
        "occurrences": [
            {
                "occurrence_index": 1,
                "started_at": "2026-09-09T14:00:00",
                "session_ids": ["20260909_140000_aaaa"],
                "fragmented": False,
            },
            {
                "occurrence_index": 2,
                "started_at": "2026-09-09T14:05:00",
                "session_ids": ["20260909_140500_bbbb", "20260909_140510_cccc"],
                "fragmented": True,
            },
        ],
    }

    result = audit_preservation_plan(inbox, frozen)

    assert result["new_session_ids"] == ["20260909_140510_cccc"]
    assert result["summary"] == {
        "remote_complete_session_count": 3,
        "covered_complete_session_count": 2,
        "new_session_count": 1,
        "new_fetch_session_count": 1,
        "new_acquisition_fault_session_count": 0,
        "new_occurrence_count": 1,
        "fragmented_new_occurrence_count": 1,
        "historical_chain_error_count": 0,
        "historical_chain_errors_block_preservation": False,
    }
    assert result["new_occurrences"][0]["partially_covered"] is True
    assert result["new_occurrences"][0]["missing_session_ids"] == ["20260909_140510_cccc"]


def test_audit_preservation_plan_ignores_unrelated_historical_score_chain_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    inbox = {
        "mode": "inbox",
        "sessions": [
            {
                "session_id": "20260918_090000_abcd",
                "completed_for_disposition": True,
                "complete_for_fetch": True,
                "provenance_invalid": False,
            }
        ],
        "occurrences": [
            {
                "occurrence_index": 1,
                "started_at": "2026-09-18T09:00:00",
                "session_ids": ["20260918_090000_abcd"],
                "fragmented": False,
            }
        ],
    }
    monkeypatch.setattr(
        harness,
        "audit_status",
        lambda *_args, **_kwargs: {
            "summary": {"unreadable_artifact_count": 0, "chain_error_count": 7},
            "audits": [],
            "preservations": [],
        },
    )

    result = audit_preservation_plan(inbox, frozen)

    assert result["new_session_ids"] == ["20260918_090000_abcd"]
    assert result["summary"]["historical_chain_error_count"] == 7
    assert result["summary"]["historical_chain_errors_block_preservation"] is False


def test_audit_preservation_plan_splits_completed_missing_media_from_fetchable(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    missing_id = "20260910_162654_663771e3"
    fetchable_id = "20260910_164000_good"
    inbox = {
        "mode": "inbox",
        "sessions": [
            {
                "session_id": missing_id,
                "completed_for_disposition": True,
                "complete_for_fetch": False,
                "acquisition_fault_candidate": True,
                "provenance_invalid": False,
                "missing_required_safe_files": ["camera_a.mp4", "camera_b.mp4", "timing.jsonl"],
                "safe_file_bytes": {
                    "validation_audit.marker": 0,
                    "validation_audit.complete": 0,
                    "timing.jsonl": 0,
                },
            },
            {
                "session_id": fetchable_id,
                "completed_for_disposition": True,
                "complete_for_fetch": True,
                "acquisition_fault_candidate": False,
                "provenance_invalid": False,
                "missing_required_safe_files": [],
                "safe_file_bytes": {
                    "validation_audit.marker": 0,
                    "validation_audit.complete": 0,
                    "camera_a.mp4": 100,
                    "camera_b.mp4": 200,
                    "timing.jsonl": 50,
                },
            },
        ],
        "occurrences": [
            {
                "occurrence_index": 1,
                "started_at": "2026-09-10T16:26:54",
                "session_ids": [missing_id],
                "fragmented": False,
            },
            {
                "occurrence_index": 2,
                "started_at": "2026-09-10T16:40:00",
                "session_ids": [fetchable_id],
                "fragmented": False,
            },
        ],
    }

    result = audit_preservation_plan(inbox, frozen)

    assert result["new_session_ids"] == [fetchable_id]
    assert result["new_disposition_session_ids"] == [missing_id, fetchable_id]
    assert result["new_acquisition_fault_sessions"] == [
        {
            "session_id": missing_id,
            "started_at": None,
            "missing_required_safe_files": ["camera_a.mp4", "camera_b.mp4", "timing.jsonl"],
            "safe_file_bytes": {
                "validation_audit.marker": 0,
                "validation_audit.complete": 0,
                "timing.jsonl": 0,
            },
        }
    ]
    assert result["summary"]["new_session_count"] == 2
    assert result["summary"]["new_fetch_session_count"] == 1
    assert result["summary"]["new_acquisition_fault_session_count"] == 1


def test_freeze_missing_audit_media_fault_closes_audit_without_media(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    session_id = "20260910_162654_663771e3"
    inbox_path = tmp_path / "inbox.json"
    inbox_path.write_text(
        json.dumps(
            {
                "mode": "inbox",
                "input_contract": "candidate-blind safe-file names and byte sizes only",
                "remote_recording_root": "/home/test/SmartCampus/output/automatic_recordings",
                "sessions": [
                    {
                        "session_id": session_id,
                        "started_at": "2026-09-10T16:26:54",
                        "completed_for_disposition": True,
                        "complete_for_fetch": False,
                        "acquisition_fault_candidate": True,
                        "provenance_invalid": False,
                        "missing_required_safe_files": [
                            "camera_a.mp4",
                            "camera_b.mp4",
                            "timing.jsonl",
                        ],
                        "safe_file_bytes": {
                            "validation_audit.marker": 0,
                            "validation_audit.complete": 0,
                            "timing.jsonl": 0,
                        },
                    }
                ],
                "occurrences": [],
            }
        ),
        encoding="utf-8",
    )
    artifact = frozen / "missing_media_fault.json"

    frozen_result = freeze_missing_audit_media_fault(inbox_path, [session_id], artifact)
    status = audit_status(frozen)
    plan = audit_preservation_plan(json.loads(inbox_path.read_text(encoding="utf-8")), frozen)

    assert frozen_result["summary"]["acquisition_fault_session_count"] == 1
    assert status["summary"]["selection_count"] == 1
    assert status["summary"]["session_count"] == 1
    assert status["summary"]["acquisition_fault_selection_count"] == 1
    assert status["summary"]["acquisition_fault_session_count"] == 1
    assert status["summary"]["chain_error_count"] == 0
    assert status["audits"][0]["status"] == "acquisition_fault"
    assert status["audits"][0]["remote_media_unavailable"] is True
    assert status["audits"][0]["valid_qualification_artifacts"][0]["qualification_basis"] == "missing_required_audit_media"
    assert plan["new_disposition_session_ids"] == []
    assert plan["new_session_ids"] == []


def test_audit_preservation_plan_fails_closed_on_invalid_remote_marker(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    inbox = {
        "mode": "inbox",
        "sessions": [
            {
                "session_id": "20260909_141500_bad0",
                "complete_for_fetch": False,
                "provenance_invalid": True,
            }
        ],
        "occurrences": [],
    }

    with pytest.raises(RuntimeError, match="invalid marker provenance"):
        audit_preservation_plan(inbox, frozen)


def test_audit_review_plan_is_chronological_and_respects_prospective_boundary(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()

    def write_preservation(name: str, session_id: str, started_at: str, continuous: bool = True) -> None:
        (frozen / name).write_text(
            json.dumps(
                {
                    "selection_policy": {
                        "validation_audit_only": True,
                        "queue_role": "preservation_only",
                        "preservation_only": True,
                    },
                    "selected_media": [{"session_id": session_id, "files": {}}],
                    "shards": {
                        "high_cadence_enrichment": {
                            "sessions": [
                                {
                                    "session_id": session_id,
                                    "directory_local_started_at": started_at,
                                    "duration_seconds": 60.0,
                                    "target_fps": 15.0,
                                    "paired_samples": 900,
                                    "source_timing_continuous": continuous,
                                }
                            ]
                        }
                    },
                }
            ),
            encoding="utf-8",
        )

    write_preservation("old.json", "20260909_161500_aaaa", "2026-09-09T16:15:00+07:00")
    write_preservation("later2.json", "20260909_164500_cccc", "2026-09-09T16:45:00+07:00", False)
    write_preservation("later1.json", "20260909_163000_bbbb", "2026-09-09T16:30:00+07:00")

    result = audit_review_plan(
        frozen,
        after_session_id="20260909_162039_4afbee8c",
        batch_size=2,
    )

    assert result["selected_session_ids"] == ["20260909_163000_bbbb"]
    assert result["selected_disposition"] == "review"
    assert result["summary"]["later_preserved_unselected_session_count"] == 2
    assert result["summary"]["recoverable_unspent_selection_count"] == 0
    assert result["summary"]["selected_session_count"] == 1
    assert result["selected_sessions"][0]["strict_negative_capable_pre_review"] is True

    # A candidate-blind scout may locate a later positive before quiet earlier
    # sessions are exhaustively reviewed. Explicit promotion spends only that
    # preserved session; it does not change chronological cohort membership.
    explicit = audit_review_plan(
        frozen,
        after_session_id="20260909_162039_4afbee8c",
        batch_size=2,
        session_id="20260909_164500_cccc",
    )
    assert explicit["explicit_session_id"] == "20260909_164500_cccc"
    assert explicit["selected_session_ids"] == ["20260909_164500_cccc"]
    assert explicit["selected_disposition"] == "timing_acquisition_fault"
    with pytest.raises(RuntimeError, match="currently preserved-unselected"):
        audit_review_plan(
            frozen,
            after_session_id="20260909_162039_4afbee8c",
            session_id="20260909_170000_missing",
        )

    first_selection = frozen / "selected_first.json"
    first_selection.write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "queue_role": "review_queue",
                    "preservation_only": False,
                },
                "selected_media": [{"session_id": "20260909_163000_bbbb", "files": {}}],
                "shards": {
                    "high_cadence_enrichment": {
                        "sessions": [
                            {
                                "session_id": "20260909_163000_bbbb",
                                "directory_local_started_at": "2026-09-09T16:30:00+07:00",
                                "duration_seconds": 60.0,
                                "target_fps": 15.0,
                                "paired_samples": 900,
                                "source_timing_continuous": True,
                            }
                        ]
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (frozen / "selected_first_truth.json").write_text(
        json.dumps(
            {
                "truth_frozen_before_live_output_review": True,
                "selection": {"sha256": harness._sha256_text(first_selection)},
                "summary": {"truth_crossings": 0},
            }
        ),
        encoding="utf-8",
    )
    second = audit_review_plan(
        frozen,
        after_session_id="20260909_162039_4afbee8c",
        batch_size=2,
    )
    assert second["recovery_selection"] is None
    assert second["selected_session_ids"] == ["20260909_164500_cccc"]
    assert second["selected_disposition"] == "timing_acquisition_fault"
    assert second["selected_sessions"][0]["strict_negative_capable_pre_review"] is False


def test_audit_review_plan_can_upgrade_sampled_positive_truth_without_reselecting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = "20260909_163000_bbbb"
    selection = tmp_path / "positive_selection.json"
    selection.write_text("{}", encoding="utf-8")
    status = {
        "audits": [
            {
                "path": str(selection),
                "sha256": harness._sha256_text(selection),
                "status": "truth_frozen_unscored",
                "session_ids": [session_id],
                "truth_reviewed_session_ids": [session_id],
                "truth_artifacts": [
                    {
                        "path": "sampled_positive_truth.json",
                        "reviewed_segments": [
                            {
                                "session_id": session_id,
                                "review_mode": "sampled",
                                "exhaustive_for_physical_crossings": False,
                            }
                        ],
                    }
                ],
                "valid_score_artifacts": [],
            }
        ],
        "review_backlog_sessions": [],
    }
    monkeypatch.setattr(harness, "audit_status", lambda *_args, **_kwargs: status)

    result = audit_review_plan(
        tmp_path,
        after_session_id="20260909_162039_4afbee8c",
        upgrade_session_id=session_id,
    )

    assert result["explicit_upgrade_session_id"] == session_id
    assert result["selected_disposition"] == "exhaustive_upgrade"
    assert result["selected_session_ids"] == [session_id]
    assert result["summary"]["selected_session_count"] == 1
    assert result["upgrade_selection"]["path"] == str(selection)
    assert result["selected_sessions"][0]["path"] == str(selection)

    status["audits"][0]["truth_artifacts"][0]["reviewed_segments"][0][
        "exhaustive_for_physical_crossings"
    ] = True
    with pytest.raises(RuntimeError, match="already has exhaustive"):
        audit_review_plan(
            tmp_path,
            after_session_id="20260909_162039_4afbee8c",
            upgrade_session_id=session_id,
        )

    with pytest.raises(ValueError, match="either session_id or upgrade_session_id"):
        audit_review_plan(
            tmp_path,
            after_session_id="20260909_162039_4afbee8c",
            session_id=session_id,
            upgrade_session_id=session_id,
        )


def test_audit_status_keeps_unreviewed_sessions_pending_after_partial_positive_score(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    first = "20260909_163000_aaaa"
    second = "20260909_164500_bbbb"
    selection = frozen / "batched_selection.json"
    selection.write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "queue_role": "review_queue",
                    "preservation_only": False,
                },
                "selected_media": [
                    {"session_id": first, "files": {}},
                    {"session_id": second, "files": {}},
                ],
                "shards": {
                    "high_cadence_enrichment": {
                        "sessions": [
                            {
                                "session_id": first,
                                "directory_local_started_at": "2026-09-09T16:30:00+07:00",
                                "duration_seconds": 60.0,
                                "target_fps": 15.0,
                                "paired_samples": 900,
                                "source_timing_continuous": True,
                            },
                            {
                                "session_id": second,
                                "directory_local_started_at": "2026-09-09T16:45:00+07:00",
                                "duration_seconds": 60.0,
                                "target_fps": 15.0,
                                "paired_samples": 900,
                                "source_timing_continuous": True,
                            },
                        ]
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    selection_sha = harness._sha256_text(selection)
    truth = frozen / "partial_truth.json"
    truth.write_text(
        json.dumps(
            {
                "truth_frozen_before_live_output_review": True,
                "selection": {"sha256": selection_sha},
                "summary": {"truth_crossings": 1},
                "reviewed_segments": [
                    {"segment_id": "R0001", "session_id": first}
                ],
            }
        ),
        encoding="utf-8",
    )
    truth_sha = harness._sha256_text(truth)
    (frozen / "partial_score.json").write_text(
        json.dumps(
            {
                "evidence_class": "post-truth actual saved live V30 pilot score",
                "selection": {"sha256": selection_sha},
                "truth": {"sha256": truth_sha},
                "score": {
                    "truth_crossings": 1,
                    "true_positive": 1,
                    "observed_emitted_events": 1,
                    "false_positive": 0,
                    "false_negative": 0,
                    "unclassified_event_count": 0,
                },
            }
        ),
        encoding="utf-8",
    )

    result = audit_status(frozen)
    row = result["audits"][0]
    assert row["status"] == "partially_spent"
    assert row["truth_reviewed_session_ids"] == [first]
    assert row["scored_session_ids"] == [first]
    assert row["unspent_session_ids"] == [second]
    assert result["summary"]["scored_session_count"] == 1
    assert result["summary"]["unspent_session_count"] == 1
    assert result["summary"]["scored_media_seconds"] == 60.0

    plan = audit_review_plan(
        frozen,
        after_session_id="20260909_162039_4afbee8c",
        batch_size=2,
    )
    assert plan["recovery_selection"] is None
    assert plan["summary"]["partial_review_pending_selection_count"] == 1
    assert plan["summary"]["partial_review_pending_session_count"] == 1
    assert plan["partial_review_pending_selections"][0]["session_ids"] == [second]


def test_audit_review_plan_explicit_earlier_session_leapfrogs_only_later_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    boundary = "20260909_162039_4afbee8c"
    earlier = "20260909_163000_aaaa"
    later = "20260909_164500_bbbb"
    status = {
        "audits": [
            {
                "path": str(tmp_path / "later_review.json"),
                "sha256": "later-sha",
                "status": "unspent",
                "session_ids": [later],
                "unspent_session_ids": [later],
                "local_starts": ["2026-09-09T16:45:00+07:00"],
                "media_seconds": 300.0,
                "queue_role": "review_queue",
                "acquisition_qualification_only": False,
                "positive_discovery_allowed": False,
                "session_details": [],
            }
        ],
        "review_backlog_sessions": [
            {
                "session_id": earlier,
                "directory_local_started_at": "2026-09-09T16:30:00+07:00",
                "target_fps": 15.0,
                "source_timing_continuous": True,
            }
        ],
    }
    monkeypatch.setattr(harness, "audit_status", lambda *_args, **_kwargs: status)

    plan = audit_review_plan(
        tmp_path,
        after_session_id=boundary,
        batch_size=1,
        session_id=earlier,
    )

    assert plan["recovery_selection"] is None
    assert plan["summary"]["blocking_recovery_selection_count"] == 1
    assert plan["summary"]["deferred_recovery_selection_count"] == 1
    assert plan["deferred_recovery_selections"][0]["session_ids"] == [later]
    assert plan["selected_session_ids"] == [earlier]


def test_audit_review_plan_explicit_session_cannot_leapfrog_earlier_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    boundary = "20260909_162039_4afbee8c"
    earlier = "20260909_163000_aaaa"
    later = "20260909_164500_bbbb"
    status = {
        "audits": [
            {
                "path": str(tmp_path / "earlier_review.json"),
                "sha256": "earlier-sha",
                "status": "unspent",
                "session_ids": [earlier],
                "unspent_session_ids": [earlier],
                "local_starts": ["2026-09-09T16:30:00+07:00"],
                "media_seconds": 300.0,
                "queue_role": "review_queue",
                "acquisition_qualification_only": False,
                "positive_discovery_allowed": False,
                "session_details": [],
            }
        ],
        "review_backlog_sessions": [
            {
                "session_id": later,
                "directory_local_started_at": "2026-09-09T16:45:00+07:00",
                "target_fps": 15.0,
                "source_timing_continuous": True,
            }
        ],
    }
    monkeypatch.setattr(harness, "audit_status", lambda *_args, **_kwargs: status)

    with pytest.raises(RuntimeError, match="earlier-or-equal review selection needs recovery"):
        audit_review_plan(
            tmp_path,
            after_session_id=boundary,
            batch_size=1,
            session_id=later,
        )


def test_audit_review_plan_positive_only_can_defer_earlier_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    boundary = "20260909_162039_4afbee8c"
    earlier = "20260909_163000_aaaa"
    later = "20260909_164500_bbbb"
    status = {
        "audits": [
            {
                "path": str(tmp_path / "earlier_review.json"),
                "sha256": "earlier-sha",
                "status": "unspent",
                "session_ids": [earlier],
                "unspent_session_ids": [earlier],
                "local_starts": ["2026-09-09T16:30:00+07:00"],
                "media_seconds": 300.0,
                "queue_role": "review_queue",
                "acquisition_qualification_only": False,
                "positive_discovery_allowed": False,
                "session_details": [],
            }
        ],
        "review_backlog_sessions": [
            {
                "session_id": later,
                "directory_local_started_at": "2026-09-09T16:45:00+07:00",
                "target_fps": 15.0,
                "source_timing_continuous": True,
            }
        ],
    }
    monkeypatch.setattr(harness, "audit_status", lambda *_args, **_kwargs: status)

    plan = audit_review_plan(
        tmp_path,
        after_session_id=boundary,
        batch_size=1,
        session_id=later,
        positive_only=True,
    )

    assert plan["positive_only"] is True
    assert plan["recovery_selection"] is None
    assert plan["summary"]["blocking_recovery_selection_count"] == 1
    assert plan["summary"]["deferred_recovery_selection_count"] == 1
    assert plan["deferred_recovery_selections"][0]["session_ids"] == [earlier]
    assert plan["selected_session_ids"] == [later]
    assert plan["selected_disposition"] == "review"


def test_audit_review_plan_positive_only_requires_explicit_session(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="positive-only audit review planning requires session_id"):
        audit_review_plan(tmp_path, positive_only=True)


def test_audit_review_plan_earlier_sampled_positive_upgrade_leapfrogs_later_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    boundary = "20260909_162039_4afbee8c"
    sampled = "20260909_163000_aaaa"
    later = "20260909_164500_bbbb"
    sampled_path = tmp_path / "sampled_positive.json"
    sampled_path.write_text("{}", encoding="utf-8")
    status = {
        "audits": [
            {
                "path": str(sampled_path),
                "sha256": harness._sha256_text(sampled_path),
                "status": "truth_frozen_unscored",
                "session_ids": [sampled],
                "truth_reviewed_session_ids": [sampled],
                "truth_artifacts": [
                    {
                        "reviewed_segments": [
                            {
                                "session_id": sampled,
                                "exhaustive_for_physical_crossings": False,
                            }
                        ]
                    }
                ],
                "valid_score_artifacts": [],
                "valid_qualification_artifacts": [],
                "acquisition_qualification_only": False,
            },
            {
                "path": str(tmp_path / "later_review.json"),
                "sha256": "later-sha",
                "status": "unspent",
                "session_ids": [later],
                "unspent_session_ids": [later],
                "local_starts": ["2026-09-09T16:45:00+07:00"],
                "media_seconds": 300.0,
                "queue_role": "review_queue",
                "acquisition_qualification_only": False,
                "positive_discovery_allowed": False,
                "session_details": [],
            },
        ],
        "review_backlog_sessions": [],
    }
    monkeypatch.setattr(harness, "audit_status", lambda *_args, **_kwargs: status)

    plan = audit_review_plan(
        tmp_path,
        after_session_id=boundary,
        batch_size=1,
        upgrade_session_id=sampled,
    )

    assert plan["recovery_selection"] is None
    assert plan["summary"]["deferred_recovery_selection_count"] == 1
    assert plan["deferred_recovery_selections"][0]["session_ids"] == [later]
    assert plan["selected_session_ids"] == [sampled]
    assert plan["selected_disposition"] == "exhaustive_upgrade"


def test_audit_review_plan_surfaces_post_boundary_unspent_selection_for_recovery(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    selection = frozen / "prospective_audit_review_20260909_163000_20260909_163000_v1.json"
    selection.write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "queue_role": "review_queue",
                    "preservation_only": False,
                },
                "selected_media": [{"session_id": "20260909_163000_bbbb", "files": {}}],
                "shards": {
                    "high_cadence_enrichment": {
                        "sessions": [
                            {
                                "session_id": "20260909_163000_bbbb",
                                "directory_local_started_at": "2026-09-09T16:30:00+07:00",
                                "duration_seconds": 60.0,
                                "target_fps": 15.0,
                                "paired_samples": 900,
                                "source_timing_continuous": True,
                            }
                        ]
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    result = audit_review_plan(
        frozen,
        after_session_id="20260909_162039_4afbee8c",
        batch_size=4,
    )

    assert result["summary"]["recoverable_unspent_selection_count"] == 1
    assert result["recovery_selection"]["path"] == str(selection)
    assert result["recovery_selection"]["session_ids"] == ["20260909_163000_bbbb"]


def test_audit_review_plan_explicit_same_session_recovers_existing_selection(
    tmp_path: Path,
) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    session_id = "20260909_163000_bbbb"
    selection = frozen / "prospective_audit_review_20260909_163000_20260909_163000_v1.json"
    selection.write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "queue_role": "review_queue",
                    "preservation_only": False,
                },
                "selected_media": [{"session_id": session_id, "files": {}}],
                "shards": {
                    "high_cadence_enrichment": {
                        "sessions": [
                            {
                                "session_id": session_id,
                                "directory_local_started_at": "2026-09-09T16:30:00+07:00",
                                "duration_seconds": 60.0,
                                "target_fps": 15.0,
                                "paired_samples": 900,
                                "source_timing_continuous": True,
                            }
                        ]
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    result = audit_review_plan(
        frozen,
        after_session_id="20260909_162039_4afbee8c",
        batch_size=1,
        session_id=session_id,
    )

    assert result["recovery_selection"]["path"] == str(selection)
    assert result["recovery_selection"]["session_ids"] == [session_id]
    assert result["selected_session_ids"] == []
    assert result["summary"]["deferred_recovery_selection_count"] == 0


def test_audit_review_plan_positive_search_debt_does_not_block_later_preserved_audit(
    tmp_path: Path,
) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    positive_search_selection = frozen / "prospective_audit_review_20260909_163000_20260909_163000_v1.json"
    positive_search_selection.write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "queue_role": "acquisition_qualification",
                    "preservation_only": False,
                    "acquisition_qualification_only": True,
                    "positive_discovery_allowed": True,
                },
                "selected_media": [{"session_id": "20260909_163000_bbbb", "files": {}}],
                "shards": {
                    "high_cadence_enrichment": {
                        "sessions": [
                            {
                                "session_id": "20260909_163000_bbbb",
                                "directory_local_started_at": "2026-09-09T16:30:00+07:00",
                                "duration_seconds": 60.0,
                                "target_fps": 15.0,
                                "paired_samples": 850,
                                "source_timing_continuous": False,
                                "max_source_gap_ms": 5000.0,
                                "source_gap_limit_ms": 150.0,
                            }
                        ]
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    later = frozen / "later_preservation.json"
    later.write_text(
        json.dumps(
            {
                "selection_policy": {
                    "validation_audit_only": True,
                    "queue_role": "preservation_only",
                    "preservation_only": True,
                },
                "selected_media": [{"session_id": "20260909_164500_cccc", "files": {}}],
                "shards": {
                    "high_cadence_enrichment": {
                        "sessions": [
                            {
                                "session_id": "20260909_164500_cccc",
                                "directory_local_started_at": "2026-09-09T16:45:00+07:00",
                                "duration_seconds": 60.0,
                                "target_fps": 15.0,
                                "paired_samples": 900,
                                "source_timing_continuous": True,
                                "max_source_gap_ms": 100.0,
                                "source_gap_limit_ms": 150.0,
                            }
                        ]
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    result = audit_review_plan(
        frozen,
        after_session_id="20260909_162039_4afbee8c",
        batch_size=1,
    )

    assert result["summary"]["recoverable_unspent_selection_count"] == 1
    assert result["summary"]["blocking_recovery_selection_count"] == 0
    assert result["summary"]["positive_search_pending_selection_count"] == 1
    assert result["summary"]["positive_search_pending_session_count"] == 1
    assert result["recovery_selection"] is None
    assert result["positive_search_pending_selections"][0]["path"] == str(
        positive_search_selection
    )
    assert result["selected_session_ids"] == ["20260909_164500_cccc"]
    assert result["selected_disposition"] == "review"


def test_recording_discovery_plan_excludes_audits_and_already_frozen_sessions(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    (frozen / "ordinary_selection.json").write_text(
        json.dumps(
            {
                "selection_policy": {"validation_audit_only": False},
                "selected_media": [{"session_id": "20260909_150000_aaaa", "files": {}}],
            }
        ),
        encoding="utf-8",
    )
    inbox = {
        "mode": "recording-inbox",
        "sessions": [
            {
                "session_id": "20260909_150000_aaaa",
                "started_at": "2026-09-09T15:00:00",
                "complete_for_fetch": True,
                "validation_audit": False,
                "provenance_invalid": False,
            },
            {
                "session_id": "20260909_150500_bbbb",
                "started_at": "2026-09-09T15:05:00",
                "complete_for_fetch": True,
                "validation_audit": False,
                "provenance_invalid": False,
            },
            {
                "session_id": "20260909_150700_cccc",
                "started_at": "2026-09-09T15:07:00",
                "complete_for_fetch": True,
                "validation_audit": True,
                "provenance_invalid": False,
            },
        ],
    }

    result = recording_discovery_plan(inbox, frozen)

    assert result["summary"] == {
        "remote_complete_ordinary_session_count": 2,
        "covered_complete_ordinary_session_count": 1,
        "new_session_count": 1,
        "historical_chain_error_count": 0,
        "historical_chain_errors_block_discovery": False,
    }
    assert result["new_session_ids"] == ["20260909_150500_bbbb"]
    assert result["new_sessions"] == [
        {"session_id": "20260909_150500_bbbb", "started_at": "2026-09-09T15:05:00"}
    ]


def test_recording_discovery_plan_ignores_unrelated_historical_score_chain_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    inbox = {
        "mode": "recording-inbox",
        "sessions": [
            {
                "session_id": "20260918_100000_abcd",
                "started_at": "2026-09-18T10:00:00",
                "complete_for_fetch": True,
                "validation_audit": False,
                "provenance_invalid": False,
            }
        ],
    }
    monkeypatch.setattr(
        harness,
        "audit_status",
        lambda *_args, **_kwargs: {
            "summary": {"unreadable_artifact_count": 0, "chain_error_count": 9}
        },
    )

    result = recording_discovery_plan(inbox, frozen)

    assert result["new_session_ids"] == ["20260918_100000_abcd"]
    assert result["summary"]["historical_chain_error_count"] == 9
    assert result["summary"]["historical_chain_errors_block_discovery"] is False


def test_recording_discovery_plan_fails_closed_on_invalid_completion_marker(tmp_path: Path) -> None:
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    inbox = {
        "mode": "recording-inbox",
        "sessions": [
            {
                "session_id": "20260909_150500_bbbb",
                "started_at": "2026-09-09T15:05:00",
                "complete_for_fetch": False,
                "validation_audit": False,
                "provenance_invalid": True,
            }
        ],
    }

    with pytest.raises(RuntimeError, match="invalid completion provenance"):
        recording_discovery_plan(inbox, frozen)
