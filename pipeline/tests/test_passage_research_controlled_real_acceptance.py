from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import pytest

from pipeline.validation.experiments.passage_research.controlled_real_acceptance import (
    _augment_truth_for_capture,
    _linkage_review_status,
    _live_v30_capture_reports,
    _match_reports,
    _wilson_interval,
    _validate_capture_universe,
    _validate_capture_rates,
    _validate_script_completion,
    _validate_runtime_dependencies,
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


def _live_event(event_id: str, direction: str, source_ms: float, arrival_ms: float) -> dict:
    return {
        "event_id": event_id,
        "revision": 1,
        "direction": direction,
        "status": "confirmed",
        "timestamp_ms": arrival_ms,
        "identity_label": None,
        "confidence": 0.9,
        "reason": "matched timestamped handoff evidence",
        "source": {
            "slot_id": "B" if direction == "entry" else "A",
            "camera_role": "outside" if direction == "entry" else "inside",
            "track_id": 10,
            "timestamp_ms": source_ms,
        },
        "arrival": {
            "slot_id": "A" if direction == "entry" else "B",
            "camera_role": "inside" if direction == "entry" else "outside",
            "track_id": 20,
            "timestamp_ms": arrival_ms,
        },
    }


def _write_live_session(
    tmp_path: Path,
    rows: list[dict],
    *,
    session_id: str = "s1",
) -> Session:
    session_path = tmp_path / session_id
    session_path.mkdir()
    samples = []
    timing = []
    for index, passage in enumerate(rows):
        captured_ns = 1_000_000_000 + index * 100_000_000
        samples.append(
            {
                "sample_index": index,
                "A": {"captured_at_ns": captured_ns},
                "B": {"captured_at_ns": captured_ns},
                "tracks": {"passage": passage},
            }
        )
        timing.append(
            {
                "sample_index": index,
                "observed_wall_offset_ms": index * 100.0,
            }
        )
    (session_path / "samples.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in samples), encoding="utf-8"
    )
    (session_path / "timing.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in timing), encoding="utf-8"
    )
    return Session(
        session_id=session_id,
        path=session_path,
        manifest={"target_fps": 15.0},
        group_id=session_id,
        started_at=datetime(2026, 9, 6, 3, 0, 0, tzinfo=timezone.utc),
        finished_at=datetime(2026, 9, 6, 3, 0, 1, tzinfo=timezone.utc),
        fps=15.0,
    )


def test_live_v30_capture_report_recovers_complete_production_event_stream(tmp_path: Path) -> None:
    event = _live_event("passage:run-a:0", "entry", 1_050.0, 1_150.0)
    common = {
        "run_id": "run-a",
        "mode": "v30_personvit",
        "candidate_id": "candidate-v30",
    }
    session = _write_live_session(
        tmp_path,
        [
            {**common, "event_history_total": 0, "events": []},
            {**common, "event_history_total": 1, "events": [event]},
            {**common, "event_history_total": 1, "events": [event]},
        ],
    )
    capture = {
        "capture_id": "capture-a",
        "capture_started_at_utc": "2026-09-06T02:59:59.900000+00:00",
        "capture_stopped_at_utc": "2026-09-06T03:00:00.300000+00:00",
        "sessions": [{"session_id": "s1"}],
    }
    truth = {
        "crossings": [
                {
                    "truth_id": "t1",
                    "direction": "entry",
                    "slice": "easy_entry",
                    "time_window_local": (
                    "2026-09-06T10:00:00.040000+07:00/"
                    "2026-09-06T10:00:00.200000+07:00"
                ),
            }
        ]
    }

    reports, evidence = _live_v30_capture_reports(
        acceptance_plan={
            "live_output_evidence": {
                "event_ring_size": 20,
                "mode": "v30_personvit",
            }
        },
        replay_plan={"replay_scoring": {"maximum_allowed_clock_offset_span_ms": 250.0}},
        truth=truth,
        capture_manifest=capture,
        sessions={"s1": session},
        expected_candidate_id="candidate-v30",
    )

    assert evidence["complete"] is True
    assert evidence["events_finished_after_first_sample"] == 1
    assert evidence["confirmed_capture_events"] == 1
    assert reports[0]["confirmed_events"][0]["event_id"] == "passage:run-a:0"
    assert _match_reports(truth, reports)["true_positive"] == 1


def test_live_v30_capture_report_detects_event_ring_rollover_loss(tmp_path: Path) -> None:
    common = {
        "run_id": "run-a",
        "mode": "v30_personvit",
        "candidate_id": "candidate-v30",
    }
    overflow_ring = [
        {
            "event_id": f"passage:run-a:{index}",
            "revision": 1,
            "status": "expired",
        }
        for index in range(5, 25)
    ]
    session = _write_live_session(
        tmp_path,
        [
            {**common, "event_history_total": 0, "events": []},
            {**common, "event_history_total": 25, "events": overflow_ring},
        ],
    )
    capture = {
        "capture_id": "capture-a",
        "capture_started_at_utc": "2026-09-06T02:59:59.900000+00:00",
        "capture_stopped_at_utc": "2026-09-06T03:00:00.300000+00:00",
        "sessions": [{"session_id": "s1"}],
    }

    with pytest.raises(RuntimeError, match="lost or invented events"):
        _live_v30_capture_reports(
            acceptance_plan={
                "live_output_evidence": {
                    "event_ring_size": 20,
                    "mode": "v30_personvit",
                }
            },
            replay_plan={
                "replay_scoring": {"maximum_allowed_clock_offset_span_ms": 250.0}
            },
            truth={"crossings": []},
            capture_manifest=capture,
            sessions={"s1": session},
            expected_candidate_id="candidate-v30",
        )


def test_wilson_safety_bound_requires_enough_emitted_events() -> None:
    _, upper_10 = _wilson_interval(0, 10)
    _, upper_72 = _wilson_interval(0, 72)
    _, upper_73 = _wilson_interval(0, 73)

    assert upper_10 > 0.27
    assert upper_72 > 0.05
    assert upper_73 <= 0.05


def test_script_completion_requires_exact_repetition_counts() -> None:
    plan = {
        "script": [
            {"bout": 1, "repetitions": 2},
            {"bout": 2, "repetitions": 3},
        ]
    }
    truth = {
        "completed_bouts": [1, 2],
        "completed_repetitions_by_bout": {"1": 2, "2": 3},
    }

    _validate_script_completion(plan, truth)

    with pytest.raises(RuntimeError, match="repetition counts"):
        _validate_script_completion(
            plan,
            {
                "completed_bouts": [1, 2],
                "completed_repetitions_by_bout": {"1": 2, "2": 2},
            },
        )


def test_script_completion_keeps_legacy_single_bout_plans_compatible() -> None:
    _validate_script_completion(
        {"script": [{"bout": 1}]},
        {"completed_bouts": [1]},
    )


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
    assert score["emitted_events"] == 2
    assert score["false_event_wilson_upper95"] > 0.5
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


def test_preflight_rejects_statistically_underpowered_acceptance_plan(tmp_path: Path) -> None:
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
    candidate_sha = hashlib.sha256(candidate_path.read_bytes()).hexdigest()
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "plan_id": "underpowered",
                "created_before_capture": True,
                "candidate": {
                    "candidate_id": "v20",
                    "sha256": candidate_sha,
                    "frozen": True,
                    "no_tuning_from_this_capture": True,
                },
                "production_constraints": {"production_passage_behavior_unchanged": True},
                "script": [{"bout": 1}],
                "acceptance": {
                    "minimum_true_crossings": 10,
                    "minimum_crowded_noncrossing_bouts": 0,
                    "easy_entries_required": False,
                    "crowded_cases_required": False,
                    "recall_min": 0.8,
                    "false_event_wilson_upper95_max": 0.05,
                    "minimum_emitted_events": 10,
                },
            }
        ),
        encoding="utf-8",
    )
    replay_path = tmp_path / "replay.json"
    replay_path.write_text(
        json.dumps({"geometry": {}, "replay_scoring": {}}), encoding="utf-8"
    )

    with pytest.raises(RuntimeError, match="statistically underpowered"):
        validate_frozen_inputs(
            acceptance_plan_path=plan_path,
            replay_plan_path=replay_path,
            candidate_path=candidate_path,
        )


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


def test_capture_manifest_adds_replay_anchor_for_unlabelled_segment() -> None:
    truth = {
        "crossings": [{"anchor_session_id": "s1", "truth_id": "t1"}],
        "noncrossing_targets": [],
    }
    capture_manifest = {
        "sessions": [{"session_id": "s1"}, {"session_id": "s2"}],
    }

    augmented, added = _augment_truth_for_capture(truth, capture_manifest)

    assert added == ["s2"]
    assert augmented["crossings"] == truth["crossings"]
    assert augmented["noncrossing_targets"] == [
        {
            "session_id": "s2",
            "slice": "capture_coverage",
            "coverage_only": True,
            "review_note": (
                "automatic replay anchor for a capture-manifest segment already covered "
                "by exhaustive blind review"
            ),
        }
    ]


def test_capture_universe_rejects_truth_outside_capture() -> None:
    with pytest.raises(RuntimeError, match="outside the frozen controlled capture"):
        _validate_capture_universe(
            acceptance_plan={"capture_precondition": {"minimum_saved_fps": 15.0}},
            truth={
                "crossings": [{"anchor_session_id": "outside"}],
                "noncrossing_targets": [],
            },
            capture_manifest={"sessions": [{"session_id": "s1"}]},
            sessions={},
        )


def _frozen_capture_session(tmp_path: Path, session_id: str) -> tuple[Session, dict]:
    session_path = tmp_path / session_id
    session_path.mkdir()
    file_rows = {}
    for name, payload in {
        "manifest.json": b"{}\n",
        "samples.jsonl": b"{}\n",
        "timing.jsonl": b"{}\n",
        "camera_a.mp4": b"camera-a",
        "camera_b.mp4": b"camera-b",
    }.items():
        path = session_path / name
        path.write_bytes(payload)
        file_rows[name] = {
            "present": True,
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    session = Session(
        session_id=session_id,
        path=session_path,
        manifest={"target_fps": 15.0},
        group_id=session_id,
        started_at=datetime(2026, 9, 6, tzinfo=timezone.utc),
        finished_at=datetime(2026, 9, 6, 0, 1, tzinfo=timezone.utc),
        fps=15.0,
    )
    return session, {"session_id": session_id, "target_fps": 15.0, "files": file_rows}


def test_capture_universe_requires_exact_sessions_and_file_hashes(tmp_path: Path) -> None:
    session, capture_row = _frozen_capture_session(tmp_path, "s1")
    plan = {"capture_precondition": {"minimum_saved_fps": 15.0}}
    capture = {"sessions": [capture_row]}
    truth = {"crossings": [], "noncrossing_targets": []}

    valid = _validate_capture_universe(
        acceptance_plan=plan,
        truth=truth,
        capture_manifest=capture,
        sessions={"s1": session},
    )
    assert valid["capture_session_ids"] == ["s1"]
    assert valid["checked_sessions"][0]["files"]["camera_a.mp4"]["sha256"] == capture_row["files"]["camera_a.mp4"]["sha256"]

    extra_session, _ = _frozen_capture_session(tmp_path, "s2")
    with pytest.raises(RuntimeError, match="outside the frozen controlled capture"):
        _validate_capture_universe(
            acceptance_plan=plan,
            truth=truth,
            capture_manifest=capture,
            sessions={"s1": session, "s2": extra_session},
        )

    (session.path / "camera_a.mp4").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="byte-size mismatch|SHA256 mismatch"):
        _validate_capture_universe(
            acceptance_plan=plan,
            truth=truth,
            capture_manifest=capture,
            sessions={"s1": session},
        )


def test_v3_preflight_requires_exact_capture_manifest_binding(tmp_path: Path) -> None:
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
    candidate_sha = hashlib.sha256(candidate_path.read_bytes()).hexdigest()

    plan_path = tmp_path / "plan.json"
    plan = {
        "plan_id": "controlled-v3",
        "created_before_capture": True,
        "candidate": {
            "candidate_id": "v20",
            "sha256": candidate_sha,
            "frozen": True,
            "no_tuning_from_this_capture": True,
        },
        "production_constraints": {"production_passage_behavior_unchanged": True},
        "truth_protocol": {
            "capture_manifest_required": True,
            "capture_plan_binding_required": True,
            "capture_deployment_binding_required": True,
            "capture_deployment_dependency_names": ["production_config"],
        },
        "frozen_dependencies": {
            "production_config": {"path": "config.json", "sha256": "a" * 64},
        },
        "script": [{"bout": 1}],
        "acceptance": {
            "minimum_true_crossings": 1,
            "minimum_crowded_noncrossing_bouts": 0,
            "easy_entries_required": False,
            "crowded_cases_required": False,
        },
    }
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    plan_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    replay_path = tmp_path / "replay.json"
    replay_path.write_text(json.dumps({"geometry": {}, "replay_scoring": {}}), encoding="utf-8")

    capture_path = tmp_path / "capture.json"
    capture_path.write_text(
        json.dumps(
            {
                "capture_id": "capture-1",
                "acceptance_plan_id": "controlled-v3",
                "acceptance_plan_sha256": plan_sha,
                "deployed_dependencies": {
                    "production_config": {"path": "config.json", "sha256": "a" * 64}
                },
                "capture_valid_for_review": True,
                "review_inputs_only": ["camera_a.mp4", "camera_b.mp4", "timing.jsonl"],
                "sessions": [{"session_id": "s1"}],
            }
        ),
        encoding="utf-8",
    )
    capture_sha = hashlib.sha256(capture_path.read_bytes()).hexdigest()
    truth_path = tmp_path / "truth.json"
    truth_path.write_text(
        json.dumps(
            {
                "frozen_before_candidate_replay": True,
                "acceptance_plan_id": "controlled-v3",
                "acceptance_plan_sha256": plan_sha,
                "capture_id": "capture-1",
                "capture_manifest_sha256": capture_sha,
                "candidate_blind_review": True,
                "review_passes_completed": 2,
                "exhaustive_within_scored_units": True,
                "exhaustive_capture_review": True,
                "completed_bouts": [1],
                "crossings": [
                    {
                        "truth_id": "t1",
                        "direction": "entry",
                        "time_window_local": (
                            "2026-09-06T10:00:00+07:00/2026-09-06T10:00:02+07:00"
                        ),
                        "anchor_session_id": "s1",
                        "slice": "easy_entry",
                    }
                ],
                "noncrossing_targets": [],
            }
        ),
        encoding="utf-8",
    )

    report = validate_frozen_inputs(
        acceptance_plan_path=plan_path,
        replay_plan_path=replay_path,
        candidate_path=candidate_path,
        truth_path=truth_path,
        capture_manifest_path=capture_path,
    )
    assert report["capture_manifest"]["sha256"] == capture_sha
    assert report["capture_manifest"]["sessions"] == 1
    assert report["capture_manifest"]["acceptance_plan_sha256"] == plan_sha

    bad_truth = json.loads(truth_path.read_text(encoding="utf-8"))
    bad_truth["capture_manifest_sha256"] = "0" * 64
    truth_path.write_text(json.dumps(bad_truth), encoding="utf-8")
    with pytest.raises(RuntimeError, match="capture-manifest bytes"):
        validate_frozen_inputs(
            acceptance_plan_path=plan_path,
            replay_plan_path=replay_path,
            candidate_path=candidate_path,
            truth_path=truth_path,
            capture_manifest_path=capture_path,
        )

    bad_capture = json.loads(capture_path.read_text(encoding="utf-8"))
    bad_capture["acceptance_plan_sha256"] = "f" * 64
    capture_path.write_text(json.dumps(bad_capture), encoding="utf-8")
    bad_truth["capture_manifest_sha256"] = hashlib.sha256(capture_path.read_bytes()).hexdigest()
    truth_path.write_text(json.dumps(bad_truth), encoding="utf-8")
    with pytest.raises(RuntimeError, match="acceptance-plan bytes"):
        validate_frozen_inputs(
            acceptance_plan_path=plan_path,
            replay_plan_path=replay_path,
            candidate_path=candidate_path,
            truth_path=truth_path,
            capture_manifest_path=capture_path,
        )

    bad_capture["acceptance_plan_sha256"] = plan_sha
    bad_capture["deployed_dependencies"]["production_config"]["sha256"] = "b" * 64
    capture_path.write_text(json.dumps(bad_capture), encoding="utf-8")
    bad_truth["capture_manifest_sha256"] = hashlib.sha256(capture_path.read_bytes()).hexdigest()
    truth_path.write_text(json.dumps(bad_truth), encoding="utf-8")
    with pytest.raises(RuntimeError, match="deployed dependency SHA256 mismatch"):
        validate_frozen_inputs(
            acceptance_plan_path=plan_path,
            replay_plan_path=replay_path,
            candidate_path=candidate_path,
            truth_path=truth_path,
            capture_manifest_path=capture_path,
        )


def test_runtime_dependencies_are_hash_bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import pipeline.validation.experiments.passage_research.controlled_real_acceptance as module

    config_path = tmp_path / "config.json"
    model_path = tmp_path / "model.onnx"
    config_path.write_bytes(b"config")
    model_path.write_bytes(b"model")
    config_sha = hashlib.sha256(b"config").hexdigest()
    model_sha = hashlib.sha256(b"model").hexdigest()
    candidate_id = "passage_personvit_v30_ignore_preexisting_active_arrival_dev"
    monkeypatch.setattr(module, "validate_v30_candidate_binding", lambda _candidate: None)
    monkeypatch.setattr(
        module,
        "production_v30_runtime_config",
        lambda _path: {
            "zones": {},
            "shadow_only": False,
            "candidate_id": candidate_id,
            "model_sha256": model_sha,
        },
    )
    plan = {
        "frozen_dependencies": {
            "production_config": {"sha256": config_sha},
            "personvit_model": {"sha256": model_sha},
        }
    }
    candidate = {
        "candidate_id": candidate_id,
        "local_appearance": {"model_sha256": model_sha},
    }

    report = _validate_runtime_dependencies(
        acceptance_plan=plan,
        candidate=candidate,
        config_path=config_path,
        model_path=model_path,
    )
    assert report["production_config"]["sha256"] == config_sha
    assert report["personvit_model"]["sha256"] == model_sha

    config_path.write_bytes(b"different-config")
    with pytest.raises(RuntimeError, match="production config SHA256"):
        _validate_runtime_dependencies(
            acceptance_plan=plan,
            candidate=candidate,
            config_path=config_path,
            model_path=model_path,
        )
