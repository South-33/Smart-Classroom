from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from smartcampus.passage.training.installed_benchmark import (
    audit_installed_suite,
    benchmark_installed_scene_crossing_suite,
    benchmark_installed_suite,
)


def _write_manifest(tmp_path: Path, sessions: list[dict]) -> Path:
    path = tmp_path / "suite.json"
    path.write_text(json.dumps({"schema_version": 1, "sessions": sessions}), encoding="utf-8")
    return path


def _session_files(tmp_path: Path, name: str) -> tuple[Path, Path]:
    traces = tmp_path / name
    traces.mkdir()
    truth = tmp_path / f"{name}.json"
    truth.write_text("{}", encoding="utf-8")
    return traces, truth


def test_installed_benchmark_aggregates_splits_boundaries_and_failures(tmp_path: Path) -> None:
    model = tmp_path / "model.pt"
    model.write_bytes(b"model")
    dev_traces, dev_truth = _session_files(tmp_path, "dev")
    held_traces, held_truth = _session_files(tmp_path, "held")
    manifest = _write_manifest(tmp_path, [
        {"session_id": "dev", "split": "development", "trace_dir": str(dev_traces), "ground_truth": str(dev_truth)},
        {"session_id": "held", "split": "heldout", "trace_dir": str(held_traces), "ground_truth": str(held_truth)},
    ])
    reports = iter([
        {
            "metrics": {"tp": 1, "fp": 0, "fn": 0, "tn": 1, "labelled_windows": 2},
            "truth_coverage": {"all_runtime_windows_labelled_unambiguously": True},
            "timing": {"cross_camera_timing_usable": False},
            "settled_event_metrics": None,
            "windows": [
                {"truth_label": 1, "prediction": 1, "boundary": "end", "camera_role": "inside", "evidence_id": "a", "decision_timestamp_ms": 100},
                {"truth_label": 0, "prediction": 0, "boundary": "start", "camera_role": "outside", "evidence_id": "b", "decision_timestamp_ms": 200},
            ],
        },
        {
            "metrics": {"tp": 0, "fp": 1, "fn": 1, "tn": 0, "labelled_windows": 2},
            "truth_coverage": {"all_runtime_windows_labelled_unambiguously": True},
            "timing": {"cross_camera_timing_usable": True},
            "settled_event_metrics": {"tp": 0, "fp": 1, "fn": 1},
            "legacy_alignment_event_diagnostic": {
                "evidence_scope": "development diagnostic only",
                "alignment": "legacy normalized frame position",
                "metrics": {"tp": 1, "fp": 2, "fn": 0},
            },
            "windows": [
                {"truth_label": 1, "prediction": 0, "boundary": "start", "camera_role": "outside", "evidence_id": "c", "decision_timestamp_ms": 300, "crossing_probability": 0.1},
                {"truth_label": 0, "prediction": 1, "boundary": "end", "camera_role": "inside", "evidence_id": "d", "decision_timestamp_ms": 400, "crossing_probability": 0.9},
            ],
        },
    ])

    with patch(
        "smartcampus.passage.training.installed_benchmark.evaluate_installed_traces",
        side_effect=lambda **_: next(reports),
    ):
        result = benchmark_installed_suite(manifest_path=manifest, model_path=model)

    assert result["overall"]["tp"] == 1
    assert result["overall"]["fp"] == 1
    assert result["overall"]["fn"] == 1
    assert result["overall"]["tn"] == 1
    assert result["by_split"]["development"]["accuracy"] == 1.0
    assert result["by_split"]["heldout"]["accuracy"] == 0.0
    assert result["by_boundary"]["start"]["fn"] == 1
    assert len(result["failures"]) == 2
    assert result["settled_event_sessions"][0]["session_id"] == "held"
    assert result["legacy_alignment_event_sessions"][0]["metrics"]["fp"] == 2


def test_installed_benchmark_allows_reviewed_historical_pilot_material(tmp_path: Path) -> None:
    model = tmp_path / "model.pt"
    model.write_bytes(b"model")
    traces, truth = _session_files(tmp_path, "quiet")
    manifest = _write_manifest(tmp_path, [{
        "session_id": "sep18_prospective_example",
        "split": "heldout",
        "trace_dir": str(traces),
        "ground_truth": str(truth),
    }])

    report = {
        "metrics": {"tp": 0, "fp": 0, "fn": 0, "tn": 1, "labelled_windows": 1},
        "truth_coverage": {"all_runtime_windows_labelled_unambiguously": True},
        "timing": {"cross_camera_timing_usable": False},
        "settled_event_metrics": None,
        "windows": [{"truth_label": 0, "prediction": 0, "boundary": "start", "camera_role": "inside"}],
    }
    with patch(
        "smartcampus.passage.training.installed_benchmark.evaluate_installed_traces",
        return_value=report,
    ):
        result = benchmark_installed_suite(manifest_path=manifest, model_path=model)

    assert result["session_count"] == 1
    assert result["overall"]["tn"] == 1


def test_installed_benchmark_accepts_utf8_bom_manifest(tmp_path: Path) -> None:
    model = tmp_path / "model.pt"
    model.write_bytes(b"model")
    traces, truth = _session_files(tmp_path, "bom")
    manifest = tmp_path / "bom-suite.json"
    manifest.write_text(
        json.dumps({
            "schema_version": 1,
            "sessions": [{
                "session_id": "bom",
                "split": "development",
                "trace_dir": str(traces),
                "ground_truth": str(truth),
            }],
        }),
        encoding="utf-8-sig",
    )
    report = {
        "metrics": {"tp": 0, "fp": 0, "fn": 0, "tn": 1, "labelled_windows": 1},
        "truth_coverage": {"all_runtime_windows_labelled_unambiguously": True},
        "timing": {"cross_camera_timing_usable": True},
        "settled_event_metrics": None,
        "windows": [{
            "truth_label": 0,
            "prediction": 0,
            "boundary": "start",
            "camera_role": "inside",
        }],
    }
    with patch(
        "smartcampus.passage.training.installed_benchmark.evaluate_installed_traces",
        return_value=report,
    ):
        result = benchmark_installed_suite(manifest_path=manifest, model_path=model)

    assert result["session_count"] == 1
    assert result["overall"]["tn"] == 1


def test_installed_benchmark_aggregates_scene_crossing_events(tmp_path: Path) -> None:
    model = tmp_path / "scene.pt"
    model.write_bytes(b"scene")
    dev_traces, dev_truth = _session_files(tmp_path, "scene-dev")
    held_traces, held_truth = _session_files(tmp_path, "scene-held")
    manifest = _write_manifest(tmp_path, [
        {
            "session_id": "scene-dev",
            "split": "development",
            "trace_dir": str(dev_traces),
            "ground_truth": str(dev_truth),
        },
        {
            "session_id": "scene-held",
            "split": "heldout",
            "trace_dir": str(held_traces),
            "ground_truth": str(held_truth),
        },
    ])
    reports = iter([
        {
            "evidence_scope": "reviewed-real shared-clock evaluation",
            "timing": {"cross_camera_timing_usable": True},
            "metrics": {
                "truth_events": 2,
                "emitted_events": 3,
                "unlabelled_emitted_events": 1,
                "ambiguous_emitted_events": 0,
                "tp": 2,
                "fp": 0,
                "fn": 0,
                "duplicates": 0,
                "wrong_direction": 0,
                "events": [],
                "missed_truth_event_ids": [],
            },
            "observation_diagnostics": {"camera_roles": {}},
            "score_diagnostics": {"truth_events": []},
        },
        {
            "evidence_scope": "development diagnostic only",
            "timing": {"cross_camera_timing_usable": False},
            "metrics": {
                "truth_events": 2,
                "emitted_events": 3,
                "unlabelled_emitted_events": 0,
                "ambiguous_emitted_events": 0,
                "tp": 1,
                "fp": 2,
                "fn": 1,
                "duplicates": 1,
                "wrong_direction": 1,
                "events": [
                    {
                        "outcome": "duplicate",
                        "direction": "entry",
                        "emitted_at_ms": 1000.0,
                        "evidence_ids": ["x"],
                        "evidence_timestamps_ms": [900.0],
                        "status": "positive_candidate",
                    },
                    {
                        "outcome": "wrong_direction",
                        "direction": "exit",
                        "emitted_at_ms": 2000.0,
                        "evidence_ids": ["y"],
                        "evidence_timestamps_ms": [1900.0],
                        "status": "wrong_direction_candidate",
                        "wrong_direction_matches": ["event-2"],
                    },
                ],
                "missed_truth_event_ids": ["event-2"],
            },
            "observation_diagnostics": {"camera_roles": {}},
            "score_diagnostics": {"truth_events": []},
        },
    ])

    with patch(
        "smartcampus.passage.training.installed_benchmark.evaluate_installed_scene_crossing",
        side_effect=lambda **_: next(reports),
    ):
        result = benchmark_installed_scene_crossing_suite(
            manifest_path=manifest,
            model_path=model,
        )

    assert result["evaluation_mode"] == "scene_crossing"
    assert result["overall"]["tp"] == 3
    assert result["overall"]["fp"] == 2
    assert result["overall"]["fn"] == 1
    assert result["overall"]["duplicates"] == 1
    assert result["overall"]["wrong_direction"] == 1
    assert result["overall"]["f1"] == 0.666667
    assert result["by_split"]["development"]["recall"] == 1.0
    assert {row["kind"] for row in result["failures"]} == {
        "duplicate",
        "wrong_direction",
        "fn",
    }


def test_scene_crossing_benchmark_keeps_nonaggregated_diagnostic_visible(
    tmp_path: Path,
) -> None:
    model = tmp_path / "scene.pt"
    model.write_bytes(b"scene")
    primary_traces, primary_truth = _session_files(tmp_path, "primary")
    diagnostic_traces, diagnostic_truth = _session_files(tmp_path, "diagnostic")
    manifest = _write_manifest(
        tmp_path,
        [
            {
                "session_id": "primary",
                "split": "diagnostic",
                "trace_dir": str(primary_traces),
                "ground_truth": str(primary_truth),
            },
            {
                "session_id": "diagnostic",
                "split": "diagnostic",
                "trace_dir": str(diagnostic_traces),
                "ground_truth": str(diagnostic_truth),
                "aggregate_metrics": False,
                "aggregation_note": "low-rate replay stress case",
            },
        ],
    )
    reports = iter(
        [
            {
                "evidence_scope": "reviewed-real shared-clock evaluation",
                "timing": {"cross_camera_timing_usable": True},
                "metrics": {
                    "truth_events": 1,
                    "emitted_events": 1,
                    "unlabelled_emitted_events": 0,
                    "ambiguous_emitted_events": 0,
                    "tp": 1,
                    "fp": 0,
                    "fn": 0,
                    "duplicates": 0,
                    "wrong_direction": 0,
                    "events": [],
                    "missed_truth_event_ids": [],
                },
                "observation_diagnostics": {},
                "score_diagnostics": {},
            },
            {
                "evidence_scope": "diagnostic low-rate replay",
                "timing": {"cross_camera_timing_usable": True},
                "metrics": {
                    "truth_events": 1,
                    "emitted_events": 0,
                    "unlabelled_emitted_events": 0,
                    "ambiguous_emitted_events": 0,
                    "tp": 0,
                    "fp": 0,
                    "fn": 1,
                    "duplicates": 0,
                    "wrong_direction": 0,
                    "events": [],
                    "missed_truth_event_ids": ["diagnostic-exit"],
                },
                "observation_diagnostics": {},
                "score_diagnostics": {},
            },
        ]
    )
    with patch(
        "smartcampus.passage.training.installed_benchmark.evaluate_installed_scene_crossing",
        side_effect=lambda **_: next(reports),
    ):
        result = benchmark_installed_scene_crossing_suite(
            manifest_path=manifest,
            model_path=model,
        )

    assert result["session_count"] == 2
    assert result["aggregate_session_count"] == 1
    assert result["overall"]["tp"] == 1
    assert result["overall"]["fn"] == 0
    diagnostic = next(
        row for row in result["sessions"] if row["session_id"] == "diagnostic"
    )
    assert diagnostic["aggregate_metrics"] is False
    assert diagnostic["metrics"]["fn"] == 1
    assert diagnostic["aggregation_note"] == "low-rate replay stress case"
    assert any(
        row.get("session_id") == "diagnostic" and row.get("kind") == "fn"
        for row in result["failures"]
    )


def test_benchmark_audit_validates_review_and_replay_source_binding(tmp_path: Path) -> None:
    trace = tmp_path / "trace"
    trace.mkdir()
    inside_sha = "a" * 64
    outside_sha = "b" * 64
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({
        "schema_version": 1,
        "session_id": "session-1",
        "events": [{"event_id": "entry-1", "direction": "entry", "start_seconds": 1, "end_seconds": 2}],
        "hard_negative_intervals": [{"start_seconds": 3, "end_seconds": 4}],
        "review": {
            "kind": "video_agent_review",
            "reviewer": "ChatGPT agent",
            "candidate_output_opened_before_truth": False,
            "selection_integrity": "candidate_blind_navigation",
        },
        "source_videos": {
            "inside": {"sha256": inside_sha, "fps": 15, "frames": 100},
            "outside": {"sha256": outside_sha, "fps": 15, "frames": 100},
        },
    }), encoding="utf-8")
    (trace / "report.json").write_text(json.dumps({
        "session_id": "session-1",
        "sources": {
            "inside": {"sha256": inside_sha},
            "outside": {"sha256": outside_sha},
        },
    }), encoding="utf-8")
    manifest = _write_manifest(tmp_path, [{
        "session_id": "session-1",
        "split": "diagnostic",
        "trace_dir": str(trace),
        "ground_truth": str(truth),
    }])

    result = audit_installed_suite(manifest_path=manifest)

    assert result["valid"] is True
    assert result["session_count"] == 1
    assert result["aggregate_truth_events"] == 1
    assert result["aggregate_hard_negative_intervals"] == 1
    assert result["sessions"][0]["trace_source_hash_match"] is True
    assert result["sessions"][0]["quality_tier"] == "explicit_candidate_hidden"
    assert result["aggregate_quality_issue_count"] == 0


def test_benchmark_audit_accepts_unmaterialized_replay_when_source_is_ready(tmp_path: Path) -> None:
    session_id = "materializable"
    source = tmp_path / session_id
    source.mkdir()
    inside = source / "camera_a.mp4"
    outside = source / "camera_b.mp4"
    inside.write_bytes(b"inside-source")
    outside.write_bytes(b"outside-source")
    inside_sha = hashlib.sha256(inside.read_bytes()).hexdigest()
    outside_sha = hashlib.sha256(outside.read_bytes()).hexdigest()
    truth = tmp_path / "truth-materializable.json"
    truth.write_text(json.dumps({
        "session_id": session_id,
        "events": [],
        "hard_negative_intervals": [],
        "review": {
            "kind": "video_agent_review",
            "reviewer_kind": "agent_visual_review",
            "candidate_output_opened_before_truth": False,
            "selection_integrity": "candidate_blind_navigation",
        },
        "source_videos": {
            "inside": {"sha256": inside_sha, "fps": 15.0, "frames": 10},
            "outside": {"sha256": outside_sha, "fps": 15.0, "frames": 10},
        },
    }), encoding="utf-8")
    manifest = _write_manifest(tmp_path, [{
        "session_id": session_id,
        "split": "diagnostic",
        "source_dir": str(source),
        "trace_dir": str(tmp_path / "not-yet-materialized"),
        "ground_truth": str(truth),
    }])

    result = audit_installed_suite(manifest_path=manifest)

    assert result["valid"] is True
    assert result["warnings"] == []
    assert result["sessions"][0]["source_status"] == "ready"
    assert result["sessions"][0]["trace_status"] == "materializable"


def test_benchmark_audit_rejects_candidate_seen_or_low_rate_from_aggregate(tmp_path: Path) -> None:
    rows = []
    for session_id, candidate_opened, fps in (
        ("candidate-seen", True, 15.0),
        ("low-rate", False, 2.0),
    ):
        trace = tmp_path / f"trace-{session_id}"
        trace.mkdir()
        inside_sha = ("a" if session_id == "candidate-seen" else "c") * 64
        outside_sha = ("b" if session_id == "candidate-seen" else "d") * 64
        truth = tmp_path / f"truth-{session_id}.json"
        truth.write_text(json.dumps({
            "session_id": session_id,
            "events": [],
            "hard_negative_intervals": [{"start_seconds": 0.0, "end_seconds": 1.0}],
            "review": {
                "kind": "video_agent_review",
                "reviewer_kind": "agent_visual_review",
                "candidate_output_opened_before_truth": candidate_opened,
                "selection_integrity": (
                    "passage_output_selected_audit"
                    if candidate_opened
                    else "candidate_blind_navigation"
                ),
            },
            "source_videos": {
                "inside": {"sha256": inside_sha, "fps": fps, "frames": 10},
                "outside": {"sha256": outside_sha, "fps": fps, "frames": 10},
            },
        }), encoding="utf-8")
        (trace / "report.json").write_text(json.dumps({
            "session_id": session_id,
            "sources": {
                "inside": {"sha256": inside_sha},
                "outside": {"sha256": outside_sha},
            },
        }), encoding="utf-8")
        rows.append({
            "session_id": session_id,
            "split": "diagnostic",
            "trace_dir": str(trace),
            "ground_truth": str(truth),
        })
    manifest = _write_manifest(tmp_path, rows)

    result = audit_installed_suite(manifest_path=manifest)

    assert result["valid"] is False
    assert result["aggregate_quality_issue_count"] == 2
    by_id = {row["session_id"]: row for row in result["sessions"]}
    assert by_id["candidate-seen"]["aggregate_quality_issues"] == [
        "candidate_output_not_confirmed_hidden"
    ]
    assert by_id["low-rate"]["aggregate_quality_issues"] == [
        "source_rate_below_10_fps"
    ]


def test_benchmark_audit_allows_same_quality_limits_when_diagnostic_only(tmp_path: Path) -> None:
    trace = tmp_path / "trace"
    trace.mkdir()
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({
        "session_id": "diagnostic",
        "events": [],
        "hard_negative_intervals": [{"start_seconds": 0.0, "end_seconds": 1.0}],
        "review": {
            "kind": "posthoc_field_review",
            "candidate_output_opened_before_truth": True,
        },
        "source_videos": {
            "inside": {"sha256": "a" * 64, "fps": 2.0, "frames": 10},
            "outside": {"sha256": "b" * 64, "fps": 2.0, "frames": 10},
        },
    }), encoding="utf-8")
    (trace / "report.json").write_text(json.dumps({
        "session_id": "diagnostic",
        "sources": {
            "inside": {"sha256": "a" * 64},
            "outside": {"sha256": "b" * 64},
        },
    }), encoding="utf-8")
    manifest = _write_manifest(tmp_path, [{
        "session_id": "diagnostic",
        "split": "diagnostic",
        "aggregate_metrics": False,
        "trace_dir": str(trace),
        "ground_truth": str(truth),
    }])

    result = audit_installed_suite(manifest_path=manifest)

    assert result["valid"] is True
    assert result["aggregate_quality_issue_count"] == 0
    assert result["sessions"][0]["quality_tier"] == "candidate_seen"


def test_benchmark_audit_rejects_nonblind_legacy_selection_from_aggregate(tmp_path: Path) -> None:
    trace = tmp_path / "trace"
    trace.mkdir()
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({
        "session_id": "legacy-selection",
        "events": [{
            "event_id": "entry-1",
            "direction": "entry",
            "start_seconds": 1.0,
            "end_seconds": 2.0,
        }],
        "hard_negative_intervals": [],
        "review": {
            "kind": "historical_signal_triaged_field_review",
            "candidate_output_opened_before_truth": False,
        },
        "source_videos": {
            "inside": {"sha256": "a" * 64, "fps": 15.0, "frames": 30},
            "outside": {"sha256": "b" * 64, "fps": 15.0, "frames": 30},
        },
    }), encoding="utf-8")
    (trace / "report.json").write_text(json.dumps({
        "session_id": "legacy-selection",
        "sources": {
            "inside": {"sha256": "a" * 64},
            "outside": {"sha256": "b" * 64},
        },
    }), encoding="utf-8")
    manifest = _write_manifest(tmp_path, [{
        "session_id": "legacy-selection",
        "split": "diagnostic",
        "trace_dir": str(trace),
        "ground_truth": str(truth),
        "source_tags": ["field", "reviewed"],
    }])

    result = audit_installed_suite(manifest_path=manifest)

    assert result["valid"] is False
    assert result["aggregate_quality_issue_count"] == 1
    assert result["sessions"][0]["quality_tier"] == "candidate_hidden_legacy_selection"
    assert result["sessions"][0]["aggregate_quality_issues"] == [
        "selection_not_confirmed_candidate_blind"
    ]


def test_benchmark_audit_rejects_structurally_invalid_truth(tmp_path: Path) -> None:
    trace = tmp_path / "trace"
    trace.mkdir()
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({
        "session_id": "bad-truth",
        "events": [
            {
                "event_id": "duplicate",
                "direction": "sideways",
                "start_seconds": 0.5,
                "end_seconds": 1.5,
            },
            {
                "event_id": "duplicate",
                "direction": "entry",
                "start_seconds": 2.5,
                "end_seconds": 4.5,
            },
        ],
        "hard_negative_intervals": [
            {"start_seconds": 1.0, "end_seconds": 2.0},
            {"start_seconds": -1.0, "end_seconds": 0.0},
        ],
        "review": {
            "kind": "video_agent_review",
            "candidate_output_opened_before_truth": False,
            "selection_integrity": "candidate_blind_navigation",
        },
        "source_videos": {
            "inside": {"sha256": "a" * 64, "fps": 10.0, "frames": 40},
            "outside": {"sha256": "b" * 64, "fps": 10.0, "frames": 40},
        },
    }), encoding="utf-8")
    (trace / "report.json").write_text(json.dumps({
        "session_id": "bad-truth",
        "sources": {
            "inside": {"sha256": "a" * 64},
            "outside": {"sha256": "b" * 64},
        },
    }), encoding="utf-8")
    manifest = _write_manifest(tmp_path, [{
        "session_id": "bad-truth",
        "split": "diagnostic",
        "trace_dir": str(trace),
        "ground_truth": str(truth),
    }])

    result = audit_installed_suite(manifest_path=manifest)

    assert result["valid"] is False
    assert any("invalid direction" in error for error in result["errors"])
    assert any("duplicate event_id" in error for error in result["errors"])
    assert any("ends outside source duration" in error for error in result["errors"])
    assert any("hard-negative interval 2 is invalid" in error for error in result["errors"])
    assert any("hard-negative interval 1 overlaps crossing duplicate" in error for error in result["errors"])


def test_benchmark_audit_rejects_replay_source_hash_mismatch(tmp_path: Path) -> None:
    trace = tmp_path / "trace"
    trace.mkdir()
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({
        "session_id": "session-1",
        "events": [],
        "hard_negative_intervals": [],
        "review": {"kind": "blind_field_review"},
        "source_videos": {
            "inside": {"sha256": "a" * 64, "fps": 15, "frames": 10},
            "outside": {"sha256": "b" * 64, "fps": 15, "frames": 10},
        },
    }), encoding="utf-8")
    (trace / "report.json").write_text(json.dumps({
        "session_id": "session-1",
        "sources": {
            "inside": {"sha256": "c" * 64},
            "outside": {"sha256": "b" * 64},
        },
    }), encoding="utf-8")
    manifest = _write_manifest(tmp_path, [{
        "session_id": "session-1",
        "split": "diagnostic",
        "trace_dir": str(trace),
        "ground_truth": str(truth),
    }])

    result = audit_installed_suite(manifest_path=manifest)

    assert result["valid"] is False
    assert result["sessions"][0]["trace_source_hash_match"] is False
    assert any("replay source hash differs" in error for error in result["errors"])
