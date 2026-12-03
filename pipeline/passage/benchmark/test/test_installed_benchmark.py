from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from pipeline.passage.benchmark.installed_benchmark import (
    audit_installed_suite,
    benchmark_installed_scene_crossing_suite,
    main,
)


def _write_manifest(tmp_path: Path, sessions: list[dict]) -> Path:
    path = tmp_path / "suite.json"
    path.write_text(json.dumps({"schema_version": 1, "sessions": sessions}), encoding="utf-8")
    return path


def _session_files(tmp_path: Path, name: str) -> tuple[Path, Path]:
    traces = tmp_path / name
    traces.mkdir()
    truth = tmp_path / f"{name}.json"
    sources = {role: {"sha256": role * 8} for role in ("inside", "outside")}
    truth.write_text(json.dumps({"source_videos": sources}), encoding="utf-8")
    (traces / "report.json").write_text(json.dumps({
        "session_id": name, "sources": sources,
    }), encoding="utf-8")
    return traces, truth


@pytest.mark.parametrize("drift", [None, "source", "trace"])
def test_suite_retains_bindings_and_rejects_drift_between_sessions(tmp_path, monkeypatch, drift):
    from pipeline.passage.benchmark import installed_benchmark as benchmark
    from pipeline.passage.training.source_binding import artifact_binding, source_bindings

    monkeypatch.setattr(benchmark, "_REPO_ROOT", tmp_path)
    source = tmp_path / "pipeline/passage/runtime.py"
    source.parent.mkdir(parents=True)
    source.write_text("original")
    model = tmp_path / "model.pt"
    model.write_bytes(b"weights")
    traces, truth = _session_files(tmp_path, "review")
    trace = traces / "camera_A.samples.jsonl.gz"
    trace.write_bytes(b"frozen trace")
    manifest = _write_manifest(tmp_path, [dict(session_id="review", split="diagnostic",
        trace_dir=str(traces), ground_truth=str(truth))])
    sources = source_bindings(tmp_path, scored_runtime_only=True)
    bindings = dict(runtime_source_sha256=sources, traces={"A": artifact_binding(trace)},
                    replay_report=artifact_binding(traces / "report.json"))

    def evaluate(**kwargs):
        if drift == "source":
            source.write_text("changed")
        if drift == "trace":
            trace.write_bytes(b"changed trace")
        return dict(metrics={}, bindings=bindings)

    monkeypatch.setattr(benchmark, "evaluate_installed_scene_crossing", evaluate)
    if drift:
        with pytest.raises(RuntimeError, match="source changed|mixed-artifact"):
            benchmark.benchmark_installed_scene_crossing_suite(manifest_path=manifest, model_path=model)
    else:
        result = benchmark.benchmark_installed_scene_crossing_suite(manifest_path=manifest, model_path=model)
        assert result["runtime_source_sha256"] == sources
        assert result["sessions"][0]["bindings"]["traces"] == bindings["traces"]
        assert result["sessions"][0]["bindings"]["replay_report"] == bindings["replay_report"]


def test_empty_benchmark_audits_without_claiming_model_accuracy(tmp_path: Path) -> None:
    manifest = _write_manifest(tmp_path, [])
    audit = audit_installed_suite(manifest_path=manifest)
    assert audit["valid"] is True
    assert audit["session_count"] == 0
    assert audit["sessions"] == []
    with pytest.raises(ValueError, match="no reviewed Passage sessions"):
        benchmark_installed_scene_crossing_suite(
            manifest_path=manifest, model_path=tmp_path / "absent-model.pt",
        )


def test_audit_report_keeps_session_details_off_stdout(tmp_path: Path, capsys) -> None:
    manifest = _write_manifest(tmp_path, [])
    report = tmp_path / "audit.json"
    main(["--audit", "--manifest", str(manifest), "--report", str(report)])
    summary = json.loads(capsys.readouterr().out)
    assert summary["valid"] and summary["report"] == str(report)
    assert "sessions" not in summary
    assert json.loads(report.read_text(encoding="utf-8"))["sessions"] == []


def test_benchmark_and_audit_reject_duplicate_sessions(tmp_path: Path) -> None:
    manifest = _write_manifest(tmp_path, [{"session_id": "repeat"}, {"session_id": "repeat"}])
    with pytest.raises(ValueError, match="duplicate benchmark session_id: repeat"):
        audit_installed_suite(manifest_path=manifest)
    with pytest.raises(ValueError, match="duplicate benchmark session_id: repeat"):
        benchmark_installed_scene_crossing_suite(manifest_path=manifest, model_path=tmp_path / "model.pt")


@pytest.mark.parametrize("changed_input", ("model", "ground truth"))
def test_benchmark_rejects_artifacts_changed_during_scoring(tmp_path: Path, changed_input: str) -> None:
    model = tmp_path / "scene.pt"
    model.write_bytes(b"scene")
    traces, truth = _session_files(tmp_path, "review")
    manifest = _write_manifest(tmp_path, [
        {"session_id": "review", "split": "development", "trace_dir": str(traces), "ground_truth": str(truth)},
    ])

    def change_input(**_kwargs):
        (model if changed_input == "model" else truth).write_bytes(b"changed")
        return {"metrics": {}}

    with patch(
        "pipeline.passage.benchmark.installed_benchmark.evaluate_installed_scene_crossing",
        side_effect=change_input,
    ), pytest.raises(RuntimeError, match=f"mixed-artifact result: {changed_input}"):
        benchmark_installed_scene_crossing_suite(manifest_path=manifest, model_path=model)


def test_benchmark_session_filter_selects_only_requested_reviews(tmp_path: Path) -> None:
    model = tmp_path / "scene.pt"
    model.write_bytes(b"scene")
    first_traces, first_truth = _session_files(tmp_path, "first-review")
    second_traces, second_truth = _session_files(tmp_path, "second-review")
    manifest = _write_manifest(tmp_path, [
        {"session_id": "first-review", "split": "development", "trace_dir": str(first_traces), "ground_truth": str(first_truth)},
        {"session_id": "second-review", "split": "diagnostic", "trace_dir": str(second_traces), "ground_truth": str(second_truth)},
    ])
    with patch(
        "pipeline.passage.benchmark.installed_benchmark.evaluate_installed_scene_crossing",
        return_value={"metrics": {}, "timing": {}, "observation_diagnostics": {}, "score_diagnostics": {}},
    ) as evaluate:
        result = benchmark_installed_scene_crossing_suite(
            manifest_path=manifest,
            model_path=model,
            session_ids=["second-review"],
        )
    assert result["session_filter"] == ["second-review"]
    assert result["session_count"] == 1
    assert result["sessions"][0]["session_id"] == "second-review"
    evaluate.assert_called_once()
    with pytest.raises(ValueError, match="requested benchmark sessions not found"):
        audit_installed_suite(manifest_path=manifest, session_ids=["missing-review"])


@pytest.mark.parametrize("action", ("bench", "audit"))
def test_installed_report_binds_manifest_read_before_new_reviews(
    tmp_path: Path, action: str,
) -> None:
    traces, truth = _session_files(tmp_path, "original-review")
    manifest = _write_manifest(tmp_path, [{
        "session_id": "original-review", "split": "development",
        "trace_dir": str(traces), "ground_truth": str(truth),
    }])
    original_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    model = tmp_path / "scene.pt"
    model.write_bytes(b"scene")

    def reviews_change_while_processing(*_args, **_kwargs) -> bool:
        _write_manifest(tmp_path, [])
        return True

    with patch(
        "pipeline.passage.benchmark.installed_benchmark._aggregate_session_metrics",
        side_effect=reviews_change_while_processing,
    ), patch(
        "pipeline.passage.benchmark.installed_benchmark.evaluate_installed_scene_crossing",
        return_value={"metrics": {}},
    ):
        result = (
            benchmark_installed_scene_crossing_suite(manifest_path=manifest, model_path=model)
            if action == "bench" else audit_installed_suite(manifest_path=manifest)
        )

    assert result["session_count"] == 1
    assert result["sessions"][0]["session_id"] == "original-review"
    assert result["manifest"]["sha256"] == original_sha
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() != original_sha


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
            "runtime": {"support_expired_total": 2, "emitted_event_diagnostics": [{"direction": "entry"}]},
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
        "pipeline.passage.benchmark.installed_benchmark.evaluate_installed_scene_crossing",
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
    assert result["sessions"][1]["event_outcomes"][0]["outcome"] == "duplicate"
    assert result["sessions"][1]["runtime"]["support_expired_total"] == 2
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
        "pipeline.passage.benchmark.installed_benchmark.evaluate_installed_scene_crossing",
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


@pytest.mark.parametrize(
    ("outside_fps", "provenance_verified", "outside_gap_ms", "expected_issues"),
    [
        (14.8, True, 100.0, []),
        (5.0, True, 100.0, ["source_rate_below_10_fps"]),
        (14.8, False, 100.0, [
            "independent_audit_source_provenance_unverified",
            "measured_source_rate_unavailable",
        ]),
        (14.8, True, 720.0, [
            "independent_audit_source_provenance_unverified",
            "measured_source_rate_unavailable",
            "audit_source_gap_unqualified",
        ]),
    ],
)
def test_benchmark_audit_uses_recorded_camera_rate_for_independent_audits(
    tmp_path: Path,
    outside_fps: float,
    provenance_verified: bool,
    outside_gap_ms: float,
    expected_issues: list[str],
) -> None:
    source = {
        "inside": {"sha256": "a" * 64, "fps": 15.0, "frames": 45},
        "outside": {"sha256": "b" * 64, "fps": 15.0, "frames": 45},
    }
    capture = {
        "marker_present": True,
        "manifest_declared": True,
        "timing_index_sha256": "c" * 64,
        "source_cadence": {
            "verified": provenance_verified,
            "cameras": {
                "A": {"verified": True, "measured_fps": 14.9, "max_source_gap_ms": 130.0},
                "B": {"verified": True, "measured_fps": outside_fps, "max_source_gap_ms": outside_gap_ms},
            },
        },
    }
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({
        "session_id": "source-cadence",
        "events": [],
        "hard_negative_intervals": [{"start_seconds": 0.0, "end_seconds": 1.0}],
        "review": {
            "kind": "video_agent_review",
            "candidate_output_opened_before_truth": False,
            "selection_integrity": "candidate_blind_navigation",
        },
        "source_videos": source,
        "audit_capture": capture,
    }))
    trace = tmp_path / "trace"
    trace.mkdir()
    (trace / "report.json").write_text(json.dumps({
        "session_id": "source-cadence",
        "sources": source,
        "audit_capture": capture,
    }))
    manifest = _write_manifest(tmp_path, [{
        "session_id": "source-cadence",
        "split": "diagnostic",
        "ground_truth": str(truth),
        "trace_dir": str(trace),
    }])

    result = audit_installed_suite(manifest_path=manifest)

    assert result["valid"] is (not expected_issues)
    row = result["sessions"][0]
    assert row["aggregate_quality_issues"] == expected_issues
    assert row["minimum_encoded_source_fps"] == 15.0
    assert row["minimum_source_fps"] == (
        min(14.9, outside_fps) if provenance_verified and outside_gap_ms <= 500 else None
    )
    assert row["source_rate_basis"] == "distinct_frame_keys_per_recorder_elapsed_time"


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
