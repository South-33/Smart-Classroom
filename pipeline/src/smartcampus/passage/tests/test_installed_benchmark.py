from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from smartcampus.passage.training.installed_benchmark import benchmark_installed_suite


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
