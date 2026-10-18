from pathlib import Path

import pytest

import jetson.benchmark.report as report


def test_recording_policy_reads_effective_preflight_settings(tmp_path: Path) -> None:
    assert report._recording_policy(tmp_path) is None
    (tmp_path / "recording-preflight.json").write_text(
        '{"free_bytes": 99, "settings": {"event_fps": 9, '
        '"origins": {"event_fps": "environment:SMARTCAMPUS_RECORDING_EVENT_FPS"}}}',
        encoding="utf-8",
    )

    assert report._recording_policy(tmp_path) == {
        "event_fps": 9,
        "origins": {
            "event_fps": "environment:SMARTCAMPUS_RECORDING_EVENT_FPS"
        },
    }


def test_compare_reports_recording_policy_change_without_rejecting_trial(
    monkeypatch,
) -> None:
    common = {
        "scenario_sha256": "same",
        "coverage_complete": True,
        "workload_complete": True,
        "provenance": {
            "complete": True,
            "source": {"digest_sha256": "source", "files": [
                {"path": "engine.py", "sha256": "unchanged"},
                {"path": "report.py", "sha256": "old-reader"},
                {"path": "removed.py", "sha256": "removed"},
            ]},
            "artifacts": {"digest_sha256": "artifacts"},
        },
        "scope": "full-device synthetic scene",
        "semantic_replacements": [],
        "omitted": [],
        "added_costs": [],
        "settings": {"recording": {"event_fps": 15}},
        "service_settings": {},
        "software": {},
        "phases": {},
    }
    reference = {**common, "run": "reference", "recording_policy": {"event_fps": 15}}
    candidate = {**common, "run": "candidate", "recording_policy": {"event_fps": 9}}
    candidate["provenance"] = {**common["provenance"], "source": {
        "digest_sha256": "changed-source", "files": [
            {"path": "engine.py", "sha256": "unchanged"},
            {"path": "report.py", "sha256": "new-reader"},
            {"path": "added.py", "sha256": "added"},
        ],
    }}

    monkeypatch.setattr(
        report,
        "summarize",
        lambda root: (
            reference if root.name == "reference" else candidate,
            [],
            [],
        ),
    )

    comparison = report.compare_runs(Path("reference"), Path("candidate"))

    assert comparison["comparable"]
    assert comparison["changed_inputs"]["recording_policy"] == {
        "reference": {"event_fps": 15},
        "candidate": {"event_fps": 9},
    }
    assert comparison["changed_inputs"]["source"]["files"] == [
        {"path": "added.py", "reference_sha256": None, "candidate_sha256": "added"},
        {"path": "removed.py", "reference_sha256": "removed", "candidate_sha256": None},
        {"path": "report.py", "reference_sha256": "old-reader", "candidate_sha256": "new-reader"},
    ]

    reference["coverage_complete"] = candidate["coverage_complete"] = False
    reference["capacity_limits"] = ["busy: camera A replaced 3 scheduler frames"]
    candidate["capacity_limits"] = ["busy: camera A replaced 1 scheduler frames"]
    comparison = report.compare_runs(Path("reference"), Path("candidate"))
    assert comparison["comparable"]
    assert comparison["capacity_note"] is not None

    candidate["workload_complete"] = False
    comparison = report.compare_runs(Path("reference"), Path("candidate"))
    assert not comparison["comparable"]
    assert "incomplete workload coverage" in comparison["reasons"][0]
    candidate["workload_complete"] = True

    # A relocated trial config can spell the same selected model path differently.
    reference["resolved_settings"] = candidate["resolved_settings"] = {"app":{"model":{"path":"/models/selected.engine"}}}
    reference["settings"] = {"model":{"path":"../models/selected.engine"}}
    candidate["settings"] = {"model":{"path":"/models/selected.engine"}}
    comparison = report.compare_runs(Path("reference"), Path("candidate"))
    assert "settings" not in comparison["changed_inputs"]
    assert "resolved_settings" not in comparison["changed_inputs"]
    candidate["resolved_settings"] = {"app":{"model":{"path":"/models/another.engine"}}}
    comparison = report.compare_runs(Path("reference"), Path("candidate"))
    assert "resolved_settings" in comparison["changed_inputs"]

    # Extra CUDA timing belongs to the comparison's measurement scope.
    reference["measurement_method"] = {"detector_gpu_events_requested": False}
    candidate["measurement_method"] = {"detector_gpu_events_requested": True}
    comparison = report.compare_runs(Path("reference"), Path("candidate"))
    assert not comparison["comparable"]
    assert "Measurement scope differs" in comparison["reasons"]
    assert comparison["changed_inputs"]["measurement_method"] == {
        "reference": reference["measurement_method"],
        "candidate": candidate["measurement_method"],
    }


def test_compare_reports_service_cgroup_resource_deltas(monkeypatch) -> None:
    common = {
        "scenario_sha256": "same",
        "coverage_complete": True,
        "workload_complete": True,
        "provenance": {
            "complete": True,
            "source": {"digest_sha256": "source"},
            "artifacts": {"digest_sha256": "artifacts"},
        },
        "scope": "full-device synthetic scene",
        "semantic_replacements": [],
        "omitted": [],
        "added_costs": [],
        "settings": {},
        "recording_policy": {},
        "service_settings": {},
        "software": {},
        "phases": {
            "busy": {
                "throughput": {
                    "A": {"basis": "completed_counter_delta", "fps": 25.0},
                    "B": {"basis": "completed_counter_delta", "fps": 25.0},
                },
                "gpu_clock_steps_hz": [816000000],
                "service_cgroup_resources": [],
            }
        },
    }
    reference = {**common, "run": "reference"}
    candidate = {**common, "run": "candidate"}
    reference["phases"] = {"busy": {**common["phases"]["busy"], "service_cgroup_resources": [
        {"service": "remote", "cpu_percent_one_core": {"mean": 34.0}, "memory_mib": {"mean": 100.0}},
        {"service": "terminal", "cpu_percent_one_core": {"mean": 15.0}, "memory_mib": {"mean": 70.0}},
    ], "remote_transport": {
        "camera_work_cpu_percent_one_core": {"mean": 19.0},
        "slots": {"A": {
            "encode_thread_cpu_ms_per_frame": {"mean": 2.5},
            "work_thread_cpu_ms_per_frame": {"mean": 3.1},
            "estimated_work_cpu_percent_one_core": {"mean": 9.3},
            "output_fps": {"mean": 30.0},
        }},
    }}}
    candidate["phases"] = {"busy": {**common["phases"]["busy"], "service_cgroup_resources": [
        {"service": "remote", "cpu_percent_one_core": {"mean": 30.5}, "memory_mib": {"mean": 98.0}},
        {"service": "terminal", "cpu_percent_one_core": {"mean": 14.0}, "memory_mib": {"mean": 70.5}},
    ], "remote_transport": {
        "camera_work_cpu_percent_one_core": {"mean": 19.2},
        "slots": {"A": {
            "encode_thread_cpu_ms_per_frame": {"mean": 2.5},
            "work_thread_cpu_ms_per_frame": {"mean": 3.0},
            "estimated_work_cpu_percent_one_core": {"mean": 9.0},
            "output_fps": {"mean": 30.0},
        }},
    }}}
    monkeypatch.setattr(
        report,
        "summarize",
        lambda root: (reference if root.name == "reference" else candidate, [], []),
    )

    comparison = report.compare_runs(Path("reference"), Path("candidate"))

    assert comparison["comparable"]
    assert comparison["candidate_minus_reference"]["busy"]["service_cgroups"] == {
        "remote": {"cpu_percent_one_core": -3.5, "memory_mib": -2.0},
        "terminal": {"cpu_percent_one_core": -1.0, "memory_mib": 0.5},
    }
    remote_delta = comparison["candidate_minus_reference"]["busy"]["remote_transport"]
    assert remote_delta["camera_work_cpu_percent_one_core"] == pytest.approx(0.2)
    assert remote_delta["slots"]["A"]["encode_thread_cpu_ms_per_frame"] == 0.0
    assert remote_delta["slots"]["A"]["work_thread_cpu_ms_per_frame"] == pytest.approx(-0.1)

    reference["phases"]["busy"]["cpu_max_steps_khz"] = [1574400]
    candidate["phases"]["busy"]["cpu_max_steps_khz"] = [1728000]
    comparison = report.compare_runs(Path("reference"), Path("candidate"))
    assert comparison["changed_inputs"]["observed_cpu_ceilings"]["busy"] == {
        "reference": [1574400], "candidate": [1728000],
    }
    assert comparison["clock_note"] is not None


def test_remote_transport_summary_estimates_encoder_thread_cpu() -> None:
    event = {
        "remote_transport": {
            "metrics": {
                "encode_A_cpu_ms": {"current_2s": 1.5},
                "work_A_cpu_ms": {"current_2s": 1.8},
                "encode_B_cpu_ms": {"current_2s": 1.6},
                "work_B_cpu_ms": {"current_2s": 1.9},
            },
            "output_fps": {
                "A": {"current_2s": 30.0},
                "B": {"current_2s": 30.0},
            },
        }
    }

    summary = report.remote_transport_summary([event])

    assert summary["slots"]["A"]["encode_thread_cpu_ms_per_frame"]["mean"] == 1.5
    assert summary["slots"]["A"]["estimated_work_cpu_percent_one_core"]["mean"] == 5.4
    assert summary["camera_work_cpu_percent_one_core"]["mean"] == pytest.approx(11.1)
    assert summary["lcd_source_sizes"] == []
    event["remote_transport"]["terminal"] = {"source_size": [1080, 1920]}
    assert report.remote_transport_summary([event, event])["lcd_source_sizes"] == [(1080, 1920)]
