from jetson.benchmark.report import benchmark_overview, brief_run, compact_report


def test_one_phase_overview_explains_fps_and_frame_losses():
    page = benchmark_overview({
        "compute_target_met": False,
        "workload_complete": True,
        "coverage_complete": False,
        "recording_dropped_pairs": 0,
        "services_restored": True,
        "counts": {"enrollment_completed": 24},
        "expected_enrollment_work": {"images": 24},
        "missing_work": ["overload: camera A missed 75 child frames"],
        "phases": {
            "overload": {
                "requested": {"people": 30, "faces": 20, "viewers": 3,
                              "enrollment_requests": 2, "enrollment_images": 12},
                "throughput": {"A": {"fps": 23.2}, "B": {"fps": 24.1}},
                "stages": {"model_batch": {"wall_ms": {"mean": 26.54}}},
                "service_cgroup_resources": [],
            },
        },
    })
    assert "Capacity target not met" in page
    assert "Camera frame coverage" in page and "Loss observed" in page
    assert "23.20 FPS" in page and "24.10 FPS" in page
    assert "30 FPS target" in page
    assert "24 / 24" in page
    assert "camera A missed 75 child frames" in page
    assert "26.5 ms" in page


def test_overview_handles_unknown_values_and_escapes_phase_names():
    page = benchmark_overview({
        "phases": {"<unexpected>": {
            "requested": {}, "throughput": {"A": {"fps": None}, "B": {}},
        }},
    })
    assert "Capacity result unknown" in page
    assert "&lt;Unexpected&gt;" in page
    assert "<unexpected>" not in page
    assert "Not measured" in page


def test_brief_is_bounded_and_keeps_camera_loss_separate_from_recording_drops():
    summary = {
        "scope": "full-device synthetic scene", "scenario_sha256": "one-scenario",
        "provenance": {"source": {"digest_sha256": "one-source"}},
        "workload_complete": True, "coverage_complete": False,
        "compute_target_met": False, "services_restored": True,
        "recording_dropped_pairs": 0, "recording_written_pairs": 500,
        "recording_complete_sessions": 1, "recording_unsealed_sessions": 0,
        "capacity_limits": [f"camera A replaced {i} frames" for i in range(100)],
        "counts": {"enrollment_completed": 24},
        "expected_enrollment_work": {"images": 24},
        "client_failures_outside_measured_phases": {"total": 43},
        "phases": {"overload": {
            "requested": {"people": 30, "faces": 20, "viewers": 3},
            "throughput": {"A": {"fps": 23.5}, "B": {"fps": 23.4}},
            "stages": {"model_batch": {"wall_ms": {"mean": 26.0}}},
            "service_cgroup_resources": [
                {"service": "recorder", "cpu_percent_one_core": {"mean": 85.3}},
            ],
        }},
    }
    brief = brief_run(summary)
    assert brief["recording"]["dropped_pairs"] == 0
    assert brief["capacity_limits"]["count"] == 100
    assert len(brief["capacity_limits"]["first"]) == 5
    assert brief["phases"]["overload"]["fps"] == {"A": 23.5, "B": 23.4}
    assert brief["phases"]["overload"]["recorder_cpu_percent_one_core"] == 85.3
    assert brief["client_failures_outside_measured_phases"] == 43
    assert "Strict camera/frame coverage failed" in brief["interpretation"][0]
    page = compact_report(summary)
    assert "23.50 FPS" in page
    assert "What the result means" in page
    assert "Other workloads" in page
    assert 'id="stages"' not in page
    assert len(page) < 25_000
