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
        "recording_queue_pressure": {"max_fill_ratio": 1.0, "full_events": 0, "unknown_sessions": 2},
        "capacity_limits": [f"camera A replaced {i} frames" for i in range(100)],
        "counts": {"enrollment_completed": 24},
        "expected_enrollment_work": {"images": 24},
        "client_failures_outside_measured_phases": {"total": 43},
        "phases": {"overload": {
            "requested": {"people": 30, "faces": 20, "viewers": 3},
            "throughput": {"A": {"fps": 23.5}, "B": {"fps": 23.4}},
            "stages": {
                "model_batch": {"wall_ms": {"mean": 26.0}, "thread_cpu_ms": {"mean": 8.0, "samples": 100}, "calls": 100, "interval_samples": 100},
                "pose": {"wall_ms": {"mean": 9.0}, "thread_cpu_ms": {"mean": 0.4},
                         "calls": 200, "interval_samples": 200},
                "detector": {"wall_ms": {"mean": 12.0}, "thread_cpu_ms": {"mean": 1.5},
                             "calls": None, "interval_samples": 40},
            },
            "service_cgroup_resources": [
                {"service": "recorder", "cpu_percent_one_core": {"mean": 85.3}},
                {"service": "engine", "cpu_percent_one_core": {"mean": 120.0}},
            ],
            "process_cpu_percent_one_core": [
                {"role": "engine", "cpu_percent_one_core": {"mean": 110.0, "samples": 22}},
                {"process": "ffmpeg", "cpu_percent_one_core": {"mean": 35.0, "samples": 12}},
                {"role": "unobserved", "cpu_percent_one_core": {"mean": None}},
            ],
            "capture_missing_sequences": {"A": 12, "B": 7},
            "scheduler_replaced_frames": {"A": 9, "B": 5},
            "gpu_clock_steps_hz": [918000000],
            "cpu_max_steps_khz": [1574400],
            "oc3_counter": {"first": 0, "last": 0},
        }},
    }
    brief = brief_run(summary)
    assert brief["recording"]["dropped_pairs"] == 0
    assert brief["recording"]["queue_peak_fill_ratio"] == 1.0
    assert brief["recording"]["queue_full_events"] == 0
    assert brief["recording"]["queue_unknown_sessions"] == 2
    assert brief["capacity_limits"]["count"] == 100
    assert len(brief["capacity_limits"]["first"]) == 5
    assert brief["phases"]["overload"]["fps"] == {"A": 23.5, "B": 23.4}
    assert brief["phases"]["overload"]["recorder_cpu_percent_one_core"] == 85.3
    phase = brief["phases"]["overload"]
    assert [row["stage"] for row in phase["top_stage_caller_cpu_per_call"]] == ["detector", "pose"]
    assert [row["stage"] for row in phase["top_stage_wall_per_call"]] == ["detector", "pose"]
    assert phase["top_stage_caller_cpu_per_call"][0]["calls"] is None
    assert phase["top_stage_caller_cpu_per_call"][0]["interval_samples"] == 40
    assert phase["top_fully_traced_stage_caller_cpu_in_phase"] == [
        {"stage": "model_batch", "caller_cpu_ms_in_phase": 800.0, "calls": 100}
    ]
    assert [row["service"] for row in phase["top_services_cpu_percent_one_core"]] == ["engine", "recorder"]
    assert phase["top_processes_cpu_percent_one_core"] == [
        {"role": "engine", "cpu_percent_one_core": 110.0, "samples": 22},
        {"role": "ffmpeg", "cpu_percent_one_core": 35.0, "samples": 12},
    ]
    assert phase["camera_missing_sequences"] == {"A": 12, "B": 7}
    assert phase["scheduler_replaced_frames"] == {"A": 9, "B": 5}
    assert phase["device_conditions"]["cpu_ceiling_steps_khz"] == [1574400]
    assert phase["device_conditions"]["gpu_clock_steps_hz"] == [918000000]
    assert phase["device_conditions"]["oc3_counter"] == {"first": 0, "last": 0}
    assert "do not sum" in brief["cost_scope"]
    assert brief["client_failures_outside_measured_phases"] == 43
    assert "Strict camera/frame coverage failed" in brief["interpretation"][0]
    page = compact_report(summary)
    assert "23.50 FPS" in page
    assert "What the result means" in page
    assert "Other workloads" in page
    assert 'id="stages"' not in page
    assert len(page) < 25_000
