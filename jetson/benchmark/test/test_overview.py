from jetson.benchmark.report import benchmark_overview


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
