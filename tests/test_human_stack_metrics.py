from __future__ import annotations

from pipeline.evaluation import human_stack_metrics as METRICS


def test_shared_numeric_summary_and_face_score_gate() -> None:
    assert METRICS.summarize_numbers([1.0, 2.0, 3.0, 4.0]) == {
        "count": 4,
        "mean": 2.5,
        "p50": 3.0,
        "p95": 4.0,
        "max": 4.0,
    }
    assert METRICS.summarize_numbers([], include_max=False) == {
        "count": 0,
        "mean": None,
        "p50": None,
        "p95": None,
    }
    assert METRICS.face_scores_usable([0.9, 0.8, 0.7], min_confidence=0.45)
    assert not METRICS.face_scores_usable([0.9, 0.8, 0.4], min_confidence=0.45)


def test_person_height_buckets_keep_requested_boundaries() -> None:
    cases = {
        500: ">400",
        400: ">400",
        399.9: "250-400",
        250: "250-400",
        249.9: "150-250",
        150: "150-250",
        149.9: "100-150",
        100: "100-150",
        99.9: "75-100",
        75: "75-100",
        74.9: "50-75",
        50: "50-75",
        49.9: "30-50",
        30: "30-50",
        29.9: "<30",
        0: "<30",
    }
    assert {value: METRICS.person_height_bucket(value) for value in cases} == cases


def test_eyes_nose_usability_matches_production_landmark_contract() -> None:
    keypoints = [[0.0, 0.0, 0.9] for _ in range(17)]
    assert METRICS.eyes_nose_usable(keypoints, min_confidence=0.45)

    keypoints[2][2] = 0.44
    assert not METRICS.eyes_nose_usable(keypoints, min_confidence=0.45)


def test_production_pose_face_gate_matches_deployed_geometry_thresholds() -> None:
    keypoints = [[0.0, 0.0, 0.9] for _ in range(17)]
    keypoints[0] = [50.0, 45.0, 0.9]  # nose
    keypoints[1] = [30.0, 30.0, 0.9]  # left eye
    keypoints[2] = [70.0, 30.0, 0.9]  # right eye
    assert METRICS.production_pose_face_gate(keypoints, [0, 0, 100, 200]) == (True, None)

    too_close = [point[:] for point in keypoints]
    too_close[1][:2] = [46.0, 30.0]
    too_close[2][:2] = [54.0, 30.0]
    assert METRICS.production_pose_face_gate(too_close, [0, 0, 100, 200])[1] == "eye_span"

    off_center = [point[:] for point in keypoints]
    off_center[0][:2] = [95.0, 45.0]
    assert METRICS.production_pose_face_gate(off_center, [0, 0, 100, 200])[1] == "nose_offset"


def test_replay_summary_preserves_height_specific_pose_usability() -> None:
    good = [[0.0, 0.0, 0.9] for _ in range(17)]
    bad_face = [[0.0, 0.0, 0.9] for _ in range(17)]
    bad_face[1][2] = 0.1
    records = [
        {
            "record_type": "pair",
            "phase": "timed",
            "streams": [
                {
                    "tracks": [
                        {
                            "track_id": 1,
                            "bbox": [0, 0, 100, 620],
                            "pose_keypoints": good,
                        },
                        {
                            "track_id": 2,
                            "bbox": [0, 0, 30, 80],
                            "pose_keypoints": bad_face,
                        },
                    ]
                },
                {"tracks": []},
            ],
        }
    ]

    summary = METRICS.summarize_replay_tracks(records)

    assert summary["track_observations"] == 2
    assert summary["pose_observations"] == 2
    assert summary["eyes_nose_usable"] == 1
    assert summary["by_person_height_px"][">400"]["eyes_nose_usable_ratio"] == 1.0
    assert summary["by_person_height_px"]["75-100"]["eyes_nose_usable_ratio"] == 0.0
    assert summary["unique_track_ids_by_stream"] == {"0": 2, "1": 0}
    assert summary["ground_truth"] is False


def test_tegrastats_summary_extracts_board_power_and_temperature() -> None:
    summary = METRICS.summarize_tegrastats(
        [
            {
                "line": (
                    "RAM 1/2MB GR3D_FREQ 10% gpu@55.5C "
                    "VDD_IN 8000mW/7900mW VDD_CPU_GPU_CV 1900mW/1800mW"
                )
            },
            "RAM 1/2MB GR3D_FREQ 20% gpu@57C VDD_IN 10000mW/8000mW",
        ]
    )

    assert summary["board_input_power_w"]["mean"] == 9.0
    assert summary["board_input_power_w"]["max"] == 10.0
    assert summary["gpu_temp_c"]["max"] == 57.0


def test_compute_gate_fails_closed_on_missing_evidence() -> None:
    result = METRICS.evaluate_compute_gate(
        pair_p95_ms=20.0,
        process_rss_mib=3500.0,
        gpu_temp_c=60.0,
        board_power_w=None,
        oc3_increase=0,
    )

    assert result["passed"] is False
    assert result["checks"]["board_power_w"]["passed"] is False


def test_compute_gate_rejects_latency_even_when_quality_could_be_higher() -> None:
    result = METRICS.evaluate_compute_gate(
        pair_p95_ms=40.0,
        process_rss_mib=3500.0,
        gpu_temp_c=60.0,
        board_power_w=12.0,
        oc3_increase=0,
    )

    assert result["passed"] is False
    assert result["checks"]["pair_p95_ms"]["passed"] is False
