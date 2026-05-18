from __future__ import annotations

import cv2
import numpy as np

from tools.evaluate_pad_models import (
    Prediction,
    SilentFASOnnxRunner,
    _iter_video_cases,
    _summarize_predictions,
    _threshold_sweep,
)


def test_video_cases_sample_frames_with_live_labels(tmp_path) -> None:
    video_path = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (32, 24),
    )
    assert writer.isOpened()
    for index in range(5):
        frame = np.full((24, 32, 3), index * 30, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    cases, skipped = _iter_video_cases(
        [video_path],
        label="live",
        sample_every=2,
        max_frames_per_video=None,
    )

    assert skipped == []
    assert [case.fixture.file for case in cases] == [
        "sample.avi::frame000000",
        "sample.avi::frame000002",
        "sample.avi::frame000004",
    ]
    assert all(case.fixture.label == "live" for case in cases)
    assert all(case.fixture.scenario == "video_live" for case in cases)


def test_summary_reports_live_frr_spoof_far_and_latency() -> None:
    predictions = [
        Prediction(
            runner="runner",
            image_name="live_ok",
            expected_live=True,
            predicted_live=True,
            live_score=0.9,
            raw_output=[0.9, 0.1],
            threshold=0.5,
            latency_ms=2.0,
            details={},
        ),
        Prediction(
            runner="runner",
            image_name="live_reject",
            expected_live=True,
            predicted_live=False,
            live_score=0.1,
            raw_output=[0.1, 0.9],
            threshold=0.5,
            latency_ms=4.0,
            details={},
        ),
        Prediction(
            runner="runner",
            image_name="spoof_accept",
            expected_live=False,
            predicted_live=True,
            live_score=0.7,
            raw_output=[0.7, 0.3],
            threshold=0.5,
            latency_ms=6.0,
            details={},
        ),
    ]

    summary = _summarize_predictions([], predictions)["runner"]["overall"]

    assert summary["correct"] == 1
    assert summary["total"] == 3
    assert summary["balanced_accuracy"] == 0.25
    assert summary["live_total"] == 2
    assert summary["live_false_rejects"] == 1
    assert summary["live_false_reject_rate"] == 0.5
    assert summary["spoof_total"] == 1
    assert summary["spoof_false_accepts"] == 1
    assert summary["spoof_false_accept_rate"] == 1.0
    assert summary["latency_ms_avg"] == 4.0


def test_threshold_sweep_reports_operating_points() -> None:
    predictions = [
        Prediction(
            runner="runner",
            image_name="live_low",
            expected_live=True,
            predicted_live=False,
            live_score=0.2,
            raw_output=[0.8, 0.2],
            threshold=0.5,
            latency_ms=1.0,
            details={},
        ),
        Prediction(
            runner="runner",
            image_name="live_high",
            expected_live=True,
            predicted_live=True,
            live_score=0.9,
            raw_output=[0.1, 0.9],
            threshold=0.5,
            latency_ms=1.0,
            details={},
        ),
        Prediction(
            runner="runner",
            image_name="spoof_mid",
            expected_live=False,
            predicted_live=True,
            live_score=0.4,
            raw_output=[0.6, 0.4],
            threshold=0.5,
            latency_ms=1.0,
            details={},
        ),
    ]

    sweep = _threshold_sweep(predictions)["runner"]

    assert sweep["best_spoof_far_zero"]["threshold"] > 0.4
    assert sweep["best_spoof_far_zero"]["spoof_false_accept_rate"] == 0.0
    assert sweep["best_live_frr_zero"]["threshold"] <= 0.2
    assert sweep["best_live_frr_zero"]["live_false_reject_rate"] == 0.0
    assert sweep["best_balanced_accuracy"]["balanced_accuracy"] >= 0.5


def test_silent_fas_crop_uses_upstream_scaled_xywh_geometry() -> None:
    runner = SilentFASOnnxRunner.__new__(SilentFASOnnxRunner)
    runner.name = "SilentFAS(test)"
    runner.scale = 2.7
    runner._input_w = 80
    runner._input_h = 80

    image = np.zeros((100, 120, 3), dtype=np.uint8)
    image[10:40, 20:60] = (10, 20, 30)

    assert runner._xyxy_to_xywh((20, 10, 60, 40)) == (20, 10, 40, 30)
    crop = runner._crop_face(image, (20, 10, 40, 30))

    assert crop.shape == (80, 80, 3)
    assert crop.dtype == np.uint8
