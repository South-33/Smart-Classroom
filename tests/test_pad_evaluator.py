from __future__ import annotations

import cv2
import numpy as np

from tools.evaluate_pad_models import (
    Prediction,
    _iter_video_cases,
    _summarize_predictions,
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
    assert summary["live_total"] == 2
    assert summary["live_false_rejects"] == 1
    assert summary["live_false_reject_rate"] == 0.5
    assert summary["spoof_total"] == 1
    assert summary["spoof_false_accepts"] == 1
    assert summary["spoof_false_accept_rate"] == 1.0
    assert summary["latency_ms_avg"] == 4.0
