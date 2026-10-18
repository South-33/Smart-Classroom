from __future__ import annotations

import numpy as np
import torch
from types import SimpleNamespace

from pipeline.tracking.tracker import BatchedPersonTracker, split_prepared_end2end_rows


def test_prepared_detector_stages_raw_bytes_for_graph_owned_conversion() -> None:
    tracker = object.__new__(BatchedPersonTracker)
    normalized = torch.full((2, 3, 4, 5), 9.0)
    raw = torch.empty((2, 4, 5, 3), dtype=torch.uint8)
    tracker._cuda_graphs = SimpleNamespace(
        input_buffer=lambda shape, dtype: normalized,
        bgr_input_buffer=lambda shape, dtype: raw,
    )
    for value in (17, 83):
        frames = [np.full((4, 5, 3), value + index, dtype=np.uint8) for index in range(2)]
        result = tracker._prepared_end2end_input(frames, device="cpu", fp16=False)
        assert result is normalized
        assert (result == 9).all()  # Conversion belongs to graph replay, after upload.
        np.testing.assert_array_equal(raw.numpy(), np.stack(frames))
        assert tracker._prepared_cuda_rgb is None
        assert tracker._prepared_rgb_index is None


def test_prepared_detector_converts_pixels_when_raw_graph_input_is_unavailable() -> None:
    tracker = object.__new__(BatchedPersonTracker)
    tracker._cuda_graphs = None
    frame = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    result = tracker._prepared_end2end_input([frame], device="cpu", fp16=False)
    expected = torch.from_numpy(frame[:, :, ::-1].copy()).permute(2, 0, 1).unsqueeze(0).float() * (1.0 / 255.0)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_prepared_detector_keeps_display_evidence_out_of_person_tracker() -> None:
    rows = np.asarray(
        [
            [10, 10, 100, 200, 0.90, 0],
            [15, 20, 90, 130, 0.88, 67],
            [20, 30, 110, 140, 0.75, 63],
            [30, 40, 120, 150, 0.70, 62],
            [40, 50, 130, 160, 0.99, 2],
            [50, 60, 140, 170, 0.10, 67],
        ],
        dtype=np.float32,
    )

    people, auxiliary = split_prepared_end2end_rows(rows, confidence=0.18)

    assert people.shape == (1, 6)
    assert int(people[0, 5]) == 0
    assert auxiliary.shape == (3, 6)
    assert {int(value) for value in auxiliary[:, 5]} == {62, 63, 67}


def test_prepared_detector_keeps_low_score_people_for_tracker_recovery_only() -> None:
    rows = np.asarray(
        [
            [10, 10, 100, 200, 0.90, 0],
            [12, 12, 102, 202, 0.10, 0],
            [15, 20, 90, 130, 0.10, 67],
            [20, 30, 110, 140, 0.25, 67],
        ],
        dtype=np.float32,
    )

    people, auxiliary = split_prepared_end2end_rows(
        rows,
        confidence=0.18,
        person_confidence=0.05,
    )

    assert people.shape == (2, 6)
    assert sorted(float(row[4]) for row in people) == [np.float32(0.10), np.float32(0.90)]
    assert auxiliary.shape == (1, 6)
    assert auxiliary[0, 4] == np.float32(0.25)


def test_overlapping_recovery_boxes_are_deduplicated_before_tracking() -> None:
    rows = np.asarray([
        [523.875, 736.5, 957.75, 1075.5, .176, 0],
        [556.5, 741.75, 955.5, 1080, .125, 0],
        [1200, 100, 1300, 300, .10, 0],
        [550, 750, 850, 1050, .80, 67],
    ], dtype=np.float32)
    people, auxiliary = split_prepared_end2end_rows(
        rows, confidence=.18, person_confidence=.05, person_iou=.78,
    )
    assert people.shape == (2, 6)
    assert auxiliary.shape == (1, 6)
    assert np.allclose(people[0, :4], rows[0, :4])


def test_person_nms_keeps_stable_greedy_chain_semantics() -> None:
    rows = np.asarray([
        [0, 0, 100, 100, .90, 0],
        [25, 0, 125, 100, .90, 0],
        [75, 0, 175, 100, .90, 0],
    ], dtype=np.float32)

    people, _ = split_prepared_end2end_rows(
        rows, confidence=.18, person_confidence=.05, person_iou=.5,
    )

    # Stable score order keeps the first row. It suppresses the middle row,
    # but the third row survives because suppression is greedy, not transitive.
    np.testing.assert_array_equal(people, rows[[0, 2]])


def test_detect_predict_policy_is_shared_by_portable_backends() -> None:
    backend = object.__new__(BatchedPersonTracker)
    backend.task = "detect"
    backend.confidence = 0.18
    backend.tracking_confidence = 0.05
    backend.detector_iou = 0.78

    kwargs = backend._predict_kwargs(imgsz=(384, 640))

    assert kwargs == {
        "conf": 0.05,
        "classes": [0, 62, 63, 67],
        "max_det": 50,
        "verbose": False,
        "nms": False,
        "iou": 0.78,
        "imgsz": (384, 640),
    }
