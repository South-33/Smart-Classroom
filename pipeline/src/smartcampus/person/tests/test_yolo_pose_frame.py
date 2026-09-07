from __future__ import annotations

import numpy as np

from smartcampus.person.yolo_pose_frame import (
    PoseFrameDetections,
    decode_end2end_pose_rows,
    match_pose_to_tracks,
)


def test_decode_end2end_pose_rows_filters_class_and_confidence() -> None:
    rows = np.zeros((4, 57), dtype=np.float32)
    rows[0, :6] = (10, 20, 110, 220, 0.8, 0)
    rows[0, 6:] = np.arange(51, dtype=np.float32)
    rows[1, :6] = (0, 0, 10, 10, 0.005, 0)
    rows[2, :6] = (0, 0, 10, 10, 0.9, 1)

    decoded = decode_end2end_pose_rows(rows)

    assert decoded.boxes.shape == (1, 4)
    np.testing.assert_allclose(decoded.confidences, [0.8])
    assert decoded.keypoints.shape == (1, 17, 3)


def test_match_pose_to_tracks_is_one_to_one_and_keeps_tracker_authority() -> None:
    points = np.zeros((2, 17, 3), dtype=np.float32)
    points[0, :, :] = (100.0, 100.0, 0.9)
    points[1, :, :] = (400.0, 100.0, 0.8)
    detections = PoseFrameDetections(
        boxes=np.asarray(
            [
                (80.0, 50.0, 220.0, 300.0),
                (360.0, 50.0, 500.0, 300.0),
            ],
            dtype=np.float32,
        ),
        confidences=np.asarray((0.9, 0.8), dtype=np.float32),
        keypoints=points,
    )
    tracks = {
        7: (240.0, 140.0, 660.0, 900.0),
        9: (1080.0, 140.0, 1500.0, 900.0),
    }

    matched = match_pose_to_tracks(
        detections,
        tracks,
        detector_shape=(384, 640),
        original_shape=(1080, 1920),
    )

    assert set(matched) == {7, 9}
    assert np.isclose(matched[7][0][2], 0.9)
    assert np.isclose(matched[9][0][2], 0.8)


def test_pose_candidate_cannot_create_a_track() -> None:
    detections = PoseFrameDetections(
        boxes=np.asarray([(10.0, 10.0, 100.0, 200.0)], dtype=np.float32),
        confidences=np.asarray((0.9,), dtype=np.float32),
        keypoints=np.zeros((1, 17, 3), dtype=np.float32),
    )

    assert match_pose_to_tracks(
        detections,
        {},
        detector_shape=(384, 640),
        original_shape=(1080, 1920),
    ) == {}
