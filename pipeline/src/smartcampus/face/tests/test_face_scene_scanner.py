from __future__ import annotations

import numpy as np

from smartcampus.face.detection import FaceDetection
from smartcampus.face.scene_scanner import (
    FaceSceneRequest,
    FaceSceneTrack,
    LatestFaceSceneScanner,
    associate_faces_to_tracks,
    dynamic_face_scene_crop_bbox,
)


class _Detector:
    def __init__(self) -> None:
        self.frames: list[np.ndarray] = []

    def detect(self, frame: np.ndarray) -> list[FaceDetection]:
        self.frames.append(frame.copy())
        return [
            FaceDetection(
                bbox=(10, 20, 50, 60),
                landmarks=np.asarray(
                    [[20, 30], [40, 30], [30, 40], [22, 52], [38, 52]],
                    dtype=np.float32,
                ),
                score=0.9,
            )
        ]


def test_dynamic_scene_crop_uses_current_people_without_site_calibration() -> None:
    crop = dynamic_face_scene_crop_bbox(
        (1080, 1920, 3),
        [(400, 480, 700, 1070), (650, 500, 900, 1060)],
    )
    assert crop is not None
    x1, y1, x2, y2 = crop
    assert x1 < 400
    assert y1 < 480
    assert x2 > 900
    assert y2 < 1070


def test_scene_face_association_fails_anonymous_when_person_boxes_overlap() -> None:
    request = FaceSceneRequest(
        crop=np.zeros((400, 500, 3), dtype=np.uint8),
        offset=(100, 100),
        source_shape=(1080, 1920, 3),
        frame_index=0,
        timestamp_ms=0.0,
        tracks=(
            FaceSceneTrack(1, (100, 100, 500, 900)),
            FaceSceneTrack(2, (300, 100, 700, 900)),
        ),
    )
    ambiguous = FaceDetection(
        bbox=(230, 80, 290, 150),
        landmarks=np.asarray([[245, 100], [275, 100], [260, 115], [248, 135], [272, 135]], dtype=np.float32),
        score=0.95,
    )
    clear = FaceDetection(
        bbox=(40, 80, 100, 150),
        landmarks=np.asarray([[55, 100], [85, 100], [70, 115], [58, 135], [82, 135]], dtype=np.float32),
        score=0.90,
    )

    assigned = associate_faces_to_tracks(request, [ambiguous, clear])

    assert set(assigned) == {1}
    assert assigned[1] is clear


def test_latest_scanner_overwrites_stale_scene_and_scans_once() -> None:
    detector = _Detector()
    scanner = LatestFaceSceneScanner(detector, scan_hz=10.0)
    tracks = [FaceSceneTrack(1, (100, 300, 700, 1000))]
    first = np.full((1080, 1920, 3), 10, dtype=np.uint8)
    newer = np.full((1080, 1920, 3), 20, dtype=np.uint8)

    assert scanner.publish(first, tracks, frame_index=0, timestamp_ms=0.0)
    assert scanner.publish(newer, tracks, frame_index=1, timestamp_ms=33.0)
    assert scanner.pending_count == 1
    assert scanner.replaced_requests == 1

    result = scanner.scan_latest()
    assert result is not None
    request, detections = result
    assert int(request.crop[0, 0, 0]) == 20
    assert scanner.pending_count == 0
    assert len(detector.frames) == 1
    assert len(detections) == 1

    assert not scanner.publish(newer, tracks, frame_index=2, timestamp_ms=80.0)
    assert scanner.publish(newer, tracks, frame_index=3, timestamp_ms=134.0)
