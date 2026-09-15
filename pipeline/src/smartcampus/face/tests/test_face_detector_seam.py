from __future__ import annotations

import numpy as np

from smartcampus.config import FaceConfig
from smartcampus.face.adaface_embedder import AdaFaceEmbedder
from smartcampus.face.detection import FIVE_LANDMARK_ORDER, FaceDetection
from smartcampus.face.yunet import YuNetFaceDetector, decode_yunet_rows


class _FakeYuNet:
    def __init__(self, rows: np.ndarray | None) -> None:
        self.rows = rows
        self.input_sizes: list[tuple[int, int]] = []
        self.detect_shapes: list[tuple[int, ...]] = []

    def setInputSize(self, size: tuple[int, int]) -> None:
        self.input_sizes.append(tuple(size))

    def detect(self, frame: np.ndarray):
        self.detect_shapes.append(tuple(frame.shape))
        return 1, self.rows


def test_face_detection_uses_one_canonical_five_point_order() -> None:
    detection = FaceDetection(
        bbox=(1, 2, 11, 12),
        landmarks=np.arange(10, dtype=np.float32).reshape(5, 2),
        score=0.9,
    )

    assert FIVE_LANDMARK_ORDER == (
        "image_left_eye",
        "image_right_eye",
        "nose",
        "image_left_mouth",
        "image_right_mouth",
    )
    assert detection.landmarks.shape == (5, 2)
    assert detection.landmarks.flags.writeable is False


def test_yunet_rows_keep_image_left_to_right_arcface_order() -> None:
    # YuNet's anatomical "right eye" is the image-left eye. Its documented
    # output already matches the x-order expected by the ArcFace template.
    row = np.asarray(
        [[10, 20, 40, 50, 20, 30, 40, 30, 30, 40, 22, 55, 38, 55, 0.91]],
        dtype=np.float32,
    )

    detections = decode_yunet_rows(
        row,
        source_size=(320, 240),
        detector_size=(160, 120),
    )

    assert len(detections) == 1
    detection = detections[0]
    assert detection.bbox == (20, 40, 100, 140)
    assert detection.score == np.float32(0.91)
    assert detection.landmarks.tolist() == [
        [40.0, 60.0],  # image-left eye (subject-right)
        [80.0, 60.0],  # image-right eye (subject-left)
        [60.0, 80.0],
        [44.0, 110.0], # image-left mouth (subject-right)
        [76.0, 110.0], # image-right mouth (subject-left)
    ]
    assert detection.landmarks[0, 0] < detection.landmarks[1, 0]
    assert detection.landmarks[3, 0] < detection.landmarks[4, 0]


def test_yunet_wrapper_resizes_only_detector_input_and_returns_source_coordinates() -> None:
    fake = _FakeYuNet(
        np.asarray(
            [[10, 20, 40, 50, 20, 30, 40, 30, 30, 40, 22, 55, 38, 55, 0.95]],
            dtype=np.float32,
        )
    )
    detector = YuNetFaceDetector(
        "unused.onnx",
        max_input_edge=160,
        detector=fake,
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    detections = detector.detect(frame)

    assert fake.input_sizes == [(160, 120)]
    assert fake.detect_shapes == [(120, 160, 3)]
    assert detections[0].bbox == (20, 40, 100, 140)


def test_yunet_wrapper_preserves_dynamic_scene_crop_aspect_ratio() -> None:
    fake = _FakeYuNet(None)
    detector = YuNetFaceDetector(
        "unused.onnx",
        max_input_edge=320,
        detector=fake,
    )

    detector.detect(np.zeros((400, 800, 3), dtype=np.uint8))
    detector.detect(np.zeros((700, 350, 3), dtype=np.uint8))

    assert fake.input_sizes == [(320, 160), (160, 320)]
    assert fake.detect_shapes == [(160, 320, 3), (320, 160, 3)]


def test_generic_face_geometry_materializes_through_adaface_alignment_seam() -> None:
    embedder = object.__new__(AdaFaceEmbedder)
    embedder.face_config = FaceConfig(min_face_size=20, min_det_score=0.3, min_blur_score=0.0)
    frame = np.zeros((160, 160, 3), dtype=np.uint8)
    cv = np.indices((80, 80)).sum(axis=0).astype(np.uint8)
    frame[30:110, 40:120] = np.stack([cv, cv, cv], axis=-1)
    detection = FaceDetection(
        bbox=(40, 30, 120, 110),
        landmarks=np.asarray(
            [[62, 60], [98, 60], [80, 76], [66, 94], [94, 94]],
            dtype=np.float32,
        ),
        score=0.95,
    )

    candidate, rejection = embedder.materialize_detection(frame, detection)

    assert rejection is None
    assert candidate is not None
    assert candidate.bbox == detection.bbox
    assert candidate.confidence == detection.score
    assert candidate.aligned.shape == (112, 112, 3)
    assert candidate.landmarks.tolist() == detection.landmarks.tolist()
