from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import cv2

from pipeline.recognition import enrollment_face_detector as detector
from pipeline.recognition.pose_face_crop import PoseEnrollmentDetector
from pipeline.runtime.config import FaceConfig


def _detection_row() -> np.ndarray:
    # 320px letterboxed face, with image-left eye/mouth appearing second.
    return np.array([
        82, 45, 156, 212,
        194, 124, 123, 122, 158, 165, 186, 205, 130, 204, .96,
    ], dtype=np.float32)


@pytest.fixture(autouse=True)
def _fresh_detector(monkeypatch):
    monkeypatch.setattr(detector._THREAD, "detector", None, raising=False)


def test_phone_fallback_accepts_exactly_one_face_and_aligns_it(monkeypatch):
    class Stub:
        def detect(self, _canvas):
            return 0, np.array([_detection_row()])

    monkeypatch.setattr(detector.cv2.FaceDetectorYN, "create", lambda *a, **k: Stub())
    frame = np.full((480, 320, 3), 134, dtype=np.uint8)
    found, reason = detector.detect_single_phone_face(frame, FaceConfig())
    assert reason is None
    assert found is not None
    assert found.aligned.shape == (112, 112, 3)
    assert found.crop.size > 0
    assert len(found.landmarks) == 5
    assert found.confidence >= .9


@pytest.mark.parametrize(
    ("face_count", "expected"),
    [
        (0, "No face detected in enrollment image"),
        (2, "Multiple faces detected in enrollment image"),
    ],
)
def test_phone_fallback_never_picks_one_from_ambiguous_faces(
    monkeypatch, face_count, expected,
):
    class Stub:
        def detect(self, _canvas):
            if face_count == 0:
                return 0, None
            return 0, np.stack([_detection_row()] * face_count)

    monkeypatch.setattr(detector.cv2.FaceDetectorYN, "create", lambda *a, **k: Stub())
    found, reason = detector.detect_single_phone_face(
        np.full((480, 320, 3), 134, dtype=np.uint8), FaceConfig(),
    )
    assert found is None
    assert reason == expected


def test_pose_enrollment_uses_face_fallback_only_for_zero_people(monkeypatch):
    calls = []

    def fallback(_frame, _face_config):
        calls.append(1)
        return "face-only", None

    monkeypatch.setattr(detector, "detect_single_phone_face", fallback)
    enrol = object.__new__(PoseEnrollmentDetector)
    enrol.person_confidence = 0.5
    enrol.face_config = FaceConfig()
    frame = np.zeros((480, 320, 3), np.uint8)
    empty = SimpleNamespace(confidences=np.array([0.2], dtype=np.float32))
    multiple = SimpleNamespace(confidences=np.array([0.9, 0.9], dtype=np.float32))
    actual = enrol.finish_prepared_detection_batch(
        [frame, frame], [frame, frame], [empty, multiple],
    )
    assert actual == [("face-only", None), (None, "Multiple people detected in enrollment image")]
    assert calls == [1]


def test_genuine_yunet_model_rejects_empty_frame():
    # Real ONNX inference, not just a mocked detection result.
    assert detector._MODEL.stat().st_size > 100_000
    face, reason = detector.detect_single_phone_face(
        np.zeros((480, 320, 3), dtype=np.uint8),
        FaceConfig(),
    )
    assert face is None
    assert reason == "No face detected in enrollment image"


def test_phone_alignment_maps_observed_eyes_nose_and_mouth_to_adaface(monkeypatch):
    from pipeline.recognition.pose_face_crop import ADAFACE_LANDMARKS

    source = ADAFACE_LANDMARKS * 1.6 + np.array([60, 35], np.float32)
    row = _detection_row()
    row[4:14] = source[[1, 0, 2, 4, 3]].reshape(-1)
    monkeypatch.setattr(detector.cv2.FaceDetectorYN, "create", lambda *a, **k: SimpleNamespace(detect=lambda _: (0, np.array([row]))))
    frame = np.zeros((320, 320, 3), np.uint8)
    for point in source:
        cv2.circle(frame, tuple(np.round(point).astype(int)), 4, (50, 100, 200), -1)
    face, reason = detector.detect_single_phone_face(frame, FaceConfig())
    assert reason is None and face is not None
    np.testing.assert_allclose(face.landmarks, source, atol=1e-5)
    for x, y in np.round(ADAFACE_LANDMARKS).astype(int):
        np.testing.assert_array_equal(face.aligned[y, x], [50, 100, 200])


def test_phone_detector_rejects_nonfinite_geometry(monkeypatch):
    row = _detection_row()
    row[4] = np.nan
    monkeypatch.setattr(detector.cv2.FaceDetectorYN, "create", lambda *a, **k: SimpleNamespace(detect=lambda _: (0, np.array([row]))))
    face, reason = detector.detect_single_phone_face(np.zeros((320, 320, 3), np.uint8), FaceConfig())
    assert face is None
    assert reason == "Enrollment face geometry invalid"
