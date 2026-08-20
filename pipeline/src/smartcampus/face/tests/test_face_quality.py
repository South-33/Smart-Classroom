from __future__ import annotations

import numpy as np

from smartcampus.config import FaceQualityConfig
from smartcampus.face.face_quality import FaceQualityGate


def _crop(size: int = 96, *, dark: bool = False) -> np.ndarray:
    rng = np.random.default_rng(313 + size + int(dark))
    low, high = (8, 55) if dark else (55, 205)
    gray = rng.integers(low, high, size=(size, size), dtype=np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)


def _landmarks(offset_x: int = 40, offset_y: int = 35) -> np.ndarray:
    return np.asarray(
        [
            (offset_x + 18, offset_y + 20),
            (offset_x + 58, offset_y + 20),
            (offset_x + 38, offset_y + 42),
            (offset_x + 24, offset_y + 68),
            (offset_x + 54, offset_y + 68),
        ],
        dtype=np.float32,
    )


def test_face_quality_allows_dark_but_detailed_crop() -> None:
    gate = FaceQualityGate(FaceQualityConfig())
    frame = np.full((180, 180, 3), 20, dtype=np.uint8)
    face_crop = _crop(dark=True)

    result = gate.evaluate(
        frame=frame,
        face_bbox=(40, 35, 136, 131),
        face_crop=face_crop,
        landmarks=_landmarks(),
    )

    assert result.usable_for_face_id is True
    assert "too_dark_flat" not in result.reasons
    assert result.metrics["mean_luma"] < 35


def test_face_quality_rejects_dark_flat_crop() -> None:
    gate = FaceQualityGate(FaceQualityConfig())
    frame = np.zeros((180, 180, 3), dtype=np.uint8)
    face_crop = np.full((96, 96, 3), 10, dtype=np.uint8)

    result = gate.evaluate(
        frame=frame,
        face_bbox=(40, 35, 136, 131),
        face_crop=face_crop,
        landmarks=_landmarks(),
    )

    assert result.usable_for_face_id is False
    assert "too_dark_flat" in result.reasons


def test_face_quality_rejects_profile_geometry() -> None:
    gate = FaceQualityGate(FaceQualityConfig())
    frame = np.full((180, 180, 3), 127, dtype=np.uint8)
    landmarks = _landmarks()
    landmarks[2, 0] = landmarks[1, 0] + 30

    result = gate.evaluate(
        frame=frame,
        face_bbox=(40, 35, 136, 131),
        face_crop=_crop(),
        landmarks=landmarks,
    )

    assert result.usable_for_face_id is False
    assert "profile_or_cheek" in result.reasons


def test_face_quality_rejects_tiny_face() -> None:
    gate = FaceQualityGate(FaceQualityConfig())
    frame = np.full((180, 180, 3), 127, dtype=np.uint8)

    result = gate.evaluate(
        frame=frame,
        face_bbox=(40, 35, 70, 65),
        face_crop=_crop(48),
        landmarks=_landmarks(40, 35),
    )

    assert result.usable_for_face_id is False
    assert "face_too_small" in result.reasons


def test_pose_validated_geometry_is_not_rejected_twice() -> None:
    gate = FaceQualityGate(FaceQualityConfig())
    frame = np.full((180, 180, 3), 127, dtype=np.uint8)

    result = gate.evaluate(
        frame=frame,
        face_bbox=(40, 35, 70, 65),
        face_crop=_crop(48),
        landmarks=_landmarks(40, 35),
        geometry_already_validated=True,
    )

    assert result.usable_for_face_id is True
    assert "face_too_small" not in result.reasons
    assert "eyes_too_close" not in result.reasons


def test_pose_validated_geometry_still_rejects_catastrophic_image_quality() -> None:
    gate = FaceQualityGate(FaceQualityConfig())
    frame = np.zeros((180, 180, 3), dtype=np.uint8)

    result = gate.evaluate(
        frame=frame,
        face_bbox=(40, 35, 136, 131),
        face_crop=np.full((96, 96, 3), 10, dtype=np.uint8),
        landmarks=_landmarks(),
        geometry_already_validated=True,
    )

    assert result.usable_for_face_id is False
    assert "too_dark_flat" in result.reasons
