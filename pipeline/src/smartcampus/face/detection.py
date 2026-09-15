from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


# Canonical ArcFace/AdaFace five-point order used everywhere after the detector
# boundary. "Left" and "right" are image coordinates, not the subject's
# anatomy. This avoids the common YuNet/SCRFD naming trap where a subject's
# right eye appears on the image-left side.
FIVE_LANDMARK_ORDER = (
    "image_left_eye",
    "image_right_eye",
    "nose",
    "image_left_mouth",
    "image_right_mouth",
)


@dataclass(frozen=True, slots=True)
class FaceDetection:
    """Detector-only face geometry in source-image coordinates."""

    bbox: tuple[int, int, int, int]
    landmarks: np.ndarray
    score: float

    def __post_init__(self) -> None:
        points = np.asarray(self.landmarks, dtype=np.float32).reshape(-1, 2)
        if points.shape != (5, 2):
            raise ValueError("FaceDetection.landmarks must contain exactly five 2D points")
        copied = np.array(points, dtype=np.float32, copy=True)
        copied.setflags(write=False)
        object.__setattr__(self, "landmarks", copied)
        x1, y1, x2, y2 = (int(value) for value in self.bbox)
        if x2 <= x1 or y2 <= y1:
            raise ValueError("FaceDetection.bbox must have positive area")
        object.__setattr__(self, "bbox", (x1, y1, x2, y2))
        object.__setattr__(self, "score", float(self.score))


class FaceDetector(Protocol):
    """Small swappable detector boundary. No recognition or identity ownership."""

    def detect(self, frame: np.ndarray) -> list[FaceDetection]: ...
