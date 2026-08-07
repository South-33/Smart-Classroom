from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .body_pose import PoseKeypoints


@dataclass(slots=True)
class PersonTrack:
    track_id: int
    bbox: tuple[int, int, int, int]
    confidence: float
    class_id: int | None = None
    class_name: str | None = None
    pose_keypoints: PoseKeypoints | None = None
    pose_direction: str | None = None

    @property
    def centroid(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


@dataclass(slots=True)
class SceneDetection:
    bbox: tuple[int, int, int, int]
    confidence: float
    class_id: int | None = None
    class_name: str | None = None
    track_id: int | None = None


@dataclass(slots=True)
class FacePose:
    yaw_deg: float | None
    pitch_deg: float | None
    roll_deg: float | None
    face_size: int
    bucket: str
    verified: bool
    reason: str


@dataclass(slots=True)
class FaceObservation:
    embedding: np.ndarray
    confidence: float
    bbox: tuple[int, int, int, int]
    blur_score: float
    brightness_score: float
    crop: np.ndarray
    pose: FacePose | None = None
    landmarks: np.ndarray | None = None
    embedding_norm: float | None = None


@dataclass(slots=True)
class MatchResult:
    best_label: str | None
    best_score: float | None
    second_label: str | None
    second_score: float | None
    score_margin: float | None
    accepted_label: str | None
    is_known: bool
    status: str


@dataclass(slots=True)
class FaceSearchResult:
    observation: FaceObservation | None
    rejection_reason: str | None
