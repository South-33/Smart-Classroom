from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pipeline.production.pose.body_pose import PoseKeypoints


@dataclass(slots=True)
class PersonTrack:
    track_id: int
    bbox: tuple[int, int, int, int]
    confidence: float
    class_id: int | None = None
    class_name: str | None = None
    pose_keypoints: PoseKeypoints | None = None
    pose_direction: str | None = None
    association_stage: str | None = None
    association_cost: float | None = None
    association_margin: float | None = None
    association_reciprocal: bool | None = None

    @property
    def centroid(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def track_association_is_ambiguous(
    track: PersonTrack,
    *,
    minimum_margin: float,
) -> bool:
    """Return whether tracker continuity is unsafe to carry across this update.

    A new track has no previous physical identity to preserve, and trackers
    without optional association diagnostics make no ambiguity claim here.
    """

    if track.association_stage in {None, "new"}:
        return False
    if track.association_reciprocal is False:
        return True
    margin = track.association_margin
    return bool(margin is not None and margin <= float(minimum_margin))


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
