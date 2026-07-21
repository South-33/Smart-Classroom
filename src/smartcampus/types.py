from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(slots=True)
class PersonTrack:
    track_id: int
    bbox: tuple[int, int, int, int]
    confidence: float
    class_id: int | None = None
    class_name: str | None = None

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
    pad_bbox: tuple[int, int, int, int] | None = None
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
class IdentityState:
    guest_label: str
    locked_label: str | None = None
    locked_score: float = 0.0
    tentative_label: str | None = None
    tentative_score: float | None = None
    decision_status: str = "unknown"
    decision_label: str | None = None
    decision_score: float | None = None
    decision_reason: str = "Waiting for face evidence"
    best_seen_label: str | None = None
    best_seen_score: float | None = None
    last_face_embedding: np.ndarray | None = None
    last_face_embedding_norm: float | None = None
    last_face_pose: FacePose | None = None
    last_face_bbox: tuple[int, int, int, int] | None = None
    last_face_track_bbox: tuple[int, int, int, int] | None = None
    last_face_confidence: float = 0.0
    last_face_blur_score: float = 0.0
    last_face_brightness_score: float = 0.0
    last_face_frame_index: int = -1
    last_match_label: str | None = None
    last_match_score: float | None = None
    last_second_match_label: str | None = None
    last_second_match_score: float | None = None
    last_match_margin: float | None = None
    last_match_status: str = "no_sample"
    last_face_rejection_reason: str | None = None
    known_scores: list[float] = field(default_factory=list)
    known_labels: list[str] = field(default_factory=list)
    strong_match_scores: dict[str, list[float]] = field(default_factory=dict)
    face_hits: int = 0
    face_checks: int = 0
    last_face_check_frame_index: int = -1
    last_face_check_sequence_index: int = -1
    last_liveness_status: str = "disabled"
    last_liveness_score: float | None = None
    last_liveness_variance: float | None = None
    last_face_quality_score: float | None = None
    last_face_quality_reasons: list[str] = field(default_factory=list)
    last_face_quality_metrics: dict[str, float | int | None] = field(default_factory=dict)
    guest_memory_label: str | None = None
    guest_memory_id: str | None = None
    guest_memory_score: float | None = None
    guest_memory_strength: float | None = None
    guest_memory_status: str = "disabled"
    guest_memory_reason: str | None = None
    guest_memory_needs: list[str] = field(default_factory=list)


@dataclass(slots=True)
class FaceSearchResult:
    observation: FaceObservation | None
    rejection_reason: str | None


@dataclass(slots=True)
class TrackSnapshot:
    track_id: int
    frame_index: int
    timestamp_ms: float
    bbox: tuple[int, int, int, int]
    confidence: float
    label: str
    is_known: bool
    candidate_label: str | None
    candidate_score: float | None
    second_candidate_label: str | None
    second_candidate_score: float | None
    candidate_margin: float | None
    decision_status: str
    decision_label: str | None
    decision_score: float | None
    decision_reason: str
    face_confidence: float
    face_blur_score: float
    face_brightness_score: float
    face_match_score: float | None
    face_match_status: str
    face_rejection_reason: str | None
    pose_bucket: str | None
    pose_verified: bool
    pose_yaw_deg: float | None
    pose_pitch_deg: float | None
    pose_roll_deg: float | None
    pose_face_size: int | None
    pose_reason: str | None
    face_hits: int
    face_checks: int
    face_checks_limit: int | None
    face_checks_exhausted: bool
    registerable: bool
    sample_state: str
    sample_age_frames: int | None = None
    face_bbox: tuple[int, int, int, int] | None = None
    metering_face_bbox: tuple[int, int, int, int] | None = None
    embedding_backend: str | None = None
    embedding: np.ndarray | None = None
    embedding_norm: float | None = None
    liveness_status: str = "disabled"
    liveness_score: float | None = None
    liveness_variance: float | None = None
    face_quality_score: float | None = None
    face_quality_reasons: list[str] = field(default_factory=list)
    face_quality_metrics: dict[str, float | int | None] = field(default_factory=dict)
    guest_memory_label: str | None = None
    guest_memory_id: str | None = None
    guest_memory_score: float | None = None
    guest_memory_strength: float | None = None
    guest_memory_status: str = "disabled"
    guest_memory_reason: str | None = None
    guest_memory_needs: list[str] = field(default_factory=list)


@dataclass(slots=True)
class DoorEvent:
    track_id: int
    label: str
    direction: str
    occupancy: int
    frame_index: int
    timestamp_ms: float
    confidence: float | None = None
