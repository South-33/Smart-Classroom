from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np

from ..config import AntiSpoofPolicy, AppConfig
from ..face.anti_spoof import AntiSpoofResult, expanded_face_crop
from ..face.face_quality import FaceQualityGate
from ..face.identity import EnrollmentStore
from ..person.body_pose import PoseKeypoints
from ..types import FaceObservation, PersonTrack, track_association_is_ambiguous
from ..utils import clamp_box
from .appearance_identity import AppearanceIdentityRecovery


@dataclass(slots=True)
class IdentityEvidence:
    unknown_label: str
    locked_label: str | None = None
    locked_score: float | None = None
    decision_status: str = "unknown"
    decision_label: str | None = None
    decision_score: float | None = None
    decision_reason: str = "Waiting for face evidence"
    scores_by_label: dict[str, list[float]] = field(default_factory=dict)
    face_checks: int = 0
    last_check_sequence: int = -1
    last_face_frame_index: int = -1
    last_face_bbox: tuple[int, int, int, int] | None = None
    last_face_track_bbox: tuple[int, int, int, int] | None = None
    last_face_confidence: float = 0.0
    last_face_blur: float = 0.0
    last_face_brightness: float = 0.0
    last_face_quality: float | None = None
    last_face_quality_metrics: dict[str, float | int | None] = field(default_factory=dict)
    last_face_rejection: str | None = None
    last_match_label: str | None = None
    last_match_score: float | None = None
    last_second_label: str | None = None
    last_second_score: float | None = None
    last_match_margin: float | None = None
    last_match_frame_index: int | None = None
    pad_status: str = "untested"
    pad_checks: int = 0
    pad_last_live_score: float | None = None
    pad_last_spoof_score: float | None = None
    pad_last_timestamp_ms: float | None = None
    pad_spoof_hits: int = 0
    pad_device_overlap: float = 0.0
    pad_device_class: str | None = None
    # Pose-first hybrid can defer an expensive SCRFD recovery to the next
    # normal recognition opportunity when the pose crop looked visually usable
    # but AdaFace itself could not produce a strong identity match.
    force_scrfd_next_check: bool = False
    association_ambiguous: bool = False


@dataclass(slots=True)
class HardIdentityLineage:
    """Face-verified identity whose current tracker localization is optional."""

    label: str
    score: float | None
    current_track_id: int | None


@dataclass(frozen=True, slots=True)
class RecognitionSnapshot:
    track_id: int
    frame_index: int
    timestamp_ms: float
    bbox: tuple[int, int, int, int]
    confidence: float
    label: str
    is_known: bool
    decision_status: str
    decision_label: str | None
    decision_score: float | None
    decision_reason: str
    candidate_label: str | None
    candidate_score: float | None
    second_candidate_label: str | None
    second_candidate_score: float | None
    candidate_margin: float | None
    face_bbox: tuple[int, int, int, int] | None
    metering_face_bbox: tuple[int, int, int, int] | None
    face_confidence: float
    face_blur_score: float
    face_brightness_score: float
    face_quality_score: float | None
    face_rejection_reason: str | None
    face_checks: int
    pad_status: str
    pad_checks: int
    pad_live_score: float | None
    pad_spoof_score: float | None
    pad_device_overlap: float
    pad_device_class: str | None
    pose_keypoints: PoseKeypoints | None
    pose_direction: str | None
    face_age_frames: int | None = None
    face_quality_metrics: dict[str, float | int | None] = field(default_factory=dict)
    match_frame_index: int | None = None
    appearance_identity_label: str | None = None
    appearance_identity_status: str | None = None
    appearance_identity_confidence: float | None = None
    appearance_identity_source_track_id: int | None = None
    appearance_recovery_source_track_ids: tuple[int, ...] = ()
    association_stage: str | None = None
    association_cost: float | None = None
    association_margin: float | None = None
    association_reciprocal: bool | None = None
    association_ambiguous: bool = False

    def payload(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "frame_index": self.frame_index,
            "timestamp_ms": self.timestamp_ms,
            "bbox": list(self.bbox),
            "confidence": self.confidence,
            "label": self.label,
            "is_known": self.is_known,
            "decision_status": self.decision_status,
            "decision_label": self.decision_label,
            "decision_score": self.decision_score,
            "decision_reason": self.decision_reason,
            "candidate_label": self.candidate_label,
            "candidate_score": self.candidate_score,
            "second_candidate_label": self.second_candidate_label,
            "second_candidate_score": self.second_candidate_score,
            "candidate_margin": self.candidate_margin,
            "match_frame_index": self.match_frame_index,
            "face_bbox": None if self.face_bbox is None else list(self.face_bbox),
            "metering_face_bbox": (
                None if self.metering_face_bbox is None else list(self.metering_face_bbox)
            ),
            "face_confidence": self.face_confidence,
            "face_blur_score": self.face_blur_score,
            "face_brightness_score": self.face_brightness_score,
            "face_quality_score": self.face_quality_score,
            "face_quality_metrics": dict(self.face_quality_metrics),
            "face_rejection_reason": self.face_rejection_reason,
            "face_checks": self.face_checks,
            "pad_status": self.pad_status,
            "pad_checks": self.pad_checks,
            "pad_live_score": self.pad_live_score,
            "pad_spoof_score": self.pad_spoof_score,
            "pad_device_overlap": self.pad_device_overlap,
            "pad_device_class": self.pad_device_class,
            "pose_keypoints": self.pose_keypoints,
            "pose_direction": self.pose_direction,
            "face_age_frames": self.face_age_frames,
            "appearance_identity": (
                None
                if self.appearance_identity_label is None
                else {
                    "label": self.appearance_identity_label,
                    "status": self.appearance_identity_status,
                    "confidence": self.appearance_identity_confidence,
                    "source_track_id": self.appearance_identity_source_track_id,
                }
            ),
            "appearance_recovery_candidate": (
                None
                if not self.appearance_recovery_source_track_ids
                else {
                    "source_track_ids": list(self.appearance_recovery_source_track_ids),
                }
            ),
            "track_association": {
                "stage": self.association_stage,
                "cost": self.association_cost,
                "margin": self.association_margin,
                "reciprocal": self.association_reciprocal,
                "ambiguous": self.association_ambiguous,
            },
        }


@dataclass(slots=True)
class FaceCandidate:
    track: PersonTrack
    evidence: IdentityEvidence
    detection: Any
    selected_path: str = "scrfd"
    frame_index: int | None = None
    timestamp_ms: float | None = None


@dataclass(slots=True)
class PendingFace:
    track: PersonTrack
    evidence: IdentityEvidence
    opportunity: Any | None
    detection: Any | None
    face_bbox: tuple[int, int, int, int]
    score: float
    selected_path: str
    frame_index: int
    timestamp_ms: float
    anti_spoof_crop: np.ndarray | None = None
    anti_spoof_priority: float = 0.0


@dataclass(slots=True)
class FaceSearchRequest:
    """Small copied face-search scene that can survive the camera-ring lease.

    Detector work is deliberately deferred from the mandatory A+B batch. The
    request owns only the crop needed by the face detector; it never keeps a
    full camera frame alive.
    """

    track: PersonTrack
    evidence: IdentityEvidence
    crop: np.ndarray
    offset: tuple[int, int]
    frame_shape: tuple[int, int, int]
    frame_index: int
    timestamp_ms: float
    auxiliary_detections: tuple[Any, ...] = ()
    score: float = 0.0
    selected_path: str = "scrfd"


@dataclass(slots=True)
class AntiSpoofCandidate:
    track: PersonTrack
    evidence: IdentityEvidence
    pending: PendingFace
    crop: np.ndarray


@dataclass(slots=True)
class PreparedRecognition:
    frame_index: int
    timestamp_ms: float
    tracks: list[PersonTrack]
    labels: dict[int, str]
    candidates: list[FaceCandidate]
    started_at: float
    scrfd_ms: float
    quality_ms: float
    face_path_metrics: dict[str, float] = field(default_factory=dict)
    match_ms: float = 0.0
    face_attempts: int = 0


def _area(box: tuple[int, int, int, int]) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _intersection_over_smaller(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = _area((x1, y1, x2, y2))
    smaller = min(_area(first), _area(second))
    return 0.0 if smaller <= 0 else intersection / smaller


def _project_face(
    face: tuple[int, int, int, int] | None,
    source_person: tuple[int, int, int, int] | None,
    current_person: tuple[int, int, int, int],
) -> tuple[int, int, int, int] | None:
    if face is None or source_person is None:
        return None
    sx1, sy1, sx2, sy2 = source_person
    cx1, cy1, cx2, cy2 = current_person
    source_width = sx2 - sx1
    source_height = sy2 - sy1
    current_width = cx2 - cx1
    current_height = cy2 - cy1
    if min(source_width, source_height, current_width, current_height) <= 0:
        return None
    fx1, fy1, fx2, fy2 = face
    projected = (
        round(cx1 + ((fx1 - sx1) / source_width) * current_width),
        round(cy1 + ((fy1 - sy1) / source_height) * current_height),
        round(cx1 + ((fx2 - sx1) / source_width) * current_width),
        round(cy1 + ((fy2 - sy1) / source_height) * current_height),
    )
    px1, py1, px2, py2 = projected
    result = (
        max(cx1, min(cx2, px1)),
        max(cy1, min(cy2, py1)),
        max(cx1, min(cx2, px2)),
        max(cy1, min(cy2, py2)),
    )
    return result if result[2] > result[0] and result[3] > result[1] else None


MAX_PENDING_FACES_PER_STREAM = 8
DUPLICATE_MIN_AREA_RATIO = 0.55
# Overlap is only a crop-contamination warning now. It can suppress face/body
# sampling, but it never decides whether an existing hard identity is safe.
BODY_CROP_OVERLAP_RATIO = 0.15


class RecognitionPipeline:
    """Per-stream face recognition policy with shared model ownership."""

    def __init__(
        self,
        config: AppConfig,
        enrollment_store: EnrollmentStore,
        face_embedder: Any,
        anti_spoof_policy: AntiSpoofPolicy | None = None,
        *,
        defer_face_search: bool = False,
        face_acquisition_enabled: bool = True,
    ) -> None:
        self.config = config
        self.enrollment_store = enrollment_store
        self.face_embedder = face_embedder
        self.defer_face_search = bool(defer_face_search)
        self.face_acquisition_enabled = bool(face_acquisition_enabled)
        self.anti_spoof_policy = anti_spoof_policy or AntiSpoofPolicy()
        self.quality_gate = FaceQualityGate(config.face_quality)
        self.states: dict[int, IdentityEvidence] = {}
        self.hard_identities: dict[str, HardIdentityLineage] = {}
        self.last_boxes: dict[int, tuple[int, int, int, int]] = {}
        self._retired: list[tuple[int, tuple[int, int, int, int], IdentityEvidence]] = []
        self._sequence = -1
        self._next_unknown = 1
        self._matcher = enrollment_store.snapshot()
        self._store_revision = self._matcher.revision
        self._last_attempted_track_id: int | None = None
        self._last_pad_track_id: int | None = None
        self._last_face_search_track_id: int | None = None
        self._pending_face_searches: dict[int, FaceSearchRequest] = {}
        self._pending_faces: dict[int, PendingFace] = {}
        self._approved_faces: dict[int, PendingFace] = {}
        # Once an empty frame has retired any previous track state, later empty
        # frames do not need to repeatedly walk the full recognition policy.
        # The next real track (or enrollment revision) automatically leaves
        # this fast path.
        self._idle_clean = True
        self.appearance_identity = AppearanceIdentityRecovery(
            enabled=config.face.appearance_soft_recovery_enabled
        )

    def _new_state(self) -> IdentityEvidence:
        state = IdentityEvidence(unknown_label=f"Unknown-{self._next_unknown}")
        self._next_unknown += 1
        return state

    def _state_for(self, track: PersonTrack) -> IdentityEvidence:
        state = self.states.get(track.track_id)
        if state is not None:
            return state
        # A new tracker ID is a new identity claim. Reusing accepted face state
        # by spatial proximity can put the previous person's name on whoever
        # appears after an occlusion or detector dropout.
        state = self._new_state()
        self.states[track.track_id] = state
        return state

    def hard_identity(self, label: str) -> HardIdentityLineage | None:
        return self.hard_identities.get(label)

    def needs_face_acquisition(self, track_id: int) -> bool:
        """Whether fresh detector geometry would be useful for this track now."""

        state = self.states.get(track_id)
        if state is None or state.association_ambiguous:
            return False
        shadow_pad_needs_sample = bool(
            self.anti_spoof_policy.enabled
            and self.anti_spoof_policy.mode == "shadow"
            and state.pad_status not in {"live", "spoof"}
        )
        return shadow_pad_needs_sample or self._should_check(state)

    def _localize_hard_identity(
        self,
        *,
        label: str,
        track_id: int,
        score: float | None,
    ) -> bool:
        lineage = self.hard_identities.get(label)
        if lineage is not None and lineage.current_track_id not in {None, track_id}:
            return False
        if lineage is None:
            lineage = HardIdentityLineage(
                label=label,
                score=score,
                current_track_id=track_id,
            )
            self.hard_identities[label] = lineage
        else:
            lineage.current_track_id = track_id
            if score is not None:
                lineage.score = score
        return True

    def _unlocalize_hard_identity(
        self,
        *,
        label: str,
        track_id: int,
        score: float | None,
    ) -> None:
        lineage = self.hard_identities.get(label)
        if lineage is None:
            self.hard_identities[label] = HardIdentityLineage(
                label=label,
                score=score,
                current_track_id=None,
            )
            return
        if lineage.current_track_id in {None, track_id}:
            lineage.current_track_id = None
            if score is not None:
                lineage.score = score

    @classmethod
    def _duplicate_person_boxes(
        cls,
        first: tuple[int, int, int, int],
        second: tuple[int, int, int, int],
    ) -> bool:
        if _intersection_over_smaller(first, second) < 0.78:
            return False
        first_area = _area(first)
        second_area = _area(second)
        larger = max(first_area, second_area)
        if larger <= 0:
            return False
        # A distant person can sit almost entirely inside a foreground person's
        # box. Only suppress boxes that are also similar in scale.
        return min(first_area, second_area) / larger >= DUPLICATE_MIN_AREA_RATIO

    def _overlapping_track_ids(
        self,
        tracks: list[PersonTrack],
    ) -> set[int]:
        overlapping: set[int] = set()
        for index, first in enumerate(tracks):
            for second in tracks[index + 1 :]:
                if (
                    _intersection_over_smaller(first.bbox, second.bbox)
                    < BODY_CROP_OVERLAP_RATIO
                ):
                    continue
                overlapping.add(first.track_id)
                overlapping.add(second.track_id)
        return overlapping

    def _association_is_ambiguous(self, track: PersonTrack) -> bool:
        return track_association_is_ambiguous(
            track,
            minimum_margin=self.config.face.identity_association_min_margin,
        )

    def _withhold_ambiguous_identity(self, track_id: int) -> IdentityEvidence:
        state = self.states[track_id]
        if not state.association_ambiguous:
            if state.locked_label is not None:
                self._unlocalize_hard_identity(
                    label=state.locked_label,
                    track_id=track_id,
                    score=state.locked_score,
                )
            state = IdentityEvidence(
                unknown_label=state.unknown_label,
                decision_reason="Identity withheld after ambiguous tracker association",
                association_ambiguous=True,
            )
            self.states[track_id] = state
        self._pending_faces.pop(track_id, None)
        self._approved_faces.pop(track_id, None)
        self._pending_face_searches.pop(track_id, None)
        return state

    def _sync_store_revision(self) -> None:
        if self.enrollment_store.revision == self._store_revision:
            return
        self.states = {
            track_id: IdentityEvidence(unknown_label=state.unknown_label)
            for track_id, state in self.states.items()
        }
        self._retired.clear()
        self.hard_identities.clear()
        self._pending_face_searches.clear()
        self._pending_faces.clear()
        self._approved_faces.clear()
        self.appearance_identity.clear()
        self._matcher = self.enrollment_store.snapshot()
        self._store_revision = self._matcher.revision

    def _retire_missing_tracks(
        self,
        tracks: list[PersonTrack],
        *,
        timestamp_ms: float,
    ) -> None:
        active_ids = {track.track_id for track in tracks}
        for track_id in set(self.states) - active_ids:
            state = self.states.pop(track_id)
            old_box = self.last_boxes.pop(track_id, None)
            if state.locked_label is not None:
                self._unlocalize_hard_identity(
                    label=state.locked_label,
                    track_id=track_id,
                    score=state.locked_score,
                )
            self.appearance_identity.retire_verified(
                track_id=track_id,
                label=state.locked_label,
                bbox=old_box,
                timestamp_ms=timestamp_ms,
            )
            if old_box is not None:
                self._retired.append((self._sequence, old_box, state))
        self._retired = [
            item for item in self._retired
            if self._sequence - item[0] <= 15
        ][-32:]

    def _suppress_duplicates(self, tracks: list[PersonTrack]) -> list[PersonTrack]:
        kept: list[PersonTrack] = []
        ranked = sorted(
            tracks,
            key=lambda track: (
                int(
                    track.track_id in self.states
                    and self.states[track.track_id].locked_label is not None
                ),
                track.confidence,
                _area(track.bbox),
            ),
            reverse=True,
        )
        for track in ranked:
            if any(
                self._duplicate_person_boxes(track.bbox, other.bbox)
                for other in kept
            ):
                continue
            kept.append(track)
        kept_ids = {track.track_id for track in kept}
        return [track for track in tracks if track.track_id in kept_ids]

    def _should_check(self, state: IdentityEvidence) -> bool:
        if state.locked_label is None:
            return True
        interval = max(1, int(self.config.face.locked_face_recheck_interval))
        return (
            state.last_check_sequence < 0
            or self._sequence - state.last_check_sequence >= interval
        )

    def _detect_face(
        self,
        frame: np.ndarray,
        track: PersonTrack,
    ) -> tuple[Any | None, tuple[int, int], str | None]:
        track_detector = getattr(self.face_embedder, "detect_best_for_track", None)
        if track_detector is not None:
            return track_detector(frame, track)
        frame_height, frame_width = frame.shape[:2]
        x1, y1, x2, y2 = clamp_box(track.bbox, frame_width, frame_height)
        head_height = max(
            self.config.face.min_face_size,
            min(y2 - y1, round((y2 - y1) * 0.72)),
        )
        crop = frame[y1 : y1 + head_height, x1:x2]
        if (
            crop.size == 0
            or crop.shape[0] < self.config.face.min_face_size
            or crop.shape[1] < self.config.face.min_face_size
        ):
            return None, (x1, y1), "Track crop unavailable"
        detection, rejection = self.face_embedder.detect_best(crop)
        return detection, (x1, y1), rejection

    def _queue_face_search(
        self,
        frame: np.ndarray,
        track: PersonTrack,
        state: IdentityEvidence,
        *,
        frame_index: int,
        timestamp_ms: float,
        auxiliary_detections: Any,
    ) -> bool:
        """Copy one bounded upper-person ROI for later SCRFD work."""
        frame_height, frame_width = frame.shape[:2]
        x1, y1, x2, y2 = clamp_box(track.bbox, frame_width, frame_height)
        head_height = max(
            self.config.face.min_face_size,
            min(y2 - y1, round((y2 - y1) * 0.72)),
        )
        crop = frame[y1 : y1 + head_height, x1:x2]
        if (
            crop.size == 0
            or crop.shape[0] < self.config.face.min_face_size
            or crop.shape[1] < self.config.face.min_face_size
        ):
            state.last_face_rejection = "Track crop unavailable"
            return False
        request = FaceSearchRequest(
            track=track,
            evidence=state,
            crop=crop.copy(),
            offset=(x1, y1),
            frame_shape=tuple(int(value) for value in frame.shape),
            frame_index=int(frame_index),
            timestamp_ms=float(timestamp_ms),
                auxiliary_detections=tuple(auxiliary_detections or ()),
                score=float(track.confidence) * float(max(1, crop.shape[0] * crop.shape[1])),
                selected_path="scrfd",
            )
        self._pending_face_searches[track.track_id] = request
        state.last_check_sequence = self._sequence
        state.last_face_rejection = None
        return True

    def prepare(
        self,
        frame: np.ndarray,
        tracks: list[PersonTrack],
        *,
        frame_index: int,
        timestamp_ms: float,
        face_attempt_budget: int | None = None,
        auxiliary_detections: Any = (),
    ) -> PreparedRecognition:
        started_at = time.perf_counter()
        self._sequence += 1
        try:
            has_auxiliary = len(auxiliary_detections) > 0
        except (TypeError, AttributeError):
            has_auxiliary = auxiliary_detections is not None
        if (
            not tracks
            and not has_auxiliary
            and self._idle_clean
            and self.enrollment_store.revision == self._store_revision
        ):
            return PreparedRecognition(
                frame_index=frame_index,
                timestamp_ms=timestamp_ms,
                tracks=[],
                labels={},
                candidates=[],
                started_at=started_at,
                scrfd_ms=0.0,
                quality_ms=0.0,
                face_path_metrics={},
                face_attempts=0,
            )

        self._sync_store_revision()
        tracks = self._suppress_duplicates(tracks)
        self._retire_missing_tracks(tracks, timestamp_ms=timestamp_ms)
        self.appearance_identity.note_active_tracks(
            {track.track_id for track in tracks},
            timestamp_ms=timestamp_ms,
        )
        self._idle_clean = bool(
            not tracks
            and not has_auxiliary
            and not self.states
            and not self._pending_face_searches
            and not self._pending_faces
            and not self._approved_faces
        )
        labels: dict[int, str] = {}
        candidates: list[FaceCandidate] = []
        scrfd_ms = 0.0
        quality_ms = 0.0
        face_path_metrics = {
            "pose_face_ms": 0.0,
            "scrfd_fallback_ms": 0.0,
            "pose_candidates": 0.0,
            "scrfd_fallbacks": 0.0,
            "scrfd_fallback_recovered": 0.0,
            "anti_spoof_prepare_ms": 0.0,
        }

        def record_face_path_call(*, include_pose: bool = True) -> None:
            selected_path = str(
                getattr(self.face_embedder, "last_selected_path", "scrfd")
            )
            if selected_path == "pose":
                face_path_metrics["pose_candidates"] += 1.0
            if include_pose:
                face_path_metrics["pose_face_ms"] += float(
                    getattr(self.face_embedder, "last_pose_detection_ms", 0.0)
                )
            face_path_metrics["scrfd_fallback_ms"] += float(
                getattr(self.face_embedder, "last_scrfd_fallback_ms", 0.0)
            )
            if bool(getattr(self.face_embedder, "last_fallback_invoked", False)):
                face_path_metrics["scrfd_fallbacks"] += 1.0

        def evaluate_quality(
            detection: Any,
            offset: tuple[int, int],
        ) -> tuple[Any, tuple[int, int, int, int]]:
            nonlocal quality_ms
            ox, oy = offset
            face_bbox = tuple(
                int(value)
                for value in (
                    ox + detection.bbox[0],
                    oy + detection.bbox[1],
                    ox + detection.bbox[2],
                    oy + detection.bbox[3],
                )
            )
            landmarks = np.asarray(detection.landmarks, dtype=np.float32) + np.float32(
                [ox, oy]
            )
            quality_started = time.perf_counter()
            selected_path = str(
                getattr(self.face_embedder, "last_selected_path", "scrfd")
            )
            quality = self.quality_gate.evaluate(
                frame=frame,
                face_bbox=face_bbox,
                face_crop=detection.crop,
                landmarks=landmarks,
                geometry_already_validated=selected_path == "pose",
            )
            quality_ms += (time.perf_counter() - quality_started) * 1000.0
            return quality, face_bbox

        for track in tracks:
            self._state_for(track)

        overlapping_track_ids = self._overlapping_track_ids(tracks)
        ambiguous_track_ids = {
            track.track_id for track in tracks if self._association_is_ambiguous(track)
        }

        # If SFSORT says the physical association became unsafe, the hard name
        # on that tracker ID is no longer trustworthy. Preserve only the last
        # clean face-verified body signature, then remove the hard identity.
        # A later face can restore hard/green; body appearance can only restore
        # provisional/orange.
        for track in tracks:
            if track.track_id not in ambiguous_track_ids:
                continue
            state = self.states[track.track_id]
            if not state.association_ambiguous and state.locked_label is not None:
                self.appearance_identity.retire_verified(
                    track_id=track.track_id,
                    label=state.locked_label,
                    bbox=self.last_boxes.get(track.track_id, track.bbox),
                    timestamp_ms=timestamp_ms,
                )
            self._withhold_ambiguous_identity(track.track_id)

        active_verified_labels = {
            state.locked_label
            for state in self.states.values()
            if state.locked_label is not None
        }
        appearance_refresh_tracks: list[PersonTrack] = []
        for track in tracks:
            state = self.states[track.track_id]
            if track.track_id not in ambiguous_track_ids and state.association_ambiguous:
                state.association_ambiguous = False
                state.decision_reason = "Waiting for fresh face evidence after tracker ambiguity"
                state.last_check_sequence = -1
            if (
                state.locked_label is None
                and track.track_id not in ambiguous_track_ids
                and track.track_id not in overlapping_track_ids
            ):
                self.appearance_identity.recover(
                    track,
                    frame,
                    timestamp_ms=timestamp_ms,
                    blocked_labels={
                        label for label in active_verified_labels if label is not None
                    },
                )
            elif state.locked_label is not None:
                # A verified track never needs a soft label. Keep its last
                # clean appearance signature, though, when it is currently
                # overlapping another person so an occlusion-induced tracker
                # break can still use the pre-overlap pixels as the source.
                self.appearance_identity.clear_link(track.track_id)
            if (
                state.locked_label is not None
                and track.track_id not in overlapping_track_ids
                and track.track_id not in ambiguous_track_ids
            ):
                appearance_refresh_tracks.append(track)
            self.last_boxes[track.track_id] = track.bbox
            labels[track.track_id] = state.locked_label or state.unknown_label

        # Cap body-signature work to two verified tracks per camera frame. The
        # start index rotates, so 30 people are refreshed in 15 frames instead
        # of adding 30 image operations to every frame. Each track also has a
        # short time throttle inside AppearanceIdentityRecovery.
        if appearance_refresh_tracks:
            refresh_count = min(2, len(appearance_refresh_tracks))
            start_index = (self._sequence * refresh_count) % len(appearance_refresh_tracks)
            for offset in range(refresh_count):
                track = appearance_refresh_tracks[
                    (start_index + offset) % len(appearance_refresh_tracks)
                ]
                self.appearance_identity.remember_verified(
                    track,
                    frame,
                    timestamp_ms=timestamp_ms,
                )

        if not self.face_acquisition_enabled:
            return PreparedRecognition(
                frame_index=frame_index,
                timestamp_ms=timestamp_ms,
                tracks=tracks,
                labels=labels,
                candidates=[],
                started_at=started_at,
                scrfd_ms=0.0,
                quality_ms=0.0,
                face_path_metrics=face_path_metrics,
                face_attempts=0,
            )

        harvest_for_track = getattr(self.face_embedder, "harvest_for_track", None)
        if getattr(self.face_embedder, "mode", None) == "pose" and harvest_for_track is not None:
            for track in tracks:
                state = self.states[track.track_id]
                shadow_pad_needs_sample = bool(
                    self.anti_spoof_policy.enabled
                    and self.anti_spoof_policy.mode == "shadow"
                    and state.pad_status not in {"live", "spoof"}
                )
                if (
                    state.association_ambiguous
                    or (
                        state.locked_label is not None
                        and track.track_id in overlapping_track_ids
                        and not shadow_pad_needs_sample
                    )
                    or (
                        state.locked_label is not None
                        and not self._should_check(state)
                        and not shadow_pad_needs_sample
                    )
                    or track.pose_keypoints is None
                ):
                    continue
                harvest_started = time.perf_counter()
                opportunity, rejection = harvest_for_track(frame, track)
                elapsed_ms = (time.perf_counter() - harvest_started) * 1000.0
                scrfd_ms += elapsed_ms
                face_path_metrics["pose_face_ms"] += elapsed_ms
                if opportunity is None:
                    if track.track_id not in self._pending_faces:
                        state.last_face_rejection = rejection
                    continue
                face_path_metrics["pose_candidates"] += 1.0
                anti_spoof_crop = None
                anti_spoof_priority = 0.0
                if self.anti_spoof_policy.enabled:
                    for auxiliary in auxiliary_detections or ():
                        auxiliary_bbox = getattr(auxiliary, "bbox", None)
                        if auxiliary_bbox is None:
                            continue
                        overlap = _intersection_over_smaller(
                            opportunity.bbox,
                            tuple(int(value) for value in auxiliary_bbox),
                        )
                        if overlap <= anti_spoof_priority:
                            continue
                        anti_spoof_priority = overlap
                        if overlap > state.pad_device_overlap:
                            state.pad_device_overlap = overlap
                            state.pad_device_class = str(
                                getattr(auxiliary, "class_name", "display")
                            )
                    pad_needs_sample = state.pad_status not in {"live", "spoof"}
                    existing_pad = self._pending_faces.get(track.track_id)
                    should_prepare_pad = bool(
                        pad_needs_sample
                        and (
                            existing_pad is None
                            or state.pad_status == "suspicious"
                            or opportunity.score > existing_pad.score
                            or anti_spoof_priority > existing_pad.anti_spoof_priority
                        )
                    )
                    if pad_needs_sample and not should_prepare_pad:
                        continue
                    if should_prepare_pad:
                        pad_prepare_started = time.perf_counter()
                        anti_spoof_crop = expanded_face_crop(
                            frame,
                            opportunity.bbox,
                            scale=self.anti_spoof_policy.crop_scale,
                            output_size=self.anti_spoof_policy.input_size,
                        )
                        face_path_metrics["anti_spoof_prepare_ms"] += (
                            time.perf_counter() - pad_prepare_started
                        ) * 1000.0
                self._store_pending_face(
                    track.track_id,
                    PendingFace(
                        track=track,
                        evidence=state,
                        opportunity=opportunity,
                        detection=None,
                        face_bbox=opportunity.bbox,
                        score=float(opportunity.score),
                        selected_path="pose",
                        frame_index=frame_index,
                        timestamp_ms=timestamp_ms,
                        anti_spoof_crop=anti_spoof_crop,
                        anti_spoof_priority=anti_spoof_priority,
                    ),
                )
            return PreparedRecognition(
                frame_index=frame_index,
                timestamp_ms=timestamp_ms,
                tracks=tracks,
                labels=labels,
                candidates=[],
                started_at=started_at,
                scrfd_ms=scrfd_ms,
                quality_ms=0.0,
                face_path_metrics=face_path_metrics,
                face_attempts=0,
            )

        if self.defer_face_search:
            ordered_tracks = list(tracks)
            if self._last_face_search_track_id is not None:
                for index, track in enumerate(ordered_tracks):
                    if track.track_id == self._last_face_search_track_id:
                        ordered_tracks = ordered_tracks[index + 1 :] + ordered_tracks[: index + 1]
                        break
            face_attempts = 0
            for track in ordered_tracks:
                state = self.states[track.track_id]
                shadow_pad_needs_sample = bool(
                    self.anti_spoof_policy.enabled
                    and self.anti_spoof_policy.mode == "shadow"
                    and state.pad_status not in {"live", "spoof"}
                )
                if state.association_ambiguous:
                    continue
                if (
                    state.locked_label is not None
                    and track.track_id in overlapping_track_ids
                    and not shadow_pad_needs_sample
                ):
                    continue
                if not self._should_check(state) and not shadow_pad_needs_sample:
                    continue
                if face_attempt_budget is not None and face_attempts >= face_attempt_budget:
                    break
                if self._queue_face_search(
                    frame,
                    track,
                    state,
                    frame_index=frame_index,
                    timestamp_ms=timestamp_ms,
                    auxiliary_detections=auxiliary_detections,
                ):
                    face_attempts += 1
                    self._last_face_search_track_id = track.track_id
            return PreparedRecognition(
                frame_index=frame_index,
                timestamp_ms=timestamp_ms,
                tracks=tracks,
                labels=labels,
                candidates=[],
                started_at=started_at,
                scrfd_ms=0.0,
                quality_ms=0.0,
                face_path_metrics=face_path_metrics,
                face_attempts=face_attempts,
            )

        ordered_tracks = list(tracks)
        if self._last_attempted_track_id is not None:
            for index, track in enumerate(ordered_tracks):
                if track.track_id == self._last_attempted_track_id:
                    ordered_tracks = ordered_tracks[index + 1 :] + ordered_tracks[: index + 1]
                    break
        face_attempts = 0
        for track in ordered_tracks:
            state = self.states[track.track_id]
            if state.association_ambiguous:
                continue
            if state.locked_label is not None and track.track_id in overlapping_track_ids:
                # Keep the already-safe hard lock, but never run face verification
                # while another person's pixels are inside the body crop.
                continue
            if (
                getattr(self.face_embedder, "mode", None) == "pose"
                and track.pose_keypoints is None
            ):
                continue
            if not self._should_check(state):
                continue
            if face_attempt_budget is not None and face_attempts >= face_attempt_budget:
                break
            face_attempts += 1
            self._last_attempted_track_id = track.track_id

            detect_started = time.perf_counter()
            forced_scrfd = bool(
                state.force_scrfd_next_check
                and bool(getattr(self.face_embedder, "allows_scrfd_fallback", False))
            )
            if forced_scrfd:
                fallback_detector = getattr(
                    self.face_embedder,
                    "detect_scrfd_for_track",
                    None,
                )
                if fallback_detector is None:
                    detection, offset, rejection = self._detect_face(frame, track)
                else:
                    detection, offset, rejection = fallback_detector(
                        frame,
                        track,
                        trigger_reason="Pose identity recovery after weak match",
                    )
                    state.force_scrfd_next_check = False
            else:
                detection, offset, rejection = self._detect_face(frame, track)
            scrfd_ms += (time.perf_counter() - detect_started) * 1000.0
            record_face_path_call()
            state.face_checks += 1
            state.last_check_sequence = self._sequence
            state.last_face_rejection = rejection
            if detection is None:
                continue

            quality, face_bbox = evaluate_quality(detection, offset)
            selected_path = str(
                getattr(self.face_embedder, "last_selected_path", "scrfd")
            )
            if (
                not quality.usable_for_face_id
                and selected_path == "pose"
                and bool(getattr(self.face_embedder, "allows_scrfd_fallback", False))
            ):
                fallback_detector = getattr(
                    self.face_embedder,
                    "detect_scrfd_for_track",
                    None,
                )
                if fallback_detector is not None:
                    fallback_reason = (
                        "Pose quality: "
                        + (", ".join(quality.reasons) or "low quality")
                    )
                    fallback_started = time.perf_counter()
                    fallback_detection, fallback_offset, fallback_rejection = (
                        fallback_detector(
                            frame,
                            track,
                            trigger_reason=fallback_reason,
                        )
                    )
                    scrfd_ms += (time.perf_counter() - fallback_started) * 1000.0
                    record_face_path_call(include_pose=False)
                    if fallback_detection is not None:
                        fallback_quality, fallback_bbox = evaluate_quality(
                            fallback_detection,
                            fallback_offset,
                        )
                        detection = fallback_detection
                        offset = fallback_offset
                        quality = fallback_quality
                        face_bbox = fallback_bbox
                    else:
                        if fallback_rejection:
                            rejection = fallback_rejection

            if bool(getattr(self.face_embedder, "last_fallback_invoked", False)):
                getattr(
                    self.face_embedder,
                    "mark_fallback_quality_recovered",
                    lambda _recovered: None,
                )(quality.usable_for_face_id)
                if quality.usable_for_face_id:
                    face_path_metrics["scrfd_fallback_recovered"] += 1.0

            state.last_face_quality = quality.quality_score
            state.last_face_quality_metrics = dict(quality.metrics)
            state.last_face_confidence = detection.confidence
            state.last_face_blur = detection.blur_score
            state.last_face_brightness = detection.brightness_score
            state.last_face_bbox = face_bbox
            state.last_face_track_bbox = track.bbox
            state.last_face_frame_index = frame_index
            if not quality.usable_for_face_id:
                state.face_checks -= 1
                state.last_face_rejection = (
                    "Face quality deferred: "
                    + (", ".join(quality.reasons) or "low quality")
                )
                continue
            state.last_face_rejection = None
            candidates.append(
                FaceCandidate(
                    track=track,
                    evidence=state,
                    detection=detection,
                    selected_path=str(
                        getattr(self.face_embedder, "last_selected_path", "scrfd")
                    ),
                    frame_index=frame_index,
                    timestamp_ms=timestamp_ms,
                )
            )

        return PreparedRecognition(
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            tracks=tracks,
            labels=labels,
            candidates=candidates,
            started_at=started_at,
            scrfd_ms=scrfd_ms,
            quality_ms=quality_ms,
            face_path_metrics=face_path_metrics,
            face_attempts=face_attempts,
        )

    @staticmethod
    def _store_best_face(
        target: dict[int, PendingFace],
        track_id: int,
        pending: PendingFace,
    ) -> None:
        existing = target.get(track_id)
        if existing is not None:
            if pending.score > existing.score:
                target[track_id] = pending
            return
        if len(target) >= MAX_PENDING_FACES_PER_STREAM:
            worst_track_id, worst = min(
                target.items(),
                key=lambda item: item[1].score,
            )
            if pending.score <= worst.score:
                return
            target.pop(worst_track_id, None)
        target[track_id] = pending

    def _store_pending_face(self, track_id: int, pending: PendingFace) -> None:
        policy = self.anti_spoof_policy
        if not policy.enabled:
            self._store_best_face(self._pending_faces, track_id, pending)
            return
        state = pending.evidence
        if state.pad_status == "live" or (state.pad_status == "spoof" and policy.mode == "shadow"):
            self._store_best_face(self._approved_faces, track_id, pending)
            return
        if state.pad_status == "spoof" and policy.mode == "enforce":
            return
        if pending.anti_spoof_crop is None:
            # A clipped/tiny source patch must never become an implicit spoof
            # decision.  Record that PAD was unavailable and fail open to the
            # existing identity quality gate.
            state.pad_status = "unavailable"
            self._store_best_face(self._approved_faces, track_id, pending)
            return
        if state.pad_status == "suspicious":
            # The confirmation must be a later presentation sample. Keeping
            # only the visually best crop can strand a too-early sample in the
            # retry window forever if every later frame has a lower face score.
            existing = self._pending_faces.get(track_id)
            if existing is None or pending.timestamp_ms > existing.timestamp_ms:
                self._pending_faces[track_id] = pending
            return
        self._store_best_face(self._pending_faces, track_id, pending)

    def pending_face_count(self) -> int:
        return len(self._pending_faces) + len(self._approved_faces)

    def pending_face_search_count(self) -> int:
        return len(self._pending_face_searches)

    def pop_pending_face_search_request(self) -> FaceSearchRequest | None:
        if not self._pending_face_searches:
            return None
        track_ids = list(self._pending_face_searches)
        if self._last_face_search_track_id in track_ids:
            start = track_ids.index(self._last_face_search_track_id) + 1
            track_ids = track_ids[start:] + track_ids[:start]
        for track_id in track_ids:
            request = self._pending_face_searches.pop(track_id, None)
            if request is None:
                continue
            self._last_face_search_track_id = track_id
            return request
        return None

    def resolve_face_search(
        self,
        request: FaceSearchRequest,
        detection: Any | None,
        rejection: str | None,
    ) -> bool:
        """Turn one deferred face-detector result into PAD/AdaFace-ready evidence."""
        state = request.evidence
        state.face_checks += 1
        state.last_face_rejection = rejection
        if detection is None:
            return False

        ox, oy = request.offset
        face_bbox = tuple(
            int(value)
            for value in (
                ox + detection.bbox[0],
                oy + detection.bbox[1],
                ox + detection.bbox[2],
                oy + detection.bbox[3],
            )
        )
        landmarks = np.asarray(detection.landmarks, dtype=np.float32) + np.float32([ox, oy])
        quality = self.quality_gate.evaluate(
            frame=request.crop,
            face_bbox=face_bbox,
            face_crop=detection.crop,
            landmarks=landmarks,
            source_frame_shape=request.frame_shape,
        )
        state.last_face_quality = quality.quality_score
        state.last_face_quality_metrics = dict(quality.metrics)
        state.last_face_confidence = detection.confidence
        state.last_face_blur = detection.blur_score
        state.last_face_brightness = detection.brightness_score
        state.last_face_bbox = face_bbox
        state.last_face_track_bbox = request.track.bbox
        state.last_face_frame_index = request.frame_index
        if not quality.usable_for_face_id:
            state.face_checks -= 1
            state.last_face_rejection = (
                "Face quality deferred: " + (", ".join(quality.reasons) or "low quality")
            )
            return False

        anti_spoof_priority = 0.0
        for auxiliary in request.auxiliary_detections:
            auxiliary_bbox = getattr(auxiliary, "bbox", None)
            if auxiliary_bbox is None:
                continue
            overlap = _intersection_over_smaller(
                face_bbox,
                tuple(int(value) for value in auxiliary_bbox),
            )
            if overlap <= anti_spoof_priority:
                continue
            anti_spoof_priority = overlap
            if overlap > state.pad_device_overlap:
                state.pad_device_overlap = overlap
                state.pad_device_class = str(getattr(auxiliary, "class_name", "display"))

        anti_spoof_crop = None
        if self.anti_spoof_policy.enabled:
            anti_spoof_crop = expanded_face_crop(
                request.crop,
                tuple(int(value) for value in detection.bbox),
                scale=self.anti_spoof_policy.crop_scale,
                output_size=self.anti_spoof_policy.input_size,
            )
        state.last_face_rejection = None
        self._store_pending_face(
            request.track.track_id,
            PendingFace(
                track=request.track,
                evidence=state,
                opportunity=None,
                detection=detection,
                face_bbox=face_bbox,
                score=float(quality.quality_score) * float(detection.confidence),
                selected_path=request.selected_path,
                frame_index=request.frame_index,
                timestamp_ms=request.timestamp_ms,
                anti_spoof_crop=anti_spoof_crop,
                anti_spoof_priority=anti_spoof_priority,
            ),
        )
        return True

    def pending_anti_spoof_count(self) -> int:
        return len(self._pending_faces) if self.anti_spoof_policy.enabled else 0

    def approved_face_count(self) -> int:
        return len(self._approved_faces) if self.anti_spoof_policy.enabled else len(self._pending_faces)

    def pop_pending_anti_spoof_candidate(self) -> AntiSpoofCandidate | None:
        policy = self.anti_spoof_policy
        if not policy.enabled or not self._pending_faces:
            return None
        track_ids = list(self._pending_faces)
        maximum_priority = max(
            self._pending_faces[track_id].anti_spoof_priority
            for track_id in track_ids
        )
        if maximum_priority > 0.0:
            track_ids = [
                track_id
                for track_id in track_ids
                if self._pending_faces[track_id].anti_spoof_priority == maximum_priority
            ]
        if self._last_pad_track_id in track_ids:
            start = track_ids.index(self._last_pad_track_id) + 1
            track_ids = track_ids[start:] + track_ids[:start]
        for track_id in track_ids:
            pending = self._pending_faces.get(track_id)
            if pending is None:
                continue
            state = pending.evidence
            if (
                state.locked_label is not None
                and not (
                    policy.mode == "shadow"
                    and state.pad_status not in {"live", "spoof"}
                )
            ):
                self._pending_faces.pop(track_id, None)
                continue
            if state.pad_status == "spoof" and policy.mode == "enforce":
                self._pending_faces.pop(track_id, None)
                continue
            if (
                state.pad_status == "suspicious"
                and state.pad_last_timestamp_ms is not None
                and pending.timestamp_ms - state.pad_last_timestamp_ms < policy.retry_ms
            ):
                continue
            crop = pending.anti_spoof_crop
            self._pending_faces.pop(track_id, None)
            if crop is None:
                state.pad_status = "unavailable"
                self._store_best_face(self._approved_faces, track_id, pending)
                continue
            self._last_pad_track_id = track_id
            return AntiSpoofCandidate(
                track=pending.track,
                evidence=state,
                pending=pending,
                crop=crop,
            )
        return None

    def resolve_anti_spoof(
        self,
        candidate: AntiSpoofCandidate,
        result: AntiSpoofResult,
    ) -> str:
        """Update per-presentation PAD state and return the resulting status.

        The policy is intentionally asymmetric. One strong spoof sample only
        creates a temporary suspicious state; a second independent high-score
        sample is required to classify the presentation as spoof. Ambiguous or
        unavailable PAD evidence never becomes a hard rejection.
        """

        policy = self.anti_spoof_policy
        if not policy.enabled:
            raise RuntimeError("anti-spoof result supplied while PAD is disabled")
        state = candidate.evidence
        state.pad_checks += 1
        state.pad_last_live_score = float(result.live_score)
        state.pad_last_spoof_score = float(result.spoof_score)
        state.pad_last_timestamp_ms = float(candidate.pending.timestamp_ms)
        strong_live = result.live_score >= policy.live_threshold
        strong_spoof = result.spoof_score >= policy.spoof_threshold

        if strong_live and result.live_score >= result.spoof_score:
            state.pad_status = "live"
            state.pad_spoof_hits = 0
        elif strong_spoof and result.spoof_score > result.live_score:
            state.pad_spoof_hits += 1
            state.pad_status = (
                "spoof"
                if state.pad_spoof_hits >= policy.confirm_spoof_hits
                else "suspicious"
            )
        else:
            # Do not let one old suspicious sample combine with unrelated weak
            # evidence much later and become a false hard rejection.
            state.pad_status = "ambiguous"
            state.pad_spoof_hits = 0

        allow_identity = (
            policy.mode == "shadow"
            or state.pad_status in {"live", "ambiguous", "unavailable"}
        )
        if allow_identity:
            self._store_best_face(
                self._approved_faces,
                candidate.track.track_id,
                candidate.pending,
            )
        return state.pad_status

    def pop_pending_candidate(self) -> FaceCandidate | None:
        """Materialize one due best-face opportunity without retaining its source frame."""
        pending_faces = (
            self._approved_faces
            if self.anti_spoof_policy.enabled
            else self._pending_faces
        )
        if not pending_faces:
            return None
        track_ids = list(pending_faces)
        if self._last_attempted_track_id in track_ids:
            start = track_ids.index(self._last_attempted_track_id) + 1
            track_ids = track_ids[start:] + track_ids[:start]
        for track_id in track_ids:
            pending = pending_faces.get(track_id)
            if pending is None:
                continue
            state = pending.evidence
            if pending.detection is None and not self._should_check(state):
                if state.locked_label is not None:
                    pending_faces.pop(track_id, None)
                continue
            self._last_attempted_track_id = track_id
            pending_faces.pop(track_id, None)
            if pending.detection is not None:
                state.last_face_rejection = None
                return FaceCandidate(
                    track=pending.track,
                    evidence=state,
                    detection=pending.detection,
                    selected_path=pending.selected_path,
                    frame_index=pending.frame_index,
                    timestamp_ms=pending.timestamp_ms,
                )
            opportunity = pending.opportunity
            materialize = getattr(self.face_embedder, "materialize_opportunity", None)
            if opportunity is None or materialize is None:
                continue
            detection = materialize(opportunity)
            quality = self.quality_gate.evaluate(
                frame=opportunity.crop,
                face_bbox=opportunity.bbox,
                face_crop=detection.crop,
                landmarks=opportunity.landmarks,
                geometry_already_validated=True,
                source_frame_shape=opportunity.frame_shape,
            )
            state.last_face_quality = quality.quality_score
            state.last_face_quality_metrics = dict(quality.metrics)
            state.last_face_confidence = detection.confidence
            state.last_face_blur = detection.blur_score
            state.last_face_brightness = detection.brightness_score
            state.last_face_bbox = pending.face_bbox
            state.last_face_track_bbox = pending.track.bbox
            state.last_face_frame_index = pending.frame_index
            if not quality.usable_for_face_id:
                state.last_face_rejection = (
                    "Face quality deferred: "
                    + (", ".join(quality.reasons) or "low quality")
                )
                continue
            state.face_checks += 1
            state.last_check_sequence = self._sequence
            state.last_face_rejection = None
            return FaceCandidate(
                track=pending.track,
                evidence=state,
                detection=detection,
                selected_path=pending.selected_path,
                frame_index=pending.frame_index,
                timestamp_ms=pending.timestamp_ms,
            )
        return None

    def resolve_candidate(
        self,
        candidate: FaceCandidate,
        observation: FaceObservation,
    ) -> None:
        state = candidate.evidence
        match = self._matcher.match(
            observation.embedding,
            self.config.face.match_threshold,
            self.face_embedder.backend_id,
        )
        state.last_match_label = match.best_label
        state.last_match_score = match.best_score
        state.last_match_frame_index = candidate.frame_index
        state.last_second_label = match.second_label
        state.last_second_score = match.second_score
        state.last_match_margin = match.score_margin
        locked_before = state.locked_label
        strong_identity_match = bool(
            match.best_label is not None
            and match.best_score is not None
            and match.best_score >= self.config.face.match_threshold
            and (
                match.second_label is None
                or match.score_margin is None
                or match.score_margin >= self.config.face.match_margin
            )
        )
        if (
            candidate.selected_path == "pose"
            and bool(getattr(self.face_embedder, "allows_scrfd_fallback", False))
            and match.best_label is not None
            and (
                not strong_identity_match
                or (
                    locked_before is not None
                    and match.best_label != locked_before
                )
            )
        ):
            state.force_scrfd_next_check = True
        elif candidate.selected_path == "pose" and strong_identity_match:
            state.force_scrfd_next_check = False
        # Body appearance is only provisional continuity evidence. A useful
        # face observation is allowed to disprove it before enough face hits
        # have accumulated to create a new hard identity.
        appearance_link = self.appearance_identity.link(
            candidate.track.track_id,
            timestamp_ms=(
                0.0 if candidate.timestamp_ms is None else float(candidate.timestamp_ms)
            ),
        )
        if appearance_link is not None and match.best_score is not None:
            face_rejects_soft_label = bool(
                match.best_score < self.config.face.hold_threshold
                or (
                    strong_identity_match
                    and match.best_label is not None
                    and match.best_label != appearance_link.label
                )
            )
            if face_rejects_soft_label:
                self.appearance_identity.clear_link(candidate.track.track_id)
        self._apply_match(candidate.track.track_id, state, match)

    def resolve(
        self,
        prepared: PreparedRecognition,
        observations: list[FaceObservation],
    ) -> list[RecognitionSnapshot]:
        if len(observations) != len(prepared.candidates):
            raise ValueError("Face observations do not match prepared candidates")
        match_started = time.perf_counter()
        for candidate, observation in zip(prepared.candidates, observations, strict=True):
            self.resolve_candidate(candidate, observation)
            prepared.labels[candidate.track.track_id] = (
                candidate.evidence.locked_label or candidate.evidence.unknown_label
            )
        prepared.match_ms = (time.perf_counter() - match_started) * 1000.0
        return [
            self._snapshot(prepared, track)
            for track in prepared.tracks
        ]

    def _apply_match(self, track_id: int, state: IdentityEvidence, match: Any) -> bool:
        if state.locked_label is not None:
            return self._apply_locked_match(track_id, state, match)
        if match.best_label is None or match.best_score is None:
            state.decision_status = "unknown"
            state.decision_label = None
            state.decision_score = None
            state.decision_reason = (
                "No enrollment loaded"
                if match.status == "no_enrollment"
                else "No usable face match"
            )
            return False
        state.decision_score = match.best_score
        if match.best_score < self.config.face.hold_threshold:
            state.decision_status = "unknown"
            state.decision_label = None
            state.decision_reason = "Below identity hold threshold"
            return False
        state.decision_label = match.best_label
        if (
            match.second_label is not None
            and match.score_margin is not None
            and match.score_margin < self.config.face.match_margin
        ):
            state.decision_status = "hold"
            state.decision_reason = f"Too close to {match.second_label}"
            return False
        if match.best_score < self.config.face.match_threshold:
            state.decision_status = "hold"
            state.decision_reason = "Need a stronger face match"
            return False
        scores = state.scores_by_label.setdefault(match.best_label, [])
        scores.append(match.best_score)
        required = max(1, int(self.config.face.min_track_face_hits))
        if len(scores) < required:
            state.decision_status = "hold"
            state.decision_reason = f"Need {required - len(scores)} more strong sample(s)"
            return True
        lineage = self.hard_identities.get(match.best_label)
        existing_owner = (
            None
            if lineage is None or lineage.current_track_id in {None, track_id}
            else lineage.current_track_id
        )
        if existing_owner is None:
            existing_owner = next(
                (
                    other_track_id
                    for other_track_id, other_state in self.states.items()
                    if other_track_id != track_id
                    and other_state.locked_label == match.best_label
                    and not other_state.association_ambiguous
                ),
                None,
            )
        if existing_owner is not None:
            state.decision_status = "hold"
            state.decision_label = match.best_label
            state.decision_score = match.best_score
            state.decision_reason = (
                f"Identity already localized on track {existing_owner}; waiting for clear evidence"
            )
            return False
        state.locked_label = match.best_label
        state.locked_score = sum(scores) / len(scores)
        if not self._localize_hard_identity(
            label=state.locked_label,
            track_id=track_id,
            score=state.locked_score,
        ):
            state.locked_label = None
            state.locked_score = None
            state.decision_status = "hold"
            state.decision_reason = "Identity became localized elsewhere; waiting for clear evidence"
            return False
        state.decision_status = "accepted"
        state.decision_label = state.locked_label
        state.decision_score = state.locked_score
        state.decision_reason = "Accepted after repeated strong face matches"
        return True

    def _apply_locked_match(
        self,
        track_id: int,
        state: IdentityEvidence,
        match: Any,
    ) -> bool:
        """Verify an existing lock without letting one sample relabel a track."""
        locked_label = state.locked_label
        if locked_label is None:
            raise RuntimeError("locked identity verification requires a lock")

        strong_match = bool(
            match.best_label is not None
            and match.best_score is not None
            and match.best_score >= self.config.face.match_threshold
            and (
                match.second_label is None
                or match.score_margin is None
                or match.score_margin >= self.config.face.match_margin
            )
        )
        if strong_match and match.best_label == locked_label:
            scores = state.scores_by_label.setdefault(locked_label, [])
            scores.append(float(match.best_score))
            if len(scores) > 8:
                del scores[:-8]
            state.locked_score = sum(scores) / len(scores)
            self._localize_hard_identity(
                label=locked_label,
                track_id=track_id,
                score=state.locked_score,
            )
            state.decision_status = "accepted"
            state.decision_label = locked_label
            state.decision_score = state.locked_score
            state.decision_reason = "Locked identity reverified"
            return True

        if strong_match and match.best_label != locked_label:
            contradicted_by = str(match.best_label)
            self._unlocalize_hard_identity(
                label=locked_label,
                track_id=track_id,
                score=state.locked_score,
            )
            state.locked_label = None
            state.locked_score = None
            state.scores_by_label.clear()
            state.decision_status = "unknown"
            state.decision_label = None
            state.decision_score = None
            state.decision_reason = (
                f"Locked identity contradicted by {contradicted_by}; waiting for re-verification"
            )
            state.last_check_sequence = -1
            return False

        # No face, weak score, or a close runner-up is not evidence that the
        # tracker changed bodies. Keep the lock and try again at the normal
        # low-rate verification cadence.
        if state.force_scrfd_next_check:
            # A weak pose recheck earns one immediate SCRFD confirmation rather
            # than waiting the full locked-identity interval again.
            state.last_check_sequence = -1
        state.decision_status = "accepted"
        state.decision_label = locked_label
        state.decision_score = state.locked_score
        state.decision_reason = "Locked identity retained; periodic face recheck inconclusive"
        return True

    def _snapshot(
        self,
        prepared: PreparedRecognition,
        track: PersonTrack,
    ) -> RecognitionSnapshot:
        state = self._state_for(track)
        appearance_link = (
            None
            if state.locked_label is not None or state.association_ambiguous
            else self.appearance_identity.link(
                track.track_id,
                timestamp_ms=prepared.timestamp_ms,
            )
        )
        recovery_candidate = self.appearance_identity.recovery_candidate(
            track.track_id,
            timestamp_ms=prepared.timestamp_ms,
        )
        face_age = prepared.frame_index - state.last_face_frame_index
        metering_face = (
            state.last_face_bbox
            if face_age == 0
            else _project_face(
                state.last_face_bbox,
                state.last_face_track_bbox,
                track.bbox,
            )
        )
        return RecognitionSnapshot(
            track_id=track.track_id,
            frame_index=prepared.frame_index,
            timestamp_ms=prepared.timestamp_ms,
            bbox=track.bbox,
            confidence=track.confidence,
            label=prepared.labels[track.track_id],
            is_known=state.locked_label is not None,
            decision_status=state.decision_status,
            decision_label=state.decision_label,
            decision_score=state.decision_score,
            decision_reason=state.decision_reason,
            candidate_label=state.last_match_label,
            candidate_score=state.last_match_score,
            second_candidate_label=state.last_second_label,
            second_candidate_score=state.last_second_score,
            candidate_margin=state.last_match_margin,
            match_frame_index=state.last_match_frame_index,
            face_bbox=state.last_face_bbox,
            metering_face_bbox=metering_face,
            face_confidence=state.last_face_confidence,
            face_blur_score=state.last_face_blur,
            face_brightness_score=state.last_face_brightness,
            face_quality_score=state.last_face_quality,
            face_quality_metrics=dict(state.last_face_quality_metrics),
            face_rejection_reason=state.last_face_rejection,
            face_checks=state.face_checks,
            pad_status=state.pad_status,
            pad_checks=state.pad_checks,
            pad_live_score=state.pad_last_live_score,
            pad_spoof_score=state.pad_last_spoof_score,
            pad_device_overlap=state.pad_device_overlap,
            pad_device_class=state.pad_device_class,
            pose_keypoints=track.pose_keypoints,
            pose_direction=track.pose_direction,
            face_age_frames=(None if state.last_face_frame_index < 0 else max(0, face_age)),
            appearance_identity_label=(
                None if appearance_link is None else appearance_link.label
            ),
            appearance_identity_status=(
                None if appearance_link is None else "provisional"
            ),
            appearance_identity_confidence=(
                None if appearance_link is None else appearance_link.confidence
            ),
            appearance_identity_source_track_id=(
                None if appearance_link is None else appearance_link.source_track_id
            ),
            appearance_recovery_source_track_ids=(
                () if recovery_candidate is None else recovery_candidate.source_track_ids
            ),
            association_stage=track.association_stage,
            association_cost=track.association_cost,
            association_margin=track.association_margin,
            association_reciprocal=track.association_reciprocal,
            association_ambiguous=state.association_ambiguous,
        )

    def close(self) -> None:
        self.states.clear()
        self._retired.clear()
        self.hard_identities.clear()
        self.appearance_identity.clear()
        self._pending_face_searches.clear()
        self._pending_faces.clear()
        self._approved_faces.clear()
