from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import time
from typing import Any, Callable, Sequence

import numpy as np
import cv2

from pipeline.cameras.yuyv import is_yuyv_frame, yuyv_to_bgr
from pipeline.runtime.config import AntiSpoofPolicy, AppConfig
from pipeline.recognition.anti_spoof import AntiSpoofResult, expanded_face_crop
from pipeline.recognition.candidate_profiles import capture_rank
from pipeline.recognition.identity import EnrollmentStore
from pipeline.recognition.pose_face_crop import ambiguous_pose_face_tracks
from pipeline.pose.body_pose import PoseKeypoints
from pipeline.runtime.types import FaceObservation, PersonTrack, track_association_is_ambiguous


_CAPTURE_SOURCE_FIELDS = ("source_frame_index", "source_timestamp_ms", "track_epoch_frame_index")


@dataclass(slots=True)
class IdentityEvidence:
    unknown_label: str
    first_seen_frame_index: int | None = None
    gallery_epoch_frame_index: int | None = None
    last_present_sequence: int | None = None
    gallery_association_ambiguous: bool = False
    first_eligible_frame_index: int | None = None
    first_eligible_timestamp_ms: float | None = None
    first_admitted_frame_index: int | None = None
    first_admitted_timestamp_ms: float | None = None
    admission_rejections: int = 0
    queue_evictions: int = 0
    locked_label: str | None = None
    locked_score: float | None = None
    decision_status: str = "unknown"
    decision_label: str | None = None
    decision_score: float | None = None
    decision_reason: str = "Waiting for face evidence"
    scores_by_label: dict[str, list[float]] = field(default_factory=dict)
    face_checks: int = 0
    last_face_frame_index: int = -1
    last_face_bbox: tuple[int, int, int, int] | None = None
    last_face_track_bbox: tuple[int, int, int, int] | None = None
    last_face_confidence: float = 0.0
    last_face_blur: float = 0.0
    last_face_brightness: float = 0.0
    last_face_quality_metrics: dict[str, float | int | None] = field(default_factory=dict)
    last_face_rejection: str | None = None
    face_capture: dict[str, Any] | None = None
    retired_progress: dict[str, Any] | None = None
    second_capture_due: tuple[int | None, float] | None = None
    last_match_label: str | None = None
    last_match_score: float | None = None
    last_second_label: str | None = None
    last_second_score: float | None = None
    last_match_margin: float | None = None
    last_match_frame_index: int | None = None
    last_match_timestamp_ms: float | None = None
    pad_status: str = "untested"
    pad_checks: int = 0
    pad_last_live_score: float | None = None
    pad_last_spoof_score: float | None = None
    pad_last_frame_index: int | None = None
    pad_last_timestamp_ms: float | None = None
    pad_device_overlap: float = 0.0
    pad_device_class: str | None = None

    def queued_source(self) -> dict[str, Any]:
        capture = self.face_capture or {}
        return {
            "last_queued_" + key: capture.get("last_queued_" + key)
            for key in _CAPTURE_SOURCE_FIELDS
        }

    def record_capture(self, capture: dict[str, Any], *, burst_interval_ms: float) -> None:
        """Latch the last queued source even when the writer outlives its track."""
        if capture["status"] == "queued":
            # Only the second crop has a fixed, view-independent burst gate.
            self.second_capture_due = None if capture["seed_reference_count"] else (
                capture["track_epoch_frame_index"],
                capture["source_timestamp_ms"] + burst_interval_ms,
            )
            queued = {"last_queued_" + key: capture[key] for key in _CAPTURE_SOURCE_FIELDS}
            if self.retired_progress is not None:
                self.retired_progress.update(queued)
        else:
            queued = self.queued_source()
        self.face_capture = {**capture, **queued}

    def rank_opportunity(
        self, source: Any, bbox: tuple[int, int, int, int], score: float,
        needed: frozenset[str] | None, epoch: int | None, timestamp_ms: float,
    ) -> tuple[bool, int, float]:
        tier, score = capture_rank(source, bbox, score, needed_views=needed)
        # A pending frame can predate the last gallery decision. Compare its
        # original capture clock, not the time the queue is drained.
        limit = self.second_capture_due
        too_early = limit is not None and epoch == limit[0] and timestamp_ms < limit[1]
        return bool(needed and tier and not too_early), tier, score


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
    association_stage: str | None = None
    association_cost: float | None = None
    association_margin: float | None = None
    association_reciprocal: bool | None = None
    association_ambiguous: bool = False
    current_pose_face_bbox: tuple[int, int, int, int] | None = None
    face_work_status: str = "needs_crop"
    pad_frame_index: int | None = None
    face_capture: dict[str, Any] | None = None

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
            "face_quality_metrics": dict(self.face_quality_metrics),
            "face_capture": self.face_capture,
            "face_rejection_reason": self.face_rejection_reason,
            "face_work_status": self.face_work_status,
            "face_checks": self.face_checks,
            "pad_status": self.pad_status,
            "pad_checks": self.pad_checks,
            "pad_frame_index": self.pad_frame_index,
            "pad_live_score": self.pad_live_score,
            "pad_spoof_score": self.pad_spoof_score,
            "pad_device_overlap": self.pad_device_overlap,
            "pad_device_class": self.pad_device_class,
            "pose_keypoints": self.pose_keypoints,
            "pose_direction": self.pose_direction,
            "face_age_frames": self.face_age_frames,
            "track_association": {
                "stage": self.association_stage,
                "cost": self.association_cost,
                "margin": self.association_margin,
                "reciprocal": self.association_reciprocal,
                "ambiguous": self.association_ambiguous,
            },
        }


@dataclass(slots=True)
class CaptureScene:
    """One owned source-frame overview, shared by its queued faces.

    The gallery writer encodes it once, after capture admission.
    """
    image: np.ndarray | None
    source_shape: tuple[int, int]
    _jpeg: bytes | None = field(default=None, init=False, repr=False)

    def jpeg(self) -> bytes:
        if self._jpeg is None:
            if self.image is None:
                raise RuntimeError("Capture scene pixels were released before encoding")
            ok, encoded = cv2.imencode(".jpg", self.image, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                raise RuntimeError("Could not encode capture scene")
            self._jpeg = encoded.tobytes()
            self.image = None
        return self._jpeg


@dataclass(slots=True)
class FaceCandidate:
    track: PersonTrack
    evidence: IdentityEvidence
    detection: Any
    selected_path: str = "pose"
    frame_index: int | None = None
    timestamp_ms: float | None = None
    track_epoch_frame_index: int | None = None
    pad_status: str = "untested"
    pad_live_score: float | None = None
    scene: CaptureScene | None = None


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
    queue_entered_at_ms: float
    track_epoch_frame_index: int | None = None
    anti_spoof_crop: np.ndarray | None = None
    anti_spoof_priority: float = 0.0
    pad_status: str = "untested"
    pad_live_score: float | None = None
    scene: CaptureScene | None = None
    needed_views: frozenset[str] | None = None

    @property
    def capture_rank(self) -> tuple[bool, int, float]:
        source = self.opportunity if self.opportunity is not None else self.detection
        return self.evidence.rank_opportunity(
            source, self.face_bbox, self.score, self.needed_views,
            self.track_epoch_frame_index, self.timestamp_ms,
        )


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
    face_candidate_ms: float
    quality_ms: float
    face_path_metrics: dict[str, float] = field(default_factory=dict)
    match_ms: float = 0.0
    current_pose_face_bboxes: dict[int, tuple[int, int, int, int]] = field(
        default_factory=dict
    )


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
LOCKED_IDENTITY_RECHECK_SECONDS = 6.0


class RecognitionPipeline:
    """Per-stream face recognition policy with shared model ownership."""

    def __init__(
        self,
        config: AppConfig,
        enrollment_store: EnrollmentStore,
        face_embedder: Any,
        anti_spoof_policy: AntiSpoofPolicy | None = None,
        *,
        face_acquisition_enabled: bool = True,
        collection_interval: Callable[[int, int | None], float | None] | None = None,
        needed_views: Callable[[int, int | None], frozenset[str]] | None = None,
    ) -> None:
        self.config = config
        self.enrollment_store = enrollment_store
        self.face_embedder = face_embedder
        self.face_acquisition_enabled = bool(face_acquisition_enabled)
        self.collection_interval = collection_interval
        self.needed_views = needed_views
        self.anti_spoof_policy = anti_spoof_policy or AntiSpoofPolicy()
        self.states: dict[int, IdentityEvidence] = {}
        self.hard_identities: dict[str, HardIdentityLineage] = {}
        self._sequence = -1
        self._next_unknown = 1
        self._matcher = enrollment_store.snapshot()
        self._store_revision = self._matcher.revision
        self._last_attempted_track_id: int | None = None
        self._last_harvest_track_id: int | None = None
        self._last_pad_track_id: int | None = None
        self._pending_faces: dict[int, PendingFace] = {}
        self._approved_faces: dict[int, PendingFace] = {}
        self._recent_retirements: deque[dict[str, Any]] = deque(maxlen=32)
        self._idle_clean = True

    def _new_state(self) -> IdentityEvidence:
        state = IdentityEvidence(unknown_label=f"Unknown-{self._next_unknown}")
        self._next_unknown += 1
        return state

    def _state_for(self, track: PersonTrack) -> IdentityEvidence:
        state = self.states.get(track.track_id)
        if state is not None:
            return state
        state = self._new_state()
        self.states[track.track_id] = state
        return state

    def _update_gallery_epoch(
        self,
        state: IdentityEvidence,
        track: PersonTrack,
        *,
        frame_index: int,
    ) -> None:
        """Conservatively split passive gallery evidence at continuity risk.

        Live identity tolerates short TrackTrack lost/recovery windows. The
        gallery splits at continuity risk to contain identity contamination;
        the resulting duplicate fragments remain a measured product failure.
        """
        ambiguous = track_association_is_ambiguous(track, minimum_margin=0.0)
        continuity_gap = bool(
            state.last_present_sequence is not None
            and state.last_present_sequence != self._sequence - 1
        )
        ambiguity_started = ambiguous and not state.gallery_association_ambiguous
        if (
            state.gallery_epoch_frame_index is None
            or continuity_gap
            or ambiguity_started
        ):
            state.gallery_epoch_frame_index = int(frame_index)
            state.pad_last_timestamp_ms = None
        state.last_present_sequence = self._sequence
        state.gallery_association_ambiguous = ambiguous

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

    def _sync_store_revision(self) -> None:
        if self.enrollment_store.revision == self._store_revision:
            return
        self.states = {
            track_id: IdentityEvidence(unknown_label=state.unknown_label)
            for track_id, state in self.states.items()
        }
        self.hard_identities.clear()
        self._pending_faces.clear()
        self._approved_faces.clear()
        self._matcher = self.enrollment_store.snapshot()
        self._store_revision = self._matcher.revision

    def _retire_missing_tracks(
        self,
        tracks: list[PersonTrack],
        *,
        timestamp_ms: float,
        lost_track_ids: tuple[int, ...] = (),
    ) -> None:
        active_ids = {track.track_id for track in tracks}
        for track_id in set(self.states) - active_ids:
            if track_id in lost_track_ids:
                continue
            state = self.states.pop(track_id)
            state.retired_progress = {
                "track_id": int(track_id),
                "retired_at_ms": float(timestamp_ms),
                "first_seen_frame_index": state.first_seen_frame_index,
                "first_eligible_frame_index": state.first_eligible_frame_index,
                "first_admitted_frame_index": state.first_admitted_frame_index,
                **state.queued_source(),
            }
            self._refresh_retired_progress(track_id, state)
            self._recent_retirements.append(state.retired_progress)
            if state.locked_label is not None:
                self._unlocalize_hard_identity(
                    label=state.locked_label,
                    track_id=track_id,
                    score=state.locked_score,
                )

    def _refresh_retired_progress(
        self,
        track_id: int,
        state: IdentityEvidence,
    ) -> None:
        """Keep late PAD/ID completion visible after tracker retirement."""
        retired = state.retired_progress
        if retired is not None:
            retired["confirmed"] = state.locked_label is not None
            retired["pad_frame_index"] = state.pad_last_frame_index
            retired["match_frame_index"] = state.last_match_frame_index
            retired["pending_pad"] = track_id in self._pending_faces
            retired["pending_id"] = track_id in self._approved_faces
            retired["admission_rejections"] = state.admission_rejections
            retired["queue_evictions"] = state.queue_evictions

    def _should_check(self, state: IdentityEvidence, timestamp_ms: float, track_id: int) -> bool:
        if state.locked_label is None:
            return True
        if state.last_match_timestamp_ms is None:
            return True
        if timestamp_ms - state.last_match_timestamp_ms >= LOCKED_IDENTITY_RECHECK_SECONDS * 1000.0:
            return True
        if self.collection_interval is not None:
            requested = self.collection_interval(track_id, state.gallery_epoch_frame_index)
            if requested is not None:
                last_attempt_ms = state.last_match_timestamp_ms
                if state.pad_last_timestamp_ms is not None:
                    last_attempt_ms = max(last_attempt_ms, state.pad_last_timestamp_ms)
                return timestamp_ms - last_attempt_ms >= requested * 1000.0
        return False

    def _detect_face(
        self,
        frame: np.ndarray,
        track: PersonTrack,
    ) -> tuple[Any | None, tuple[int, int], str | None]:
        return self.face_embedder.detect_best_for_track(frame, track)

    def prepare(
        self,
        frame: np.ndarray,
        tracks: list[PersonTrack],
        *,
        frame_index: int,
        timestamp_ms: float,
        auxiliary_detections: Any = (),
        lost_track_ids: tuple[int, ...] = (),
        context_frame: np.ndarray | None = None,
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
                face_candidate_ms=0.0,
                quality_ms=0.0,
                face_path_metrics={},
            )

        self._sync_store_revision()
        self._retire_missing_tracks(
            tracks, timestamp_ms=timestamp_ms, lost_track_ids=lost_track_ids,
        )
        self._idle_clean = bool(
            not tracks
            and not has_auxiliary
            and not self.states
            and not self._pending_faces
            and not self._approved_faces
        )
        labels: dict[int, str] = {}
        face_path_metrics = {
            "pose_face_ms": 0.0,
            "pose_candidates": 0.0,
            "anti_spoof_prepare_ms": 0.0,
        }

        for track in tracks:
            state = self._state_for(track)
            if state.first_seen_frame_index is None:
                state.first_seen_frame_index = int(frame_index)
            self._update_gallery_epoch(state, track, frame_index=frame_index)
            labels[track.track_id] = state.locked_label or state.unknown_label

        if not self.face_acquisition_enabled:
            return PreparedRecognition(
                frame_index=frame_index,
                timestamp_ms=timestamp_ms,
                tracks=tracks,
                labels=labels,
                candidates=[],
                started_at=started_at,
                face_candidate_ms=0.0,
                quality_ms=0.0,
                face_path_metrics=face_path_metrics,
            )

        shared_faces: set[int] | None = None

        def face_is_shared(track_id: int) -> bool:
            nonlocal shared_faces
            if shared_faces is None:
                shared_faces = ambiguous_pose_face_tracks(tracks)
                for owner in shared_faces:
                    self.states[owner].last_face_rejection = "Pose face shared by multiple tracks"
            return track_id in shared_faces

        geometry_for_track = getattr(self.face_embedder, "geometry_for_track", None)
        geometry_for_tracks = getattr(self.face_embedder, "geometry_for_tracks", None)
        copy_opportunity = getattr(self.face_embedder, "copy_opportunity", None)
        if geometry_for_track is not None and copy_opportunity is not None:
            return self._prepare_with_geometry(
                frame=frame,
                tracks=tracks,
                labels=labels,
                frame_index=frame_index,
                timestamp_ms=timestamp_ms,
                started_at=started_at,
                context_frame=context_frame,
                auxiliary_detections=auxiliary_detections,
                geometry_for_track=geometry_for_track,
                geometry_for_tracks=geometry_for_tracks,
                copy_opportunity=copy_opportunity,
                face_is_shared=face_is_shared,
                face_path_metrics=face_path_metrics,
            )

        capture_scene: CaptureScene | None = None
        pixel_frame: np.ndarray | None = None

        def pixels() -> np.ndarray:
            nonlocal pixel_frame
            if pixel_frame is None:
                pixel_frame = yuyv_to_bgr(frame) if is_yuyv_frame(frame) else frame
            return pixel_frame

        candidates: list[FaceCandidate] = []
        face_candidate_ms = 0.0
        quality_ms = 0.0

        def record_face_path_call() -> None:
            selected_path = str(
                getattr(self.face_embedder, "last_selected_path", "pose")
            )
            if selected_path == "pose":
                face_path_metrics["pose_candidates"] += 1.0
            face_path_metrics["pose_face_ms"] += float(
                getattr(self.face_embedder, "last_pose_detection_ms", 0.0)
            )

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
            quality_started = time.perf_counter()
            metrics = detection.metrics
            quality_ms += (time.perf_counter() - quality_started) * 1000.0
            return metrics, face_bbox

        ordered_tracks = list(tracks)
        if self._last_attempted_track_id is not None:
            for index, track in enumerate(ordered_tracks):
                if track.track_id == self._last_attempted_track_id:
                    ordered_tracks = ordered_tracks[index + 1 :] + ordered_tracks[: index + 1]
                    break

        for track in ordered_tracks:
            state = self.states[track.track_id]
            if (
                track.pose_keypoints is None
            ):
                continue
            if not self._should_check(state, timestamp_ms, track.track_id):
                continue
            if face_is_shared(track.track_id):
                continue
            self._last_attempted_track_id = track.track_id

            detect_started = time.perf_counter()
            detection, offset, rejection = self._detect_face(pixels(), track)
            face_candidate_ms += (time.perf_counter() - detect_started) * 1000.0
            record_face_path_call()
            state.face_checks += 1
            state.last_face_rejection = rejection
            if detection is None:
                continue

            if state.first_eligible_frame_index is None:
                state.first_eligible_frame_index = int(frame_index)
                state.first_eligible_timestamp_ms = float(timestamp_ms)
            if state.first_admitted_frame_index is None:
                state.first_admitted_frame_index = int(frame_index)
                state.first_admitted_timestamp_ms = float(timestamp_ms)

            metrics, face_bbox = evaluate_quality(detection, offset)
            state.last_face_quality_metrics = dict(metrics)
            state.last_face_confidence = detection.confidence
            state.last_face_blur = detection.blur_score
            state.last_face_brightness = detection.brightness_score
            state.last_face_bbox = face_bbox
            state.last_face_track_bbox = track.bbox
            state.last_face_frame_index = frame_index
            state.last_face_rejection = None
            if capture_scene is None and context_frame is not None and self.collection_interval is not None:
                capture_scene = CaptureScene(context_frame.copy(), frame.shape[:2])
            candidates.append(
                FaceCandidate(
                    track=track,
                    evidence=state,
                    detection=detection,
                    selected_path=str(
                        getattr(self.face_embedder, "last_selected_path", "pose")
                    ),
                    frame_index=frame_index,
                    timestamp_ms=timestamp_ms,
                    track_epoch_frame_index=state.gallery_epoch_frame_index,
                    scene=capture_scene,
                )
            )

        return PreparedRecognition(
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            tracks=tracks,
            labels=labels,
            candidates=candidates,
            started_at=started_at,
            face_candidate_ms=face_candidate_ms,
            quality_ms=quality_ms,
            face_path_metrics=face_path_metrics,
        )

    def _prepare_with_geometry(
        self,
        *,
        frame: np.ndarray,
        tracks: list[PersonTrack],
        labels: dict[int, str],
        frame_index: int,
        timestamp_ms: float,
        started_at: float,
        context_frame: np.ndarray | None,
        auxiliary_detections: Sequence[Any] | None,
        geometry_for_track: Any,
        geometry_for_tracks: Any,
        copy_opportunity: Any,
        face_is_shared: Callable[[int], bool],
        face_path_metrics: dict[str, float],
    ) -> PreparedRecognition:
        # Round-robin unknown tracks so every new track gets a queue turn before repeats.
        never_admitted = [
            track
            for track in tracks
            if self.states[track.track_id].first_admitted_frame_index is None
        ]
        already_admitted = [
            track
            for track in tracks
            if self.states[track.track_id].first_admitted_frame_index is not None
        ]

        def rotate_after(values: list[PersonTrack]) -> list[PersonTrack]:
            if self._last_harvest_track_id is None:
                return values
            for index, value in enumerate(values):
                if value.track_id == self._last_harvest_track_id:
                    return values[index + 1 :] + values[: index + 1]
            return values

        ordered_tracks = rotate_after(never_admitted) + rotate_after(already_admitted)
        device_regions: list[tuple[tuple[int, int, int, int], Any]] | None = None
        eligible_tracks: list[PersonTrack] = []
        for track in ordered_tracks:
            state = self.states[track.track_id]
            if not self._should_check(state, timestamp_ms, track.track_id) or track.pose_keypoints is None:
                continue
            if face_is_shared(track.track_id):
                continue
            self._last_harvest_track_id = track.track_id
            eligible_tracks.append(track)

        geometries: list[tuple[Any | None, str | None]] = []
        if geometry_for_tracks is not None and eligible_tracks:
            harvest_started = time.perf_counter()
            geometries = list(geometry_for_tracks(eligible_tracks, frame.shape))
            elapsed_ms = (time.perf_counter() - harvest_started) * 1000.0
            face_path_metrics["pose_face_ms"] += elapsed_ms
            if len(geometries) != len(eligible_tracks):
                raise RuntimeError("pose geometry batch did not cover every eligible track")
        else:
            for track in eligible_tracks:
                harvest_started = time.perf_counter()
                geometries.append(geometry_for_track(track, frame.shape))
                elapsed_ms = (time.perf_counter() - harvest_started) * 1000.0
                face_path_metrics["pose_face_ms"] += elapsed_ms

        capture_scene: CaptureScene | None = None
        current_pose_face_bboxes: dict[int, tuple[int, int, int, int]] = {}
        for track, (geometry, rejection) in zip(eligible_tracks, geometries, strict=True):
            state = self.states[track.track_id]
            bbox = None if geometry is None else geometry.bbox
            score = None if geometry is None else float(geometry.score)
            if bbox is None or score is None:
                state.last_face_rejection = rejection
                continue
            state.last_face_rejection = None
            if state.first_eligible_frame_index is None:
                state.first_eligible_frame_index = int(frame_index)
                state.first_eligible_timestamp_ms = float(timestamp_ms)
            face_path_metrics["pose_candidates"] += 1.0
            current_pose_face_bboxes[track.track_id] = bbox
            anti_spoof_priority = 0.0
            if self.anti_spoof_policy.enabled:
                if device_regions is None:
                    device_regions = [
                        (tuple(int(value) for value in auxiliary_bbox), auxiliary)
                        for auxiliary in (auxiliary_detections or ())
                        if (auxiliary_bbox := getattr(auxiliary, "bbox", None)) is not None
                    ]
                for auxiliary_bbox, auxiliary in device_regions:
                    overlap = _intersection_over_smaller(bbox, auxiliary_bbox)
                    if overlap <= anti_spoof_priority:
                        continue
                    anti_spoof_priority = overlap
                    if overlap > state.pad_device_overlap:
                        state.pad_device_overlap = overlap
                        state.pad_device_class = str(getattr(auxiliary, "class_name", "display"))
            existing = self._pending_faces.get(track.track_id)
            needed = (
                self.needed_views(track.track_id, state.gallery_epoch_frame_index)
                if self.needed_views is not None
                else None
            )
            if existing is not None:
                existing.needed_views = needed
            identity_check_due = (
                state.locked_label is None
                or state.last_match_timestamp_ms is None
                or (
                    timestamp_ms - state.last_match_timestamp_ms
                    >= LOCKED_IDENTITY_RECHECK_SECONDS * 1000.0
                )
            )
            candidate_rank = state.rank_opportunity(
                geometry, bbox, score, needed, state.gallery_epoch_frame_index, timestamp_ms,
            )
            if not identity_check_due:
                touches_edge = (
                    min(bbox[0], bbox[1], frame.shape[1] - bbox[2], frame.shape[0] - bbox[3]) < 2
                )
                if candidate_rank[1] == 0 or touches_edge or (needed and not candidate_rank[0]):
                    continue
            if (
                existing is not None
                and candidate_rank <= existing.capture_rank
            ):
                continue
            if (
                existing is None
                and len(self._pending_faces) >= MAX_PENDING_FACES_PER_STREAM
                and (
                    state.locked_label is not None
                    or not any(item.evidence.locked_label is not None for item in self._pending_faces.values())
                )
            ):
                state.admission_rejections += 1
                continue
            copy_started = time.perf_counter()
            opportunity = copy_opportunity(frame, geometry)
            if (
                opportunity is not None
                and capture_scene is None
                and context_frame is not None
                and self.collection_interval is not None
            ):
                capture_scene = CaptureScene(context_frame.copy(), frame.shape[:2])
            copy_ms = (time.perf_counter() - copy_started) * 1000.0
            face_path_metrics["pose_face_ms"] += copy_ms
            if opportunity is None:
                state.last_face_rejection = "Pose face crop unavailable"
                continue
            anti_spoof_crop = None
            if self.anti_spoof_policy.enabled:
                pad_prepare_started = time.perf_counter()
                anti_spoof_crop = expanded_face_crop(
                    frame,
                    bbox,
                    scale=self.anti_spoof_policy.crop_scale,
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
                    face_bbox=bbox,
                    score=score,
                    selected_path="pose",
                    frame_index=frame_index,
                    timestamp_ms=timestamp_ms,
                    queue_entered_at_ms=time.monotonic() * 1_000.0,
                    track_epoch_frame_index=state.gallery_epoch_frame_index,
                    anti_spoof_crop=anti_spoof_crop,
                    anti_spoof_priority=anti_spoof_priority,
                    scene=capture_scene,
                    needed_views=needed,
                ),
            )
        return PreparedRecognition(
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            tracks=tracks,
            labels=labels,
            candidates=[],
            started_at=started_at,
            face_candidate_ms=face_path_metrics["pose_face_ms"],
            quality_ms=0.0,
            face_path_metrics=face_path_metrics,
            current_pose_face_bboxes=current_pose_face_bboxes,
        )

    @staticmethod
    def _store_best_face(
        target: dict[int, PendingFace],
        track_id: int,
        pending: PendingFace,
    ) -> tuple[str, PendingFace | None]:
        existing = target.get(track_id)
        if existing is not None:
            if (pending.pad_status == "live", pending.capture_rank) > (existing.pad_status == "live", existing.capture_rank):
                target[track_id] = pending
            return "existing", None
        if len(target) >= MAX_PENDING_FACES_PER_STREAM:
            if getattr(getattr(pending, "evidence", None), "locked_label", None) is not None:
                return "rejected", None
            locked_ids = [
                tid for tid, item in target.items()
                if getattr(getattr(item, "evidence", None), "locked_label", None) is not None
            ]
            if not locked_ids:
                return "rejected", None
            evict_id = min(locked_ids, key=lambda tid: target[tid].capture_rank)
            evicted = target.pop(evict_id)
            target[track_id] = pending
            return "added", evicted
        target[track_id] = pending
        return "added", None

    def _store_pending_face(self, track_id: int, pending: PendingFace) -> None:
        policy = self.anti_spoof_policy
        if not policy.enabled:
            status, evicted = self._store_best_face(self._pending_faces, track_id, pending)
            self._record_initial_admission(pending, status, evicted)
            return
        if pending.anti_spoof_crop is None:
            pending.evidence.last_face_rejection = "PAD crop unavailable"
            return
        status, evicted = self._store_best_face(self._pending_faces, track_id, pending)
        self._record_initial_admission(pending, status, evicted)

    @staticmethod
    def _record_initial_admission(
        pending: PendingFace,
        status: str,
        evicted: PendingFace | None,
    ) -> None:
        state = pending.evidence
        if status == "rejected":
            state.admission_rejections += 1
            return
        if status == "added" and state.first_admitted_frame_index is None:
            state.first_admitted_frame_index = int(pending.frame_index)
            state.first_admitted_timestamp_ms = float(pending.timestamp_ms)
        if evicted is not None:
            evicted.evidence.queue_evictions += 1

    def pending_face_count(self) -> int:
        return len(self._pending_faces) + len(self._approved_faces)


    def pending_anti_spoof_count(self) -> int:
        return len(self._pending_faces) if self.anti_spoof_policy.enabled else 0

    def approved_face_count(self) -> int:
        return len(self._approved_faces) if self.anti_spoof_policy.enabled else len(self._pending_faces)

    def progress_snapshot(self, *, now_ms: float) -> dict[str, Any]:
        """Return bounded recognition admission and retirement diagnostics."""
        queued = list(self._pending_faces.values()) + list(self._approved_faces.values())
        queue_ages = [
            max(0.0, float(now_ms) - float(item.queue_entered_at_ms))
            for item in queued
        ]
        unadmitted_ages = [
            max(0.0, float(now_ms) - float(state.first_eligible_timestamp_ms))
            for state in self.states.values()
            if state.locked_label is None
            and state.first_eligible_timestamp_ms is not None
            and state.first_admitted_timestamp_ms is None
        ]
        tracks = []
        for track_id, state in self.states.items():
            pending = self._approved_faces.get(track_id) or self._pending_faces.get(track_id)
            if track_id in self._approved_faces:
                work_status = "waiting_id"
            elif track_id in self._pending_faces:
                work_status = "waiting_pad" if self.anti_spoof_policy.enabled else "waiting_id"
            else:
                work_status = "confirmed" if state.locked_label is not None else "needs_crop"
            work_frame_index = None if pending is None else int(pending.frame_index)
            work_started_ms = (
                None if pending is None else float(pending.queue_entered_at_ms)
            )
            if (
                work_frame_index is None
                and state.locked_label is None
                and state.first_admitted_frame_index is None
                and state.first_eligible_frame_index is not None
            ):
                work_frame_index = int(state.first_eligible_frame_index)
                work_started_ms = state.first_eligible_timestamp_ms
            tracks.append(
                {
                    "track_id": int(track_id),
                    "is_known": state.locked_label is not None,
                    "face_work_status": work_status,
                    "first_seen_frame_index": state.first_seen_frame_index,
                    "first_eligible_frame_index": state.first_eligible_frame_index,
                    "first_admitted_frame_index": state.first_admitted_frame_index,
                    "face_work_frame_index": work_frame_index,
                    "face_work_age_ms": (
                        None
                        if work_started_ms is None
                        else round(max(0.0, float(now_ms) - float(work_started_ms)), 3)
                    ),
                    "pad_frame_index": state.pad_last_frame_index,
                    "match_frame_index": state.last_match_frame_index,
                    "admission_rejections": state.admission_rejections,
                    "queue_evictions": state.queue_evictions,
                }
            )
        return {
            "active_tracks": len(self.states),
            "unknown_tracks": sum(
                state.locked_label is None for state in self.states.values()
            ),
            "pending_pad": self.pending_anti_spoof_count(),
            "pending_id": self.approved_face_count(),
            "oldest_queue_age_ms": (
                None if not queue_ages else round(max(queue_ages), 3)
            ),
            "oldest_unadmitted_age_ms": (
                None if not unadmitted_ages else round(max(unadmitted_ages), 3)
            ),
            "pad_completed_tracks": sum(
                state.pad_last_frame_index is not None
                for state in self.states.values()
            ),
            "id_completed_tracks": sum(
                state.last_match_frame_index is not None
                for state in self.states.values()
            ),
            "admission_rejections": sum(
                state.admission_rejections for state in self.states.values()
            ),
            "queue_evictions": sum(
                state.queue_evictions for state in self.states.values()
            ),
            "tracks": tracks,
            "recent_retirements": [dict(row) for row in self._recent_retirements],
        }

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
        else:
            now_ms = time.monotonic() * 1_000.0
            priority_ids = [
                track_id for track_id in track_ids
                if self._pending_faces[track_id].evidence.locked_label is None
                or now_ms - self._pending_faces[track_id].queue_entered_at_ms >= 1_000.0
            ]
            if priority_ids:
                track_ids = priority_ids
        if self._last_pad_track_id in track_ids:
            start = track_ids.index(self._last_pad_track_id) + 1
            track_ids = track_ids[start:] + track_ids[:start]
        for track_id in track_ids:
            pending = self._pending_faces.get(track_id)
            if pending is None:
                continue
            state = pending.evidence
            crop = pending.anti_spoof_crop
            self._pending_faces.pop(track_id, None)
            if crop is None:
                state.last_face_rejection = "PAD crop unavailable"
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
        """Check this crop independently; a strong spoof blocks only this crop."""

        policy = self.anti_spoof_policy
        if not policy.enabled:
            raise RuntimeError("anti-spoof result supplied while PAD is disabled")
        state = candidate.evidence
        state.pad_checks += 1
        state.pad_last_live_score = float(result.live_score)
        state.pad_last_spoof_score = float(result.spoof_score)
        state.pad_last_frame_index = candidate.pending.frame_index
        state.pad_last_timestamp_ms = float(candidate.pending.timestamp_ms)
        strong_live = result.live_score >= policy.live_threshold
        strong_spoof = result.spoof_score >= policy.spoof_threshold

        if strong_live and result.live_score >= result.spoof_score:
            state.pad_status = "live"
        elif strong_spoof and result.spoof_score > result.live_score:
            state.pad_status = "spoof"
        else:
            state.pad_status = "ambiguous"

        candidate.pending.pad_status = state.pad_status
        candidate.pending.pad_live_score = float(result.live_score)
        identity_check_due = (
            state.locked_label is None
            or state.last_match_timestamp_ms is None
            or (
                float(candidate.pending.timestamp_ms)
                - float(state.last_match_timestamp_ms)
                >= LOCKED_IDENTITY_RECHECK_SECONDS * 1000.0
            )
        )
        if state.pad_status == "live" or (
            state.pad_status != "spoof" and identity_check_due
        ):
            candidate.pending.queue_entered_at_ms = time.monotonic() * 1_000.0
            if self.needed_views is not None:
                needed = self.needed_views(
                    candidate.track.track_id,
                    candidate.pending.track_epoch_frame_index,
                )
                candidate.pending.needed_views = needed
                existing_approved = self._approved_faces.get(candidate.track.track_id)
                if existing_approved is not None:
                    existing_approved.needed_views = needed
            status, evicted = self._store_best_face(
                self._approved_faces,
                candidate.track.track_id,
                candidate.pending,
            )
            if status == "rejected":
                state.admission_rejections += 1
            if evicted is not None:
                evicted.evidence.queue_evictions += 1
        self._refresh_retired_progress(candidate.track.track_id, state)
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
        now_ms = time.monotonic() * 1_000.0
        priority_ids = [
            track_id for track_id in track_ids
            if pending_faces[track_id].evidence.locked_label is None
            or now_ms - pending_faces[track_id].queue_entered_at_ms >= 1_000.0
        ]
        if priority_ids:
            track_ids = priority_ids
        if self._last_attempted_track_id in track_ids:
            start = track_ids.index(self._last_attempted_track_id) + 1
            track_ids = track_ids[start:] + track_ids[:start]
        for track_id in track_ids:
            pending = pending_faces.get(track_id)
            if pending is None:
                continue
            state = pending.evidence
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
                    track_epoch_frame_index=pending.track_epoch_frame_index,
                    pad_status=pending.pad_status,
                    pad_live_score=pending.pad_live_score,
                    scene=pending.scene,
                )
            opportunity = pending.opportunity
            materialize = getattr(self.face_embedder, "materialize_opportunity", None)
            if opportunity is None or materialize is None:
                continue
            detection = materialize(opportunity)
            metrics = detection.metrics
            state.last_face_quality_metrics = dict(metrics)
            state.last_face_confidence = detection.confidence
            state.last_face_blur = detection.blur_score
            state.last_face_brightness = detection.brightness_score
            state.last_face_bbox = pending.face_bbox
            state.last_face_track_bbox = pending.track.bbox
            state.last_face_frame_index = pending.frame_index
            state.face_checks += 1
            state.last_face_rejection = None
            return FaceCandidate(
                track=pending.track,
                evidence=state,
                detection=detection,
                selected_path=pending.selected_path,
                frame_index=pending.frame_index,
                timestamp_ms=pending.timestamp_ms,
                track_epoch_frame_index=pending.track_epoch_frame_index,
                pad_status=pending.pad_status,
                pad_live_score=pending.pad_live_score,
                scene=pending.scene,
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
        state.last_match_timestamp_ms = candidate.timestamp_ms
        state.last_second_label = match.second_label
        state.last_second_score = match.second_score
        state.last_match_margin = match.score_margin
        previous_gallery_epoch = state.gallery_epoch_frame_index
        self._apply_match(candidate.track.track_id, state, match)
        if (
            state.gallery_epoch_frame_index != previous_gallery_epoch
            and state.gallery_epoch_frame_index == candidate.frame_index
        ):
            candidate.track_epoch_frame_index = state.gallery_epoch_frame_index
        self._refresh_retired_progress(candidate.track.track_id, state)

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
        scores = state.scores_by_label.get(match.best_label, [])
        state.scores_by_label = {match.best_label: scores}
        scores.append(match.best_score)
        required = max(1, int(self.config.face.min_track_face_hits))
        if len(scores) < required:
            state.decision_status = "hold"
            state.decision_reason = f"Need {required - len(scores)} more strong sample(s)"
            return True
        if self.states.get(track_id) is not state:
            state.locked_label = match.best_label
            state.locked_score = sum(scores) / len(scores)
            state.decision_status = "accepted"
            state.decision_label = state.locked_label
            state.decision_score = state.locked_score
            state.decision_reason = "Accepted source face after tracker retirement"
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
        self._pending_faces.pop(track_id, None)
        self._approved_faces.pop(track_id, None)
        return True

    def _apply_locked_match(
        self,
        track_id: int,
        state: IdentityEvidence,
        match: Any,
    ) -> bool:
        """Reverify a locked identity without letting one sample relabel it."""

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
            del scores[:-8]
            state.locked_score = sum(scores) / len(scores)
            if self.states.get(track_id) is state:
                self._localize_hard_identity(
                    label=locked_label, track_id=track_id, score=state.locked_score
                )
            state.decision_status = "accepted"
            state.decision_label = locked_label
            state.decision_score = state.locked_score
            state.decision_reason = "Locked identity reverified"
            return True
        if strong_match and match.best_label != locked_label:
            contradicted_by = str(match.best_label)
            if state.last_match_frame_index is not None:
                state.gallery_epoch_frame_index = int(state.last_match_frame_index)
            self._unlocalize_hard_identity(
                label=locked_label, track_id=track_id, score=state.locked_score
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
            return False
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
        track_id = track.track_id
        state = self.states.get(track_id)
        if state is None:
            state = self._state_for(track)
        face_age = prepared.frame_index - state.last_face_frame_index
        if track_id in self._approved_faces:
            face_work_status = "waiting_id"
        elif track_id in self._pending_faces:
            face_work_status = "waiting_pad" if self.anti_spoof_policy.enabled else "waiting_id"
        else:
            face_work_status = "confirmed" if state.locked_label is not None else "needs_crop"
        last_face_bbox = state.last_face_bbox
        if last_face_bbox is None or face_age == 0:
            metering_face = last_face_bbox
        else:
            metering_face = _project_face(
                last_face_bbox,
                state.last_face_track_bbox,
                track.bbox,
            )
        quality_metrics = state.last_face_quality_metrics
        return RecognitionSnapshot(
            track_id=track_id,
            frame_index=prepared.frame_index,
            timestamp_ms=prepared.timestamp_ms,
            bbox=track.bbox,
            confidence=track.confidence,
            label=prepared.labels[track_id],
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
            face_bbox=last_face_bbox,
            metering_face_bbox=metering_face,
            face_confidence=state.last_face_confidence,
            face_blur_score=state.last_face_blur,
            face_brightness_score=state.last_face_brightness,
            face_quality_metrics=dict(quality_metrics) if quality_metrics else {},
            face_capture=state.face_capture,
            face_rejection_reason=state.last_face_rejection,
            face_work_status=face_work_status,
            face_checks=state.face_checks,
            pad_status=state.pad_status,
            pad_checks=state.pad_checks,
            pad_frame_index=state.pad_last_frame_index,
            pad_live_score=state.pad_last_live_score,
            pad_spoof_score=state.pad_last_spoof_score,
            pad_device_overlap=state.pad_device_overlap,
            pad_device_class=state.pad_device_class,
            pose_keypoints=track.pose_keypoints,
            pose_direction=track.pose_direction,
            face_age_frames=(None if state.last_face_frame_index < 0 else max(0, face_age)),
            association_stage=track.association_stage,
            association_cost=track.association_cost,
            association_margin=track.association_margin,
            association_reciprocal=track.association_reciprocal,
            association_ambiguous=track_association_is_ambiguous(track, minimum_margin=0.0),
            current_pose_face_bbox=prepared.current_pose_face_bboxes.get(track_id),
        )

    def close(self) -> None:
        self.states.clear()
        self.hard_identities.clear()
        self._pending_faces.clear()
        self._approved_faces.clear()
        self._recent_retirements.clear()
