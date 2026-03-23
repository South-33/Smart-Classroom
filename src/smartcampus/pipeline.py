from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np

from .backends.insightface_embedder import InsightFaceEmbedder
from .backends.opencv_sface_embedder import OpenCvSFaceEmbedder
from .backends.ultralytics_tracker import UltralyticsTrackerBackend
from .config import AppConfig
from .doorway import DoorwayStateMachine
from .identity import EnrollmentStore
from .types import DoorEvent, FaceObservation, FaceSearchResult, IdentityState, PersonTrack, TrackSnapshot
from .utils import clamp_box

PREFERRED_CAMERA_MODES: tuple[tuple[int, int], ...] = (
    (1920, 1080),
    (1280, 720),
    (960, 540),
    (640, 480)
)


def _frame_has_signal(frame: np.ndarray | None) -> bool:
    if frame is None or frame.size == 0:
        return False
    return bool(frame.max() > 4 or frame.mean() > 1.0)


def configure_camera_capture(capture: cv2.VideoCapture) -> cv2.VideoCapture:
    for width, height in PREFERRED_CAMERA_MODES:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        for _ in range(4):
            ok, frame = capture.read()
            if not ok:
                continue
            if _frame_has_signal(frame):
                return capture
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, PREFERRED_CAMERA_MODES[-1][0])
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, PREFERRED_CAMERA_MODES[-1][1])
    return capture


def open_video_capture(source: int | str) -> cv2.VideoCapture:
    if isinstance(source, str):
        return cv2.VideoCapture(source)

    if hasattr(cv2, "CAP_MSMF"):
        capture = cv2.VideoCapture(source, cv2.CAP_MSMF)
        if capture.isOpened():
            return configure_camera_capture(capture)
        capture.release()

    if hasattr(cv2, "CAP_DSHOW"):
        capture = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if capture.isOpened():
            return configure_camera_capture(capture)
        capture.release()

    return configure_camera_capture(cv2.VideoCapture(source))


class DoorwayPipeline:
    def __init__(self, config: AppConfig, enrollment_store: EnrollmentStore) -> None:
        self.config = config
        self.enrollment_store = enrollment_store
        self.tracker = UltralyticsTrackerBackend(
            model_name=config.model.yolo_model,
            tracker_name=config.model.tracker,
            confidence=config.model.person_confidence
        )
        self.face_embedder = self._build_face_embedder(config)
        self.doorway = DoorwayStateMachine(config.doorway)
        self.identity_states: dict[int, IdentityState] = {}
        self.next_guest_number = 1

    def _build_face_embedder(self, config: AppConfig):
        if config.model.face_backend == "opencv_sface":
            return OpenCvSFaceEmbedder(
                detector_model=config.model.opencv_face_detector,
                recognizer_model=config.model.opencv_face_recognizer,
                face_config=config.face
            )
        return InsightFaceEmbedder(
            det_size=config.model.face_det_size,
            providers=config.model.face_providers,
            face_config=config.face
        )

    def _identity_state(self, track_id: int) -> IdentityState:
        if track_id not in self.identity_states:
            guest_label = f"Guest-{self.next_guest_number}"
            self.next_guest_number += 1
            self.identity_states[track_id] = IdentityState(guest_label=guest_label)
        return self.identity_states[track_id]

    def _sample_state(self, state: IdentityState, frame_index: int) -> tuple[str, int | None]:
        if state.last_face_frame_index < 0:
            return "none", None
        sample_age_frames = frame_index - state.last_face_frame_index
        if sample_age_frames <= 0:
            return "live", 0
        return "stale", sample_age_frames

    def _face_search_regions(
        self,
        bbox: tuple[int, int, int, int],
        frame_width: int,
        frame_height: int
    ) -> list[tuple[int, int, int, int]]:
        x1, y1, x2, y2 = clamp_box(bbox, frame_width, frame_height)
        width = x2 - x1
        height = y2 - y1
        if width <= 0 or height <= 0:
            return []

        regions: list[tuple[int, int, int, int]] = []
        head_region_height = max(
            self.config.face.min_face_size,
            min(height, int(round(height * 0.72)))
        )
        if head_region_height < height:
            regions.append((x1, y1, x2, y1 + head_region_height))
        regions.append((x1, y1, x2, y2))
        return regions

    def _search_track_face(
        self,
        frame: np.ndarray,
        bbox: tuple[int, int, int, int]
    ) -> FaceSearchResult:
        frame_height, frame_width = frame.shape[:2]
        regions = self._face_search_regions(bbox, frame_width, frame_height)
        if not regions:
            return FaceSearchResult(observation=None, rejection_reason="Track crop unavailable")

        best_rejection_reason: str | None = None
        rejection_priority = {
            "Track crop unavailable": 5,
            "Face too blurry": 4,
            "Face confidence below minimum": 3,
            "Track crop too dark for a usable face": 2,
            "Face too small": 1,
            "No face detected in track crop": 0
        }

        for region_x1, region_y1, region_x2, region_y2 in regions:
            crop = frame[region_y1:region_y2, region_x1:region_x2]
            if crop.size == 0:
                best_rejection_reason = "Track crop unavailable"
                continue

            search_result = self.face_embedder.best_face(crop)
            observation = search_result.observation
            if observation is not None:
                face_x1, face_y1, face_x2, face_y2 = observation.bbox
                return FaceSearchResult(
                    observation=FaceObservation(
                        embedding=np.array(observation.embedding, dtype=np.float32, copy=True),
                        confidence=observation.confidence,
                        bbox=(
                            region_x1 + face_x1,
                            region_y1 + face_y1,
                            region_x1 + face_x2,
                            region_y1 + face_y2
                        ),
                        blur_score=observation.blur_score,
                        brightness_score=observation.brightness_score,
                        crop=observation.crop,
                        pose=observation.pose
                    ),
                    rejection_reason=None
                )

            reason = search_result.rejection_reason
            if reason is None:
                continue
            if best_rejection_reason is None or rejection_priority.get(reason, -1) > rejection_priority.get(best_rejection_reason, -1):
                best_rejection_reason = reason

        return FaceSearchResult(observation=None, rejection_reason=best_rejection_reason)

    def _set_decision(
        self,
        state: IdentityState,
        status: str,
        label: str | None,
        score: float | None,
        reason: str
    ) -> None:
        state.decision_status = status
        state.decision_label = label
        state.decision_score = score
        state.decision_reason = reason

    def _leading_evidence(self, state: IdentityState) -> tuple[str | None, float | None, int]:
        if not state.strong_match_scores:
            return None, None, 0

        winner_label = None
        winner_count = -1
        winner_average = -1.0
        for label, scores in state.strong_match_scores.items():
            if not scores:
                continue
            count = len(scores)
            average = float(sum(scores) / count)
            if count > winner_count or (count == winner_count and average > winner_average):
                winner_label = label
                winner_count = count
                winner_average = average

        if winner_label is None:
            return None, None, 0
        return winner_label, winner_average, winner_count

    def _update_decision_from_match(self, state: IdentityState, match) -> None:
        if state.locked_label is not None:
            self._set_decision(
                state,
                status="accepted",
                label=state.locked_label,
                score=state.locked_score,
                reason="Accepted after repeated strong face matches"
            )
            return

        if match.status == "incompatible_backend":
            self._set_decision(state, "unknown", None, None, "Enrollment memory uses a different face backend")
            return
        if match.status == "no_enrollment":
            self._set_decision(state, "unknown", None, None, "No enrollment memory loaded for this backend")
            return
        if match.best_label is None or match.best_score is None:
            self._set_decision(state, "unknown", None, None, "No usable face match yet")
            return

        state.tentative_label = match.best_label
        state.tentative_score = match.best_score

        if match.best_score < self.config.face.hold_threshold:
            self._set_decision(state, "unknown", None, match.best_score, "Best match is still below the hold threshold")
            return

        if (
            match.second_label is not None
            and match.score_margin is not None
            and match.score_margin < self.config.face.match_margin
        ):
            self._set_decision(
                state,
                "hold",
                match.best_label,
                match.best_score,
                f"Need clearer separation from {match.second_label}"
            )
            return

        if match.best_score < self.config.face.match_threshold:
            self._set_decision(state, "hold", match.best_label, match.best_score, "Need a stronger match score before accepting")
            return

        state.known_labels.append(match.best_label)
        state.known_scores.append(match.best_score)
        state.strong_match_scores.setdefault(match.best_label, []).append(match.best_score)

        if state.best_seen_score is None or match.best_score > state.best_seen_score:
            state.best_seen_score = match.best_score
            state.best_seen_label = match.best_label

        winner_label, winner_average, winner_count = self._leading_evidence(state)
        if winner_label is None or winner_average is None:
            self._set_decision(state, "hold", match.best_label, match.best_score, "Collecting strong face evidence")
            return

        if winner_count >= self.config.face.min_track_face_hits:
            state.locked_label = winner_label
            state.locked_score = winner_average
            self._set_decision(
                state,
                "accepted",
                winner_label,
                winner_average,
                "Accepted after repeated strong face matches"
            )
            return

        remaining = self.config.face.min_track_face_hits - winner_count
        self._set_decision(
            state,
            "hold",
            winner_label,
            winner_average,
            f"Need {remaining} more strong sample{'s' if remaining != 1 else ''} to accept"
        )

    def _update_identity(self, frame: np.ndarray, track: PersonTrack, frame_index: int) -> str:
        state = self._identity_state(track.track_id)
        if state.locked_label is not None:
            self._set_decision(
                state,
                "accepted",
                state.locked_label,
                state.locked_score,
                "Accepted after repeated strong face matches"
            )
            return state.locked_label
        if (
            self.config.face.max_face_checks_per_track is not None
            and state.face_checks >= self.config.face.max_face_checks_per_track
        ):
            return state.guest_label
        if frame_index % self.config.face.face_check_interval != 0:
            return state.guest_label

        search_result = self._search_track_face(frame, track.bbox)
        state.face_checks += 1
        state.last_face_rejection_reason = search_result.rejection_reason
        observation = search_result.observation
        if observation is None:
            return state.guest_label

        face_x1, face_y1, face_x2, face_y2 = observation.bbox
        state.last_face_embedding = np.array(observation.embedding, dtype=np.float32, copy=True)
        state.last_face_pose = observation.pose
        state.last_face_confidence = observation.confidence
        state.last_face_blur_score = observation.blur_score
        state.last_face_brightness_score = observation.brightness_score
        state.last_face_frame_index = frame_index
        state.last_face_bbox = (face_x1, face_y1, face_x2, face_y2)

        match = self.enrollment_store.match(
            observation.embedding,
            self.config.face.match_threshold,
            self.face_embedder.backend_id
        )
        state.last_match_label = match.best_label
        state.last_match_score = match.best_score
        state.last_second_match_label = match.second_label
        state.last_second_match_score = match.second_score
        state.last_match_margin = match.score_margin
        state.last_match_status = match.status
        state.face_hits += 1
        self._update_decision_from_match(state, match)

        if state.locked_label is not None:
            return state.locked_label

        return state.guest_label

    def process_frame(
        self,
        frame: np.ndarray,
        frame_index: int,
        timestamp_ms: float
    ) -> tuple[np.ndarray, list[TrackSnapshot], list[DoorEvent]]:
        tracks = self.tracker.track(frame)
        rendered = frame.copy()
        snapshots: list[TrackSnapshot] = []
        events: list[DoorEvent] = []
        for track in tracks:
            label = self._update_identity(frame, track, frame_index)
            state = self._identity_state(track.track_id)
            display_label = label
            if state.decision_status == "hold" and state.decision_label:
                display_label = f"{state.decision_label}?"
            sample_state, sample_age_frames = self._sample_state(state, frame_index)
            event = self.doorway.update(
                track=track,
                frame_width=frame.shape[1],
                frame_height=frame.shape[0],
                label=label,
                frame_index=frame_index,
                timestamp_ms=timestamp_ms
            )
            self._draw_track(rendered, track, display_label)
            if event is not None:
                self._draw_event(rendered, event)
                events.append(event)

            if state.last_face_bbox is not None and sample_age_frames == 0:
                self._draw_face_box(rendered, state.last_face_bbox)

            snapshots.append(
                TrackSnapshot(
                    track_id=track.track_id,
                    frame_index=frame_index,
                    timestamp_ms=timestamp_ms,
                    bbox=track.bbox,
                    confidence=track.confidence,
                    label=label,
                    is_known=state.locked_label is not None,
                    candidate_label=None if state.locked_label is not None else state.last_match_label,
                    candidate_score=None if state.locked_label is not None else state.last_match_score,
                    second_candidate_label=state.last_second_match_label,
                    second_candidate_score=state.last_second_match_score,
                    candidate_margin=state.last_match_margin,
                    decision_status=state.decision_status,
                    decision_label=state.decision_label,
                    decision_score=state.decision_score,
                    decision_reason=state.decision_reason,
                    face_confidence=state.last_face_confidence,
                    face_blur_score=state.last_face_blur_score,
                    face_brightness_score=state.last_face_brightness_score,
                    face_match_score=state.last_match_score,
                    face_match_status=state.last_match_status,
                    face_rejection_reason=state.last_face_rejection_reason,
                    pose_bucket=None if state.last_face_pose is None else state.last_face_pose.bucket,
                    pose_verified=False if state.last_face_pose is None else state.last_face_pose.verified,
                    pose_yaw_deg=None if state.last_face_pose is None else state.last_face_pose.yaw_deg,
                    pose_pitch_deg=None if state.last_face_pose is None else state.last_face_pose.pitch_deg,
                    pose_roll_deg=None if state.last_face_pose is None else state.last_face_pose.roll_deg,
                    pose_face_size=None if state.last_face_pose is None else state.last_face_pose.face_size,
                    pose_reason=None if state.last_face_pose is None else state.last_face_pose.reason,
                    face_hits=state.face_hits,
                    face_checks=state.face_checks,
                    face_checks_limit=self.config.face.max_face_checks_per_track,
                    face_checks_exhausted=(
                        self.config.face.max_face_checks_per_track is not None
                        and state.face_checks >= self.config.face.max_face_checks_per_track
                    ),
                    registerable=state.last_face_embedding is not None,
                    sample_state=sample_state,
                    sample_age_frames=sample_age_frames,
                    face_bbox=state.last_face_bbox,
                    embedding_backend=None if state.last_face_embedding is None else self.face_embedder.backend_id,
                    embedding=None if state.last_face_embedding is None else np.array(state.last_face_embedding, copy=True)
                )
            )

        self._draw_zones(rendered)
        self._draw_status(rendered)
        return rendered, snapshots, events

    def process_source(
        self,
        source: str,
        output_video: str | None = None,
        events_path: str | None = None,
        display: bool = False,
        should_stop: Callable[[], bool] | None = None,
        on_frame_processed: Callable[[np.ndarray, list[TrackSnapshot], list[DoorEvent], int, float], None] | None = None,
        on_rendered_frame: Callable[[np.ndarray, int, float], None] | None = None,
        on_tracks: Callable[[list[TrackSnapshot]], None] | None = None
    ) -> None:
        is_camera = source.isdigit()
        capture_source: int | str = int(source) if is_camera else source
        capture = self._open_capture(capture_source)
        if not capture.isOpened():
            raise RuntimeError(f"Unable to open source: {source}")

        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        writer = None
        if output_video is not None:
            target = Path(output_video)
            target.parent.mkdir(parents=True, exist_ok=True)
            writer_target = target
        else:
            writer_target = None

        event_file = None
        if events_path is not None:
            target = Path(events_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            event_file = target.open("w", encoding="utf-8")

        frame_index = 0
        try:
            while True:
                if should_stop is not None and should_stop():
                    break

                ok, frame = capture.read()
                if not ok:
                    if frame_index == 0:
                        raise RuntimeError(f"Unable to read frames from source: {source}")
                    break

                timestamp_ms = (frame_index / fps) * 1000.0

                if writer is None and writer_target is not None:
                    frame_height, frame_width = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        str(writer_target),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (frame_width, frame_height)
                    )

                rendered, snapshots, frame_events = self.process_frame(frame, frame_index, timestamp_ms)
                if event_file is not None:
                    for event in frame_events:
                        event_file.write(json.dumps(asdict(event)) + "\n")
                if on_frame_processed is not None:
                    on_frame_processed(rendered, snapshots, frame_events, frame_index, timestamp_ms)
                else:
                    if on_rendered_frame is not None:
                        on_rendered_frame(rendered, frame_index, timestamp_ms)
                    if on_tracks is not None:
                        on_tracks(snapshots)

                if writer is not None:
                    writer.write(rendered)
                if display:
                    cv2.imshow("SmartCampus Doorway", rendered)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                frame_index += 1
        finally:
            capture.release()
            if writer is not None:
                writer.release()
            if event_file is not None:
                event_file.close()
            if display:
                cv2.destroyAllWindows()

    def _open_capture(self, source: int | str) -> cv2.VideoCapture:
        return open_video_capture(source)

    def _draw_track(self, frame: np.ndarray, track: PersonTrack, label: str) -> None:
        x1, y1, x2, y2 = track.bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)
        cv2.putText(
            frame,
            f"{label} #{track.track_id}",
            (x1, max(24, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

    def _draw_face_box(self, frame: np.ndarray, face_bbox: tuple[int, int, int, int]) -> None:
        x1, y1, x2, y2 = face_bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 80, 80), 2)

    def _draw_zones(self, frame: np.ndarray) -> None:
        height, width = frame.shape[:2]
        if self.config.doorway.axis == "y":
            outside_y = int(self.config.doorway.outside_max * height)
            inside_y = int(self.config.doorway.inside_min * height)
            cv2.line(frame, (0, outside_y), (width, outside_y), (255, 255, 0), 2)
            cv2.line(frame, (0, inside_y), (width, inside_y), (0, 255, 0), 2)
        else:
            outside_x = int(self.config.doorway.outside_max * width)
            inside_x = int(self.config.doorway.inside_min * width)
            cv2.line(frame, (outside_x, 0), (outside_x, height), (255, 255, 0), 2)
            cv2.line(frame, (inside_x, 0), (inside_x, height), (0, 255, 0), 2)

    def _draw_status(self, frame: np.ndarray) -> None:
        cv2.putText(
            frame,
            f"Occupancy: {self.doorway.occupancy}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    def _draw_event(self, frame: np.ndarray, event: DoorEvent) -> None:
        cv2.putText(
            frame,
            f"{event.direction.upper()}: {event.label}",
            (20, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 180, 255),
            2
        )
