from __future__ import annotations

import numpy as np

from smartcampus.config import AppConfig, CameraConfig, DoorwayConfig, FaceConfig, ModelConfig
from smartcampus.doorway import DoorwayStateMachine
from smartcampus.pipeline import DoorwayPipeline
from smartcampus.types import FaceObservation, FacePose, FaceSearchResult, MatchResult, PersonTrack


class FakeFaceEmbedder:
    backend_id = "insightface-buffalo_l"

    def __init__(self) -> None:
        self.calls = 0

    def best_face(self, _frame: np.ndarray) -> FaceSearchResult:
        self.calls += 1
        return FaceSearchResult(
            observation=FaceObservation(
                embedding=np.array([1.0, 0.0], dtype=np.float32),
                confidence=0.9,
                bbox=(0, 0, 80, 80),
                blur_score=100.0,
                brightness_score=128.0,
                crop=np.zeros((80, 80, 3), dtype=np.uint8)
            ),
            rejection_reason=None
        )


class FakeEnrollmentStore:
    def match(self, _embedding: np.ndarray, _threshold: float, _embedding_backend: str) -> MatchResult:
        return MatchResult(
            best_label=None,
            best_score=None,
            second_label=None,
            second_score=None,
            score_margin=None,
            accepted_label=None,
            is_known=False,
            status="no_enrollment"
        )


class HeadFocusedFaceEmbedder:
    backend_id = "insightface-buffalo_l"

    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def best_face(self, frame: np.ndarray) -> FaceSearchResult:
        self.calls.append(frame.shape[:2])
        height, width = frame.shape[:2]
        if height >= 170:
            return FaceSearchResult(observation=None, rejection_reason="No face detected in track crop")
        return FaceSearchResult(
            observation=FaceObservation(
                embedding=np.array([1.0, 0.0], dtype=np.float32),
                confidence=0.91,
                bbox=(10, 20, min(width, 90), min(height, 110)),
                blur_score=90.0,
                brightness_score=120.0,
                crop=np.zeros((80, 80, 3), dtype=np.uint8)
            ),
            rejection_reason=None
        )


class PosedFaceEmbedder:
    backend_id = "insightface-buffalo_l"

    def best_face(self, _frame: np.ndarray) -> FaceSearchResult:
        return FaceSearchResult(
            observation=FaceObservation(
                embedding=np.array([1.0, 0.0], dtype=np.float32),
                confidence=0.93,
                bbox=(12, 18, 92, 108),
                blur_score=110.0,
                brightness_score=126.0,
                crop=np.zeros((80, 80, 3), dtype=np.uint8),
                pose=FacePose(
                    yaw_deg=-17.5,
                    pitch_deg=3.2,
                    roll_deg=1.4,
                    face_size=80,
                    bucket="left",
                    verified=True,
                    reason="Left pose verified"
                )
            ),
            rejection_reason=None
        )


class SequenceTracker:
    def __init__(self, frames: list[list[PersonTrack]]) -> None:
        self.frames = frames
        self.index = 0

    def track(self, _frame: np.ndarray) -> list[PersonTrack]:
        current = self.frames[min(self.index, len(self.frames) - 1)]
        self.index += 1
        return current


def test_identity_updates_continue_without_face_check_cap() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None),
        camera=CameraConfig()
    )
    pipeline.enrollment_store = FakeEnrollmentStore()
    pipeline.face_embedder = FakeFaceEmbedder()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1

    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    track = PersonTrack(track_id=1, bbox=(10, 10, 170, 170), confidence=0.8)

    for frame_index in range(15):
        pipeline._update_identity(frame, track, frame_index)

    state = pipeline._identity_state(track.track_id)
    assert state.face_checks == 15
    assert state.face_hits == 15
    assert pipeline.face_embedder.calls == 15


def test_identity_search_prefers_head_focused_crop_for_face_detection() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None, min_face_size=70),
        camera=CameraConfig()
    )
    pipeline.enrollment_store = FakeEnrollmentStore()
    pipeline.face_embedder = HeadFocusedFaceEmbedder()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1

    frame = np.zeros((240, 240, 3), dtype=np.uint8)
    track = PersonTrack(track_id=1, bbox=(10, 10, 170, 210), confidence=0.8)

    pipeline._update_identity(frame, track, 0)

    state = pipeline._identity_state(track.track_id)
    assert state.face_checks == 1
    assert state.face_hits == 1
    assert pipeline.face_embedder.calls == [(144, 160)]
    assert state.last_face_bbox == (20, 30, 100, 120)


def test_identity_updates_capture_pose_state() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None),
        camera=CameraConfig()
    )
    pipeline.enrollment_store = FakeEnrollmentStore()
    pipeline.face_embedder = PosedFaceEmbedder()
    pipeline.doorway = DoorwayStateMachine(DoorwayConfig())
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1

    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    track = PersonTrack(track_id=1, bbox=(10, 10, 170, 170), confidence=0.8)
    pipeline.tracker = type("StaticTracker", (), {"track": lambda self, _frame: [track]})()

    pipeline._update_identity(frame, track, 0)

    state = pipeline._identity_state(track.track_id)
    assert state.last_face_pose is not None
    assert state.last_face_pose.bucket == "left"
    rendered, snapshots, _events = pipeline.process_frame(frame, 0, 0.0)
    assert rendered.shape == frame.shape
    assert snapshots[0].pose_bucket == "left"
    assert snapshots[0].pose_verified is True


def test_guest_label_reuses_recent_track_after_short_fragmentation() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None),
        camera=CameraConfig()
    )
    pipeline.enrollment_store = FakeEnrollmentStore()
    pipeline.face_embedder = FakeFaceEmbedder()
    pipeline.doorway = DoorwayStateMachine(DoorwayConfig())
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.active_enrollment_track_ids = set()
    pipeline.last_active_track_ids = set()
    pipeline.last_track_boxes = {}
    pipeline.recent_guest_tracks = {}
    pipeline.tracker = SequenceTracker(
        [
            [PersonTrack(track_id=1, bbox=(10, 10, 170, 170), confidence=0.8)],
            [PersonTrack(track_id=2, bbox=(18, 12, 176, 174), confidence=0.81)]
        ]
    )

    frame = np.zeros((220, 220, 3), dtype=np.uint8)
    _rendered0, snapshots0, _events0 = pipeline.process_frame(frame, 0, 0.0)
    _rendered1, snapshots1, _events1 = pipeline.process_frame(frame, 1, 33.3)

    assert snapshots0[0].label == "Guest-1"
    assert snapshots1[0].label == "Guest-1"
    assert pipeline.identity_states[2].guest_label == "Guest-1"
    assert pipeline.identity_states[2].face_hits == 2


def test_guest_label_does_not_reuse_for_far_apart_new_track() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None),
        camera=CameraConfig()
    )
    pipeline.enrollment_store = FakeEnrollmentStore()
    pipeline.face_embedder = FakeFaceEmbedder()
    pipeline.doorway = DoorwayStateMachine(DoorwayConfig())
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.active_enrollment_track_ids = set()
    pipeline.last_active_track_ids = set()
    pipeline.last_track_boxes = {}
    pipeline.recent_guest_tracks = {}
    pipeline.tracker = SequenceTracker(
        [
            [PersonTrack(track_id=1, bbox=(10, 10, 120, 170), confidence=0.8)],
            [PersonTrack(track_id=2, bbox=(150, 20, 210, 180), confidence=0.81)]
        ]
    )

    frame = np.zeros((240, 240, 3), dtype=np.uint8)
    _rendered0, snapshots0, _events0 = pipeline.process_frame(frame, 0, 0.0)
    _rendered1, snapshots1, _events1 = pipeline.process_frame(frame, 1, 33.3)

    assert snapshots0[0].label == "Guest-1"
    assert snapshots1[0].label == "Guest-2"
