from __future__ import annotations

import numpy as np
import pytest
import cv2
import time
from types import SimpleNamespace

from smartcampus.config import AppConfig, CameraConfig, DoorwayConfig, FaceConfig, GuestMemoryConfig, LivenessConfig, ModelConfig
from smartcampus.guest_memory import GuestMemoryStore, GuestProfile, GuestSample
from smartcampus.identity import EnrollmentStore
from smartcampus.passage_counter import DoorPassageCounter, PassageSample
import smartcampus.pipeline as pipeline_module
from smartcampus.pipeline import CaptureNegotiation, DoorwayPipeline, _FrameFreshnessMonitor, normalize_camera_frame
from smartcampus.types import FaceObservation, FacePose, FaceSearchResult, IdentityState, MatchResult, PersonTrack


def _quality_crop(size: int = 96) -> np.ndarray:
    rng = np.random.default_rng(1729 + size)
    gray = rng.integers(45, 215, size=(size, size), dtype=np.uint8)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return np.repeat(gray[:, :, None], 3, axis=2)


def _quality_landmarks(x: int = 0, y: int = 0) -> np.ndarray:
    return np.asarray(
        [
            (x + 22, y + 28),
            (x + 58, y + 28),
            (x + 40, y + 48),
            (x + 27, y + 70),
            (x + 55, y + 70),
        ],
        dtype=np.float32,
    )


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
                crop=_quality_crop(80),
                landmarks=_quality_landmarks(),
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


class AcceptingEnrollmentStore:
    def __init__(self) -> None:
        self.calls = 0

    def match(self, _embedding: np.ndarray, _threshold: float, _embedding_backend: str) -> MatchResult:
        self.calls += 1
        return MatchResult(
            best_label="South",
            best_score=0.9,
            second_label=None,
            second_score=None,
            score_margin=None,
            accepted_label="South",
            is_known=True,
            status="matched",
        )


class TwoHitEnrollmentStore:
    def __init__(self) -> None:
        self.calls = 0

    def match(self, _embedding: np.ndarray, _threshold: float, _embedding_backend: str) -> MatchResult:
        self.calls += 1
        if self.calls == 1:
            return MatchResult(
                best_label="South",
                best_score=0.58,
                second_label=None,
                second_score=None,
                score_margin=None,
                accepted_label=None,
                is_known=False,
                status="below_threshold",
            )
        return MatchResult(
            best_label="South",
            best_score=0.9,
            second_label=None,
            second_score=None,
            score_margin=None,
            accepted_label="South",
            is_known=True,
            status="matched",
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
                crop=_quality_crop(80),
                landmarks=_quality_landmarks(10, 20),
            ),
            rejection_reason=None
        )


class NoFaceBatchEmbedder:
    backend_id = "adaface-ir101"

    def __init__(self) -> None:
        self.detect_calls = 0

    def detect_best(self, _frame: np.ndarray):
        self.detect_calls += 1
        return None, "No face detected in track crop"

    def embed_detections_batch(self, _dets: list[object]) -> list[FaceObservation]:
        raise AssertionError("No face detections should reach AdaFace embedding")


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
                crop=_quality_crop(80),
                pose=FacePose(
                    yaw_deg=-17.5,
                    pitch_deg=3.2,
                    roll_deg=1.4,
                    face_size=80,
                    bucket="left",
                    verified=True,
                    reason="Left pose verified"
                ),
                landmarks=_quality_landmarks(12, 18),
            ),
            rejection_reason=None
        )


class PadAwareFaceEmbedder:
    backend_id = "insightface-buffalo_l"

    def best_face(self, _frame: np.ndarray) -> FaceSearchResult:
        return FaceSearchResult(
            observation=FaceObservation(
                embedding=np.array([1.0, 0.0], dtype=np.float32),
                confidence=0.9,
                bbox=(10, 20, 80, 90),
                pad_bbox=(12, 24, 76, 86),
                blur_score=100.0,
                brightness_score=128.0,
                crop=_quality_crop(80),
                landmarks=_quality_landmarks(10, 20),
            ),
            rejection_reason=None,
        )


class FakeLivenessGate:
    def __init__(self) -> None:
        self.check_bboxes: list[tuple[int, int, int, int]] = []
        self.antispoof_bboxes: list[tuple[int, int, int, int]] = []
        self.variance_calls = 0

    def check(self, _frame: np.ndarray, face_bbox: tuple[int, int, int, int], _embedding: np.ndarray, _track_id: int):
        self.check_bboxes.append(face_bbox)
        return type(
            "Result",
            (),
            {"is_live": True, "status": "live", "antispoof_score": 0.9, "variance": 0.02, "reason": None},
        )()

    def check_antispoof(self, _frame: np.ndarray, face_bbox: tuple[int, int, int, int], _track_id: int):
        self.antispoof_bboxes.append(face_bbox)
        return type(
            "Result",
            (),
            {"is_live": True, "status": "live", "antispoof_score": 0.9, "variance": None, "reason": None},
        )()

    def check_variance(self, _embedding: np.ndarray, _track_id: int, *, antispoof_score: float | None = None):
        self.variance_calls += 1
        return type(
            "Result",
            (),
            {"is_live": True, "status": "live", "antispoof_score": antispoof_score, "variance": 0.02, "reason": None},
        )()

    def evict(self, _track_id: int) -> None:
        return None


class SpoofingLivenessGate(FakeLivenessGate):
    def check_antispoof(self, _frame: np.ndarray, face_bbox: tuple[int, int, int, int], _track_id: int):
        self.antispoof_bboxes.append(face_bbox)
        return type(
            "Result",
            (),
            {
                "is_live": False,
                "status": "spoof",
                "antispoof_score": 0.03,
                "variance": None,
                "reason": "anti-spoof 0.030 < 0.55",
            },
        )()


class FakeBatchDetection:
    def __init__(self) -> None:
        self.bbox = (5, 6, 85, 86)
        self.pad_bbox = (8, 9, 82, 83)
        self.confidence = 0.92
        self.blur_score = 110.0
        self.brightness_score = 126.0
        self.crop = _quality_crop(80)
        self.pose = None
        self.aligned = np.zeros((112, 112, 3), dtype=np.uint8)
        self.landmarks = _quality_landmarks(5, 6)


class BatchFaceEmbedder:
    backend_id = "adaface-ir101"

    def detect_best(self, _frame: np.ndarray):
        return FakeBatchDetection(), None

    def embed_detections_batch(self, dets: list[FakeBatchDetection]) -> list[FaceObservation]:
        return [
            FaceObservation(
                embedding=np.array([1.0, 0.0], dtype=np.float32),
                confidence=det.confidence,
                bbox=det.bbox,
                pad_bbox=det.pad_bbox,
                blur_score=det.blur_score,
            brightness_score=det.brightness_score,
            crop=det.crop,
            pose=det.pose,
            landmarks=det.landmarks,
        )
            for det in dets
        ]


class ShapeRecordingBatchEmbedder(BatchFaceEmbedder):
    def __init__(self) -> None:
        self.detect_shapes: list[tuple[int, int]] = []
        self.embed_calls = 0

    def detect_best(self, frame: np.ndarray):
        self.detect_shapes.append(frame.shape[:2])
        return FakeBatchDetection(), None

    def embed_detections_batch(self, dets: list[FakeBatchDetection]) -> list[FaceObservation]:
        self.embed_calls += len(dets)
        return super().embed_detections_batch(dets)


class BadThenGoodBatchFaceEmbedder(BatchFaceEmbedder):
    def __init__(self) -> None:
        self.detect_calls = 0
        self.embed_calls = 0

    def detect_best(self, _frame: np.ndarray):
        self.detect_calls += 1
        detection = FakeBatchDetection()
        if self.detect_calls == 1:
            detection.crop = np.full((80, 80, 3), 8, dtype=np.uint8)
        return detection, None

    def embed_detections_batch(self, dets: list[FakeBatchDetection]) -> list[FaceObservation]:
        self.embed_calls += len(dets)
        return super().embed_detections_batch(dets)


class TwoStepFaceEmbedder:
    backend_id = "adaface-ir101"

    def __init__(self) -> None:
        self.detect_calls = 0
        self.embed_calls = 0

    def detect_best(self, _frame: np.ndarray):
        self.detect_calls += 1
        return FakeBatchDetection(), None

    def embed_detection(self, det: FakeBatchDetection) -> FaceObservation:
        self.embed_calls += 1
        return FaceObservation(
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            confidence=det.confidence,
            bbox=det.bbox,
            pad_bbox=det.pad_bbox,
            blur_score=det.blur_score,
            brightness_score=det.brightness_score,
            crop=det.crop,
            pose=det.pose,
            landmarks=det.landmarks,
        )


class SequenceTracker:
    def __init__(self, frames: list[list[PersonTrack]]) -> None:
        self.frames = frames
        self.index = 0

    def track(self, _frame: np.ndarray) -> list[PersonTrack]:
        current = self.frames[min(self.index, len(self.frames) - 1)]
        self.index += 1
        return current


class ShapeRecordingTracker:
    last_non_person_detections: list = []

    def __init__(self, tracks: list[PersonTrack]) -> None:
        self.tracks = tracks
        self.shapes: list[tuple[int, int]] = []

    def track(self, frame: np.ndarray) -> list[PersonTrack]:
        self.shapes.append(frame.shape[:2])
        return self.tracks


def test_frame_freshness_monitor_counts_repeated_frames() -> None:
    monitor = _FrameFreshnessMonitor()
    frame_a = np.zeros((64, 64, 3), dtype=np.uint8)
    frame_b = frame_a.copy()
    frame_c = frame_a.copy()
    frame_c[0, 0, 1] = 255

    first = monitor.update(frame_a, 0.0)
    second = monitor.update(frame_b, 100.0)
    third = monitor.update(frame_c, 200.0)

    assert first["repeated_frames"] == 0
    assert second["repeated_frames"] == 1
    assert second["max_repeat_run"] == 1
    assert third["repeated_frames"] == 1
    assert third["unique_frames"] == 2
    assert third["total_frames"] == 3


def test_frame_freshness_monitor_uses_rolling_current_fps() -> None:
    monitor = _FrameFreshnessMonitor()

    result = None
    timestamp_ms = 0.0
    for index in range(61):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        frame[0, 0, 1] = index + 1
        result = monitor.update(frame, timestamp_ms)
        timestamp_ms += 1000.0 / 30.0

    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    frame[0, 0, 1] = 200
    result = monitor.update(frame, timestamp_ms + 1.0)

    assert result is not None
    assert 29.0 <= result["current_delivered_fps"] <= 31.0
    assert 29.0 <= result["current_unique_fps"] <= 31.0


def test_identity_updates_continue_without_face_check_cap() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None),
        camera=CameraConfig(),
        guest_memory=GuestMemoryConfig(enabled=False),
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
    assert state.last_face_track_bbox == track.bbox


def test_face_metering_bbox_follows_person_track_without_another_face_check() -> None:
    projected = DoorwayPipeline._project_face_bbox(
        (30, 20, 70, 60),
        (10, 10, 110, 210),
        (210, 30, 410, 430),
    )

    assert projected == (250, 50, 330, 130)


def test_locked_track_skips_face_pipeline_after_acceptance() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None, min_track_face_hits=1),
        camera=CameraConfig(),
        liveness=LivenessConfig(antispoof_enabled=True),
    )
    pipeline.enrollment_store = AcceptingEnrollmentStore()
    pipeline.face_embedder = TwoStepFaceEmbedder()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.active_enrollment_track_ids = set()
    pipeline.last_active_track_ids = set()
    pipeline.last_track_boxes = {}
    pipeline.recent_guest_tracks = {}
    pipeline.liveness_gate = FakeLivenessGate()
    pipeline.last_frame_breakdown = None
    pipeline.tracker = SequenceTracker(
        [
            [PersonTrack(track_id=7, bbox=(20, 20, 120, 180), confidence=0.8)],
            [PersonTrack(track_id=7, bbox=(22, 22, 122, 182), confidence=0.82)],
        ]
    )
    pipeline.doorway = DoorPassageCounter()

    frame = np.zeros((240, 240, 3), dtype=np.uint8)

    pipeline.process_frame(frame, 0, 0.0)
    first = dict(pipeline.last_frame_breakdown or {})
    pipeline.process_frame(frame, 1, 33.3)
    second = dict(pipeline.last_frame_breakdown or {})

    assert first["tracked_persons"] == 1
    assert first["locked_skip_tracks"] == 0
    assert first["face_checks_scheduled"] == 1
    assert first["face_detect_runs"] == 1
    assert first["face_detect_region_runs"] == 1
    assert first["antispoof_runs"] == 1
    assert first["embed_runs"] == 1
    assert first["variance_runs"] == 1
    assert first["match_runs"] == 1

    assert second["tracked_persons"] == 1
    assert second["locked_skip_tracks"] == 1
    assert second["face_checks_scheduled"] == 0
    assert second["face_detect_runs"] == 0
    assert second["face_detect_region_runs"] == 0
    assert second["antispoof_runs"] == 0
    assert second["embed_runs"] == 0
    assert second["variance_runs"] == 0
    assert second["match_runs"] == 0
    assert pipeline.face_embedder.detect_calls == 1
    assert pipeline.face_embedder.embed_calls == 1
    assert len(pipeline.liveness_gate.antispoof_bboxes) == 1
    assert pipeline.liveness_gate.variance_calls == 1


def test_locked_identity_reuses_state_after_short_tracker_gap() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.1),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None, min_track_face_hits=1),
        camera=CameraConfig(),
    )
    pipeline.enrollment_store = AcceptingEnrollmentStore()
    pipeline.face_embedder = TwoStepFaceEmbedder()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.active_enrollment_track_ids = set()
    pipeline.last_active_track_ids = set()
    pipeline.last_track_boxes = {}
    pipeline.recent_guest_tracks = {}
    pipeline.liveness_gate = FakeLivenessGate()
    pipeline.last_frame_breakdown = None
    pipeline.tracker = SequenceTracker(
        [
            [PersonTrack(track_id=7, bbox=(20, 20, 120, 180), confidence=0.8)],
            [],
            [PersonTrack(track_id=12, bbox=(22, 22, 122, 182), confidence=0.42)],
        ]
    )
    pipeline.doorway = DoorPassageCounter()

    frame = np.zeros((240, 240, 3), dtype=np.uint8)

    _rendered, first_snapshots, _events = pipeline.process_frame(frame, 0, 0.0)
    pipeline.process_frame(frame, 1, 33.3)
    _rendered, resumed_snapshots, _events = pipeline.process_frame(frame, 2, 66.6)
    resumed_breakdown = dict(pipeline.last_frame_breakdown or {})

    assert first_snapshots[0].label == "South"
    assert resumed_snapshots[0].track_id == 12
    assert resumed_snapshots[0].label == "South"
    assert resumed_snapshots[0].is_known is True
    assert resumed_breakdown["locked_skip_tracks"] == 1
    assert resumed_breakdown["face_detect_runs"] == 0
    assert pipeline.face_embedder.detect_calls == 1
    assert pipeline.face_embedder.embed_calls == 1


def test_face_check_cadence_is_per_track_not_global_modulo() -> None:
    pipeline = DoorwayPipeline(
        AppConfig(
            model=ModelConfig(face_backend="insightface"),
            doorway=DoorwayConfig(),
            face=FaceConfig(face_check_interval=2, max_face_checks_per_track=None),
            camera=CameraConfig(),
            guest_memory=GuestMemoryConfig(enabled=False),
            liveness=LivenessConfig(enabled=False),
        ),
        FakeEnrollmentStore(),
    )
    pipeline.enrollment_store = FakeEnrollmentStore()
    pipeline.face_embedder = FakeFaceEmbedder()
    frame = np.zeros((240, 240, 3), dtype=np.uint8)
    track = PersonTrack(track_id=7, bbox=(10, 10, 140, 180), confidence=0.92)

    pipeline._update_identity(frame, track, frame_index=1)
    pipeline._update_identity(frame, track, frame_index=2)
    pipeline._update_identity(frame, track, frame_index=3)

    state = pipeline.identity_states[track.track_id]
    assert pipeline.face_embedder.calls == 2
    assert state.face_checks == 2
    assert state.last_face_check_frame_index == 3


def test_face_check_cadence_uses_processed_frames_when_source_frames_jump() -> None:
    pipeline = DoorwayPipeline(
        AppConfig(
            model=ModelConfig(face_backend="insightface"),
            doorway=DoorwayConfig(),
            face=FaceConfig(face_check_interval=3, max_face_checks_per_track=None),
            camera=CameraConfig(),
            guest_memory=GuestMemoryConfig(enabled=False),
            liveness=LivenessConfig(enabled=False),
        ),
        FakeEnrollmentStore(),
        enable_tracker=False,
    )
    pipeline.enrollment_store = FakeEnrollmentStore()
    pipeline.face_embedder = FakeFaceEmbedder()
    frame = np.zeros((240, 240, 3), dtype=np.uint8)
    track = PersonTrack(track_id=7, bbox=(10, 10, 140, 180), confidence=0.92)

    for source_frame_index in (0, 20, 40, 60):
        pipeline.process_frame_with_tracks(
            frame, source_frame_index, float(source_frame_index), [track]
        )

    assert pipeline.face_embedder.calls == 2
    assert pipeline.identity_states[7].last_face_check_frame_index == 60
    assert pipeline.identity_states[7].last_face_check_sequence_index == 3


def test_ambiguous_lost_track_does_not_open_entry_hypothesis() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = SimpleNamespace(doorway=DoorwayConfig())
    decision = SimpleNamespace(
        track_id=17,
        frame_index=42,
        timestamp_ms=1_400.0,
        direction=None,
        reason="no stable passage pattern",
        confidence=0.1,
        near_edge=True,
        peak_area=0.12,
        first_to_peak_ratio=0.4,
        peak_to_last_ratio=0.9,
    )

    assert pipeline._entry_hypothesis_from_passage_decision(decision) is None


def test_pipeline_can_skip_internal_tracker_for_external_track_callers(monkeypatch: pytest.MonkeyPatch) -> None:
    tracker_calls = 0

    class FakeTracker:
        def __init__(self, *_args, **_kwargs) -> None:
            nonlocal tracker_calls
            tracker_calls += 1

    monkeypatch.setattr(pipeline_module, "UltralyticsTrackerBackend", FakeTracker)
    monkeypatch.setattr(pipeline_module, "create_face_embedder", lambda _config: FakeFaceEmbedder())

    pipeline = DoorwayPipeline(
        AppConfig(
            model=ModelConfig(face_backend="insightface"),
            doorway=DoorwayConfig(),
            face=FaceConfig(),
            camera=CameraConfig(),
        ),
        FakeEnrollmentStore(),
        enable_tracker=False,
    )

    assert pipeline.tracker is None
    assert tracker_calls == 0
    with pytest.raises(RuntimeError, match="tracker is disabled"):
        pipeline.process_frame(np.zeros((24, 24, 3), dtype=np.uint8), 0, 0.0)


def test_pipeline_passes_detector_iou_to_internal_tracker(monkeypatch: pytest.MonkeyPatch) -> None:
    tracker_kwargs: dict = {}

    class FakeTracker:
        def __init__(self, **kwargs) -> None:
            tracker_kwargs.update(kwargs)

    monkeypatch.setattr(pipeline_module, "UltralyticsTrackerBackend", FakeTracker)
    monkeypatch.setattr(pipeline_module, "create_face_embedder", lambda _config: FakeFaceEmbedder())

    DoorwayPipeline(
        AppConfig(
            model=ModelConfig(face_backend="insightface", detector_iou=0.45),
            doorway=DoorwayConfig(),
            face=FaceConfig(),
            camera=CameraConfig(),
        ),
        FakeEnrollmentStore(),
    )

    assert tracker_kwargs["detector_iou"] == 0.45


def test_normalize_camera_frame_can_mirror_horizontally() -> None:
    config = CameraConfig(flip_horizontal=True)
    frame = np.repeat(np.asarray([[[1], [2], [3]], [[4], [5], [6]]], dtype=np.uint8), 3, axis=2)

    normalized = normalize_camera_frame(frame, config)

    assert normalized[:, :, 0].tolist() == [[3, 2, 1], [6, 5, 4]]


def test_open_video_capture_skips_msmf_fallback_for_windows_mjpeg_cameras(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = CameraConfig(
        preferred_backend_order=("DSHOW", "MSMF", "DEFAULT"),
        prefer_mjpeg=True,
    )

    calls: list[tuple[int | None, int | None]] = []

    class FakeCapture:
        def __init__(self, source=None, backend=None) -> None:
            calls.append((source, backend))

        def isOpened(self) -> bool:
            return False

        def release(self) -> None:
            return None

    monkeypatch.setattr(pipeline_module.sys, "platform", "win32")
    monkeypatch.setattr(
        pipeline_module,
        "DirectShowCameraCapture",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("dshow failed")),
    )
    monkeypatch.setattr(pipeline_module.cv2, "VideoCapture", FakeCapture)

    capture, negotiation = pipeline_module.open_video_capture(1, cfg)

    assert negotiation is None
    assert capture.isOpened() is False
    assert calls == [(1, getattr(pipeline_module.cv2, "CAP_DSHOW", None)), (None, None)]


def test_open_video_capture_uses_explicit_dshow_for_yuy2_profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = CameraConfig(
        preferred_backend_order=("DSHOW", "MSMF", "DEFAULT"),
        preferred_resolutions=((1920, 1080),),
        preferred_fps=(60.0,),
        fps=60.0,
        prefer_mjpeg=False,
    )

    class FakeDirectShowCapture:
        selected_format = {
            "media_type_str": "YUY2",
            "width": 1920,
            "height": 1080,
            "max_framerate": 60.0,
        }

        def get(self, prop_id: int) -> float:
            if prop_id == pipeline_module.cv2.CAP_PROP_FPS:
                return 60.0
            return 0.0

    monkeypatch.setattr(pipeline_module.sys, "platform", "win32")
    monkeypatch.setattr(pipeline_module, "DirectShowCameraCapture", lambda *_args, **_kwargs: FakeDirectShowCapture())

    capture, negotiation = pipeline_module.open_video_capture(1, cfg)

    assert isinstance(capture, FakeDirectShowCapture)
    assert negotiation is not None
    assert negotiation.delivered_backend == "DSHOW"
    assert negotiation.delivered_fourcc == "YUY2"
    assert negotiation.delivered_width == 1920
    assert negotiation.delivered_height == 1080


def test_open_video_capture_uses_v4l2_on_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = CameraConfig(
        preferred_backend_order=("DSHOW", "V4L2", "DEFAULT"),
        preferred_resolutions=((1920, 1080),),
        preferred_fps=(60.0,),
        fps=60.0,
        prefer_mjpeg=False,
    )
    calls: list[tuple[int | None, int | None]] = []

    class FakeCapture:
        def __init__(self, source=None, backend=None) -> None:
            calls.append((source, backend))
            self.props: dict[int, float] = {}

        def isOpened(self) -> bool:
            return True

        def read(self):
            return True, np.ones((1080, 1920, 3), dtype=np.uint8) * 32

        def set(self, prop_id: int, value: float) -> bool:
            self.props[prop_id] = value
            return True

        def get(self, prop_id: int) -> float:
            if prop_id == pipeline_module.cv2.CAP_PROP_FRAME_WIDTH:
                return 1920.0
            if prop_id == pipeline_module.cv2.CAP_PROP_FRAME_HEIGHT:
                return 1080.0
            if prop_id == pipeline_module.cv2.CAP_PROP_FPS:
                return 60.0
            if prop_id == pipeline_module.cv2.CAP_PROP_BACKEND:
                return float(getattr(pipeline_module.cv2, "CAP_V4L2", 0) or 0)
            return self.props.get(prop_id, 0.0)

        def release(self) -> None:
            return None

    monkeypatch.setattr(pipeline_module.sys, "platform", "linux")
    monkeypatch.setattr(pipeline_module.cv2, "VideoCapture", FakeCapture)

    _capture, negotiation = pipeline_module.open_video_capture(2, cfg)

    assert calls == [(2, getattr(pipeline_module.cv2, "CAP_V4L2", None))]
    assert negotiation is not None
    assert negotiation.requested_backend == "V4L2"
    assert negotiation.delivered_backend == "V4L2"
    assert negotiation.delivered_width == 1920
    assert negotiation.delivered_height == 1080


def test_directshow_format_selection_prefers_yuy2_for_non_mjpeg_profiles() -> None:
    capture = pipeline_module.DirectShowCameraCapture.__new__(pipeline_module.DirectShowCameraCapture)
    capture.profile = CameraConfig(
        preferred_resolutions=((1920, 1080),),
        preferred_fps=(60.0,),
        fps=60.0,
        prefer_mjpeg=False,
    ).active_profile()

    selected = capture._select_format(
        [
            {"index": 1, "media_type_str": "I420", "width": 1920, "height": 1080, "max_framerate": 60.0},
            {"index": 2, "media_type_str": "NV12", "width": 1920, "height": 1080, "max_framerate": 60.0},
            {"index": 3, "media_type_str": "YUY2", "width": 1920, "height": 1080, "max_framerate": 60.0},
        ]
    )

    assert selected is not None
    assert selected["media_type_str"] == "YUY2"


def test_configure_camera_capture_applies_backlight_compensation() -> None:
    cfg = CameraConfig(
        preferred_resolutions=((1920, 1080),),
        preferred_fps=(60.0,),
        fps=60.0,
        backlight_compensation=1.0,
    )

    class FakeCapture:
        def __init__(self) -> None:
            self.values: dict[int, float] = {}

        def set(self, prop_id: int, value: float) -> bool:
            self.values[prop_id] = value
            return True

        def read(self):
            return True, np.full((1080, 1920, 3), 127, dtype=np.uint8)

        def get(self, prop_id: int) -> float:
            if prop_id == pipeline_module.cv2.CAP_PROP_FRAME_WIDTH:
                return 1920.0
            if prop_id == pipeline_module.cv2.CAP_PROP_FRAME_HEIGHT:
                return 1080.0
            if prop_id == pipeline_module.cv2.CAP_PROP_FPS:
                return 60.0
            return 0.0

    capture = FakeCapture()

    negotiation = pipeline_module.configure_camera_capture(capture, cfg)  # type: ignore[arg-type]

    assert negotiation.delivered_width == 1920
    assert negotiation.delivered_height == 1080
    assert capture.values[pipeline_module.cv2.CAP_PROP_BACKLIGHT] == 1.0


def test_configure_camera_capture_applies_v4l2_uvc_controls(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = CameraConfig(
        preferred_resolutions=((1280, 720),),
        preferred_fps=(30.0,),
        fps=30.0,
        uvc_controls={
            "auto_exposure": 1,
            "exposure_time_absolute": 313,
            "saturation": 128,
            "gain": 100,
        },
    )
    commands: list[list[str]] = []
    monkeypatch.setattr(pipeline_module.sys, "platform", "linux")
    monkeypatch.setattr(pipeline_module.shutil, "which", lambda name: "/usr/bin/v4l2-ctl" if name == "v4l2-ctl" else None)

    def fake_run(command, **_kwargs):
        commands.append(list(command))
        return None

    monkeypatch.setattr(pipeline_module.subprocess, "run", fake_run)

    class FakeCapture:
        def set(self, _prop_id: int, _value: float) -> bool:
            return True

        def read(self):
            return True, np.full((720, 1280, 3), 127, dtype=np.uint8)

        def get(self, prop_id: int) -> float:
            if prop_id == pipeline_module.cv2.CAP_PROP_FRAME_WIDTH:
                return 1280.0
            if prop_id == pipeline_module.cv2.CAP_PROP_FRAME_HEIGHT:
                return 720.0
            if prop_id == pipeline_module.cv2.CAP_PROP_FPS:
                return 30.0
            return 0.0

    negotiation = pipeline_module.configure_camera_capture(FakeCapture(), cfg, camera_index=2)  # type: ignore[arg-type]

    assert negotiation.delivered_width == 1280
    assert commands
    assert commands[0] == [
        "/usr/bin/v4l2-ctl",
        "-d",
        "/dev/video2",
        "--set-ctrl",
        "auto_exposure=1,exposure_time_absolute=313,saturation=128,gain=100",
    ]
    assert len(commands) == 3
    assert commands[-1] == commands[0]


def test_process_source_reports_negotiated_camera_fps_and_includes_denoise_time(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeCapture:
        def __init__(self) -> None:
            self._reads = 0

        def isOpened(self) -> bool:
            return True

        def read(self):
            self._reads += 1
            frame = np.full((120, 160, 3), 127, dtype=np.uint8)
            if self._reads <= 3:
                return True, frame
            return False, None

        def get(self, prop: int) -> float:
            if prop == pipeline_module.cv2.CAP_PROP_FPS:
                return 1454.9
            if prop == pipeline_module.cv2.CAP_PROP_FRAME_WIDTH:
                return 160
            if prop == pipeline_module.cv2.CAP_PROP_FRAME_HEIGHT:
                return 120
            return 0.0

        def release(self) -> None:
            return None

    opened: list[tuple[float, int, int, dict | None]] = []
    timings: list[tuple[float, dict | None]] = []

    class SlowDenoiser:
        def process(self, frame):
            time.sleep(0.01)
            return SimpleNamespace(frame=frame, active=True, metric=3.0, processing_ms=10.0)

    monkeypatch.setattr(pipeline_module, "create_camera_denoiser", lambda _camera: SlowDenoiser())

    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None),
        camera=CameraConfig(),
    )
    pipeline.enrollment_store = FakeEnrollmentStore()
    pipeline.tracker = SequenceTracker([[]])
    pipeline.face_embedder = FakeFaceEmbedder()
    pipeline.doorway = DoorPassageCounter()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.active_enrollment_track_ids = set()
    pipeline.last_active_track_ids = set()
    pipeline.last_track_boxes = {}
    pipeline.recent_guest_tracks = {}
    pipeline.liveness_gate = None
    pipeline._open_capture = lambda _source: (
        FakeCapture(),
        CaptureNegotiation(
            requested_backend="DSHOW",
            delivered_backend="DSHOW",
            requested_fourcc="MJPG",
            delivered_fourcc="MJPG",
            requested_width=160,
            requested_height=120,
            delivered_width=160,
            delivered_height=120,
            requested_fps=30.0,
            delivered_fps=30.0,
            profile_id="default",
        ),
    )

    pipeline.process_source(
        source="0",
        output_video=None,
        events_path=tmp_path / "events.jsonl",
        display=False,
        on_source_opened=lambda fps, width, height, capture_info=None: opened.append((fps, width, height, capture_info)),
        on_frame_timing=lambda _index, _timestamp, elapsed, payload: timings.append((elapsed, payload)),
    )

    assert opened
    fps, width, height, capture_info = opened[0]
    assert fps == 30.0
    assert width == 160
    assert height == 120
    assert capture_info is not None
    assert capture_info["delivered_fps"] == 30.0
    assert timings
    assert all(elapsed >= 9.0 for elapsed, _payload in timings)
    assert all(payload is not None and payload["camera_denoise_ms"] == 10.0 for _elapsed, payload in timings)


def test_identity_updates_capture_pose_state() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None),
        camera=CameraConfig(),
        guest_memory=GuestMemoryConfig(enabled=False),
    )
    pipeline.enrollment_store = FakeEnrollmentStore()
    pipeline.face_embedder = PosedFaceEmbedder()
    pipeline.doorway = DoorPassageCounter()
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
        camera=CameraConfig(),
        guest_memory=GuestMemoryConfig(enabled=False),
    )
    pipeline.enrollment_store = FakeEnrollmentStore()
    pipeline.face_embedder = FakeFaceEmbedder()
    pipeline.doorway = DoorPassageCounter()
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

    assert snapshots0[0].label == "Unknown-1"
    assert snapshots1[0].label == "Unknown-1"
    assert pipeline.identity_states[2].guest_label == "Unknown-1"
    assert pipeline.identity_states[2].face_hits == 2


def test_guest_label_does_not_reuse_when_recent_candidates_are_ambiguous() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None),
        camera=CameraConfig(),
        guest_memory=GuestMemoryConfig(enabled=False),
    )
    pipeline.enrollment_store = FakeEnrollmentStore()
    pipeline.face_embedder = FakeFaceEmbedder()
    pipeline.doorway = DoorPassageCounter()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.active_enrollment_track_ids = set()
    pipeline.last_active_track_ids = set()
    pipeline.last_track_boxes = {}
    pipeline.recent_guest_tracks = {}
    pipeline.tracker = SequenceTracker(
        [
            [
                PersonTrack(track_id=1, bbox=(10, 20, 90, 180), confidence=0.8),
                PersonTrack(track_id=2, bbox=(130, 20, 210, 180), confidence=0.8),
            ],
            [PersonTrack(track_id=3, bbox=(70, 20, 150, 180), confidence=0.81)],
        ]
    )

    frame = np.zeros((220, 220, 3), dtype=np.uint8)
    _rendered0, snapshots0, _events0 = pipeline.process_frame(frame, 0, 0.0)
    _rendered1, snapshots1, _events1 = pipeline.process_frame(frame, 1, 33.3)

    assert [snapshot.label for snapshot in snapshots0] == ["Unknown-1", "Unknown-2"]
    assert snapshots1[0].label == "Unknown-3"
    assert pipeline.identity_states[3].guest_label == "Unknown-3"
    assert 1 in pipeline.identity_states
    assert 2 in pipeline.identity_states


def test_duplicate_person_tracks_are_suppressed_before_identity_work() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None),
        camera=CameraConfig(),
        guest_memory=GuestMemoryConfig(enabled=False),
    )
    pipeline.enrollment_store = FakeEnrollmentStore()
    pipeline.face_embedder = FakeFaceEmbedder()
    pipeline.doorway = DoorPassageCounter()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.active_enrollment_track_ids = set()
    pipeline.last_active_track_ids = set()
    pipeline.last_track_boxes = {}
    pipeline.recent_guest_tracks = {}
    pipeline.tracker = SequenceTracker(
        [
            [
                PersonTrack(track_id=1, bbox=(10, 20, 190, 190), confidence=0.65),
                PersonTrack(track_id=2, bbox=(22, 24, 180, 190), confidence=0.82),
                PersonTrack(track_id=3, bbox=(150, 120, 178, 188), confidence=0.55),
            ],
        ]
    )

    frame = np.zeros((240, 240, 3), dtype=np.uint8)
    _rendered, snapshots, _events = pipeline.process_frame(frame, 0, 0.0)

    assert [(snapshot.track_id, snapshot.label) for snapshot in snapshots] == [(2, "Unknown-1")]
    assert pipeline.last_frame_breakdown["tracked_persons"] == 1
    assert pipeline.face_embedder.calls == 1


def test_duplicate_suppression_prefers_locked_identity_track() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None, min_track_face_hits=1),
        camera=CameraConfig(),
        guest_memory=GuestMemoryConfig(enabled=False),
    )
    pipeline.enrollment_store = AcceptingEnrollmentStore()
    pipeline.face_embedder = FakeFaceEmbedder()
    pipeline.doorway = DoorPassageCounter()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.active_enrollment_track_ids = set()
    pipeline.last_active_track_ids = set()
    pipeline.last_track_boxes = {}
    pipeline.recent_guest_tracks = {}
    pipeline.tracker = SequenceTracker(
        [
            [PersonTrack(track_id=1, bbox=(10, 20, 190, 190), confidence=0.65)],
            [
                PersonTrack(track_id=1, bbox=(10, 20, 190, 190), confidence=0.50),
                PersonTrack(track_id=2, bbox=(22, 24, 180, 190), confidence=0.90),
            ],
        ]
    )

    frame = np.zeros((240, 240, 3), dtype=np.uint8)
    pipeline.process_frame(frame, 0, 0.0)
    _rendered, snapshots, _events = pipeline.process_frame(frame, 1, 33.3)

    assert [(snapshot.track_id, snapshot.label) for snapshot in snapshots] == [(1, "South")]
    assert 2 not in pipeline.identity_states


def test_locked_identity_suppresses_large_lower_body_fragment() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None, min_track_face_hits=1),
        camera=CameraConfig(),
        guest_memory=GuestMemoryConfig(enabled=False),
    )
    pipeline.enrollment_store = AcceptingEnrollmentStore()
    pipeline.face_embedder = FakeFaceEmbedder()
    pipeline.doorway = DoorPassageCounter()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.active_enrollment_track_ids = set()
    pipeline.last_active_track_ids = set()
    pipeline.last_track_boxes = {}
    pipeline.recent_guest_tracks = {}
    pipeline.tracker = SequenceTracker(
        [
            [PersonTrack(track_id=25, bbox=(710, 395, 1881, 1074), confidence=0.53)],
            [
                PersonTrack(track_id=25, bbox=(710, 395, 1881, 1074), confidence=0.53),
                PersonTrack(track_id=28, bbox=(438, 714, 1660, 1080), confidence=0.42),
            ],
        ]
    )

    frame = np.zeros((1080, 2048, 3), dtype=np.uint8)
    pipeline.process_frame(frame, 0, 0.0)
    _rendered, snapshots, _events = pipeline.process_frame(frame, 1, 33.3)

    assert [(snapshot.track_id, snapshot.label) for snapshot in snapshots] == [(25, "South")]
    assert 28 not in pipeline.identity_states


def test_guest_label_does_not_reuse_for_far_apart_new_track() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None),
        camera=CameraConfig(),
        guest_memory=GuestMemoryConfig(enabled=False),
    )
    pipeline.enrollment_store = FakeEnrollmentStore()
    pipeline.face_embedder = FakeFaceEmbedder()
    pipeline.doorway = DoorPassageCounter()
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

    assert snapshots0[0].label == "Unknown-1"
    assert snapshots1[0].label == "Unknown-2"


def test_guest_memory_recovers_label_for_returning_unknown_track() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None),
        camera=CameraConfig(),
        guest_memory=GuestMemoryConfig(enabled=True),
    )
    pipeline.enrollment_store = FakeEnrollmentStore()
    pipeline.face_embedder = FakeFaceEmbedder()
    pipeline.doorway = DoorPassageCounter()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.active_enrollment_track_ids = set()
    pipeline.last_active_track_ids = set()
    pipeline.last_track_boxes = {}
    pipeline.recent_guest_tracks = {}
    pipeline.tracker = SequenceTracker(
        [
            [PersonTrack(track_id=1, bbox=(10, 10, 120, 170), confidence=0.8)],
            [],
            [PersonTrack(track_id=2, bbox=(150, 20, 210, 180), confidence=0.81)],
        ]
    )

    frame = np.zeros((240, 240, 3), dtype=np.uint8)
    _rendered0, snapshots0, _events0 = pipeline.process_frame(frame, 0, 0.0)
    pipeline.process_frame(frame, 1, 33.3)
    _rendered2, snapshots2, _events2 = pipeline.process_frame(frame, 2, 66.6)

    assert snapshots0[0].label == "Guest-0001"
    assert snapshots2[0].label == "Guest-0001"
    assert snapshots2[0].is_known is False
    assert snapshots2[0].guest_memory_label == "Guest-0001"


def test_guest_memory_label_slows_future_face_checks() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None),
        camera=CameraConfig(),
        guest_memory=GuestMemoryConfig(enabled=True, recheck_interval_frames=5),
    )
    pipeline.enrollment_store = FakeEnrollmentStore()
    pipeline.face_embedder = FakeFaceEmbedder()
    pipeline.doorway = DoorPassageCounter()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.active_enrollment_track_ids = set()
    pipeline.last_active_track_ids = set()
    pipeline.last_track_boxes = {}
    pipeline.recent_guest_tracks = {}
    pipeline.tracker = SequenceTracker(
        [
            [PersonTrack(track_id=1, bbox=(10, 10, 120, 170), confidence=0.8)],
            [PersonTrack(track_id=1, bbox=(10, 10, 120, 170), confidence=0.8)],
            [PersonTrack(track_id=1, bbox=(10, 10, 120, 170), confidence=0.8)],
            [PersonTrack(track_id=1, bbox=(10, 10, 120, 170), confidence=0.8)],
            [PersonTrack(track_id=1, bbox=(10, 10, 120, 170), confidence=0.8)],
            [PersonTrack(track_id=1, bbox=(10, 10, 120, 170), confidence=0.8)],
        ]
    )

    frame = np.zeros((240, 240, 3), dtype=np.uint8)
    pipeline.process_frame(frame, 0, 0.0)
    first_state = pipeline._identity_state(1)
    assert first_state.face_checks == 1
    assert first_state.guest_memory_label == "Guest-0001"

    for frame_index in range(1, 5):
        pipeline.process_frame(frame, frame_index, frame_index * 33.3)
    assert first_state.face_checks == 1

    pipeline.process_frame(frame, 5, 166.5)
    assert first_state.face_checks == 2


def test_guest_profile_resolves_when_track_later_locks_to_student() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None, min_track_face_hits=1),
        camera=CameraConfig(),
        guest_memory=GuestMemoryConfig(enabled=True, student_guard_margin=0.0, recheck_interval_frames=1),
    )
    pipeline.enrollment_store = TwoHitEnrollmentStore()
    pipeline.face_embedder = FakeFaceEmbedder()
    pipeline.doorway = DoorPassageCounter()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.active_enrollment_track_ids = set()
    pipeline.last_active_track_ids = set()
    pipeline.last_track_boxes = {}
    pipeline.recent_guest_tracks = {}
    pipeline.guest_memory_store = GuestMemoryStore(config=pipeline.config.guest_memory)
    pipeline.liveness_gate = None
    pipeline.tracker = SequenceTracker(
        [
            [PersonTrack(track_id=1, bbox=(10, 10, 120, 170), confidence=0.8)],
            [PersonTrack(track_id=1, bbox=(10, 10, 120, 170), confidence=0.8)],
        ]
    )

    frame = np.zeros((240, 240, 3), dtype=np.uint8)
    _rendered0, snapshots0, _events0 = pipeline.process_frame(frame, 0, 0.0)
    _rendered1, snapshots1, _events1 = pipeline.process_frame(frame, 1, 33.3)

    assert snapshots0[0].label == "Guest-0001"
    assert snapshots1[0].label == "South"
    assert pipeline.guest_memory_store.profiles[0].resolved_label == "South"
    assert pipeline.identity_states[1].guest_memory_id is None
    assert pipeline.identity_states[1].guest_memory_status == "resolved_to_enrollment"


def test_resolving_guest_to_student_cleans_up_same_person_fragments() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None, min_track_face_hits=1),
        camera=CameraConfig(),
        guest_memory=GuestMemoryConfig(enabled=True, student_guard_margin=0.0, recheck_interval_frames=1),
    )
    pipeline.enrollment_store = TwoHitEnrollmentStore()
    pipeline.face_embedder = FakeFaceEmbedder()
    pipeline.doorway = DoorPassageCounter()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.active_enrollment_track_ids = set()
    pipeline.last_active_track_ids = set()
    pipeline.last_track_boxes = {}
    pipeline.recent_guest_tracks = {}
    pipeline.guest_memory_store = GuestMemoryStore(config=pipeline.config.guest_memory)
    pipeline.liveness_gate = None
    pipeline.tracker = SequenceTracker(
        [
            [PersonTrack(track_id=1, bbox=(10, 10, 120, 170), confidence=0.8)],
            [PersonTrack(track_id=1, bbox=(10, 10, 120, 170), confidence=0.8)],
        ]
    )

    frame = np.zeros((240, 240, 3), dtype=np.uint8)
    pipeline.process_frame(frame, 0, 0.0)
    sibling_sample = GuestSample(
        embedding=np.array([0.96, 0.08], dtype=np.float32),
        quality_score=0.9,
        usefulness=0.9,
        liveness_status="live",
        liveness_score=0.9,
        embedding_norm=None,
        pose_bucket="frontal",
        face_size=96,
        frame_index=0,
        timestamp_ms=10.0,
        source_track_id=99,
    )
    pipeline.guest_memory_store.profiles.append(
        GuestProfile(
            guest_id="Guest-0099",
            samples=[sibling_sample],
            created_at_ms=10.0,
            last_seen_ms=10.0,
        )
    )

    pipeline.process_frame(frame, 1, 33.3)

    resolved = {profile.guest_id: profile.resolved_label for profile in pipeline.guest_memory_store.profiles}
    assert resolved == {"Guest-0001": "South", "Guest-0099": "South"}


def test_matching_guest_profile_resolves_when_new_track_locks_to_student() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None, min_track_face_hits=1),
        camera=CameraConfig(),
        guest_memory=GuestMemoryConfig(enabled=True),
    )
    pipeline.enrollment_store = AcceptingEnrollmentStore()
    pipeline.face_embedder = FakeFaceEmbedder()
    pipeline.doorway = DoorPassageCounter()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.active_enrollment_track_ids = set()
    pipeline.last_active_track_ids = set()
    pipeline.last_track_boxes = {}
    pipeline.recent_guest_tracks = {}
    pipeline.guest_memory_store = GuestMemoryStore(config=pipeline.config.guest_memory)
    pipeline.guest_memory_store.remember(
        GuestSample(
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            quality_score=0.9,
            usefulness=0.9,
            liveness_status="live",
            liveness_score=0.9,
            embedding_norm=None,
            pose_bucket="frontal",
            face_size=96,
            frame_index=0,
            timestamp_ms=0.0,
            source_track_id=99,
        ),
        embedding_backend=FakeFaceEmbedder.backend_id,
    )
    pipeline.liveness_gate = None
    pipeline.tracker = SequenceTracker(
        [[PersonTrack(track_id=7, bbox=(10, 10, 120, 170), confidence=0.8)]]
    )

    frame = np.zeros((240, 240, 3), dtype=np.uint8)
    _rendered, snapshots, _events = pipeline.process_frame(frame, 4, 133.2)

    assert snapshots[0].label == "South"
    assert pipeline.guest_memory_store.profiles[0].resolved_label == "South"
    assert pipeline.identity_states[7].guest_memory_status == "resolved_to_enrollment"


def test_enrollment_memory_can_be_disabled_without_clearing_store() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None, use_enrollment_memory=False),
        camera=CameraConfig(),
        guest_memory=GuestMemoryConfig(enabled=True),
    )
    store = AcceptingEnrollmentStore()
    pipeline.enrollment_store = store
    pipeline.face_embedder = FakeFaceEmbedder()
    pipeline.doorway = DoorPassageCounter()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.active_enrollment_track_ids = set()
    pipeline.last_active_track_ids = set()
    pipeline.last_track_boxes = {}
    pipeline.recent_guest_tracks = {}
    pipeline.tracker = SequenceTracker(
        [[PersonTrack(track_id=1, bbox=(10, 10, 120, 170), confidence=0.8)]]
    )

    frame = np.zeros((240, 240, 3), dtype=np.uint8)
    _rendered, snapshots, _events = pipeline.process_frame(frame, 0, 0.0)

    assert store.calls == 0
    assert snapshots[0].label == "Guest-0001"
    assert snapshots[0].decision_reason.startswith("Guest memory updated")
    assert "better_frontal" in snapshots[0].guest_memory_needs


def test_enrollment_change_resets_locked_live_identity_evidence() -> None:
    backend = "adaface-test"
    store = EnrollmentStore([], embedding_backend=backend)
    store.add("Alice", [np.array([1.0, 0.0], dtype=np.float32)], backend)
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.enrollment_store = store
    pipeline._enrollment_store_revision = store.revision
    pipeline.identity_states = {
        7: IdentityState(
            guest_label="Unknown-1",
            locked_label="Alice",
            locked_score=0.9,
            decision_status="accepted",
            decision_label="Alice",
            face_checks=9,
        )
    }
    pipeline.recent_guest_tracks = {}

    store.delete("Alice")
    pipeline._sync_enrollment_store_revision()

    state = pipeline.identity_states[7]
    assert state.guest_label == "Unknown-1"
    assert state.locked_label is None
    assert state.decision_status == "unknown"
    assert state.face_checks == 0


def test_single_step_liveness_prefers_pad_bbox_when_available() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None),
        camera=CameraConfig(),
        liveness=LivenessConfig(antispoof_enabled=True),
    )
    pipeline.enrollment_store = FakeEnrollmentStore()
    pipeline.face_embedder = PadAwareFaceEmbedder()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.liveness_gate = FakeLivenessGate()

    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    track = PersonTrack(track_id=1, bbox=(10, 10, 170, 170), confidence=0.8)

    pipeline._update_identity(frame, track, 0)

    assert pipeline.liveness_gate.check_bboxes == [(22, 34, 86, 96)]


def test_batched_identity_path_uses_pad_bbox_for_antispoof() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None, min_face_size=40),
        camera=CameraConfig(),
        liveness=LivenessConfig(antispoof_enabled=True),
    )
    pipeline.enrollment_store = FakeEnrollmentStore()
    pipeline.face_embedder = BatchFaceEmbedder()
    pipeline.doorway = DoorPassageCounter()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.liveness_gate = FakeLivenessGate()
    pipeline.active_enrollment_track_ids = set()
    pipeline.last_active_track_ids = set()
    pipeline.last_track_boxes = {}
    pipeline.recent_guest_tracks = {}
    pipeline.tracker = type(
        "StaticTracker",
        (),
        {
            "last_non_person_detections": [],
            "track": lambda self, _frame: [PersonTrack(track_id=1, bbox=(10, 10, 170, 170), confidence=0.8)],
        },
    )()

    frame = np.zeros((220, 220, 3), dtype=np.uint8)
    pipeline.process_frame(frame, 0, 0.0)

    assert pipeline.liveness_gate.antispoof_bboxes == [(18, 19, 92, 93)]


def test_batched_identity_path_skips_antispoof_by_default() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None, min_face_size=40),
        camera=CameraConfig(),
    )
    pipeline.enrollment_store = FakeEnrollmentStore()
    pipeline.face_embedder = BatchFaceEmbedder()
    pipeline.doorway = DoorPassageCounter()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.liveness_gate = FakeLivenessGate()
    pipeline.active_enrollment_track_ids = set()
    pipeline.last_active_track_ids = set()
    pipeline.last_track_boxes = {}
    pipeline.recent_guest_tracks = {}
    pipeline.tracker = type(
        "StaticTracker",
        (),
        {
            "last_non_person_detections": [],
            "track": lambda self, _frame: [PersonTrack(track_id=1, bbox=(10, 10, 170, 170), confidence=0.8)],
        },
    )()

    frame = np.zeros((220, 220, 3), dtype=np.uint8)
    pipeline.process_frame(frame, 0, 0.0)
    breakdown = dict(pipeline.last_frame_breakdown or {})

    assert breakdown["antispoof_runs"] == 0
    assert breakdown["embed_runs"] == 1
    assert breakdown["variance_runs"] == 1
    assert breakdown["match_runs"] == 1
    assert pipeline.liveness_gate.antispoof_bboxes == []
    assert pipeline.liveness_gate.variance_calls == 1


def test_batched_identity_quality_skip_does_not_block_future_face_checks() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None, min_face_size=40),
        camera=CameraConfig(),
        guest_memory=GuestMemoryConfig(enabled=True),
        liveness=LivenessConfig(antispoof_enabled=True),
    )
    pipeline.enrollment_store = FakeEnrollmentStore()
    pipeline.face_embedder = BadThenGoodBatchFaceEmbedder()
    pipeline.doorway = DoorPassageCounter()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.liveness_gate = FakeLivenessGate()
    pipeline.active_enrollment_track_ids = set()
    pipeline.last_active_track_ids = set()
    pipeline.last_track_boxes = {}
    pipeline.recent_guest_tracks = {}
    pipeline.tracker = SequenceTracker(
        [
            [PersonTrack(track_id=1, bbox=(10, 10, 170, 170), confidence=0.8)],
            [PersonTrack(track_id=1, bbox=(10, 10, 170, 170), confidence=0.8)],
        ]
    )

    frame = np.zeros((220, 220, 3), dtype=np.uint8)
    _rendered, first_snapshots, _events = pipeline.process_frame(frame, 0, 0.0)
    first = dict(pipeline.last_frame_breakdown or {})
    first_state = pipeline._identity_state(1)

    assert first["quality_runs"] == 1
    assert first["quality_skips"] == 1
    assert first["quality_skip_too_dark_flat"] == 1
    assert first["antispoof_runs"] == 0
    assert first["embed_runs"] == 0
    assert first["match_runs"] == 0
    assert first_state.face_checks == 0
    assert first_snapshots[0].label == "Unknown-1"

    _rendered, second_snapshots, _events = pipeline.process_frame(frame, 1, 33.3)
    second = dict(pipeline.last_frame_breakdown or {})
    second_state = pipeline._identity_state(1)

    assert second["quality_runs"] == 1
    assert second["quality_passes"] == 1
    assert second["antispoof_runs"] == 1
    assert second["embed_runs"] == 1
    assert second["match_runs"] == 1
    assert second_state.face_checks == 1
    assert second_snapshots[0].label == "Guest-0001"


def test_batched_identity_quality_skip_does_not_consume_cadence_window() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=3, max_face_checks_per_track=None, min_face_size=40),
        camera=CameraConfig(),
    )
    pipeline.enrollment_store = FakeEnrollmentStore()
    pipeline.face_embedder = BadThenGoodBatchFaceEmbedder()
    pipeline.doorway = DoorPassageCounter()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.liveness_gate = FakeLivenessGate()
    pipeline.active_enrollment_track_ids = set()
    pipeline.last_active_track_ids = set()
    pipeline.last_track_boxes = {}
    pipeline.recent_guest_tracks = {}
    pipeline.tracker = SequenceTracker(
        [
            [PersonTrack(track_id=1, bbox=(10, 10, 170, 170), confidence=0.8)],
            [PersonTrack(track_id=1, bbox=(10, 10, 170, 170), confidence=0.8)],
        ]
    )

    frame = np.zeros((220, 220, 3), dtype=np.uint8)
    pipeline.process_frame(frame, 0, 0.0)
    first_state = pipeline._identity_state(1)

    assert first_state.face_checks == 0
    assert first_state.last_face_check_frame_index == -1

    pipeline.process_frame(frame, 1, 33.3)
    second = dict(pipeline.last_frame_breakdown or {})
    second_state = pipeline._identity_state(1)

    assert second["cadence_skip_tracks"] == 0
    assert second["quality_runs"] == 1
    assert second["quality_passes"] == 1
    assert second["embed_runs"] == 1
    assert second["match_runs"] == 1
    assert second_state.face_checks == 1
    assert second_state.last_face_check_frame_index == 1


def test_batched_identity_no_face_uses_one_head_region_probe() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None, min_face_size=40),
        camera=CameraConfig(),
    )
    pipeline.enrollment_store = FakeEnrollmentStore()
    pipeline.face_embedder = NoFaceBatchEmbedder()
    pipeline.doorway = DoorPassageCounter()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.liveness_gate = FakeLivenessGate()
    pipeline.active_enrollment_track_ids = set()
    pipeline.last_active_track_ids = set()
    pipeline.last_track_boxes = {}
    pipeline.recent_guest_tracks = {}
    pipeline.tracker = SequenceTracker(
        [
            [PersonTrack(track_id=1, bbox=(10, 10, 170, 210), confidence=0.8)],
        ]
    )

    frame = np.zeros((240, 240, 3), dtype=np.uint8)
    _rendered, snapshots, _events = pipeline.process_frame(frame, 0, 0.0)
    breakdown = dict(pipeline.last_frame_breakdown or {})

    assert breakdown["face_detect_runs"] == 1
    assert breakdown["face_detect_region_runs"] == 1
    assert breakdown["quality_runs"] == 0
    assert breakdown["antispoof_runs"] == 0
    assert breakdown["embed_runs"] == 0
    assert breakdown["match_runs"] == 0
    assert pipeline.face_embedder.detect_calls == 1
    assert snapshots[0].label == "Unknown-1"
    assert snapshots[0].face_rejection_reason == "No face detected in track crop"


def test_detector_cap_does_not_downscale_face_pipeline_or_rendered_frame() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3, detector_max_side=640),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None, min_face_size=40),
        camera=CameraConfig(),
    )
    pipeline.enrollment_store = FakeEnrollmentStore()
    pipeline.face_embedder = ShapeRecordingBatchEmbedder()
    pipeline.doorway = DoorPassageCounter()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.liveness_gate = FakeLivenessGate()
    pipeline.active_enrollment_track_ids = set()
    pipeline.last_active_track_ids = set()
    pipeline.last_track_boxes = {}
    pipeline.recent_guest_tracks = {}
    pipeline.tracker = ShapeRecordingTracker(
        [PersonTrack(track_id=1, bbox=(100, 120, 700, 920), confidence=0.8)]
    )

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    rendered, _snapshots, _events = pipeline.process_frame(frame, 0, 0.0)

    assert pipeline.tracker.shapes == [(1080, 1920)]
    assert pipeline.face_embedder.detect_shapes == [(576, 600)]
    assert pipeline.face_embedder.embed_calls == 1
    assert rendered.shape[:2] == (1080, 1920)


def test_detector_frame_does_not_replace_face_or_render_frame() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3, detector_max_side=800),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None, min_face_size=40),
        camera=CameraConfig(),
    )
    pipeline.enrollment_store = FakeEnrollmentStore()
    pipeline.face_embedder = ShapeRecordingBatchEmbedder()
    pipeline.doorway = DoorPassageCounter()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.liveness_gate = FakeLivenessGate()
    pipeline.active_enrollment_track_ids = set()
    pipeline.last_active_track_ids = set()
    pipeline.last_track_boxes = {}
    pipeline.recent_guest_tracks = {}
    pipeline.tracker = ShapeRecordingTracker(
        [PersonTrack(track_id=1, bbox=(20, 20, 140, 180), confidence=0.8)]
    )

    raw_frame = np.full((240, 320, 3), 11, dtype=np.uint8)
    detector_frame = np.full((120, 160, 3), 99, dtype=np.uint8)
    rendered, _snapshots, _events = pipeline.process_frame(
        raw_frame,
        0,
        0.0,
        detector_frame=detector_frame,
    )

    assert pipeline.tracker.shapes == [(120, 160)]
    assert pipeline.face_embedder.detect_shapes == [(115, 120)]
    assert rendered.shape[:2] == (240, 320)
    assert int(rendered[0, 0, 0]) == 11


def test_display_track_smoothing_does_not_mutate_source_track() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(track_bbox_smoothing_beta=0.5),
        doorway=DoorwayConfig(),
        face=FaceConfig(),
        camera=CameraConfig(),
    )
    pipeline.display_track_boxes = {}

    first = PersonTrack(track_id=7, bbox=(0, 0, 100, 200), confidence=0.9)
    second = PersonTrack(track_id=7, bbox=(20, 40, 140, 260), confidence=0.8)

    assert pipeline._display_track(first).bbox == first.bbox
    smoothed = pipeline._display_track(second)

    assert second.bbox == (20, 40, 140, 260)
    assert smoothed.bbox == (10, 20, 120, 230)
    assert smoothed.track_id == second.track_id
    assert smoothed.confidence == second.confidence


def test_batched_identity_path_treats_antispoof_as_advisory_by_default() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None, min_face_size=40, min_track_face_hits=1),
        camera=CameraConfig(),
        liveness=LivenessConfig(antispoof_enabled=True),
    )
    pipeline.enrollment_store = AcceptingEnrollmentStore()
    pipeline.face_embedder = BatchFaceEmbedder()
    pipeline.doorway = DoorPassageCounter()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.liveness_gate = SpoofingLivenessGate()
    pipeline.active_enrollment_track_ids = set()
    pipeline.last_active_track_ids = set()
    pipeline.last_track_boxes = {}
    pipeline.recent_guest_tracks = {}
    pipeline.tracker = type(
        "StaticTracker",
        (),
        {
            "last_non_person_detections": [],
            "track": lambda self, _frame: [PersonTrack(track_id=1, bbox=(10, 10, 170, 170), confidence=0.8)],
        },
    )()

    frame = np.zeros((220, 220, 3), dtype=np.uint8)
    _rendered, snapshots, _events = pipeline.process_frame(frame, 0, 0.0)

    breakdown = dict(pipeline.last_frame_breakdown or {})
    assert breakdown["antispoof_runs"] == 1
    assert breakdown["embed_runs"] == 1
    assert breakdown["match_runs"] == 1
    assert snapshots[0].label == "South"
    assert snapshots[0].liveness_status == "spoof"
    assert snapshots[0].face_rejection_reason == "Spoof detected (pre-embed): anti-spoof 0.030 < 0.55"


def test_batched_identity_path_can_block_identity_on_antispoof_failure() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.3),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None, min_face_size=40, min_track_face_hits=1),
        camera=CameraConfig(),
        liveness=LivenessConfig(antispoof_enabled=True, antispoof_blocks_identity=True),
    )
    pipeline.enrollment_store = AcceptingEnrollmentStore()
    pipeline.face_embedder = BatchFaceEmbedder()
    pipeline.doorway = DoorPassageCounter()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.liveness_gate = SpoofingLivenessGate()
    pipeline.active_enrollment_track_ids = set()
    pipeline.last_active_track_ids = set()
    pipeline.last_track_boxes = {}
    pipeline.recent_guest_tracks = {}
    pipeline.tracker = type(
        "StaticTracker",
        (),
        {
            "last_non_person_detections": [],
            "track": lambda self, _frame: [PersonTrack(track_id=1, bbox=(10, 10, 170, 170), confidence=0.8)],
        },
    )()

    frame = np.zeros((220, 220, 3), dtype=np.uint8)
    _rendered, snapshots, _events = pipeline.process_frame(frame, 0, 0.0)

    breakdown = dict(pipeline.last_frame_breakdown or {})
    assert breakdown["antispoof_runs"] == 1
    assert breakdown["embed_runs"] == 0
    assert breakdown["match_runs"] == 0
    assert snapshots[0].label == "Unknown-1"
    assert snapshots[0].liveness_status == "spoof"


def test_liveness_state_transferred_on_reuse() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(person_confidence=0.1),
        doorway=DoorwayConfig(),
        face=FaceConfig(face_check_interval=1, max_face_checks_per_track=None, min_track_face_hits=1),
        camera=CameraConfig(),
    )
    pipeline.enrollment_store = AcceptingEnrollmentStore()
    pipeline.face_embedder = TwoStepFaceEmbedder()
    pipeline.identity_states = {}
    pipeline.next_guest_number = 1
    pipeline.active_enrollment_track_ids = set()
    pipeline.last_active_track_ids = set()
    pipeline.last_track_boxes = {}
    pipeline.recent_guest_tracks = {}
    
    from smartcampus.liveness import LivenessGate
    pipeline.liveness_gate = LivenessGate(LivenessConfig(enabled=True, antispoof_enabled=False, variance_enabled=False))
    
    pipeline.last_frame_breakdown = None
    pipeline.tracker = SequenceTracker(
        [
            [PersonTrack(track_id=7, bbox=(20, 20, 120, 180), confidence=0.8)],
            [],
            [PersonTrack(track_id=12, bbox=(22, 22, 122, 182), confidence=0.42)],
        ]
    )
    pipeline.doorway = DoorPassageCounter()

    frame = np.zeros((240, 240, 3), dtype=np.uint8)

    from smartcampus.liveness import _TrackState
    liveness_state = _TrackState()
    liveness_state.antispoof_scores.append(0.95)
    pipeline.liveness_gate._states[7] = liveness_state

    # Process frame 0 (track 7 active)
    pipeline.process_frame(frame, 0, 0.0)
    # Process frame 1 (gap, track 7 disappears but liveness is delayed pruned, i.e. NOT evicted yet)
    pipeline.process_frame(frame, 1, 33.3)
    
    # Verify that liveness state of 7 is STILL there on frame 1
    assert 7 in pipeline.liveness_gate._states
    
    # Process frame 2 (track 12 appears, state of 7 is reused, and liveness should be transferred to 12)
    pipeline.process_frame(frame, 2, 66.6)
    
    # Verify liveness state of 7 is removed and transferred to 12
    assert 7 not in pipeline.liveness_gate._states
    assert 12 in pipeline.liveness_gate._states
    assert list(pipeline.liveness_gate._states[12].antispoof_scores) == [0.95]


def test_active_outside_track_opens_one_pending_hypothesis_before_track_loss() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(),
        doorway=DoorwayConfig(passage_min_track_frames=3),
        face=FaceConfig(),
        camera=CameraConfig(camera_role="outside_cam"),
    )
    pipeline.doorway = DoorPassageCounter()
    pipeline.doorway.states[7] = SimpleNamespace(samples=[object(), object(), object()])
    pipeline._reconciled_decision_keys = set()
    snapshot = SimpleNamespace(
        track_id=7,
        frame_index=12,
        timestamp_ms=400.0,
        decision_status="accepted",
        decision_label="South",
        guest_memory_id=None,
        label="South",
    )

    first = pipeline._entry_hypothesis_from_active_snapshot(snapshot)
    second = pipeline._entry_hypothesis_from_active_snapshot(snapshot)

    assert first is not None
    assert first.identity_key == "student:South"
    assert first.confidence == 0.45
    assert second is None


def test_paired_motion_track_disappearance_expires_without_counting_entry() -> None:
    from smartcampus.entry_reconciler import DoorEntryReconciler, EXPIRED, ReconcilerConfig

    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(),
        doorway=DoorwayConfig(),
        face=FaceConfig(),
        camera=CameraConfig(camera_role="outside_cam", room_id="room-a"),
    )
    pipeline.doorway = SimpleNamespace(decisions=[])
    pipeline.entry_reconciler = DoorEntryReconciler(
        ReconcilerConfig(confirmation_window_ms=1_000.0, motion_handoff_window_ms=1_000.0)
    )
    pipeline._motion_emitted_tracks = set()
    prediction = SimpleNamespace(
        label="outside_approach",
        raw_label="outside_unknown",
        confidence=0.02,
        reason="outside_approach score 0.020 at threshold 0.010",
    )
    pipeline._motion_prediction_from_snapshot = lambda *_args, **_kwargs: prediction
    snapshot = SimpleNamespace(
        track_id=7,
        frame_index=12,
        timestamp_ms=10_000.0,
        decision_status="unknown",
        decision_label=None,
        guest_memory_id=None,
        label="Unknown-7",
    )

    opened = pipeline._reconcile_entry_evidence(
        snapshots=[snapshot],
        previous_decision_count=0,
        timestamp_ms=10_000.0,
        frame_width=1920,
        frame_height=1080,
    )
    after_loss = pipeline._reconcile_entry_evidence(
        snapshots=[],
        previous_decision_count=0,
        timestamp_ms=11_001.0,
        frame_width=1920,
        frame_height=1080,
    )

    assert len(opened) == 1
    assert opened[0].source == "paired_motion"
    assert after_loss == [opened[0]]
    assert opened[0].status == EXPIRED
    assert pipeline.entry_reconciler.confirmed_events() == []


def test_outside_presence_only_rejects_after_inside_makes_event_provisional() -> None:
    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    event = SimpleNamespace(status="pending", identity_key="student:South")
    pipeline.entry_reconciler = SimpleNamespace(events={"episode": event})

    assert pipeline._has_matching_provisional_entry("student:South") is False

    event.status = "provisional"

    assert pipeline._has_matching_provisional_entry("student:South") is True
    assert pipeline._has_matching_provisional_entry("student:North") is False


def test_inside_shadow_classifier_is_cpu_track_level_and_throttled() -> None:
    class FakeInput:
        name = "features"

    class FakeSession:
        def get_inputs(self):
            return [FakeInput()]

        def run(self, _outputs, inputs):
            count = next(iter(inputs.values())).shape[0]
            return [np.zeros(count, dtype=np.int64), np.asarray([[0.1, 0.9]] * count, dtype=np.float32)]

    pipeline = DoorwayPipeline.__new__(DoorwayPipeline)
    pipeline.config = AppConfig(
        model=ModelConfig(),
        doorway=DoorwayConfig(
            passage_min_track_frames=3,
            entry_shadow_enabled=True,
            entry_classifier_model_path="unused.joblib",
            entry_scene_path="unused.json",
            entry_classifier_interval_frames=5,
        ),
        face=FaceConfig(),
        camera=CameraConfig(camera_role="inside_cam"),
    )
    pipeline.entry_shadow_model = FakeSession()
    camera = SimpleNamespace(
        role="inside_facing",
        position=(-0.7, 0.0, 1.35),
        yaw_deg=-40.0,
        pitch_deg=-6.0,
    )
    pipeline.entry_shadow_scene = SimpleNamespace(
        cameras=(camera,),
        camera=camera,
        door=SimpleNamespace(center=(0.0, 0.0, 1.1), width=1.45),
        entry_commit_y=0.35,
    )
    pipeline.entry_shadow_last_evaluated_samples = {}
    pipeline.last_entry_shadow_confirmation = None
    pipeline.doorway = DoorPassageCounter()
    samples = [
        PassageSample(
            frame_index=index,
            timestamp_ms=index * 100.0,
            cx=0.5,
            cy=0.5,
            width=0.2,
            height=0.5,
            area_fraction=0.1,
            touches_edge=False,
        )
        for index in range(3)
    ]
    pipeline.doorway.states[4] = SimpleNamespace(samples=samples)
    snapshot = SimpleNamespace(track_id=4, frame_index=3)

    assert pipeline._inside_entry_shadow_confirms(snapshot, frame_width=1920, frame_height=1080) is True
    assert pipeline._inside_entry_shadow_confirms(snapshot, frame_width=1920, frame_height=1080) is False
    assert pipeline.last_entry_shadow_confirmation["probability"] == pytest.approx(0.9)

