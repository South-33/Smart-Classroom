from __future__ import annotations

import json
import time
from dataclasses import dataclass
from io import StringIO
from types import SimpleNamespace

import numpy as np
import pytest

from smartcampus.config import AppConfig, CameraConfig, DoorwayConfig, FaceConfig, ModelConfig
from smartcampus.identity import EnrollmentStore
from smartcampus.jobs import (
    EnrollmentAcceptedSample,
    JobManager,
    JobRecord,
    _CameraReadState,
    dual_camera_adaptive_batch_wait_seconds,
    dual_camera_batch_wait_seconds,
)
from smartcampus.types import PersonTrack, TrackSnapshot


def _make_fake_camera_reader_process_class(captures: dict[int, object]):
    """Build a hermetic stand-in for the spawned live-camera reader."""

    class FakeCameraReaderProcess:
        def __init__(self, camera_index: int, _config_payload: dict, **_kwargs) -> None:
            self.camera_index = camera_index
            self.capture = captures[camera_index]
            self.sequence = 0
            self.stopped = False

        def start(self) -> dict:
            return {
                "shm_name": "fake",
                "frame_shape": [24, 32, 3],
                "frame_dtype": "uint8",
                "fps": float(self.capture.get(0) or 30.0),
                "width": 32,
                "height": 24,
                "capture_info": None,
            }

        def wait_frame(self, last_seq: int, *, timeout: float = 0.1):
            if self.stopped:
                return None, last_seq, 0.0
            ok, frame = self.capture.read()
            if not ok or frame is None:
                time.sleep(min(timeout, 0.001))
                return None, last_seq, 0.0
            self.sequence += 1
            return frame, self.sequence, time.monotonic()

        def check_error(self):
            return None

        def drain_metrics(self) -> list:
            return []

        def is_alive(self) -> bool:
            return not self.stopped

        def stop(self) -> None:
            self.stopped = True

    return FakeCameraReaderProcess


def test_job_manager_applies_live_camera_orientation_override(tmp_path) -> None:
    manager = JobManager(tmp_path / "jobs")
    config = CameraConfig(flip_vertical=False, flip_horizontal=False)
    frame = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)

    assert np.array_equal(manager.normalize_camera_frame(0, frame, config), frame)

    manager.set_camera_orientation(0, flip_vertical=True, flip_horizontal=False)

    assert np.array_equal(manager.normalize_camera_frame(0, frame, config), np.flipud(frame))


def test_job_manager_performance_activity_callback_is_fail_open(tmp_path) -> None:
    activity: list[bool] = []
    manager = JobManager(
        tmp_path / "jobs",
        performance_activity_callback=activity.append,
    )

    manager._notify_person_activity(True)
    manager._notify_person_activity(False)

    assert activity == [True, False]

    def broken_callback(_active: bool) -> None:
        raise RuntimeError("optional tuning failed")

    manager._performance_activity_callback = broken_callback
    manager._notify_person_activity(True)
    assert manager._performance_activity_callback is None


def test_job_manager_exposes_only_registered_live_face_embedder(tmp_path) -> None:
    manager = JobManager(tmp_path / "jobs")
    embedder = object()

    assert manager.active_face_embedder() is None

    manager._register_active_face_embedder("paired:a:b", embedder)
    assert manager.active_face_embedder() is embedder

    manager._unregister_active_face_embedder("paired:a:b", object())
    assert manager.active_face_embedder() is embedder

    manager._unregister_active_face_embedder("paired:a:b", embedder)
    assert manager.active_face_embedder() is None


def test_job_manager_applies_live_camera_denoise_override(tmp_path) -> None:
    manager = JobManager(tmp_path / "jobs")
    config = CameraConfig(low_light_denoise_enabled=True)

    assert manager.camera_denoiser_enabled(0, config) is True

    manager.set_camera_denoiser_enabled(0, False)

    assert manager.camera_denoiser_enabled(0, config) is False


def make_track(
    embedding: np.ndarray | None,
    *,
    sample_state: str = "live",
    embedding_backend: str = "insightface-buffalo_l",
    pose_bucket: str | None = "frontal",
    pose_verified: bool = True,
    pose_yaw_deg: float | None = 0.0,
    pose_pitch_deg: float | None = 0.0,
    pose_roll_deg: float | None = 0.0,
    pose_face_size: int | None = 78,
    pose_reason: str | None = "Frontal pose verified",
    embedding_norm: float | None = None,
) -> TrackSnapshot:
    return TrackSnapshot(
        track_id=1,
        frame_index=12,
        timestamp_ms=400.0,
        bbox=(10, 10, 120, 140),
        confidence=0.91,
        label="guest",
        is_known=False,
        candidate_label=None,
        candidate_score=None,
        second_candidate_label=None,
        second_candidate_score=None,
        candidate_margin=None,
        decision_status="unknown",
        decision_label=None,
        decision_score=None,
        decision_reason="Waiting for face evidence",
        face_confidence=0.88,
        face_blur_score=120.0,
        face_brightness_score=130.0,
        face_match_score=None,
        face_match_status="no_sample",
        face_rejection_reason=None,
        pose_bucket=pose_bucket,
        pose_verified=pose_verified,
        pose_yaw_deg=pose_yaw_deg,
        pose_pitch_deg=pose_pitch_deg,
        pose_roll_deg=pose_roll_deg,
        pose_face_size=pose_face_size if embedding is not None else None,
        pose_reason=pose_reason if embedding is not None else None,
        face_hits=1,
        face_checks=1,
        face_checks_limit=None,
        face_checks_exhausted=False,
        registerable=embedding is not None,
        sample_state=sample_state,
        sample_age_frames=0 if sample_state == "live" else 6,
        face_bbox=(12, 14, 90, 102) if embedding is not None else None,
        embedding_backend=embedding_backend,
        embedding=embedding,
        embedding_norm=embedding_norm,
    )


def make_record(tmp_path) -> JobRecord:
    return JobRecord(
        job_id="job-1",
        input_source_name="camera:0",
        config={},
        job_dir=tmp_path,
        source_kind="camera"
    )


def test_record_frame_metrics_uses_recent_window_for_current_values(tmp_path) -> None:
    manager = JobManager(tmp_path / "jobs")
    record = make_record(tmp_path)

    for processing_ms in (30.0, 32.0, 31.0, 1.0):
        manager._record_frame_metrics(record, processing_ms, {"detect_ms": processing_ms, "render_ms": 1.0})

    assert record.metrics["current_processing_ms"] > 20.0
    assert record.metrics["current_processed_fps"] < 50.0
    assert record.metrics["current_detect_ms"] > 20.0


def test_analysis_tolerates_an_accepted_observation_without_a_candidate_score(tmp_path) -> None:
    manager = JobManager(tmp_path / "jobs")
    record = make_record(tmp_path)
    record.config = {"face": {"match_threshold": 0.5}}
    base = {
        "candidate_label": "Smey",
        "second_candidate_label": None,
        "second_candidate_score": None,
        "candidate_margin": None,
        "face_match_status": "accepted",
        "frame_index": 1,
        "timestamp_ms": 10.0,
    }
    record.track_observations[1] = [
        {**base, "candidate_score": None},
        {**base, "candidate_score": 0.72, "frame_index": 2, "timestamp_ms": 20.0},
    ]

    analysis = manager.get_analysis(record)

    assert analysis["tracks"][0]["accepted_candidate_score"] == pytest.approx(0.72)


def test_start_enrollment_session_creates_collecting_state(tmp_path) -> None:
    manager = JobManager(tmp_path / "jobs")
    record = make_record(tmp_path)
    record.latest_tracks = [make_track(np.array([1.0, 0.0], dtype=np.float32))]

    session = manager.start_enrollment_session(record, track_id=1, label="ASouth", embedding_backend="insightface-buffalo_l")
    tracks = manager.get_tracks(record)

    assert session["status"] == "collecting"
    assert session["accepted_count"] == 0
    assert session["target_count"] == 7
    assert session["coverage"][0]["bucket"] == "frontal"
    assert session["pose_target_bucket"] == "frontal"
    assert session["pose_streak_count"] == 1
    assert tracks[0]["enrollment_session"]["label"] == "ASouth"


def test_duplicate_samples_do_not_count_twice(tmp_path) -> None:
    manager = JobManager(tmp_path / "jobs")
    record = make_record(tmp_path)
    track = make_track(
        np.array([1.0, 0.0], dtype=np.float32),
        pose_bucket="left",
        pose_verified=True,
        pose_reason="Left pose verified"
    )
    record.latest_tracks = [track]

    manager.start_enrollment_session(record, track_id=1, label="ASouth", embedding_backend="insightface-buffalo_l")
    session = record.enrollment_sessions[1]
    session.accepted_samples = [
        EnrollmentAcceptedSample(
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            bucket="left",
            quality_score=0.9,
            diversity_score=0.0,
            face_confidence=0.9,
            blur_score=100.0,
            brightness_score=128.0,
            face_size=78,
            frame_index=11
        )
    ]
    session.last_sample_at_monotonic = time.monotonic() - 1.0
    session.pose_enabled = False
    session.pose_stability_frames = 1

    manager._advance_enrollment_session_locked(session, track, time.monotonic())

    assert session.accepted_count == 1
    assert session.latest_rejection_reason == "Need a different angle before saving another sample"


def test_session_times_out_when_not_enough_samples(tmp_path) -> None:
    manager = JobManager(tmp_path / "jobs")
    record = make_record(tmp_path)
    track = make_track(None, sample_state="stale")
    record.latest_tracks = [track]

    manager.start_enrollment_session(record, track_id=1, label="ASouth", embedding_backend="insightface-buffalo_l")
    session = record.enrollment_sessions[1]
    session.started_at_monotonic -= session.duration_seconds + 0.5

    manager._advance_enrollment_session_locked(session, track, time.monotonic())

    assert session.status == "failed"
    assert session.latest_rejection_reason == "Timed out before collecting enough diverse face samples"


def test_commit_completed_session_persists_all_embeddings(tmp_path) -> None:
    manager = JobManager(tmp_path / "jobs")
    record = make_record(tmp_path)
    record.latest_tracks = [make_track(np.array([1.0, 0.0], dtype=np.float32))]
    store = EnrollmentStore([], embedding_backend="insightface-buffalo_l")

    manager.start_enrollment_session(record, track_id=1, label="ASouth", embedding_backend="insightface-buffalo_l")
    session = record.enrollment_sessions[1]
    session.accepted_embeddings = [
        np.array([1.0, 0.0], dtype=np.float32),
        np.array([0.998, 0.012], dtype=np.float32),
        np.array([0.996, -0.018], dtype=np.float32),
        np.array([0.994, 0.026], dtype=np.float32),
        np.array([0.993, -0.031], dtype=np.float32),
        np.array([0.991, 0.038], dtype=np.float32),
        np.array([0.989, -0.044], dtype=np.float32)
    ]
    session.status = "completed"

    payload = manager.commit_enrollment_session(record, track_id=1, store=store)

    assert payload["persisted"] is True
    assert payload["saved_embedding_count"] == 8
    assert payload["template_embedding_count"] == 1
    assert store.summaries() == [{"label": "ASouth", "embedding_count": 8}]


def test_commit_completed_session_persists_sample_metadata(tmp_path) -> None:
    manager = JobManager(tmp_path / "jobs")
    record = make_record(tmp_path)
    record.latest_tracks = [make_track(np.array([1.0, 0.0], dtype=np.float32), embedding_norm=28.0)]
    store = EnrollmentStore([], embedding_backend="insightface-buffalo_l")

    manager.start_enrollment_session(record, track_id=1, label="ASouth", embedding_backend="insightface-buffalo_l")
    session = record.enrollment_sessions[1]
    session.accepted_samples = [
        EnrollmentAcceptedSample(
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            bucket="frontal",
            quality_score=0.9,
            diversity_score=0.0,
            face_confidence=0.9,
            blur_score=100.0,
            brightness_score=128.0,
            face_size=78,
            frame_index=11,
            embedding_norm=28.0,
            liveness_status="live",
            liveness_score=0.8,
            liveness_variance=0.01,
            timestamp_ms=366.0,
        ),
        EnrollmentAcceptedSample(
            embedding=np.array([0.98, 0.05], dtype=np.float32),
            bucket="left",
            quality_score=0.8,
            diversity_score=0.2,
            face_confidence=0.88,
            blur_score=90.0,
            brightness_score=120.0,
            face_size=76,
            frame_index=12,
            embedding_norm=27.0,
            liveness_status="live",
            liveness_score=0.82,
            liveness_variance=0.02,
            timestamp_ms=400.0,
        ),
    ]
    session.status = "completed"

    manager.commit_enrollment_session(record, track_id=1, store=store)

    samples = store.records[0].samples
    assert samples is not None
    assert samples[0].pose_bucket == "frontal"
    assert samples[0].embedding_norm == 28.0
    assert samples[-1].is_template is True


def test_frame_history_round_trips_frame_bundles(tmp_path) -> None:
    manager = JobManager(tmp_path / "jobs")
    record = make_record(tmp_path)
    track = make_track(np.array([1.0, 0.0], dtype=np.float32))
    record.frame_log_path = tmp_path / "frames.jsonl"

    payload = manager._frame_bundle_payload(
        frame_index=7,
        timestamp_ms=233.4,
        tracks=[track],
        events=[
            {
                "track_id": 1,
                "label": "South",
                "direction": "entry",
                "occupancy": 1,
                "frame_index": 7,
                "timestamp_ms": 233.4
            }
        ]
    )
    record.frame_log_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    frames = manager.get_frame_history(record)

    assert frames[0]["frame_index"] == 7
    assert frames[0]["timestamp_ms"] == 233.4
    assert frames[0]["tracks"][0]["track_id"] == 1
    assert frames[0]["events"][0]["direction"] == "entry"


def test_camera_records_do_not_persist_frame_history_by_default(tmp_path) -> None:
    manager = JobManager(tmp_path / "jobs")
    record = make_record(tmp_path)

    assert record.persists_frame_history is False
    assert manager.get_frame_history(record) == []


def test_job_metrics_record_source_and_processing_timing(tmp_path) -> None:
    manager = JobManager(tmp_path / "jobs")
    record = make_record(tmp_path)

    manager._record_source_info(
        record,
        30.0,
        1280,
        720,
        {
            "backend": "MSMF",
            "fourcc": "MJPG",
            "requested_backend": "MSMF",
            "requested_fourcc": "MJPG",
            "requested_width": 2048,
            "requested_height": 1536,
            "requested_fps": 30.0,
            "fps": 30.0,
            "profile_id": "webcam_2k_4_3",
        },
    )
    manager._record_frame_metrics(
        record,
        22.5,
        {
            "delivered_fps": 18.5,
            "unique_fps": 17.0,
            "total_frames": 10,
            "unique_frames": 9,
            "repeated_frames": 1,
            "repeat_ratio": 0.1,
            "max_repeat_run": 1,
        },
    )
    manager._record_frame_metrics(
        record,
        27.5,
        {
            "delivered_fps": 17.9,
            "unique_fps": 15.2,
            "total_frames": 20,
            "unique_frames": 17,
            "repeated_frames": 3,
            "repeat_ratio": 0.15,
            "max_repeat_run": 2,
        },
    )

    metrics = manager.get_metrics(record)

    assert metrics["reported_source_fps"] == 30.0
    assert metrics["source_fps"] == 17.9
    assert metrics["unique_fps"] == 15.2
    assert metrics["source_width"] == 1280
    assert metrics["source_height"] == 720
    assert metrics["source_backend"] == "MSMF"
    assert metrics["source_fourcc"] == "MJPG"
    assert metrics["requested_width"] == 2048
    assert metrics["requested_height"] == 1536
    assert metrics["requested_fps"] == 30.0
    assert metrics["camera_profile_id"] == "webcam_2k_4_3"
    assert metrics["total_source_frames"] == 20
    assert metrics["unique_frames"] == 17
    assert metrics["repeated_frames"] == 3
    assert metrics["repeat_ratio"] == 0.15
    assert metrics["max_repeat_run"] == 2
    assert metrics["processed_frames"] == 2
    assert metrics["last_processing_ms"] == 27.5
    assert metrics["average_processing_ms"] == 25.0
    assert metrics["processed_fps"] == 40.0
    assert metrics["average_detect_ms"] is None
    assert metrics["average_face_ms"] is None
    assert metrics["average_render_ms"] is None
    assert metrics["average_other_ms"] is None


def test_job_metrics_track_rolling_work_split_averages(tmp_path) -> None:
    manager = JobManager(tmp_path / "jobs")
    record = make_record(tmp_path)

    manager._record_frame_metrics(
        record,
        30.0,
        {
            "delivered_fps": 18.0,
            "unique_fps": 18.0,
            "detect_ms": 12.0,
            "face_ms": 8.0,
            "render_ms": 4.0,
        },
    )
    manager._record_frame_metrics(
        record,
        24.0,
        {
            "delivered_fps": 19.0,
            "unique_fps": 19.0,
            "detect_ms": 10.0,
            "face_ms": 6.0,
            "render_ms": 2.0,
        },
    )

    metrics = manager.get_metrics(record)

    assert metrics["detect_ms"] == 10.0
    assert metrics["face_ms"] == 6.0
    assert metrics["render_ms"] == 2.0
    assert metrics["other_ms"] == 6.0
    assert metrics["average_detect_ms"] == 11.0
    assert metrics["average_face_ms"] == 7.0
    assert metrics["average_render_ms"] == 3.0
    assert metrics["average_other_ms"] == 6.0


def test_job_metrics_record_dual_camera_batch_shape(tmp_path) -> None:
    manager = JobManager(tmp_path / "jobs")
    record = make_record(tmp_path)

    manager._record_frame_metrics(
        record,
        20.0,
        {
            "dual_batch_size": 1,
            "dual_single_frame_batch": True,
            "dual_batch_wait_ms": 12.5,
            "dual_adaptive_batch_wait_ms": 4.0,
        },
    )

    metrics = manager.get_metrics(record)

    assert metrics["dual_batch_size"] == 1
    assert metrics["dual_single_frame_batch"] is True
    assert metrics["dual_batch_wait_ms"] == 12.5
    assert metrics["dual_adaptive_batch_wait_ms"] == 4.0


def test_job_source_info_accepts_capture_negotiation_keys(tmp_path) -> None:
    manager = JobManager(tmp_path / "jobs")
    record = make_record(tmp_path)

    manager._record_source_info(
        record,
        60.0,
        1920,
        1080,
        {
            "requested_backend": "DSHOW",
            "delivered_backend": "DSHOW",
            "requested_fourcc": "YUY2",
            "delivered_fourcc": "YUY2",
            "requested_width": 1920,
            "requested_height": 1080,
            "requested_fps": 60.0,
            "profile_id": "arducam_b0497_1080p60",
        },
    )
    metrics = manager.get_metrics(record)

    assert metrics["source_backend"] == "DSHOW"
    assert metrics["source_fourcc"] == "YUY2"
    assert metrics["requested_backend"] == "DSHOW"
    assert metrics["requested_fourcc"] == "YUY2"
    assert metrics["camera_profile_id"] == "arducam_b0497_1080p60"


def test_dual_camera_batch_wait_scales_with_fastest_camera_period() -> None:
    assert dual_camera_batch_wait_seconds((60.0, 60.0)) == pytest.approx(0.0125)
    assert dual_camera_batch_wait_seconds((30.0, 10.0)) == pytest.approx(0.025)
    assert dual_camera_batch_wait_seconds((90.0, 60.0)) == pytest.approx(1.0 / 90.0 * 0.75)


def test_dual_camera_batch_wait_is_bounded_for_missing_or_slow_rates() -> None:
    assert dual_camera_batch_wait_seconds((None, 0.0)) == pytest.approx(0.050)
    assert dual_camera_batch_wait_seconds((5.0, 10.0)) == pytest.approx(0.050)
    assert dual_camera_batch_wait_seconds((1000.0, 60.0)) == pytest.approx(0.004)


def test_dual_camera_adaptive_batch_wait_predicts_missing_frame_due_soon() -> None:
    states = {
        "A": _CameraReadState(frame=np.zeros((1, 1, 3), dtype=np.uint8), frame_index=10, timestamp_ms=1000.0, period_seconds=1.0 / 30.0),
        "B": _CameraReadState(frame=np.zeros((1, 1, 3), dtype=np.uint8), frame_index=9, timestamp_ms=973.0, period_seconds=1.0 / 30.0),
    }

    wait = dual_camera_adaptive_batch_wait_seconds(["A"], states, 0.025)

    assert wait == pytest.approx(0.01133, abs=0.001)


def test_dual_camera_adaptive_batch_wait_caps_when_missing_frame_is_late() -> None:
    states = {
        "A": _CameraReadState(frame=np.zeros((1, 1, 3), dtype=np.uint8), frame_index=10, timestamp_ms=1000.0, period_seconds=1.0 / 30.0),
        "B": _CameraReadState(frame=np.zeros((1, 1, 3), dtype=np.uint8), frame_index=5, timestamp_ms=900.0, period_seconds=1.0 / 30.0),
    }

    wait = dual_camera_adaptive_batch_wait_seconds(["A"], states, 0.025)

    assert wait == pytest.approx(0.004)


def test_dual_camera_pair_scheduler_batches_ready_slots_and_keeps_fast_slot_moving(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import smartcampus.backends.ultralytics_batched as batched_backend
    import smartcampus.jobs as jobs_module
    import smartcampus.pipeline as pipeline_module

    manager = JobManager(tmp_path / "jobs")
    records: dict[str, JobRecord] = {}
    for slot_id, camera_index in {"A": 0, "B": 1}.items():
        job_dir = tmp_path / slot_id
        (job_dir / "output").mkdir(parents=True)
        records[slot_id] = JobRecord(
            job_id=f"job-{slot_id}",
            input_source_name=f"camera:{camera_index}",
            config={},
            job_dir=job_dir,
            source_kind="camera",
        )

    configs = {
        slot_id: AppConfig(
            model=ModelConfig(),
            doorway=DoorwayConfig(),
            face=FaceConfig(),
            camera=CameraConfig(camera_role=slot_id, fps=60.0 if slot_id == "A" else 30.0),
        )
        for slot_id in records
    }
    frame_a0 = np.full((24, 32, 3), 10, dtype=np.uint8)
    frame_a1 = np.full((24, 32, 3), 20, dtype=np.uint8)
    frame_b0 = np.full((24, 32, 3), 30, dtype=np.uint8)
    stop_events = [record.stop_event for record in records.values()]

    class FakeCapture:
        def __init__(self, frames: list[np.ndarray], fps: float) -> None:
            self.frames = list(frames)
            self.fps = fps
            self.opened = True

        def isOpened(self) -> bool:
            return self.opened

        def read(self) -> tuple[bool, np.ndarray]:
            if self.frames:
                return True, self.frames.pop(0).copy()
            time.sleep(0.01)
            return True, np.full((24, 32, 3), 40, dtype=np.uint8)

        def get(self, _prop: int) -> float:
            return self.fps

        def release(self) -> None:
            self.opened = False

    captures = {
        0: FakeCapture([frame_a0, frame_a1, frame_a1, frame_a1], fps=60.0),
        1: FakeCapture([frame_b0, frame_b0, frame_b0], fps=30.0),
    }

    def fake_open_video_capture(camera_index: int, _camera_config: CameraConfig):
        return captures[camera_index], None

    class FakePipeline:
        init_kwargs: list[dict] = []

        def __init__(self, config: AppConfig, _enrollment_store: EnrollmentStore, **_kwargs) -> None:
            self.__class__.init_kwargs.append(dict(_kwargs))
            self.slot_id = config.camera.camera_role
            self.face_embedder = type("FakeEmbedder", (), {"model": object()})()
            self.last_frame_breakdown = {"detect_ms": 0.0, "face_ms": 0.0, "render_ms": 0.0}
            self.active_enrollment_track_ids: set[int] = set()

        def process_frame_with_tracks(self, frame, *_args, **_kwargs):
            if self.slot_id == "B":
                time.sleep(0.05)
            return frame, [], []

    class FakeBatchedDetector:
        calls: list[tuple[int, ...]] = []
        live_embedder_states: list[object | None] = []
        init_kwargs: dict | None = None

        def __init__(self, **_kwargs) -> None:
            self.__class__.init_kwargs = dict(_kwargs)

        def track_frames(self, frames, stream_indices=None):
            indices = tuple(stream_indices or range(len(frames)))
            self.calls.append(indices)
            self.live_embedder_states.append(manager.active_face_embedder())
            if len(indices) == 1 and indices == (0,):
                for stop_event in stop_events:
                    stop_event.set()
            return [
                type(
                    "FakeBatchedResult",
                    (),
                    {"person_tracks": [], "non_person_detections": []},
                )()
                for _frame in frames
            ]

    monkeypatch.setattr(pipeline_module, "open_video_capture", fake_open_video_capture)
    monkeypatch.setattr(pipeline_module, "normalize_camera_frame", lambda frame, _cfg: frame)
    monkeypatch.setattr(pipeline_module, "_frame_has_signal", lambda _frame: True)
    monkeypatch.setattr(jobs_module, "DoorwayPipeline", FakePipeline)
    monkeypatch.setattr(batched_backend, "UltralyticsBatchedByteTracker", FakeBatchedDetector)
    monkeypatch.setattr(
        jobs_module,
        "CameraReaderProcess",
        _make_fake_camera_reader_process_class(captures),
    )
    monkeypatch.setattr(jobs_module, "DUAL_CAMERA_BATCH_WAIT_MIN_SECONDS", 0.001)
    monkeypatch.setattr(jobs_module, "DUAL_CAMERA_BATCH_WAIT_MAX_SECONDS", 0.005)

    manager._run_camera_job_pair(
        records,
        {"A": 0, "B": 1},
        configs,
        {"A": EnrollmentStore([]), "B": EnrollmentStore([])},
    )

    assert FakeBatchedDetector.calls[0] == (0, 1)
    assert FakeBatchedDetector.live_embedder_states[0] is None
    assert any(value is not None for value in FakeBatchedDetector.live_embedder_states[1:])
    assert manager.active_face_embedder() is None
    assert FakeBatchedDetector.init_kwargs is not None
    assert FakeBatchedDetector.init_kwargs["frame_rates"] == [60.0, 30.0]
    assert FakeBatchedDetector.init_kwargs["detector_iou"] == pytest.approx(0.7)
    assert len(FakePipeline.init_kwargs) == 2
    assert all(kwargs["enable_tracker"] is False for kwargs in FakePipeline.init_kwargs)
    assert all(kwargs["guest_memory_store"] is None for kwargs in FakePipeline.init_kwargs)
    assert FakePipeline.init_kwargs[0]["entry_reconciler"] is FakePipeline.init_kwargs[1]["entry_reconciler"]
    assert FakePipeline.init_kwargs[0]["shared_face_embedding_source"] is None
    assert FakePipeline.init_kwargs[1]["shared_face_embedding_source"] is not None
    assert (0,) in FakeBatchedDetector.calls
    assert records["A"].metrics["dual_batch_size"] == 1
    assert records["A"].status == "stopped"
    assert records["B"].status == "stopped"


def test_dual_camera_metrics_use_full_shared_batch_latency(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import smartcampus.backends.ultralytics_batched as batched_backend
    import smartcampus.camera_denoise as camera_denoise_module
    import smartcampus.jobs as jobs_module
    import smartcampus.pipeline as pipeline_module

    manager = JobManager(tmp_path / "jobs")
    records: dict[str, JobRecord] = {}
    for slot_id, camera_index in {"A": 0, "B": 1}.items():
        job_dir = tmp_path / f"latency-{slot_id}"
        (job_dir / "output").mkdir(parents=True)
        records[slot_id] = JobRecord(
            job_id=f"job-latency-{slot_id}",
            input_source_name=f"camera:{camera_index}",
            config={},
            job_dir=job_dir,
            source_kind="camera",
        )

    configs = {
        slot_id: AppConfig(
            model=ModelConfig(),
            doorway=DoorwayConfig(),
            face=FaceConfig(),
            camera=CameraConfig(camera_role=slot_id, fps=60.0, low_light_denoise_enabled=True),
        )
        for slot_id in records
    }
    class FakeCapture:
        def __init__(self, value: int) -> None:
            self.value = value
            self.reads = 0
            self.opened = True

        def isOpened(self) -> bool:
            return self.opened

        def read(self) -> tuple[bool, np.ndarray]:
            self.reads += 1
            return True, np.full((24, 32, 3), (self.value + self.reads) % 255, dtype=np.uint8)

        def get(self, _prop: int) -> float:
            return 60.0

        def release(self) -> None:
            self.opened = False

    captures = {0: FakeCapture(10), 1: FakeCapture(40)}

    def fake_open_video_capture(camera_index: int, _camera_config: CameraConfig):
        return captures[camera_index], None

    class FakePipeline:
        calls = 0

        def __init__(self, _config: AppConfig, _enrollment_store: EnrollmentStore, **_kwargs) -> None:
            self.last_frame_breakdown = {"detect_ms": 0.0, "face_ms": 0.0, "render_ms": 0.0}
            self.active_enrollment_track_ids: set[int] = set()

        def can_batch_identity_embeddings(self) -> bool:
            return False

        def process_frame_with_tracks(self, frame, *_args, detect_ms=None, **_kwargs):
            FakePipeline.calls += 1
            if FakePipeline.calls >= 2:
                for record in records.values():
                    record.stop_event.set()
            self.last_frame_breakdown = {"detect_ms": round(float(detect_ms or 0.0), 2), "face_ms": 0.0, "render_ms": 0.0}
            return frame, [], []

    class FakeBatchedDetector:
        def __init__(self, **_kwargs) -> None:
            pass

        def track_frames(self, frames, stream_indices=None):
            time.sleep(0.02)
            return [
                type(
                    "FakeBatchedResult",
                    (),
                    {"person_tracks": [], "non_person_detections": []},
                )()
                for _frame in frames
            ]

    class SlowDenoiser:
        def process(self, frame):
            time.sleep(0.015)
            return type(
                "FakeDenoiseResult",
                (),
                {"frame": frame, "active": True, "metric": 3.0, "processing_ms": 15.0},
            )()

    monkeypatch.setattr(pipeline_module, "open_video_capture", fake_open_video_capture)
    monkeypatch.setattr(pipeline_module, "normalize_camera_frame", lambda frame, _cfg: frame)
    monkeypatch.setattr(pipeline_module, "_frame_has_signal", lambda _frame: True)
    monkeypatch.setattr(jobs_module, "DoorwayPipeline", FakePipeline)
    monkeypatch.setattr(batched_backend, "UltralyticsBatchedByteTracker", FakeBatchedDetector)
    monkeypatch.setattr(camera_denoise_module, "create_camera_denoiser", lambda _cfg, **_kwargs: SlowDenoiser())
    monkeypatch.setattr(
        jobs_module,
        "CameraReaderProcess",
        _make_fake_camera_reader_process_class(captures),
    )

    manager._run_camera_job_pair(
        records,
        {"A": 0, "B": 1},
        configs,
        {"A": EnrollmentStore([]), "B": EnrollmentStore([])},
    )

    detect_values = [
        float(record.metrics["detect_ms"])
        for record in records.values()
        if record.metrics.get("detect_ms") is not None
    ]
    processing_values = [
        float(record.metrics["last_processing_ms"])
        for record in records.values()
        if record.metrics.get("last_processing_ms") is not None
    ]
    assert detect_values and max(detect_values) >= 18.0
    assert processing_values and max(processing_values) >= 33.0
    assert all(record.metrics["camera_denoise_ms"] == 15.0 for record in records.values())


def test_dual_camera_pair_scheduler_batches_face_id_across_ready_streams(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import smartcampus.backends.ultralytics_batched as batched_backend
    import smartcampus.jobs as jobs_module
    import smartcampus.pipeline as pipeline_module

    manager = JobManager(tmp_path / "jobs")
    records: dict[str, JobRecord] = {}
    for slot_id, camera_index in {"A": 0, "B": 1}.items():
        job_dir = tmp_path / slot_id
        (job_dir / "output").mkdir(parents=True)
        records[slot_id] = JobRecord(
            job_id=f"job-{slot_id}",
            input_source_name=f"camera:{camera_index}",
            config={},
            job_dir=job_dir,
            source_kind="camera",
        )
    configs = {
        slot_id: AppConfig(
            model=ModelConfig(),
            doorway=DoorwayConfig(),
            face=FaceConfig(),
            camera=CameraConfig(camera_role=slot_id, fps=30.0),
        )
        for slot_id in records
    }
    stop_events = [record.stop_event for record in records.values()]

    class FakeCapture:
        def __init__(self, value: int) -> None:
            self.frame = np.full((24, 32, 3), value, dtype=np.uint8)

        def isOpened(self) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray]:
            return True, self.frame.copy()

        def get(self, _prop: int) -> float:
            return 30.0

        def release(self) -> None:
            pass

    captures = {0: FakeCapture(20), 1: FakeCapture(40)}

    def fake_open_video_capture(camera_index: int, _camera_config: CameraConfig):
        return captures[camera_index], None

    class FakeEmbedder:
        calls: list[list[str]] = []

        def embed_detections_batch(self, raw_dets):
            self.calls.append(list(raw_dets))
            return [
                type(
                    "FakeObservation",
                    (),
                    {
                        "embedding": np.array([1.0], dtype=np.float32),
                        "pose": None,
                    },
                )()
                for _raw_det in raw_dets
            ]

    shared_embedder = FakeEmbedder()

    class FakePipeline:
        def __init__(self, config: AppConfig, _enrollment_store: EnrollmentStore, **_kwargs) -> None:
            self.slot_id = config.camera.camera_role
            self.face_embedder = shared_embedder
            self.last_frame_breakdown = {"detect_ms": 0.0, "face_ms": 0.0, "render_ms": 0.0}
            self.active_enrollment_track_ids: set[int] = set()

        def can_batch_identity_embeddings(self) -> bool:
            return True

        def prepare_identity_frame(self, _frame_index, tracks, _non_person_detections=None):
            return {track.track_id for track in tracks}

        def begin_batched_identity_resolution(self, _frame, tracks, _frame_index):
            labels = {track.track_id: f"guest-{self.slot_id}" for track in tracks}
            pending = [
                type(
                    "FakeCandidate",
                    (),
                    {
                        "track": track,
                        "pre": type("FakePre", (), {"raw_det": f"{self.slot_id}:{track.track_id}"})(),
                        "antispoof": object(),
                    },
                )()
                for track in tracks
            ]
            return labels, pending

        def _count_face_gate(self, *_args, **_kwargs):
            pass

        def finish_batched_identity_resolution(self, labels, pending, _observations):
            for candidate in pending:
                labels[candidate.track.track_id] = f"known-{self.slot_id}"

        def render_frame_with_resolved_identities(
            self,
            frame,
            frame_index,
            _timestamp_ms,
            _tracks,
            _labels,
            **_kwargs,
        ):
            self.last_frame_breakdown = {"detect_ms": 1.0, "face_ms": 2.0, "render_ms": 1.0}
            return frame, [], []

    class FakeBatchedDetector:
        def __init__(self, **_kwargs) -> None:
            pass

        def track_frames(self, frames, stream_indices=None):
            indices = tuple(stream_indices or range(len(frames)))
            if indices == (0, 1):
                for stop_event in stop_events:
                    stop_event.set()
            return [
                type(
                    "FakeBatchedResult",
                    (),
                    {
                        "person_tracks": [
                            PersonTrack(
                                track_id=int(index) + 1,
                                bbox=(1, 1, 10, 10),
                                confidence=0.9,
                                class_id=0,
                                class_name="person",
                            )
                        ],
                        "non_person_detections": [],
                    },
                )()
                for index, _frame in zip(indices, frames, strict=True)
            ]

    monkeypatch.setattr(pipeline_module, "open_video_capture", fake_open_video_capture)
    monkeypatch.setattr(pipeline_module, "normalize_camera_frame", lambda frame, _cfg: frame)
    monkeypatch.setattr(pipeline_module, "_frame_has_signal", lambda _frame: True)
    monkeypatch.setattr(jobs_module, "DoorwayPipeline", FakePipeline)
    monkeypatch.setattr(batched_backend, "UltralyticsBatchedByteTracker", FakeBatchedDetector)
    monkeypatch.setattr(
        jobs_module,
        "CameraReaderProcess",
        _make_fake_camera_reader_process_class(captures),
    )

    manager._run_camera_job_pair(
        records,
        {"A": 0, "B": 1},
        configs,
        {"A": EnrollmentStore([]), "B": EnrollmentStore([])},
    )

    assert FakeEmbedder.calls == [["A:1", "B:2"]]
    assert records["A"].metrics["cross_stream_faceid_batch"] is True
    assert records["A"].metrics["cross_stream_faceid_candidates"] == 2
    assert records["B"].metrics["cross_stream_faceid_batch"] is True
    assert records["B"].metrics["cross_stream_faceid_candidates"] == 2


def test_job_metrics_separate_capture_and_ai_input_fps(tmp_path) -> None:
    manager = JobManager(tmp_path / "jobs")
    record = make_record(tmp_path)

    manager._record_capture_freshness_metrics(
        record,
        {
            "current_delivered_fps": 30.0,
            "delivered_fps": 29.8,
            "current_unique_fps": 29.7,
            "unique_fps": 29.5,
            "total_frames": 60,
            "unique_frames": 59,
            "repeated_frames": 1,
            "repeat_ratio": 0.0167,
            "max_repeat_run": 1,
        },
    )
    manager._record_frame_metrics(
        record,
        50.0,
        {
            "current_delivered_fps": 14.0,
            "delivered_fps": 15.0,
            "current_unique_fps": 14.0,
            "unique_fps": 15.0,
            "total_frames": 30,
            "unique_frames": 30,
            "repeated_frames": 0,
            "repeat_ratio": 0.0,
            "max_repeat_run": 0,
        },
    )

    metrics = manager.get_metrics(record)

    assert metrics["current_capture_unique_fps"] == 29.7
    assert metrics["capture_unique_fps"] == 29.5
    assert metrics["current_ai_input_unique_fps"] == 14.0
    assert metrics["ai_input_unique_fps"] == 15.0
    assert metrics["current_unique_fps"] == 14.0


def test_single_camera_job_uses_latest_frame_reader(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import smartcampus.camera_denoise as camera_denoise_module
    import smartcampus.adaptive_exposure as adaptive_exposure_module
    import smartcampus.jobs as jobs_module
    import smartcampus.pipeline as pipeline_module

    manager = JobManager(tmp_path / "jobs")
    job_dir = tmp_path / "job"
    (job_dir / "output").mkdir(parents=True)
    record = JobRecord(
        job_id="job-single",
        input_source_name="camera:0",
        config={},
        job_dir=job_dir,
        source_kind="camera",
    )
    config = AppConfig(
        model=ModelConfig(),
        doorway=DoorwayConfig(),
        face=FaceConfig(),
        camera=CameraConfig(fps=60.0, low_light_denoise_enabled=True),
    )

    class FakeCapture:
        def __init__(self) -> None:
            self.frames = [
                np.full((24, 32, 3), value, dtype=np.uint8)
                for value in range(10, 90, 5)
            ]
            self.opened = True

        def isOpened(self) -> bool:
            return self.opened

        def read(self) -> tuple[bool, np.ndarray | None]:
            if not self.frames:
                # A real live camera is retried after EOF. Stop this finite
                # fixture explicitly so the test exercises latest-frame
                # handoff without entering the production reconnect loop.
                record.stop_event.set()
                return False, None
            time.sleep(0.001)
            return True, self.frames.pop(0).copy()

        def get(self, _prop: int) -> float:
            return 60.0

        def release(self) -> None:
            self.opened = False

    def fake_open_video_capture(_camera_index: int, _camera_config: CameraConfig):
        return FakeCapture(), None

    class FakePipeline:
        def __init__(self, _config: AppConfig, _enrollment_store: EnrollmentStore, **_kwargs) -> None:
            self.last_frame_breakdown = {"detect_ms": 0.0, "face_ms": 0.0, "render_ms": 0.0}
            self.active_enrollment_track_ids: set[int] = set()

        def process_frame(self, frame, *_args, **_kwargs):
            time.sleep(0.006)
            return frame, [], []

    class SlowDenoiser:
        active = True
        metric_ema = 3.0

        def process(self, frame):
            time.sleep(0.01)
            return type(
                "FakeDenoiseResult",
                (),
                {"frame": frame, "active": True, "metric": 3.0, "processing_ms": 10.0},
            )()

    class FakeExposureController:
        calls: list[dict[str, object]] = []

        def observe(self, _frame, _snapshots, **kwargs):
            assert kwargs.get("captured_at", 0.0) > 0.0
            assert kwargs.get("frame_id") is not None
            self.calls.append(dict(kwargs))
            return {}

        def close(self) -> None:
            pass

    monkeypatch.setattr(pipeline_module, "open_video_capture", fake_open_video_capture)
    monkeypatch.setattr(pipeline_module, "normalize_camera_frame", lambda frame, _cfg: frame)
    monkeypatch.setattr(pipeline_module, "_frame_has_signal", lambda _frame: True)
    monkeypatch.setattr(jobs_module, "DoorwayPipeline", FakePipeline)
    monkeypatch.setattr(camera_denoise_module, "create_camera_denoiser", lambda _cfg, **_kwargs: SlowDenoiser())
    exposure_controller = FakeExposureController()
    monkeypatch.setattr(
        adaptive_exposure_module,
        "create_adaptive_exposure_controller",
        lambda *_args, **_kwargs: exposure_controller,
    )

    manager._run_camera_job(record, 0, config, EnrollmentStore([]))

    metrics = manager.get_metrics(record)
    assert record.status == "stopped"
    assert metrics["capture_total_frames"] > metrics["processed_frames"]
    assert metrics["capture_unique_frames"] > metrics["unique_frames"]
    assert metrics["camera_denoise_ms"] == 10.0
    assert metrics["last_processing_ms"] >= 15.0
    assert exposure_controller.calls
    assert len(exposure_controller.calls) == metrics["processed_frames"]


def test_stop_marks_running_job_as_stopping(tmp_path) -> None:
    manager = JobManager(tmp_path / "jobs")
    record = make_record(tmp_path)
    record.status = "running"
    manager._jobs[record.job_id] = record

    stopped = manager.stop(record.job_id)

    assert stopped is record
    assert record.stop_event.is_set() is True
    assert record.status == "stopping"


def test_shutdown_stops_all_live_jobs(tmp_path) -> None:
    manager = JobManager(tmp_path / "jobs")
    records = [make_record(tmp_path), make_record(tmp_path)]
    records[1].job_id = "job-second"
    for record in records:
        record.status = "running"
        manager._jobs[record.job_id] = record

    manager.shutdown()

    assert all(record.stop_event.is_set() for record in records)
    assert all(record.status == "stopping" for record in records)


def test_get_latest_frame_encodes_from_latest_stage_frame_on_demand(tmp_path) -> None:
    manager = JobManager(tmp_path / "jobs")
    record = make_record(tmp_path)
    record.latest_stage_frame = np.full((16, 16, 3), 120, dtype=np.uint8)
    record.latest_frame_bytes = None
    record.latest_frame_bytes_dirty = True

    payload = manager.get_latest_frame(record)

    assert payload is not None
    assert record.latest_frame_bytes == payload
    assert record.latest_frame_bytes_dirty is False


def test_frame_bundle_payload_includes_passage_decision_and_shadow_confirmation(tmp_path) -> None:
    manager = JobManager(tmp_path / "jobs")
    passage_decision = {"track_id": 1, "reason": "test passage"}
    shadow_confirmation = {"track_id": 1, "confirmed": False, "reason": "test shadow"}

    payload = manager._frame_bundle_payload(
        frame_index=5,
        timestamp_ms=166.7,
        tracks=[],
        events=[],
        reconciled_entry_events=[],
        passage_decision=passage_decision,
        entry_shadow_confirmation=shadow_confirmation,
        confirmed_inside_labels=["Alice"],
    )

    assert payload["frame_index"] == 5
    assert payload["passage_decision"] == passage_decision
    assert payload["entry_shadow_confirmation"] == shadow_confirmation
    assert payload["confirmed_inside_labels"] == ["Alice"]


def test_frame_bundle_writer_persists_occupancy_without_repeating_old_evidence(tmp_path) -> None:
    @dataclass
    class Decision:
        track_id: int
        frame_index: int
        reason: str = "test passage"

    class ReconciledEvent:
        def to_dict(self) -> dict:
            return {
                "status": "confirmed",
                "direction": "entry",
                "label": "Alice",
                "identity_key": "student:alice",
                "last_update_frame_index": 5,
            }

    class Doorway:
        decisions = [Decision(track_id=1, frame_index=5)]

    class Pipeline:
        doorway = Doorway()
        last_reconciled_entry_events = [ReconciledEvent()]
        last_entry_shadow_confirmation = {
            "track_id": 1,
            "frame_index": 5,
            "confirmed": False,
            "reason": "ambiguous",
        }
        active_enrollment_track_ids: set[int] = set()

    manager = JobManager(tmp_path / "jobs")
    record = make_record(tmp_path)
    related_record = make_record(tmp_path)
    related_record.job_id = "job-related"
    event_file = StringIO()
    frame_log_file = StringIO()
    pipeline = Pipeline()
    writer = manager._make_frame_bundle_writer(
        record,
        event_file,
        frame_log_file,
        pipeline,
        occupancy_records=[record, related_record],
    )

    writer(np.zeros((4, 4, 3), dtype=np.uint8), [], [], 5, 166.7)
    pipeline.last_reconciled_entry_events = []
    writer(np.zeros((4, 4, 3), dtype=np.uint8), [], [], 6, 200.0)

    frames = [json.loads(line) for line in frame_log_file.getvalue().splitlines()]
    assert frames[0]["confirmed_inside_labels"] == ["Alice"]
    assert frames[0]["passage_decision"]["frame_index"] == 5
    assert frames[0]["entry_shadow_confirmation"]["frame_index"] == 5
    assert frames[1]["confirmed_inside_labels"] == ["Alice"]
    assert "passage_decision" not in frames[1]
    assert "entry_shadow_confirmation" not in frames[1]
    assert record.confirmed_inside_labels == ["Alice"]
    assert related_record.confirmed_inside_labels == ["Alice"]


def test_inside_accepted_identity_populates_and_persists_session_occupancy(tmp_path) -> None:
    class Pipeline:
        config = SimpleNamespace(camera=SimpleNamespace(camera_role="inside_cam"))
        doorway = SimpleNamespace(decisions=[])
        last_reconciled_entry_events: list = []
        last_entry_shadow_confirmation = None
        active_enrollment_track_ids: set[int] = set()

    manager = JobManager(tmp_path / "jobs")
    record = make_record(tmp_path)
    related_record = make_record(tmp_path)
    related_record.job_id = "job-related"
    frame_log_file = StringIO()
    writer = manager._make_frame_bundle_writer(
        record,
        StringIO(),
        frame_log_file,
        Pipeline(),
        occupancy_records=[record, related_record],
    )
    track = make_track(None)
    track.label = "Phanith"
    track.is_known = True
    track.decision_status = "accepted"
    track.decision_label = "Phanith"

    writer(np.zeros((4, 4, 3), dtype=np.uint8), [track], [], 5, 166.7)
    writer(np.zeros((4, 4, 3), dtype=np.uint8), [], [], 6, 200.0)

    frames = [json.loads(line) for line in frame_log_file.getvalue().splitlines()]
    assert frames[0]["confirmed_inside_labels"] == ["Phanith"]
    assert frames[1]["confirmed_inside_labels"] == ["Phanith"]
    assert related_record.confirmed_inside_labels == ["Phanith"]


def test_frame_writer_removes_deleted_identity_from_persisted_occupancy(tmp_path) -> None:
    backend = "adaface-test"
    store = EnrollmentStore([], embedding_backend=backend)
    store.add("Alice", [np.array([1.0], dtype=np.float32)], backend)

    class Pipeline:
        config = SimpleNamespace(camera=SimpleNamespace(camera_role="inside_cam"))
        doorway = SimpleNamespace(decisions=[])
        last_reconciled_entry_events: list = []
        last_entry_shadow_confirmation = None
        active_enrollment_track_ids: set[int] = set()
        enrollment_store = store

    manager = JobManager(tmp_path / "jobs")
    record = make_record(tmp_path)
    record.confirmed_inside_labels = ["Alice"]
    frame_log_file = StringIO()
    writer = manager._make_frame_bundle_writer(
        record,
        StringIO(),
        frame_log_file,
        Pipeline(),
        occupancy_records=[record],
    )

    store.delete("Alice")
    writer(np.zeros((4, 4, 3), dtype=np.uint8), [], [], 6, 200.0)

    assert record.confirmed_inside_labels == []
    assert json.loads(frame_log_file.getvalue())["confirmed_inside_labels"] == []


def test_outside_identity_does_not_populate_inside_occupancy() -> None:
    pipeline = SimpleNamespace(
        config=SimpleNamespace(camera=SimpleNamespace(camera_role="outside_cam")),
    )
    track = make_track(None)
    track.label = "Phanith"
    track.is_known = True
    track.decision_status = "accepted"
    track.decision_label = "Phanith"

    assert JobManager._inside_identity_labels(pipeline, [track]) == []
