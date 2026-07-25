from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import json
import logging
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import queue
from statistics import median
import shutil
import threading
import time
from typing import Any, Callable
import uuid

import cv2
import numpy as np

from .config import AppConfig
from .camera_reader_process import CameraReaderProcess
from .entry_reconciler import DoorEntryReconciler, ReconcilerConfig
from .guest_memory import GuestMemoryStore
from .identity import EnrollmentSample, EnrollmentStore
from .pipeline import DoorwayPipeline
from .system_resources import defragment_runtime_memory, jetson_thermal_snapshot, system_memory_snapshot
from .types import TrackSnapshot
from .utils import cosine_similarity, l2_normalize


logger = logging.getLogger(__name__)

ENROLLMENT_CAPTURE_PLAN = (
    ("frontal", 1, "Look forward and hold steady"),
    ("left_34", 1, "Turn partly left"),
    ("left", 1, "Turn farther left"),
    ("right_34", 1, "Turn partly right"),
    ("right", 1, "Turn farther right"),
    ("vertical", 1, "Lift your chin slightly"),
    ("down", 1, "Lower your chin slightly")
)
ENROLLMENT_TARGET_SAMPLES = sum(target for _bucket, target, _instruction in ENROLLMENT_CAPTURE_PLAN)
ENROLLMENT_DURATION_SECONDS = 10.0
ENROLLMENT_MIN_SAMPLE_GAP_SECONDS = 0.45
ENROLLMENT_DUPLICATE_SIMILARITY = 0.985
ENROLLMENT_BUCKET_DIVERSITY_SIMILARITY = 0.975
ENROLLMENT_OUTLIER_SIMILARITY = 0.85
ROLLING_METRIC_WINDOW_SECONDS = 10.0
CURRENT_METRIC_WINDOW_SECONDS = 2.0
DUAL_CAMERA_BATCH_WAIT_MIN_SECONDS = 0.004
DUAL_CAMERA_BATCH_WAIT_MAX_SECONDS = 0.050
DUAL_CAMERA_BATCH_WAIT_FRACTION = 0.75
DUAL_CAMERA_BATCH_WAIT_SLACK_FRACTION = 0.15
DUAL_CAMERA_BATCH_WAIT_MIN_SLACK_SECONDS = 0.001
DUAL_CAMERA_BATCH_WAIT_MAX_SLACK_SECONDS = 0.006
CAMERA_READ_FAILURES_BEFORE_RECONNECT = 3
CAMERA_RECONNECT_INITIAL_DELAY_SECONDS = 0.25
CAMERA_RECONNECT_MAX_DELAY_SECONDS = 5.0


def _config_to_payload_dict(config: AppConfig) -> dict[str, Any]:
    """Return a spawn-safe config payload for a camera reader process."""

    def _convert(value: object) -> object:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {str(key): _convert(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [_convert(item) for item in value]
        return value

    return _convert(asdict(config))  # type: ignore[return-value]


def _wait_until_camera_retry(
    delay_seconds: float,
    *stop_events: threading.Event,
) -> bool:
    """Wait for a camera retry while remaining responsive to every stop event."""
    deadline = time.monotonic() + max(0.0, delay_seconds)
    while True:
        if any(event.is_set() for event in stop_events):
            return False
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return True
        stop_events[0].wait(min(0.1, remaining))


def _camera_retry_is_logworthy(attempt: int) -> bool:
    return attempt <= 3 or attempt & (attempt - 1) == 0 or attempt % 12 == 0


def dual_camera_batch_wait_seconds(fps_values: list[float | None] | tuple[float | None, ...]) -> float:
    valid_fps = [float(fps) for fps in fps_values if fps is not None and float(fps) > 0.0]
    if not valid_fps:
        return DUAL_CAMERA_BATCH_WAIT_MAX_SECONDS
    fastest_period_seconds = 1.0 / max(valid_fps)
    return max(
        DUAL_CAMERA_BATCH_WAIT_MIN_SECONDS,
        min(DUAL_CAMERA_BATCH_WAIT_MAX_SECONDS, fastest_period_seconds * DUAL_CAMERA_BATCH_WAIT_FRACTION),
    )


def dual_camera_adaptive_batch_wait_seconds(
    ready_slots: list[str] | tuple[str, ...],
    read_states: dict[str, "_CameraReadState"],
    fallback_wait_seconds: float,
    *,
    now_ms: float | None = None,
) -> float:
    """Return a bounded wait that predicts whether the missing camera is almost due.

    The live scheduler only calls this when exactly one slot is ready. The policy
    stays intentionally small: estimate the other camera's next frame from its
    observed period, add a little slack for jitter, and never exceed the existing
    FPS-derived max queue delay.
    """
    if len(ready_slots) != 1:
        return 0.0
    ready_slot = ready_slots[0]
    ready_state = read_states.get(ready_slot)
    if ready_state is None:
        return fallback_wait_seconds
    reference_now_ms = ready_state.timestamp_ms if now_ms is None else now_ms
    waits: list[float] = []
    for slot_id, state in read_states.items():
        if slot_id == ready_slot or state.frame is None:
            continue
        period_seconds = state.period_seconds
        if period_seconds is None or period_seconds <= 0.0:
            continue
        elapsed_since_other_seconds = max(0.0, (reference_now_ms - state.timestamp_ms) / 1000.0)
        slack_seconds = max(
            DUAL_CAMERA_BATCH_WAIT_MIN_SLACK_SECONDS,
            min(DUAL_CAMERA_BATCH_WAIT_MAX_SLACK_SECONDS, period_seconds * DUAL_CAMERA_BATCH_WAIT_SLACK_FRACTION),
        )
        waits.append(max(0.0, period_seconds - elapsed_since_other_seconds + slack_seconds))
    if not waits:
        return fallback_wait_seconds
    return max(
        DUAL_CAMERA_BATCH_WAIT_MIN_SECONDS,
        min(fallback_wait_seconds, DUAL_CAMERA_BATCH_WAIT_MAX_SECONDS, min(waits)),
    )


@dataclass(slots=True)
class EnrollmentAcceptedSample:
    embedding: np.ndarray
    bucket: str
    quality_score: float
    diversity_score: float
    face_confidence: float
    blur_score: float
    brightness_score: float
    face_size: int
    frame_index: int
    embedding_norm: float | None = None
    liveness_status: str = "unknown"
    liveness_score: float | None = None
    liveness_variance: float | None = None
    timestamp_ms: float | None = None


@dataclass(slots=True)
class EnrollmentSessionRecord:
    track_id: int
    label: str
    embedding_backend: str
    status: str = "collecting"
    target_samples: int = ENROLLMENT_TARGET_SAMPLES
    duration_seconds: float = ENROLLMENT_DURATION_SECONDS
    accepted_samples: list[EnrollmentAcceptedSample] = field(default_factory=list)
    latest_rejection_reason: str | None = None
    instruction: str = "Look forward"
    persisted: bool = False
    saved_embedding_count: int = 0
    template_embedding_count: int = 0
    min_face_size: int = 70
    min_det_score: float = 0.6
    min_blur_score: float = 20.0
    pose_enabled: bool = True
    pose_frontal_yaw_max_deg: float = 12.0
    pose_frontal_pitch_max_deg: float = 10.0
    pose_frontal_roll_max_deg: float = 12.0
    pose_side_yaw_min_deg: float = 18.0
    pose_side_pitch_max_deg: float = 14.0
    pose_side_roll_max_deg: float = 15.0
    pose_vertical_pitch_min_deg: float = 12.0
    pose_vertical_roll_max_deg: float = 16.0
    pose_depth_face_size_delta_ratio: float = 0.12
    pose_stability_frames: int = 2
    pose_target_bucket: str | None = None
    pose_streak_count: int = 0
    pose_bucket: str | None = None
    pose_verified: bool = False
    pose_yaw_deg: float | None = None
    pose_pitch_deg: float | None = None
    pose_roll_deg: float | None = None
    pose_face_size: int | None = None
    pose_reason: str | None = None
    started_at_monotonic: float = field(default_factory=time.monotonic)
    updated_at_monotonic: float = field(default_factory=time.monotonic)
    last_sample_at_monotonic: float | None = None

    @property
    def accepted_count(self) -> int:
        return len(self.accepted_samples)

    @property
    def accepted_embeddings(self) -> list[np.ndarray]:
        return [sample.embedding for sample in self.accepted_samples]

    @accepted_embeddings.setter
    def accepted_embeddings(self, embeddings: list[np.ndarray]) -> None:
        self.accepted_samples = [
            EnrollmentAcceptedSample(
                embedding=np.asarray(embedding, dtype=np.float32),
                bucket="legacy",
                quality_score=0.0,
                diversity_score=0.0,
                face_confidence=0.0,
                blur_score=0.0,
                brightness_score=0.0,
                embedding_norm=None,
                liveness_status="unknown",
                liveness_score=None,
                liveness_variance=None,
                face_size=0,
                frame_index=0,
                timestamp_ms=None,
            )
            for embedding in embeddings
        ]


def _enrollment_sample_from_session_sample(sample: EnrollmentAcceptedSample, *, is_template: bool) -> EnrollmentSample:
    usefulness = max(0.0, min(1.0, (0.85 * sample.quality_score) + (0.15 * sample.diversity_score)))
    return EnrollmentSample(
        embedding=np.asarray(sample.embedding, dtype=np.float32),
        quality_score=float(sample.quality_score),
        usefulness=usefulness,
        liveness_status=sample.liveness_status,
        liveness_score=sample.liveness_score,
        embedding_norm=sample.embedding_norm,
        pose_bucket=sample.bucket,
        face_size=sample.face_size,
        frame_index=sample.frame_index,
        timestamp_ms=sample.timestamp_ms,
        source_track_id=None,
        bucket=sample.bucket,
        face_confidence=sample.face_confidence,
        blur_score=sample.blur_score,
        brightness_score=sample.brightness_score,
        diversity_score=sample.diversity_score,
        is_template=is_template,
    )


# Maximum face-hit observations recorded per track per job.  Each dict is
# ~500 bytes; capping at 200 keeps a single long-loitering track under 100 KB
# and prevents unbounded growth during 24/7 operation.
_MAX_TRACK_OBSERVATIONS_PER_TRACK = 200

# How many completed / failed / stopped jobs to keep in memory after they
# finish. Older jobs are evicted; their metadata is already on disk.
_MAX_COMPLETED_JOBS_RETAINED = 10
_HEALTH_LOG_INTERVAL_SECONDS = 60.0


@dataclass(slots=True)
class JobRecord:
    job_id: str
    input_source_name: str
    config: dict
    job_dir: Path
    source_kind: str
    status: str = "queued"
    error: str | None = None
    output_video_name: str | None = None
    events_path: Path | None = None
    frame_log_path: Path | None = None
    latest_frame_bytes: bytes | None = None
    latest_stage_frame: np.ndarray | None = None
    latest_stage_frame_index: int = -1
    latest_frame_bytes_dirty: bool = False
    latest_tracks: list[TrackSnapshot] = field(default_factory=list)
    latest_reconciled_entry_events: list[dict] = field(default_factory=list)
    latest_entry_shadow_confirmation: dict[str, object] | None = None
    latest_passage_decision: dict[str, object] | None = None
    confirmed_inside_labels: list[str] = field(default_factory=list)
    track_observations: dict[int, list[dict]] = field(default_factory=dict)
    last_observed_face_hits: dict[int, int] = field(default_factory=dict)
    frame_count: int = 0
    analysis: dict | None = None
    enrollment_sessions: dict[int, EnrollmentSessionRecord] = field(default_factory=dict)
    stop_event: threading.Event = field(default_factory=threading.Event)
    preview_frame_queue: queue.Queue[tuple[np.ndarray, float] | None] | None = None
    worker_thread: threading.Thread | None = None
    timing_samples: deque[dict[str, float | None]] = field(default_factory=deque)
    last_health_log_monotonic: float = field(default_factory=time.monotonic)
    metrics: dict = field(default_factory=lambda: {
        "source_fps": None,
        "current_source_fps": None,
        "capture_source_fps": None,
        "current_capture_source_fps": None,
        "capture_unique_fps": None,
        "current_capture_unique_fps": None,
        "ai_input_fps": None,
        "current_ai_input_fps": None,
        "ai_input_unique_fps": None,
        "current_ai_input_unique_fps": None,
        "reported_source_fps": None,
        "current_reported_source_fps": None,
        "unique_fps": None,
        "current_unique_fps": None,
        "source_width": None,
        "source_height": None,
        "source_backend": None,
        "source_fourcc": None,
        "requested_backend": None,
        "requested_fourcc": None,
        "requested_width": None,
        "requested_height": None,
        "requested_fps": None,
        "camera_profile_id": None,
        "processed_fps": None,
        "current_processed_fps": None,
        "last_processing_ms": None,
        "current_processing_ms": None,
        "average_processing_ms": None,
        "dropped_frames": 0,
        "processed_frames": 0,
        "latest_frame_strategy": "latest-available",
        "total_source_frames": 0,
        "unique_frames": 0,
        "repeated_frames": 0,
        "repeat_ratio": None,
        "max_repeat_run": 0,
        "detect_ms": None,
        "current_detect_ms": None,
        "average_detect_ms": None,
        "face_ms": None,
        "current_face_ms": None,
        "average_face_ms": None,
        "render_ms": None,
        "current_render_ms": None,
        "average_render_ms": None,
        "other_ms": None,
        "current_other_ms": None,
        "average_other_ms": None,
        "dual_batch_size": None,
        "dual_single_frame_batch": None,
        "dual_batch_wait_ms": None,
        "dual_adaptive_batch_wait_ms": None,
        "cross_stream_faceid_batch": None,
        "cross_stream_faceid_candidates": None,
        "tracked_persons": 0,
        "locked_skip_tracks": 0,
        "max_face_checks_skip_tracks": 0,
        "cadence_skip_tracks": 0,
        "face_checks_scheduled": 0,
        "face_detect_runs": 0,
        "face_detect_region_runs": 0,
        "quality_runs": 0,
        "quality_passes": 0,
        "quality_skips": 0,
        "antispoof_runs": 0,
        "embed_runs": 0,
        "variance_runs": 0,
        "match_runs": 0,
    })

    @property
    def persists_frame_history(self) -> bool:
        return self.source_kind == "video"


@dataclass(slots=True)
class _CameraReadState:
    frame: np.ndarray | None = None
    detector_frame: np.ndarray | None = None
    captured_at_monotonic: float = 0.0
    timestamp_ms: float = 0.0
    frame_index: int = -1
    period_seconds: float | None = None
    error: str | None = None
    ended: bool = False


class JobManager:
    def __init__(
        self,
        root_dir: Path,
        *,
        performance_activity_callback: Callable[[bool], None] | None = None,
    ) -> None:
        self.root_dir = root_dir
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._camera_orientation_overrides: dict[int, tuple[bool, bool]] = {}
        self._camera_denoiser_enabled_overrides: dict[int, bool] = {}
        self._adaptive_exposure_controllers: dict[int, Any] = {}
        self._active_face_embedders: dict[str, Any] = {}
        self._performance_activity_callback = performance_activity_callback

    def active_face_embedder(self) -> Any | None:
        """Return one face stack owned by a currently running live job.

        Hosted enrollment borrows this object instead of allocating a second
        SCRFD/AdaFace stack on memory-constrained Jetsons. The embedder's own
        detector/model locks serialize calls with live identity work.
        """
        with self._lock:
            return next(iter(self._active_face_embedders.values()), None)

    def _register_active_face_embedder(self, owner_id: str, embedder: Any) -> None:
        with self._lock:
            self._active_face_embedders[str(owner_id)] = embedder

    def _unregister_active_face_embedder(self, owner_id: str, embedder: Any) -> None:
        with self._lock:
            if self._active_face_embedders.get(str(owner_id)) is embedder:
                self._active_face_embedders.pop(str(owner_id), None)

    def _notify_person_activity(self, active: bool) -> None:
        callback = self._performance_activity_callback
        if callback is None:
            return
        try:
            callback(bool(active))
        except Exception:
            # Performance tuning is optional and must never take down inference.
            logger.exception("Disabling failed performance activity callback")
            self._performance_activity_callback = None

    def set_camera_orientation(self, camera_index: int, *, flip_vertical: bool, flip_horizontal: bool) -> None:
        with self._lock:
            self._camera_orientation_overrides[int(camera_index)] = (bool(flip_vertical), bool(flip_horizontal))

    def camera_orientation(self, camera_index: int, camera_cfg) -> tuple[bool, bool]:
        with self._lock:
            override = self._camera_orientation_overrides.get(int(camera_index))
        if override is not None:
            return override
        profile = camera_cfg.active_profile()
        return bool(profile.flip_vertical), bool(profile.flip_horizontal)

    def set_camera_denoiser_enabled(self, camera_index: int, enabled: bool) -> None:
        with self._lock:
            self._camera_denoiser_enabled_overrides[int(camera_index)] = bool(enabled)

    def camera_denoiser_enabled(self, camera_index: int, camera_cfg) -> bool:
        with self._lock:
            override = self._camera_denoiser_enabled_overrides.get(int(camera_index))
        if override is not None:
            return override
        return bool(camera_cfg.active_profile().low_light_denoise_enabled)

    def set_camera_adaptive_exposure(self, camera_index: int, enabled: bool) -> None:
        with self._lock:
            controller = self._adaptive_exposure_controllers.get(int(camera_index))
        if controller is not None:
            controller.set_enabled(bool(enabled))

    def set_camera_control_state(
        self,
        camera_index: int,
        name: str,
        value: int | float | bool,
    ) -> None:
        with self._lock:
            controller = self._adaptive_exposure_controllers.get(int(camera_index))
        if controller is not None:
            controller.set_current_control(name, value)

    def _register_adaptive_exposure_controller(self, camera_index: int, controller: Any) -> None:
        if controller is None:
            return
        with self._lock:
            self._adaptive_exposure_controllers[int(camera_index)] = controller

    def _unregister_adaptive_exposure_controller(self, camera_index: int, controller: Any) -> None:
        if controller is None:
            return
        with self._lock:
            if self._adaptive_exposure_controllers.get(int(camera_index)) is controller:
                self._adaptive_exposure_controllers.pop(int(camera_index), None)

    def normalize_camera_frame(self, camera_index: int, frame: np.ndarray, camera_cfg) -> np.ndarray:
        from .pipeline import normalize_camera_frame

        normalized = normalize_camera_frame(frame, camera_cfg)
        return self.apply_camera_orientation(camera_index, normalized, camera_cfg)

    def apply_camera_orientation(self, camera_index: int, frame: np.ndarray, camera_cfg) -> np.ndarray:
        """Apply only the live orientation delta to an already-normalized frame."""
        profile = camera_cfg.active_profile()
        desired_vertical, desired_horizontal = self.camera_orientation(camera_index, camera_cfg)
        delta_vertical = bool(profile.flip_vertical) != desired_vertical
        delta_horizontal = bool(profile.flip_horizontal) != desired_horizontal
        if delta_vertical and delta_horizontal:
            return cv2.flip(frame, -1)
        if delta_vertical:
            return cv2.flip(frame, 0)
        if delta_horizontal:
            return cv2.flip(frame, 1)
        return frame

    def create_video_job(
        self,
        video_path: Path,
        config: AppConfig,
        config_payload: dict,
        enrollment_store: EnrollmentStore,
        guest_memory_store: GuestMemoryStore | None = None,
    ) -> JobRecord:
        job_id = uuid.uuid4().hex[:12]
        job_dir = self.root_dir / job_id
        input_dir = job_dir / "input"
        output_dir = job_dir / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        video_copy = input_dir / video_path.name
        shutil.copy2(video_path, video_copy)

        record = JobRecord(
            job_id=job_id,
            input_source_name=video_path.name,
            config=config_payload,
            job_dir=job_dir,
            source_kind="video"
        )
        with self._lock:
            self._jobs[job_id] = record

        thread = threading.Thread(
            target=self._run_job,
            args=(record, config, str(video_copy), enrollment_store, True, guest_memory_store),
            daemon=True
        )
        record.worker_thread = thread
        thread.start()
        return record

    def create_camera_job(
        self,
        camera_index: int,
        config: AppConfig,
        config_payload: dict,
        enrollment_store: EnrollmentStore,
        guest_memory_store: GuestMemoryStore | None = None,
    ) -> JobRecord:
        job_id = uuid.uuid4().hex[:12]
        job_dir = self.root_dir / job_id
        input_dir = job_dir / "input"
        output_dir = job_dir / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        record = JobRecord(
            job_id=job_id,
            input_source_name=f"camera:{camera_index}",
            config=config_payload,
            job_dir=job_dir,
            source_kind="camera"
        )
        with self._lock:
            self._jobs[job_id] = record

        thread = threading.Thread(
            target=self._run_camera_job,
            args=(record, camera_index, config, enrollment_store, guest_memory_store),
            daemon=True
        )
        record.worker_thread = thread
        thread.start()
        return record

    def create_camera_job_pair(
        self,
        *,
        camera_indices: dict[str, int],
        configs: dict[str, AppConfig],
        config_payloads: dict[str, dict],
        enrollment_stores: dict[str, EnrollmentStore],
        guest_memory_store: GuestMemoryStore | None = None,
        render_overlays: bool = True,
    ) -> dict[str, JobRecord]:
        records: dict[str, JobRecord] = {}
        for slot_id, camera_index in camera_indices.items():
            job_id = uuid.uuid4().hex[:12]
            job_dir = self.root_dir / job_id
            input_dir = job_dir / "input"
            output_dir = job_dir / "output"
            input_dir.mkdir(parents=True, exist_ok=True)
            output_dir.mkdir(parents=True, exist_ok=True)
            records[slot_id] = JobRecord(
                job_id=job_id,
                input_source_name=f"camera:{camera_index}",
                config=config_payloads[slot_id],
                job_dir=job_dir,
                source_kind="camera",
            )

        with self._lock:
            self._jobs.update({record.job_id: record for record in records.values()})

        thread = threading.Thread(
            target=self._run_camera_job_pair,
            args=(records, camera_indices, configs, enrollment_stores, guest_memory_store, render_overlays),
            daemon=True,
        )
        for record in records.values():
            record.worker_thread = thread
        thread.start()
        return records

    def create_preview_stream_job(
        self,
        source_name: str,
        config: AppConfig,
        config_payload: dict,
        enrollment_store: EnrollmentStore,
        guest_memory_store: GuestMemoryStore | None = None,
    ) -> JobRecord:
        job_id = uuid.uuid4().hex[:12]
        job_dir = self.root_dir / job_id
        input_dir = job_dir / "input"
        output_dir = job_dir / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        record = JobRecord(
            job_id=job_id,
            input_source_name=source_name,
            config=config_payload,
            job_dir=job_dir,
            source_kind="camera",
            preview_frame_queue=queue.Queue(maxsize=2)
        )
        with self._lock:
            self._jobs[job_id] = record

        thread = threading.Thread(
            target=self._run_preview_stream_job,
            args=(record, config, enrollment_store, guest_memory_store),
            daemon=True
        )
        record.worker_thread = thread
        thread.start()
        return record

    def _run_job(
        self,
        record: JobRecord,
        config: AppConfig,
        source: str,
        enrollment_store: EnrollmentStore,
        save_video: bool,
        guest_memory_store: GuestMemoryStore | None = None,
    ) -> None:
        with self._lock:
            record.status = "running"

        events_path = record.job_dir / "output" / "events.jsonl"
        frame_log_path = (record.job_dir / "output" / "frames.jsonl") if record.persists_frame_history else None
        output_video_path = record.job_dir / "output" / "annotated.mp4"
        record.events_path = events_path
        record.frame_log_path = frame_log_path
        record.metrics["processed_frames"] = 0
        record.metrics["current_processed_fps"] = None
        record.metrics["processed_fps"] = None
        record.metrics["last_processing_ms"] = None
        record.metrics["average_processing_ms"] = None

        try:
            pipeline = DoorwayPipeline(config, enrollment_store, guest_memory_store=guest_memory_store)
            with events_path.open("w", encoding="utf-8") as event_file:
                frame_log_file = frame_log_path.open("w", encoding="utf-8") if frame_log_path is not None else None
                try:
                    pipeline.process_source(
                        source=source,
                        output_video=str(output_video_path) if save_video else None,
                        events_path=None,
                        display=False,
                        should_stop=record.stop_event.is_set,
                        on_frame_processed=self._make_frame_bundle_writer(record, event_file, frame_log_file, pipeline),
                        on_source_opened=lambda fps, width, height, capture_info=None: self._record_source_info(record, fps, width, height, capture_info),
                        on_frame_timing=lambda _frame_index, _timestamp_ms, processing_ms, freshness_metrics=None: self._record_frame_metrics(record, processing_ms, freshness_metrics)
                    )
                finally:
                    if frame_log_file is not None:
                        frame_log_file.close()

            with self._lock:
                record.analysis = self._build_analysis_locked(record)
                record.status = "stopped" if record.stop_event.is_set() else "completed"
                record.output_video_name = output_video_path.name if output_video_path.exists() else None
                self._release_job_memory_locked(record)
                self._prune_completed_jobs_locked()
        except Exception as exc:  # pragma: no cover - runtime surface
            with self._lock:
                record.status = "failed"
                record.error = str(exc)
                self._release_job_memory_locked(record)
                self._prune_completed_jobs_locked()

    def _run_camera_job(
        self,
        record: JobRecord,
        camera_index: int,
        config: AppConfig,
        enrollment_store: EnrollmentStore,
        guest_memory_store: GuestMemoryStore | None = None,
    ) -> None:
        from .adaptive_exposure import create_adaptive_exposure_controller
        from .camera_denoise import create_camera_denoiser
        from .pipeline import _FrameFreshnessMonitor, _frame_has_signal, open_video_capture

        with self._lock:
            record.status = "running"
            record.metrics["processed_frames"] = 0
            record.metrics["current_processed_fps"] = None
            record.metrics["processed_fps"] = None
            record.metrics["last_processing_ms"] = None
            record.metrics["average_processing_ms"] = None

        events_path = record.job_dir / "output" / "events.jsonl"
        frame_log_path = (record.job_dir / "output" / "frames.jsonl") if record.persists_frame_history else None
        record.events_path = events_path
        record.frame_log_path = frame_log_path

        capture = None
        event_file = None
        frame_log_file = None
        read_condition = threading.Condition()
        stop_reader = threading.Event()
        read_state = _CameraReadState()
        reader_thread: threading.Thread | None = None
        exposure_controller = None

        try:
            pipeline = DoorwayPipeline(config, enrollment_store, guest_memory_store=guest_memory_store)
            event_file = events_path.open("w", encoding="utf-8")
            frame_log_file = frame_log_path.open("w", encoding="utf-8") if frame_log_path is not None else None
            frame_writer = self._make_frame_bundle_writer(record, event_file, frame_log_file, pipeline)
            capture_negotiation = None
            probe = None
            probe_captured_at = 0.0
            startup_attempts = 0
            startup_delay_seconds = CAMERA_RECONNECT_INITIAL_DELAY_SECONDS
            while not record.stop_event.is_set():
                candidate = None
                try:
                    candidate, candidate_negotiation = open_video_capture(camera_index, config.camera)
                    ok, candidate_probe = candidate.read() if candidate.isOpened() else (False, None)
                    if ok and candidate_probe is not None and candidate_probe.size > 0:
                        candidate_captured_at = time.monotonic()
                        candidate_probe = self.normalize_camera_frame(
                            camera_index,
                            candidate_probe,
                            config.camera,
                        )
                        if _frame_has_signal(candidate_probe):
                            capture = candidate
                            capture_negotiation = candidate_negotiation
                            probe = candidate_probe
                            probe_captured_at = candidate_captured_at
                            if startup_attempts:
                                with self._lock:
                                    record.metrics["camera_reconnects"] = int(
                                        record.metrics.get("camera_reconnects", 0)
                                    ) + 1
                                    record.metrics["camera_connection_state"] = "connected"
                                    record.metrics["camera_last_error"] = None
                                logger.info(
                                    "Camera %s connected after %s startup attempt(s)",
                                    camera_index,
                                    startup_attempts,
                                )
                            break
                except Exception as exc:
                    startup_error = f"{type(exc).__name__}: {exc}"
                else:
                    startup_error = f"Camera {camera_index} is not delivering a valid signal"
                if candidate is not None:
                    try:
                        candidate.release()
                    except Exception:
                        pass
                startup_attempts += 1
                if _camera_retry_is_logworthy(startup_attempts):
                    logger.warning(
                        "Camera %s is unavailable at startup (attempt %s): %s",
                        camera_index,
                        startup_attempts,
                        startup_error,
                    )
                with self._lock:
                    record.metrics["camera_connection_state"] = "connecting"
                    record.metrics["camera_reconnect_attempts"] = startup_attempts
                    record.metrics["camera_last_error"] = startup_error
                if not _wait_until_camera_retry(
                    startup_delay_seconds,
                    record.stop_event,
                ):
                    break
                startup_delay_seconds = min(
                    CAMERA_RECONNECT_MAX_DELAY_SECONDS,
                    startup_delay_seconds * 2.0,
                )
            if capture is None or probe is None:
                with self._lock:
                    record.status = "stopped"
                    record.error = None
                return
            denoise_enabled = self.camera_denoiser_enabled(camera_index, config.camera)
            camera_denoiser = (
                create_camera_denoiser(config.camera, enabled=True)
                if denoise_enabled
                else None
            )

            reported_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
            active_camera_profile = config.camera.active_profile()
            exposure_controller = create_adaptive_exposure_controller(camera_index, active_camera_profile)
            self._register_adaptive_exposure_controller(camera_index, exposure_controller)
            if active_camera_profile.forced_fps is not None:
                fps = active_camera_profile.forced_fps
            elif capture_negotiation is not None and capture_negotiation.delivered_fps is not None:
                fps = capture_negotiation.delivered_fps
            elif capture_negotiation is not None and capture_negotiation.requested_fps is not None:
                fps = capture_negotiation.requested_fps
            else:
                fps = reported_fps

            height, width = probe.shape[:2]
            capture_info = None
            if capture_negotiation is not None:
                capture_negotiation.delivered_width = width
                capture_negotiation.delivered_height = height
                capture_info = asdict(capture_negotiation)
            self._record_source_info(record, float(fps), width, height, capture_info)
            logger.info(
                "Camera %s started profile=%s source=%sx%s@%s detector=%s face=%s",
                camera_index,
                config.camera.profile_id,
                width,
                height,
                fps,
                config.model.yolo_model,
                config.model.face_backend,
            )

            pipeline_wall_start = time.monotonic()
            capture_freshness_monitor = _FrameFreshnessMonitor()
            ai_input_freshness_monitor = _FrameFreshnessMonitor()
            initial_freshness = capture_freshness_monitor.update(probe, 0.0)
            self._record_capture_freshness_metrics(record, initial_freshness)
            read_state = _CameraReadState(
                frame=probe,
                detector_frame=probe,
                captured_at_monotonic=probe_captured_at,
                timestamp_ms=0.0,
                frame_index=0,
                period_seconds=(1.0 / float(fps)) if fps is not None and float(fps) > 0.0 else None,
            )

            def _reader() -> None:
                nonlocal capture, read_state
                next_frame_index = 1
                previous_timestamp_ms: float | None = None
                observed_period_seconds = read_state.period_seconds
                consecutive_read_failures = 0
                reconnect_attempts = int(record.metrics.get("camera_reconnect_attempts", 0))

                def _set_connection_metrics(state: str, *, error: str | None = None) -> None:
                    with self._lock:
                        record.metrics["camera_connection_state"] = state
                        record.metrics["camera_reconnect_attempts"] = reconnect_attempts
                        record.metrics["camera_last_error"] = error

                def _reconnect() -> np.ndarray | None:
                    nonlocal capture, reconnect_attempts
                    try:
                        capture.release()
                    except Exception:
                        pass
                    delay_seconds = CAMERA_RECONNECT_INITIAL_DELAY_SECONDS
                    while not stop_reader.is_set() and not record.stop_event.is_set():
                        reconnect_attempts += 1
                        message = f"Camera {camera_index} read failed; reconnect attempt {reconnect_attempts}"
                        if _camera_retry_is_logworthy(reconnect_attempts):
                            logger.warning("%s", message)
                        _set_connection_metrics("reconnecting", error=message)
                        if not _wait_until_camera_retry(delay_seconds, stop_reader, record.stop_event):
                            return None
                        candidate = None
                        try:
                            candidate, _negotiation = open_video_capture(camera_index, config.camera)
                            ok, recovered_frame = candidate.read() if candidate.isOpened() else (False, None)
                            if (
                                ok
                                and recovered_frame is not None
                                and recovered_frame.size > 0
                            ):
                                normalized_recovered_frame = self.normalize_camera_frame(
                                    camera_index,
                                    recovered_frame,
                                    config.camera,
                                )
                                if _frame_has_signal(normalized_recovered_frame):
                                    capture = candidate
                                    with self._lock:
                                        record.metrics["camera_reconnects"] = int(
                                            record.metrics.get("camera_reconnects", 0)
                                        ) + 1
                                    _set_connection_metrics("connected")
                                    logger.info(
                                        "Camera %s recovered after %s reconnect attempt(s)",
                                        camera_index,
                                        reconnect_attempts,
                                    )
                                    return recovered_frame
                        except Exception as exc:
                            message = f"{type(exc).__name__}: {exc}"
                            _set_connection_metrics("reconnecting", error=message)
                        if candidate is not None:
                            try:
                                candidate.release()
                            except Exception:
                                pass
                        delay_seconds = min(
                            CAMERA_RECONNECT_MAX_DELAY_SECONDS,
                            delay_seconds * 2.0,
                        )
                    return None

                _set_connection_metrics("connected")
                try:
                    while not stop_reader.is_set() and not record.stop_event.is_set():
                        try:
                            ok, frame = capture.read()
                        except Exception:
                            ok, frame = False, None
                        if not ok or frame is None or frame.size == 0:
                            consecutive_read_failures += 1
                            if consecutive_read_failures < CAMERA_READ_FAILURES_BEFORE_RECONNECT:
                                if not _wait_until_camera_retry(0.05, stop_reader, record.stop_event):
                                    break
                                continue
                            frame = _reconnect()
                            if frame is None:
                                break
                            consecutive_read_failures = 0
                            previous_timestamp_ms = None
                        else:
                            consecutive_read_failures = 0
                        captured_at_monotonic = time.monotonic()
                        frame = self.normalize_camera_frame(camera_index, frame, config.camera)
                        timestamp_ms = (time.monotonic() - pipeline_wall_start) * 1000.0
                        if previous_timestamp_ms is not None:
                            interval_seconds = max(0.001, (timestamp_ms - previous_timestamp_ms) / 1000.0)
                            observed_period_seconds = (
                                interval_seconds
                                if observed_period_seconds is None
                                else (observed_period_seconds * 0.8) + (interval_seconds * 0.2)
                            )
                        capture_freshness = capture_freshness_monitor.update(frame, timestamp_ms)
                        self._record_capture_freshness_metrics(record, capture_freshness)
                        with read_condition:
                            read_state = _CameraReadState(
                                frame=frame,
                                detector_frame=frame,
                                captured_at_monotonic=captured_at_monotonic,
                                timestamp_ms=timestamp_ms,
                                frame_index=next_frame_index,
                                period_seconds=observed_period_seconds,
                            )
                            read_condition.notify_all()
                        previous_timestamp_ms = timestamp_ms
                        next_frame_index += 1
                except Exception as exc:
                    with read_condition:
                        read_state.error = str(exc)
                        read_state.ended = True
                        read_condition.notify_all()
                    return
                with read_condition:
                    read_state.ended = True
                    read_condition.notify_all()
                _set_connection_metrics("stopped" if record.stop_event.is_set() else "ended")

            reader_thread = threading.Thread(target=_reader, daemon=True)
            reader_thread.start()
            last_processed_index = -1

            while True:
                if record.stop_event.is_set():
                    break
                with read_condition:
                    read_condition.wait_for(
                        lambda: (
                            read_state.error is not None
                            or read_state.frame_index > last_processed_index
                            or read_state.ended
                            or record.stop_event.is_set()
                        ),
                        timeout=0.25,
                    )
                    if read_state.error:
                        raise RuntimeError(str(read_state.error))
                    if read_state.frame_index <= last_processed_index:
                        if read_state.ended:
                            break
                        continue
                    frame_state = read_state
                    last_processed_index = frame_state.frame_index

                if frame_state.frame is None:
                    if frame_state.ended:
                        break
                    continue

                frame_started = time.perf_counter()
                frame = np.asarray(frame_state.frame)
                detector_frame = (
                    np.asarray(frame_state.detector_frame)
                    if frame_state.detector_frame is not None
                    else frame
                )
                next_denoise_enabled = self.camera_denoiser_enabled(camera_index, config.camera)
                if next_denoise_enabled:
                    if camera_denoiser is None:
                        camera_denoiser = create_camera_denoiser(config.camera, enabled=True)
                    if camera_denoiser is not None and not denoise_enabled:
                        camera_denoiser.reset()
                    denoise_result = (
                        camera_denoiser.process(detector_frame)
                        if camera_denoiser is not None
                        else None
                    )
                else:
                    if camera_denoiser is not None and denoise_enabled:
                        camera_denoiser.reset()
                    denoise_result = None
                denoise_enabled = next_denoise_enabled
                if denoise_result is not None:
                    detector_frame = denoise_result.frame
                freshness_payload = ai_input_freshness_monitor.update(detector_frame, frame_state.timestamp_ms)
                rendered, snapshots, events = pipeline.process_frame(
                    frame,
                    frame_state.frame_index,
                    frame_state.timestamp_ms,
                    detector_frame=detector_frame,
                )
                self._notify_person_activity(bool(snapshots))
                exposure_metrics = (
                    exposure_controller.observe(
                        frame,
                        snapshots,
                        captured_at=frame_state.captured_at_monotonic,
                        frame_id=frame_state.frame_index,
                    )
                    if exposure_controller is not None
                    else None
                )
                frame_writer(rendered, snapshots, events, frame_state.frame_index, frame_state.timestamp_ms)
                processing_ms = (time.perf_counter() - frame_started) * 1000.0
                timing_payload = dict(freshness_payload)
                if pipeline.last_frame_breakdown:
                    timing_payload.update(pipeline.last_frame_breakdown)
                timing_payload["camera_denoise_enabled"] = denoise_enabled
                if denoise_enabled and camera_denoiser is not None:
                    timing_payload["camera_denoise_active"] = camera_denoiser.active
                    timing_payload["camera_denoise_metric"] = round(camera_denoiser.metric_ema, 3)
                    if denoise_result is not None:
                        timing_payload["camera_denoise_ms"] = round(denoise_result.processing_ms, 2)
                else:
                    timing_payload["camera_denoise_active"] = False
                    timing_payload["camera_denoise_metric"] = 0.0
                    timing_payload["camera_denoise_ms"] = 0.0
                if exposure_metrics is not None:
                    timing_payload.update(exposure_metrics)
                self._record_frame_metrics(record, processing_ms, timing_payload)

            with self._lock:
                record.analysis = self._build_analysis_locked(record)
                record.status = "stopped" if record.stop_event.is_set() else "completed"
                record.output_video_name = None
                self._release_job_memory_locked(record)
                self._prune_completed_jobs_locked()
        except Exception as exc:  # pragma: no cover - runtime surface
            with self._lock:
                record.status = "failed"
                record.error = str(exc)
                self._release_job_memory_locked(record)
                self._prune_completed_jobs_locked()
        finally:
            stop_reader.set()
            with read_condition:
                read_condition.notify_all()
            if reader_thread is not None:
                reader_thread.join(timeout=1.0)
            if capture is not None:
                capture.release()
            if exposure_controller is not None:
                self._unregister_adaptive_exposure_controller(camera_index, exposure_controller)
                exposure_controller.close()
            if frame_log_file is not None:
                frame_log_file.close()
            if event_file is not None:
                event_file.close()

    def _run_preview_stream_job(
        self,
        record: JobRecord,
        config: AppConfig,
        enrollment_store: EnrollmentStore,
        guest_memory_store: GuestMemoryStore | None = None,
    ) -> None:
        with self._lock:
            record.status = "running"

        preview_queue = record.preview_frame_queue
        if preview_queue is None:
            with self._lock:
                record.status = "failed"
                record.error = "Preview frame queue was not initialized"
            return

        events_path = record.job_dir / "output" / "events.jsonl"
        frame_log_path = (record.job_dir / "output" / "frames.jsonl") if record.persists_frame_history else None
        record.events_path = events_path
        record.frame_log_path = frame_log_path
        record.metrics["processed_frames"] = 0
        record.metrics["current_processed_fps"] = None
        record.metrics["processed_fps"] = None
        record.metrics["last_processing_ms"] = None
        record.metrics["average_processing_ms"] = None

        try:
            pipeline = DoorwayPipeline(config, enrollment_store, guest_memory_store=guest_memory_store)
            with events_path.open("w", encoding="utf-8") as event_file:
                frame_log_file = frame_log_path.open("w", encoding="utf-8") if frame_log_path is not None else None
                try:
                    on_frame_processed = self._make_frame_bundle_writer(record, event_file, frame_log_file, pipeline)
                    frame_index = 0
                    first_frame_deadline = time.monotonic() + 10.0
                    first_source_timestamp_ms: float | None = None
                    last_timestamp_ms: float | None = None
                    first_processed_monotonic: float | None = None

                    while True:
                        if record.stop_event.is_set() and preview_queue.empty():
                            break

                        try:
                            item = preview_queue.get(timeout=0.5)
                        except queue.Empty:
                            if frame_index == 0 and time.monotonic() > first_frame_deadline:
                                raise RuntimeError("No preview frames were received from the browser")
                            continue

                        if item is None:
                            if record.stop_event.is_set():
                                break
                            continue

                        frame, timestamp_ms = item
                        if frame.size == 0:
                            continue

                        if first_source_timestamp_ms is None:
                            first_source_timestamp_ms = timestamp_ms

                        normalized_timestamp_ms = max(0.0, timestamp_ms - first_source_timestamp_ms)
                        if last_timestamp_ms is not None and normalized_timestamp_ms <= last_timestamp_ms:
                            normalized_timestamp_ms = last_timestamp_ms + (1000.0 / 12.0)
                        last_timestamp_ms = normalized_timestamp_ms

                        frame_started_monotonic = time.monotonic()
                        rendered, snapshots, events = pipeline.process_frame(frame, frame_index, normalized_timestamp_ms)
                        self._notify_person_activity(bool(snapshots))
                        on_frame_processed(rendered, snapshots, events, frame_index, normalized_timestamp_ms)
                        if first_processed_monotonic is None:
                            first_processed_monotonic = frame_started_monotonic
                        self._record_source_info(
                            record,
                            self._fps_from_timestamps(frame_index + 1, first_source_timestamp_ms, timestamp_ms),
                            frame.shape[1],
                            frame.shape[0],
                        )
                        self._record_frame_metrics(record, (time.monotonic() - frame_started_monotonic) * 1000.0)
                        frame_index += 1
                finally:
                    if frame_log_file is not None:
                        frame_log_file.close()

            with self._lock:
                record.analysis = self._build_analysis_locked(record)
                record.status = "stopped" if record.stop_event.is_set() else "completed"
                record.output_video_name = None
                self._release_job_memory_locked(record)
                self._prune_completed_jobs_locked()
        except Exception as exc:  # pragma: no cover - runtime surface
            with self._lock:
                record.status = "failed"
                record.error = str(exc)
                self._release_job_memory_locked(record)
                self._prune_completed_jobs_locked()

    def _run_camera_job_pair(
        self,
        records: dict[str, JobRecord],
        camera_indices: dict[str, int],
        configs: dict[str, AppConfig],
        enrollment_stores: dict[str, EnrollmentStore],
        guest_memory_store: GuestMemoryStore | None = None,
        render_overlays: bool = True,
    ) -> None:
        from .adaptive_exposure import create_adaptive_exposure_controller
        from .backends.ultralytics_batched import UltralyticsBatchedByteTracker
        from .camera_denoise import create_camera_denoiser
        from .pipeline import _FrameFreshnessMonitor

        ordered_slots = [slot_id for slot_id in records if slot_id in camera_indices]
        if len(ordered_slots) != 2:
            raise ValueError("Dual camera jobs require exactly two slots")

        events_files: dict[str, object] = {}
        frame_log_files: dict[str, object | None] = {}
        pipelines: dict[str, DoorwayPipeline] = {}
        first_frames: dict[str, np.ndarray] = {}
        first_detector_frames: dict[str, np.ndarray] = {}
        freshness_monitors: dict[str, _FrameFreshnessMonitor] = {}
        capture_freshness_monitors: dict[str, _FrameFreshnessMonitor] = {}
        frame_writers: dict[str, Callable] = {}
        source_slots: dict[int, list[str]] = {}
        source_configs: dict[int, AppConfig] = {}
        reader_processes: dict[int, CameraReaderProcess] = {}
        source_reader_sequences: dict[int, int] = {}
        source_denoisers: dict[int, Any] = {}
        source_exposure_controllers: dict[int, Any] = {}
        source_capture_infos: dict[int, dict | None] = {}
        source_reported_fps: dict[int, float | None] = {}
        source_dimensions: dict[int, tuple[int, int]] = {}
        source_first_captured_at: dict[int, float] = {}
        settlement_ms = min(
            float(configs[slot_id].doorway.entry_provisional_settlement_ms)
            for slot_id in ordered_slots
        )
        motion_handoff_window_ms = min(
            float(configs[slot_id].doorway.motion_handoff_window_ms)
            for slot_id in ordered_slots
        )
        entry_reconciler = DoorEntryReconciler(
            ReconcilerConfig(
                provisional_settlement_ms=max(0.0, settlement_ms),
                motion_handoff_window_ms=max(0.0, motion_handoff_window_ms),
            )
        )
        face_embedder_owner_id = "paired:" + ":".join(
            records[slot_id].job_id for slot_id in ordered_slots
        )
        registered_face_embedder = None
        face_embedder_registered = False

        try:
            with self._lock:
                for record in records.values():
                    record.status = "running"
                    record.metrics["processed_frames"] = 0
                    record.metrics["current_processed_fps"] = None
                    record.metrics["processed_fps"] = None
                    record.metrics["last_processing_ms"] = None
                    record.metrics["average_processing_ms"] = None

            first_config = configs[ordered_slots[0]]
            configured_tracker_frame_rates = [
                configs[slot_id].camera.active_profile().fps
                or first_config.camera.active_profile().fps
                or 30.0
                for slot_id in ordered_slots
            ]
            # TensorRT must own its execution context before the shared SCRFD/AdaFace
            # sessions are loaded on memory-constrained Jetsons.
            detector = UltralyticsBatchedByteTracker(
                model_name=first_config.model.yolo_model,
                tracker_name=first_config.model.tracker,
                confidence=first_config.model.person_confidence,
                detector_max_side=first_config.model.detector_max_side,
                detector_iou=first_config.model.detector_iou,
                stream_count=len(ordered_slots),
                frame_rate=int(round(first_config.camera.active_profile().fps or 30.0)),
                frame_rates=configured_tracker_frame_rates,
            )

            shared_face_embedding_source = None
            for slot_id in ordered_slots:
                record = records[slot_id]
                config = configs[slot_id]
                enrollment_store = enrollment_stores[slot_id]
                events_path = record.job_dir / "output" / "events.jsonl"
                frame_log_path = (record.job_dir / "output" / "frames.jsonl") if record.persists_frame_history else None
                record.events_path = events_path
                record.frame_log_path = frame_log_path
                events_file = events_path.open("w", encoding="utf-8")
                frame_log_file = frame_log_path.open("w", encoding="utf-8") if frame_log_path is not None else None
                events_files[slot_id] = events_file
                frame_log_files[slot_id] = frame_log_file
            
            shared_reconciler_lock = threading.RLock()
            for slot_id in ordered_slots:
                record = records[slot_id]
                config = configs[slot_id]
                enrollment_store = enrollment_stores[slot_id]
                events_file = events_files[slot_id]
                frame_log_file = frame_log_files[slot_id]
                pipeline = DoorwayPipeline(
                    config,
                    enrollment_store,
                    enable_tracker=False,
                    guest_memory_store=guest_memory_store,
                    entry_reconciler=entry_reconciler,
                    shared_face_embedding_source=shared_face_embedding_source,
                    shared_reconciler_lock=shared_reconciler_lock,
                )
                pipelines[slot_id] = pipeline
                if (
                    shared_face_embedding_source is None
                    and hasattr(pipeline, "face_embedder")
                    and hasattr(pipeline.face_embedder, "model")
                ):
                    shared_face_embedding_source = pipeline.face_embedder
                    registered_face_embedder = shared_face_embedding_source
                frame_writers[slot_id] = self._make_frame_bundle_writer(
                    record,
                    events_file,
                    frame_log_file,
                    pipeline,
                    occupancy_records=list(records.values()),
                )
                freshness_monitors[slot_id] = _FrameFreshnessMonitor()
                capture_freshness_monitors[slot_id] = _FrameFreshnessMonitor()
                camera_index = camera_indices[slot_id]
                source_slots.setdefault(camera_index, []).append(slot_id)

                if camera_index in reader_processes:
                    first_frames[slot_id] = np.asarray(first_frames[source_slots[camera_index][0]]).copy()
                    first_detector_frames[slot_id] = np.asarray(
                        first_detector_frames[source_slots[camera_index][0]]
                    ).copy()
                    capture_freshness = capture_freshness_monitors[slot_id].update(first_frames[slot_id], 0.0)
                    self._record_capture_freshness_metrics(record, capture_freshness)
                    self._record_source_info(
                        record,
                        source_reported_fps.get(camera_index),
                        source_dimensions.get(camera_index, (first_frames[slot_id].shape[1], first_frames[slot_id].shape[0]))[0],
                        source_dimensions.get(camera_index, (first_frames[slot_id].shape[1], first_frames[slot_id].shape[0]))[1],
                        source_capture_infos.get(camera_index),
                    )
                    continue

                reader_process = CameraReaderProcess(
                    camera_index,
                    _config_to_payload_dict(config),
                )
                with self._lock:
                    record.metrics["camera_connection_state"] = "connecting"
                ready_payload = reader_process.start()
                probe, probe_sequence, probe_captured_at = reader_process.wait_frame(
                    0,
                    timeout=1.0,
                )
                if probe is None:
                    reader_process.stop()
                    raise RuntimeError(f"Camera {camera_index} reader published no startup frame")
                probe = self.apply_camera_orientation(camera_index, probe, config.camera)
                reader_processes[camera_index] = reader_process
                source_reader_sequences[camera_index] = probe_sequence
                denoiser = (
                    create_camera_denoiser(config.camera, enabled=True)
                    if self.camera_denoiser_enabled(camera_index, config.camera)
                    else None
                )
                source_denoisers[camera_index] = denoiser
                first_frames[slot_id] = probe
                first_detector_frames[slot_id] = probe
                source_configs[camera_index] = config
                source_first_captured_at[camera_index] = probe_captured_at
                self._record_capture_freshness_metrics(
                    record,
                    capture_freshness_monitors[slot_id].update(probe, 0.0),
                )

                reported_fps = float(ready_payload.get("fps") or 30.0)
                width = int(probe.shape[1])
                height = int(probe.shape[0])
                active_camera_profile = config.camera.active_profile()
                capture_info = ready_payload.get("capture_info") or {}
                source_exposure_controllers[camera_index] = create_adaptive_exposure_controller(
                    camera_index,
                    active_camera_profile,
                )
                self._register_adaptive_exposure_controller(
                    camera_index,
                    source_exposure_controllers[camera_index],
                )
                if active_camera_profile.forced_fps is not None:
                    fps = active_camera_profile.forced_fps
                elif capture_info.get("delivered_fps") is not None:
                    fps = float(capture_info["delivered_fps"])
                elif capture_info.get("requested_fps") is not None:
                    fps = float(capture_info["requested_fps"])
                else:
                    fps = reported_fps
                source_capture_infos[camera_index] = capture_info
                source_reported_fps[camera_index] = float(fps) if fps is not None else None
                source_dimensions[camera_index] = (width, height)
                self._record_source_info(record, float(fps), width, height, capture_info)

            tracker_frame_rates = [
                source_reported_fps.get(camera_indices[slot_id])
                or configs[slot_id].camera.active_profile().fps
                or first_config.camera.active_profile().fps
                or 30.0
                for slot_id in ordered_slots
            ]
            if hasattr(detector, "set_frame_rates"):
                detector.set_frame_rates(tracker_frame_rates)
            logger.info(
                "Dual-camera pipeline started cameras=%s detector=%s face=%s rates=%s",
                [camera_indices[slot_id] for slot_id in ordered_slots],
                first_config.model.yolo_model,
                first_config.model.face_backend,
                tracker_frame_rates,
            )

            batch_wait_seconds = dual_camera_batch_wait_seconds(tuple(source_reported_fps.values()))
            with self._lock:
                for record in records.values():
                    record.metrics["dual_batch_wait_ms"] = round(batch_wait_seconds * 1000.0, 2)

            pipeline_wall_start = time.monotonic()
            read_condition = threading.Condition()
            stop_readers = threading.Event()
            read_states = {
                slot_id: _CameraReadState(
                    frame=first_frames[slot_id],
                    detector_frame=first_detector_frames[slot_id],
                    captured_at_monotonic=source_first_captured_at[
                        camera_indices[slot_id]
                    ],
                    timestamp_ms=0.0,
                    frame_index=0,
                    period_seconds=(
                        1.0 / source_reported_fps[camera_indices[slot_id]]
                        if source_reported_fps.get(camera_indices[slot_id]) is not None
                        and float(source_reported_fps[camera_indices[slot_id]] or 0.0) > 0.0
                        else None
                    ),
                )
                for slot_id in ordered_slots
            }
            # Each source keeps at most one unconsumed parent-side frame. The
            # capture process continues draining the camera into its latest-
            # frame ring, but we avoid copying every 6-12 MB camera frame into
            # the AI process while the detector is still busy with an older
            # one. This is especially important for the ELP MJPEG stream:
            # otherwise decode, two full-frame copies, and YOLO preprocessing
            # compete for every CPU core even though most copies are dropped.
            last_processed_indices = {slot_id: -1 for slot_id in ordered_slots}
            slot_busy = {slot_id: False for slot_id in ordered_slots}
            reader_threads: list[threading.Thread] = []

            def _relay(camera_index: int, slots: list[str]) -> None:
                config = source_configs[camera_index]
                next_frame_index = 1
                previous_timestamp_ms: float | None = None
                reconnect_attempts = max(
                    int(records[slot_id].metrics.get("camera_reconnect_attempts", 0))
                    for slot_id in slots
                )
                observed_period_seconds = (
                    1.0 / source_reported_fps[camera_index]
                    if source_reported_fps.get(camera_index) is not None and float(source_reported_fps[camera_index] or 0.0) > 0.0
                    else None
                )

                def _stopping() -> bool:
                    return stop_readers.is_set() or any(
                        records[slot_id].stop_event.is_set()
                        for slot_id in slots
                    )

                def _set_connection_metrics(state: str, *, error: str | None = None) -> None:
                    with self._lock:
                        for slot_id in slots:
                            records[slot_id].metrics["camera_connection_state"] = state
                            records[slot_id].metrics["camera_reconnect_attempts"] = reconnect_attempts
                            records[slot_id].metrics["camera_last_error"] = error

                reader_process = reader_processes[camera_index]
                try:
                    _set_connection_metrics("connected")
                    last_sequence = source_reader_sequences[camera_index]
                    while not _stopping():
                        error = reader_process.check_error()
                        if error is not None:
                            raise RuntimeError(error)
                        if not reader_process.is_alive():
                            raise RuntimeError(f"Camera {camera_index} reader process exited unexpectedly")
                        for update in reader_process.drain_metrics():
                            capture_freshness = update.get("capture_freshness")
                            if isinstance(capture_freshness, dict):
                                for slot_id in slots:
                                    self._record_capture_freshness_metrics(
                                        records[slot_id],
                                        capture_freshness,
                                    )
                            state = update.get("camera_connection_state")
                            reconnect_attempts = max(
                                reconnect_attempts,
                                int(update.get("camera_reconnect_attempts") or 0),
                            )
                            if int(update.get("camera_reconnects") or 0):
                                with self._lock:
                                    for slot_id in slots:
                                        record = records[slot_id]
                                        record.metrics["camera_reconnects"] = int(
                                            record.metrics.get("camera_reconnects", 0)
                                        ) + int(update["camera_reconnects"])
                            if state:
                                _set_connection_metrics(
                                    str(state),
                                    error=(
                                        str(update["camera_last_error"])
                                        if update.get("camera_last_error")
                                        else None
                                    ),
                                )

                        with read_condition:
                            read_condition.wait_for(
                                lambda: _stopping()
                                or all(
                                    read_states[slot_id].frame_index
                                    <= last_processed_indices[slot_id]
                                    for slot_id in slots
                                ),
                                timeout=0.1,
                            )
                            if _stopping():
                                return
                            if any(
                                read_states[slot_id].frame_index
                                > last_processed_indices[slot_id]
                                for slot_id in slots
                            ):
                                continue

                        frame, last_sequence, captured_at_monotonic = reader_process.wait_frame(
                            last_sequence,
                            timeout=0.1,
                        )
                        if frame is None:
                            continue
                        frame = self.apply_camera_orientation(camera_index, frame, config.camera)
                        timestamp_ms = (time.monotonic() - pipeline_wall_start) * 1000.0
                        if previous_timestamp_ms is not None:
                            interval_seconds = max(
                                0.001,
                                (timestamp_ms - previous_timestamp_ms) / 1000.0,
                            )
                            observed_period_seconds = (
                                interval_seconds
                                if observed_period_seconds is None
                                else (observed_period_seconds * 0.8) + (interval_seconds * 0.2)
                            )
                        with read_condition:
                            for idx, slot_id in enumerate(slots):
                                slot_frame = frame if idx == 0 else frame.copy()
                                slot_detector_frame = slot_frame
                                read_states[slot_id] = _CameraReadState(
                                    frame=slot_frame,
                                    detector_frame=slot_detector_frame,
                                    captured_at_monotonic=captured_at_monotonic,
                                    timestamp_ms=timestamp_ms,
                                    frame_index=next_frame_index,
                                    period_seconds=observed_period_seconds,
                                )
                            read_condition.notify_all()
                        previous_timestamp_ms = timestamp_ms
                        next_frame_index += 1
                except Exception as exc:
                    with read_condition:
                        for slot_id in slots:
                            read_states[slot_id].error = str(exc)
                            read_states[slot_id].ended = True
                        read_condition.notify_all()
                    return
                finally:
                    reader_process.stop()
                    reader_processes.pop(camera_index, None)
                    with read_condition:
                        for slot_id in slots:
                            read_states[slot_id].ended = True
                        read_condition.notify_all()
                    _set_connection_metrics("stopped" if _stopping() else "ended")

            for camera_index, slots in source_slots.items():
                reader = threading.Thread(target=_relay, args=(camera_index, list(slots)), daemon=True)
                reader_threads.append(reader)
                reader.start()

            downstream_errors: dict[str, str] = {}
            executor = ThreadPoolExecutor(max_workers=len(ordered_slots))
            stream_indices_by_slot = {slot_id: index for index, slot_id in enumerate(ordered_slots)}

            def _ready_slots_locked() -> list[str]:
                return [
                    slot_id
                    for slot_id in ordered_slots
                    if (
                        read_states[slot_id].frame is not None
                        and read_states[slot_id].frame_index > last_processed_indices[slot_id]
                        and not slot_busy[slot_id]
                    )
                ]

            while True:
                if any(records[slot_id].stop_event.is_set() for slot_id in ordered_slots):
                    break

                adaptive_wait_seconds = 0.0
                with read_condition:
                    # For multi-camera runs, wait for ALL active camera slots to have a fresh frame ready,
                    # ensuring 100% 2x paired batch execution without partial 1x splits.
                    read_condition.wait_for(
                        lambda: (
                            (
                                len(_ready_slots_locked()) == len(ordered_slots)
                                if len(ordered_slots) > 1
                                else bool(_ready_slots_locked())
                            )
                            or any(read_states[slot_id].error for slot_id in ordered_slots)
                            or bool(downstream_errors)
                            or all(read_states[slot_id].ended for slot_id in ordered_slots)
                            or any(records[slot_id].stop_event.is_set() for slot_id in ordered_slots)
                        ),
                        timeout=0.050,
                    )
                    for slot_id in ordered_slots:
                        if read_states[slot_id].error:
                            raise RuntimeError(str(read_states[slot_id].error))
                    if downstream_errors:
                        slot_id, message = next(iter(downstream_errors.items()))
                        raise RuntimeError(f"Camera {slot_id} downstream processing failed: {message}")
                    ready_slots = _ready_slots_locked()
                    # Fallback for camera stall/lag: if full batch wait timed out after 50ms, process available ready slots
                    if not ready_slots and len(ordered_slots) > 1:
                        ready_slots = [
                            s for s in ordered_slots
                            if not slot_busy[s]
                            and not read_states[s].ended
                            and read_states[s].frame_index > last_processed_indices[s]
                        ]
                    state_snapshot = {slot_id: read_states[slot_id] for slot_id in ready_slots}
                    for slot_id in ready_slots:
                        slot_busy[slot_id] = True
                        last_processed_indices[slot_id] = state_snapshot[slot_id].frame_index
                    read_condition.notify_all()

                if not ready_slots:
                    continue

                frame_started_by_slot = {
                    slot_id: time.perf_counter()
                    for slot_id in ready_slots
                }
                frames = {
                    slot_id: np.asarray(state_snapshot[slot_id].frame)
                    for slot_id in ready_slots
                    if state_snapshot[slot_id].frame is not None
                }
                detector_frames = {
                    slot_id: (
                        np.asarray(state_snapshot[slot_id].detector_frame)
                        if state_snapshot[slot_id].detector_frame is not None
                        else frames[slot_id]
                    )
                    for slot_id in ready_slots
                    if slot_id in frames
                }
                denoise_results: dict[str, Any] = {}
                denoise_enabled_by_slot: dict[str, bool] = {}
                for slot_id in list(detector_frames):
                    camera_index = camera_indices[slot_id]
                    denoise_enabled = self.camera_denoiser_enabled(camera_index, configs[slot_id].camera)
                    denoise_enabled_by_slot[slot_id] = denoise_enabled
                    denoiser = source_denoisers.get(camera_index)
                    if not denoise_enabled:
                        if denoiser is not None:
                            denoiser.reset()
                        continue
                    if denoiser is None:
                        denoiser = create_camera_denoiser(configs[slot_id].camera, enabled=True)
                        source_denoisers[camera_index] = denoiser
                    if denoiser is None:
                        continue
                    denoise_result = denoiser.process(detector_frames[slot_id])
                    denoise_results[slot_id] = denoise_result
                    detector_frames[slot_id] = denoise_result.frame
                freshness_payloads = {
                    slot_id: freshness_monitors[slot_id].update(
                        detector_frames[slot_id],
                        state_snapshot[slot_id].timestamp_ms,
                        frame_id=state_snapshot[slot_id].frame_index,
                    )
                    for slot_id in ready_slots
                }
                for payload in freshness_payloads.values():
                    payload["dual_batch_size"] = len(ready_slots)
                    payload["dual_single_frame_batch"] = len(ready_slots) == 1
                    payload["dual_batch_wait_ms"] = round(batch_wait_seconds * 1000.0, 2)
                    payload["dual_adaptive_batch_wait_ms"] = round(adaptive_wait_seconds * 1000.0, 2)
                for slot_id, denoise_enabled in denoise_enabled_by_slot.items():
                    freshness_payloads[slot_id]["camera_denoise_enabled"] = denoise_enabled
                    if not denoise_enabled:
                        freshness_payloads[slot_id]["camera_denoise_active"] = False
                        freshness_payloads[slot_id]["camera_denoise_metric"] = 0.0
                        freshness_payloads[slot_id]["camera_denoise_ms"] = 0.0
                for slot_id, denoise_result in denoise_results.items():
                    freshness_payloads[slot_id]["camera_denoise_active"] = bool(denoise_result.active)
                    freshness_payloads[slot_id]["camera_denoise_metric"] = round(float(denoise_result.metric), 3)
                    freshness_payloads[slot_id]["camera_denoise_ms"] = round(float(denoise_result.processing_ms), 2)

                detect_started = time.perf_counter()
                batch_results = detector.track_frames(
                    [detector_frames[slot_id] for slot_id in ready_slots],
                    stream_indices=[stream_indices_by_slot[slot_id] for slot_id in ready_slots],
                )
                detect_batch_ms = (time.perf_counter() - detect_started) * 1000.0
                shared_detect_ms = detect_batch_ms
                if registered_face_embedder is not None and not face_embedder_registered:
                    # The TensorRT YOLO context is lazy and allocates on its
                    # first inference. Publish the shared face stack only
                    # after that allocation so hosted enrollment cannot warm
                    # AdaFace first and fragment Jetson unified memory.
                    self._register_active_face_embedder(
                        face_embedder_owner_id,
                        registered_face_embedder,
                    )
                    face_embedder_registered = True
                self._notify_person_activity(
                    any(batch_result.person_tracks for batch_result in batch_results)
                )
                use_shared_faceid = (
                    len(ready_slots) > 1
                    and all(
                        hasattr(pipelines[slot_id], "can_batch_identity_embeddings")
                        and pipelines[slot_id].can_batch_identity_embeddings()
                        for slot_id in ready_slots
                    )
                )
                shared_faceid_context: dict[str, Any] | None = None
                if use_shared_faceid:
                    shared_faceid_context = {
                        "condition": threading.Condition(),
                        "expected": len(ready_slots),
                        "slot_order": list(ready_slots),
                        "payloads": {},
                        "done": False,
                        "error": None,
                        "face_started": time.perf_counter(),
                        "shared_face_ms": None,
                        "candidate_count": 0,
                        "batched": False,
                    }

                def _worker(
                    slot_id: str,
                    pipeline: DoorwayPipeline,
                    frame: np.ndarray,
                    frame_state: _CameraReadState,
                    batch_result: Any,
                    detect_ms_for_frame: float,
                    freshness_payload: dict[str, Any],
                    record: JobRecord,
                    frame_writer: Callable[..., None],
                    shared_context: dict[str, Any] | None,
                    frame_started: float,
                ) -> None:
                    try:
                        if shared_context is not None:
                            current_track_ids = pipeline.prepare_identity_frame(
                                frame_state.frame_index,
                                batch_result.person_tracks,
                                batch_result.non_person_detections,
                            )
                            labels, pending = pipeline.begin_batched_identity_resolution(
                                frame,
                                batch_result.person_tracks,
                                frame_state.frame_index,
                            )
                            if pending:
                                pipeline._count_face_gate("embed_runs", len(pending))

                            condition = shared_context["condition"]
                            with condition:
                                shared_context["payloads"][slot_id] = {
                                    "pipeline": pipeline,
                                    "labels": labels,
                                    "pending": pending,
                                    "current_track_ids": current_track_ids,
                                }
                                if len(shared_context["payloads"]) == shared_context["expected"]:
                                    try:
                                        pending_entries: list[tuple[str, Any]] = []
                                        for shared_slot_id in shared_context["slot_order"]:
                                            payload = shared_context["payloads"][shared_slot_id]
                                            pending_entries.extend(
                                                (shared_slot_id, candidate)
                                                for candidate in payload["pending"]
                                            )
                                        shared_context["candidate_count"] = len(pending_entries)
                                        shared_context["batched"] = bool(pending_entries)
                                        if pending_entries:
                                            face_exec_started = time.perf_counter()
                                            shared_embedder = pipelines[shared_context["slot_order"][0]].face_embedder
                                            observations = shared_embedder.embed_detections_batch(
                                                [candidate.pre.raw_det for _slot_id, candidate in pending_entries]
                                            )
                                            observations_by_slot: dict[str, list[Any]] = {
                                                shared_slot_id: []
                                                for shared_slot_id in shared_context["slot_order"]
                                            }
                                            for (shared_slot_id, _candidate), observation in zip(
                                                pending_entries,
                                                observations,
                                                strict=True,
                                            ):
                                                observations_by_slot[shared_slot_id].append(observation)
                                            for shared_slot_id in shared_context["slot_order"]:
                                                payload = shared_context["payloads"][shared_slot_id]
                                                payload["pipeline"].finish_batched_identity_resolution(
                                                    payload["labels"],
                                                    payload["pending"],
                                                    observations_by_slot[shared_slot_id],
                                                )
                                            shared_context["shared_face_ms"] = (
                                                time.perf_counter() - face_exec_started
                                            ) * 1000.0
                                        else:
                                            shared_context["shared_face_ms"] = 0.0
                                        shared_context["done"] = True
                                    except Exception as exc:
                                        shared_context["error"] = exc
                                        shared_context["done"] = True
                                    finally:
                                        condition.notify_all()
                                else:
                                    condition.wait_for(lambda: bool(shared_context["done"]))
                                if shared_context["error"] is not None:
                                    raise shared_context["error"]
                                payload = shared_context["payloads"][slot_id]
                                shared_face_ms = float(shared_context["shared_face_ms"] or 0.0)
                                freshness_payload["cross_stream_faceid_batch"] = bool(shared_context["batched"])
                                freshness_payload["cross_stream_faceid_candidates"] = int(
                                    shared_context["candidate_count"]
                                )
                            rendered, snapshots, events = pipeline.render_frame_with_resolved_identities(
                                frame,
                                frame_state.frame_index,
                                frame_state.timestamp_ms,
                                batch_result.person_tracks,
                                payload["labels"],
                                detect_ms=detect_ms_for_frame,
                                face_ms=shared_face_ms,
                                current_track_ids=payload["current_track_ids"],
                            )
                        else:
                            rendered, snapshots, events = pipeline.process_frame_with_tracks(
                                frame,
                                frame_state.frame_index,
                                frame_state.timestamp_ms,
                                batch_result.person_tracks,
                                non_person_detections=batch_result.non_person_detections,
                                detect_ms=detect_ms_for_frame,
                            )
                        ipc_started = time.perf_counter()
                        frame_writer(
                            rendered,
                            snapshots,
                            events,
                            frame_state.frame_index,
                            frame_state.timestamp_ms,
                        )
                        ipc_write_ms = (time.perf_counter() - ipc_started) * 1000.0

                        exposure_controller = source_exposure_controllers.get(camera_indices[slot_id])
                        exposure_metrics = None
                        exposure_ms = 0.0
                        if (
                            exposure_controller is not None
                            and source_slots[camera_indices[slot_id]][0] == slot_id
                        ):
                            exp_started = time.perf_counter()
                            exposure_metrics = exposure_controller.observe(
                                frame,
                                snapshots,
                                captured_at=frame_state.captured_at_monotonic,
                                frame_id=frame_state.frame_index,
                            )
                            exposure_ms = (time.perf_counter() - exp_started) * 1000.0

                        processing_ms = (time.perf_counter() - frame_started) * 1000.0
                        timing_payload = dict(freshness_payload)
                        if pipeline.last_frame_breakdown:
                            timing_payload.update(pipeline.last_frame_breakdown)
                        timing_payload["ipc_write_ms"] = round(ipc_write_ms, 2)
                        timing_payload["exposure_ms"] = round(exposure_ms, 2)
                        if exposure_metrics is not None:
                            timing_payload.update(exposure_metrics)
                        self._record_frame_metrics(record, processing_ms, timing_payload)
                    except Exception as exc:
                        logger.exception(
                            "Camera %s downstream worker failed at frame %s",
                            slot_id,
                            frame_state.frame_index,
                        )
                        if shared_context is not None:
                            condition = shared_context["condition"]
                            with condition:
                                if shared_context.get("error") is None:
                                    shared_context["error"] = exc
                                shared_context["done"] = True
                                condition.notify_all()
                        with read_condition:
                            downstream_errors[slot_id] = f"{type(exc).__name__}: {exc}"
                            read_condition.notify_all()
                    finally:
                        with read_condition:
                            slot_busy[slot_id] = False
                            read_condition.notify_all()

                for result_index, slot_id in enumerate(ready_slots):
                    executor.submit(
                        _worker,
                        slot_id,
                        pipelines[slot_id],
                        frames[slot_id],
                        state_snapshot[slot_id],
                        batch_results[result_index],
                        shared_detect_ms,
                        dict(freshness_payloads[slot_id]),
                        records[slot_id],
                        frame_writers[slot_id],
                        shared_faceid_context,
                        frame_started_by_slot[slot_id],
                    )

            executor.shutdown(wait=True)
            executor = None
            with self._lock:
                for slot_id, record in records.items():
                    record.analysis = self._build_analysis_locked(record)
                    record.status = "stopped" if record.stop_event.is_set() else "completed"
                    record.output_video_name = None
                    self._release_job_memory_locked(record)
                self._prune_completed_jobs_locked()
        except Exception as exc:  # pragma: no cover - runtime surface
            logger.exception("Dual-camera pipeline failed: %s", exc)
            if "executor" in locals() and executor is not None:
                executor.shutdown(wait=True)
                executor = None
            with self._lock:
                for record in records.values():
                    if record.status not in {"completed", "stopped"}:
                        record.status = "failed"
                        record.error = str(exc)
                        self._release_job_memory_locked(record)
                self._prune_completed_jobs_locked()
        finally:
            if registered_face_embedder is not None and face_embedder_registered:
                self._unregister_active_face_embedder(
                    face_embedder_owner_id,
                    registered_face_embedder,
                )
            if "stop_readers" in locals():
                stop_readers.set()
            if "read_condition" in locals():
                with read_condition:
                    read_condition.notify_all()
            if "executor" in locals() and executor is not None:
                executor.shutdown(wait=True)
            for reader_process in list(locals().get("reader_processes", {}).values()):
                reader_process.stop()
            for reader in locals().get("reader_threads", []):
                reader.join(timeout=6.0)
            for camera_index, controller in source_exposure_controllers.items():
                self._unregister_adaptive_exposure_controller(camera_index, controller)
                if controller is not None:
                    controller.close()
            for slot_id, frame_log_file in frame_log_files.items():
                if frame_log_file is not None:
                    frame_log_file.close()
                events_files[slot_id].close()

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def has_active_inference_jobs(self) -> bool:
        with self._lock:
            return any(
                record.status in {"queued", "running", "stopping"}
                for record in self._jobs.values()
            )

    def stop(self, job_id: str) -> JobRecord | None:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            record.stop_event.set()
            if record.status == "running":
                record.status = "stopping"
            if record.preview_frame_queue is not None:
                try:
                    record.preview_frame_queue.put_nowait(None)
                except queue.Full:
                    try:
                        record.preview_frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        record.preview_frame_queue.put_nowait(None)
                    except queue.Full:
                        pass
            worker_thread = record.worker_thread
        if worker_thread is not None and worker_thread is not threading.current_thread():
            worker_thread.join(timeout=5.0)
        return record

    def shutdown(self) -> None:
        """Stop every live job and give native readers a bounded cleanup window."""
        with self._lock:
            job_ids = [
                record.job_id
                for record in self._jobs.values()
                if record.status in {"queued", "running", "stopping"}
            ]
        for job_id in job_ids:
            self.stop(job_id)

    def push_preview_frame(self, record: JobRecord, frame: np.ndarray, timestamp_ms: float) -> None:
        preview_queue = record.preview_frame_queue
        if preview_queue is None:
            raise ValueError("Job does not accept preview-stream frames")

        item = (frame, timestamp_ms)
        while True:
            try:
                preview_queue.put_nowait(item)
                return
            except queue.Full:
                with self._lock:
                    record.metrics["dropped_frames"] = int(record.metrics.get("dropped_frames", 0)) + 1
                try:
                    preview_queue.get_nowait()
                except queue.Empty:
                    return

    def get_metrics(self, record: JobRecord) -> dict:
        with self._lock:
            return json.loads(json.dumps(record.metrics))

    def _record_source_info(
        self,
        record: JobRecord,
        fps: float | None,
        width: int,
        height: int,
        capture_info: dict | None = None,
    ) -> None:
        with self._lock:
            reported_fps = None if fps is None or fps <= 0 else round(float(fps), 2)
            record.metrics["reported_source_fps"] = reported_fps
            record.metrics["current_reported_source_fps"] = reported_fps
            if record.metrics.get("source_fps") is None:
                record.metrics["source_fps"] = reported_fps
            if record.metrics.get("current_source_fps") is None:
                record.metrics["current_source_fps"] = reported_fps
            record.metrics["source_width"] = int(width)
            record.metrics["source_height"] = int(height)
            if capture_info:
                record.metrics["source_backend"] = capture_info.get("backend") or capture_info.get("delivered_backend")
                record.metrics["source_fourcc"] = capture_info.get("fourcc") or capture_info.get("delivered_fourcc")
                record.metrics["requested_backend"] = capture_info.get("requested_backend")
                record.metrics["requested_fourcc"] = capture_info.get("requested_fourcc")
                record.metrics["requested_width"] = capture_info.get("requested_width")
                record.metrics["requested_height"] = capture_info.get("requested_height")
                record.metrics["requested_fps"] = capture_info.get("requested_fps")
                record.metrics["camera_profile_id"] = capture_info.get("profile_id")

    def _record_capture_freshness_metrics(self, record: JobRecord, freshness_metrics: dict | None) -> None:
        if not freshness_metrics:
            return
        with self._lock:
            record.metrics["current_capture_source_fps"] = freshness_metrics.get("current_delivered_fps")
            record.metrics["capture_source_fps"] = freshness_metrics.get("delivered_fps")
            record.metrics["current_capture_unique_fps"] = freshness_metrics.get("current_unique_fps")
            record.metrics["capture_unique_fps"] = freshness_metrics.get("unique_fps")
            record.metrics["capture_total_frames"] = int(freshness_metrics.get("total_frames") or 0)
            record.metrics["capture_unique_frames"] = int(freshness_metrics.get("unique_frames") or 0)
            record.metrics["capture_repeated_frames"] = int(freshness_metrics.get("repeated_frames") or 0)
            record.metrics["capture_repeat_ratio"] = freshness_metrics.get("repeat_ratio")
            record.metrics["capture_max_repeat_run"] = int(freshness_metrics.get("max_repeat_run") or 0)

    def _record_frame_metrics(
        self,
        record: JobRecord,
        processing_ms: float,
        freshness_metrics: dict | None = None,
    ) -> None:
        health_payload: dict[str, Any] | None = None
        with self._lock:
            processed_frames = int(record.metrics.get("processed_frames", 0)) + 1
            record.metrics["processed_frames"] = processed_frames
            record.metrics["last_processing_ms"] = round(float(processing_ms), 2)
            detect_ms = None if not freshness_metrics else freshness_metrics.get("detect_ms")
            face_ms = None if not freshness_metrics else freshness_metrics.get("face_ms")
            post_ms = None if not freshness_metrics else freshness_metrics.get("post_ms")
            render_ms = None if not freshness_metrics else freshness_metrics.get("render_ms")
            camera_denoise_ms = None if not freshness_metrics else freshness_metrics.get("camera_denoise_ms")
            ipc_write_ms = None if not freshness_metrics else freshness_metrics.get("ipc_write_ms")
            exposure_ms = None if not freshness_metrics else freshness_metrics.get("exposure_ms")
            known_parts = [
                float(value)
                for value in (detect_ms, face_ms, post_ms, render_ms, camera_denoise_ms, ipc_write_ms, exposure_ms)
                if value is not None
            ]
            other_ms = None if not known_parts else max(0.0, float(processing_ms) - sum(known_parts))
            record.metrics["detect_ms"] = detect_ms
            record.metrics["face_ms"] = face_ms
            record.metrics["post_ms"] = post_ms
            record.metrics["render_ms"] = render_ms
            record.metrics["camera_denoise_ms"] = camera_denoise_ms
            record.metrics["ipc_write_ms"] = ipc_write_ms
            record.metrics["exposure_ms"] = exposure_ms
            record.metrics["other_ms"] = None if other_ms is None else round(other_ms, 2)

            now = time.monotonic()
            record.timing_samples.append(
                {
                    "timestamp": now,
                    "processing_ms": float(processing_ms),
                    "detect_ms": None if detect_ms is None else float(detect_ms),
                    "face_ms": None if face_ms is None else float(face_ms),
                    "post_ms": None if post_ms is None else float(post_ms),
                    "render_ms": None if render_ms is None else float(render_ms),
                    "camera_denoise_ms": None if camera_denoise_ms is None else float(camera_denoise_ms),
                    "ipc_write_ms": None if ipc_write_ms is None else float(ipc_write_ms),
                    "exposure_ms": None if exposure_ms is None else float(exposure_ms),
                    "other_ms": other_ms,
                }
            )
            cutoff = now - ROLLING_METRIC_WINDOW_SECONDS
            while record.timing_samples and float(record.timing_samples[0]["timestamp"] or 0.0) < cutoff:
                record.timing_samples.popleft()

            processing_values = [float(sample["processing_ms"] or 0.0) for sample in record.timing_samples]
            recent_cutoff = now - CURRENT_METRIC_WINDOW_SECONDS
            recent_processing_values = [
                float(sample["processing_ms"] or 0.0)
                for sample in record.timing_samples
                if float(sample["timestamp"] or 0.0) >= recent_cutoff
            ]
            current_average = (
                float(sum(recent_processing_values) / len(recent_processing_values))
                if recent_processing_values
                else float(processing_ms)
            )
            record.metrics["current_processing_ms"] = round(current_average, 2)
            if current_average > 0:
                record.metrics["current_processed_fps"] = round(1000.0 / current_average, 2)
            average = float(sum(processing_values) / len(processing_values)) if processing_values else float(processing_ms)
            record.metrics["average_processing_ms"] = round(average, 2)
            if average > 0:
                record.metrics["processed_fps"] = round(1000.0 / average, 2)

            for key in ("detect_ms", "face_ms", "render_ms", "camera_denoise_ms", "other_ms"):
                recent_values = [
                    float(sample[key])
                    for sample in record.timing_samples
                    if sample.get(key) is not None and float(sample["timestamp"] or 0.0) >= recent_cutoff
                ]
                current_key = f"current_{key}"
                record.metrics[current_key] = None if not recent_values else round(sum(recent_values) / len(recent_values), 2)
                values = [
                    float(sample[key])
                    for sample in record.timing_samples
                    if sample.get(key) is not None
                ]
                average_key = f"average_{key}"
                record.metrics[average_key] = None if not values else round(sum(values) / len(values), 2)
            if freshness_metrics:
                record.metrics["current_ai_input_fps"] = freshness_metrics.get("current_delivered_fps")
                record.metrics["ai_input_fps"] = freshness_metrics.get("delivered_fps")
                record.metrics["current_ai_input_unique_fps"] = freshness_metrics.get("current_unique_fps")
                record.metrics["ai_input_unique_fps"] = freshness_metrics.get("unique_fps")
                record.metrics["current_source_fps"] = freshness_metrics.get("current_delivered_fps")
                record.metrics["source_fps"] = freshness_metrics.get("delivered_fps")
                record.metrics["current_unique_fps"] = freshness_metrics.get("current_unique_fps")
                record.metrics["unique_fps"] = freshness_metrics.get("unique_fps")
                record.metrics["total_source_frames"] = int(freshness_metrics.get("total_frames") or 0)
                record.metrics["unique_frames"] = int(freshness_metrics.get("unique_frames") or 0)
                record.metrics["repeated_frames"] = int(freshness_metrics.get("repeated_frames") or 0)
                record.metrics["repeat_ratio"] = freshness_metrics.get("repeat_ratio")
                record.metrics["max_repeat_run"] = int(freshness_metrics.get("max_repeat_run") or 0)
                for key in (
                    "tracked_persons",
                    "locked_skip_tracks",
                    "max_face_checks_skip_tracks",
                    "cadence_skip_tracks",
                    "face_checks_scheduled",
                    "face_detect_runs",
                    "face_detect_region_runs",
                    "quality_runs",
                    "quality_passes",
                    "quality_skips",
                    "antispoof_runs",
                    "embed_runs",
                    "variance_runs",
                    "match_runs",
                ):
                    if key in freshness_metrics:
                        record.metrics[key] = int(freshness_metrics.get(key) or 0)
                for key, value in freshness_metrics.items():
                    if str(key).startswith("quality_skip_"):
                        record.metrics[str(key)] = int(value or 0)
                if "dual_batch_size" in freshness_metrics:
                    record.metrics["dual_batch_size"] = int(freshness_metrics.get("dual_batch_size") or 0)
                    record.metrics["dual_single_frame_batch"] = bool(freshness_metrics.get("dual_single_frame_batch"))
                if "dual_batch_wait_ms" in freshness_metrics:
                    record.metrics["dual_batch_wait_ms"] = freshness_metrics.get("dual_batch_wait_ms")
                if "dual_adaptive_batch_wait_ms" in freshness_metrics:
                    record.metrics["dual_adaptive_batch_wait_ms"] = freshness_metrics.get("dual_adaptive_batch_wait_ms")
                if "cross_stream_faceid_batch" in freshness_metrics:
                    record.metrics["cross_stream_faceid_batch"] = bool(freshness_metrics.get("cross_stream_faceid_batch"))
                if "cross_stream_faceid_candidates" in freshness_metrics:
                    record.metrics["cross_stream_faceid_candidates"] = int(
                        freshness_metrics.get("cross_stream_faceid_candidates") or 0
                    )
                if "camera_denoise_active" in freshness_metrics:
                    record.metrics["camera_denoise_active"] = bool(freshness_metrics.get("camera_denoise_active"))
                if "camera_denoise_metric" in freshness_metrics:
                    record.metrics["camera_denoise_metric"] = freshness_metrics.get("camera_denoise_metric")
                for key, value in freshness_metrics.items():
                    if str(key).startswith("adaptive_exposure_"):
                        record.metrics[str(key)] = value
            if now - record.last_health_log_monotonic >= _HEALTH_LOG_INTERVAL_SECONDS:
                record.last_health_log_monotonic = now
                health_payload = {
                    "processed_frames": processed_frames,
                    "processed_fps": record.metrics.get("current_processed_fps"),
                    "capture_fps": record.metrics.get("current_capture_unique_fps"),
                    "ai_fps": record.metrics.get("current_ai_input_unique_fps"),
                    "processing_ms": record.metrics.get("current_processing_ms"),
                    "detect_ms": record.metrics.get("detect_ms"),
                    "face_ms": record.metrics.get("face_ms"),
                    "render_ms": record.metrics.get("render_ms"),
                    "denoise_ms": record.metrics.get("camera_denoise_ms"),
                    "batch_size": record.metrics.get("dual_batch_size"),
                    "connection": record.metrics.get("camera_connection_state"),
                }

        if health_payload is not None:
            defragment_runtime_memory()
            memory = system_memory_snapshot()
            thermals = jetson_thermal_snapshot()
            available_bytes = memory.get("memory_available_bytes")
            rss_bytes = memory.get("process_rss_bytes")
            logger.info(
                "Pipeline health source=%s frames=%s process_fps=%s capture_fps=%s ai_fps=%s "
                "latency_ms=%s detect_ms=%s face_ms=%s render_ms=%s denoise_ms=%s "
                "batch=%s camera=%s memory=%s available_mb=%s rss_mb=%s "
                "cpu_c=%s gpu_c=%s oc3=%s",
                record.input_source_name,
                health_payload["processed_frames"],
                health_payload["processed_fps"],
                health_payload["capture_fps"],
                health_payload["ai_fps"],
                health_payload["processing_ms"],
                health_payload["detect_ms"],
                health_payload["face_ms"],
                health_payload["render_ms"],
                health_payload["denoise_ms"],
                health_payload["batch_size"],
                health_payload["connection"],
                memory.get("memory_pressure"),
                None if available_bytes is None else round(int(available_bytes) / (1024 * 1024)),
                None if rss_bytes is None else round(int(rss_bytes) / (1024 * 1024)),
                thermals.get("cpu_temp_c"),
                thermals.get("gpu_temp_c"),
                thermals.get("oc3_count"),
            )

    def _fps_from_timestamps(self, frame_count: int, first_timestamp_ms: float | None, current_timestamp_ms: float) -> float | None:
        if first_timestamp_ms is None or frame_count <= 1:
            return None
        elapsed_ms = current_timestamp_ms - first_timestamp_ms
        if elapsed_ms <= 0:
            return None
        return ((frame_count - 1) * 1000.0) / elapsed_ms

    def read_events(self, record: JobRecord) -> list[dict]:
        if record.events_path is None or not record.events_path.exists():
            return []

        events: list[dict] = []
        for line in record.events_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped:
                events.append(json.loads(stripped))
        return events

    def has_latest_frame(self, record: JobRecord) -> bool:
        with self._lock:
            return record.latest_frame_bytes is not None

    def get_latest_frame(self, record: JobRecord) -> bytes | None:
        with self._lock:
            if record.latest_stage_frame is None:
                return None
            if record.latest_frame_bytes is None or record.latest_frame_bytes_dirty:
                ok, encoded = cv2.imencode(".jpg", record.latest_stage_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if not ok:
                    return None
                record.latest_frame_bytes = encoded.tobytes()
                record.latest_frame_bytes_dirty = False
            return record.latest_frame_bytes

    def get_latest_stage_frame(self, record: JobRecord) -> dict[str, object] | None:
        with self._lock:
            if record.latest_stage_frame is None:
                return None
            return {
                "frame_index": int(record.latest_stage_frame_index),
                # Published render frames are immutable and replaced atomically;
                # retaining this reference is safe and avoids a full-frame copy
                # on every UI poll.
                "frame": record.latest_stage_frame,
            }

    def _track_snapshot_payload(self, track: TrackSnapshot, *, include_session: bool = False, record: JobRecord | None = None) -> dict:
        payload = {
            "track_id": track.track_id,
            "frame_index": track.frame_index,
            "timestamp_ms": track.timestamp_ms,
            "bbox": track.bbox,
            "confidence": track.confidence,
            "label": track.label,
            "is_known": track.is_known,
            "candidate_label": track.candidate_label,
            "candidate_score": track.candidate_score,
            "second_candidate_label": track.second_candidate_label,
            "second_candidate_score": track.second_candidate_score,
            "candidate_margin": track.candidate_margin,
            "decision_status": track.decision_status,
            "decision_label": track.decision_label,
            "decision_score": track.decision_score,
            "decision_reason": track.decision_reason,
            "face_confidence": track.face_confidence,
            "face_blur_score": track.face_blur_score,
            "face_brightness_score": track.face_brightness_score,
            "face_match_score": track.face_match_score,
            "face_match_status": track.face_match_status,
            "face_rejection_reason": track.face_rejection_reason,
            "pose_bucket": track.pose_bucket,
            "pose_verified": track.pose_verified,
            "pose_yaw_deg": track.pose_yaw_deg,
            "pose_pitch_deg": track.pose_pitch_deg,
            "pose_roll_deg": track.pose_roll_deg,
            "pose_face_size": track.pose_face_size,
            "pose_reason": track.pose_reason,
            "face_hits": track.face_hits,
            "face_checks": track.face_checks,
            "face_checks_limit": track.face_checks_limit,
            "face_checks_exhausted": track.face_checks_exhausted,
            "registerable": track.registerable,
            "sample_state": track.sample_state,
            "sample_age_frames": track.sample_age_frames,
            "face_bbox": track.face_bbox,
            "embedding_backend": track.embedding_backend,
            "liveness_status": track.liveness_status,
            "liveness_score": track.liveness_score,
            "liveness_variance": track.liveness_variance,
            "face_quality_score": track.face_quality_score,
            "face_quality_reasons": track.face_quality_reasons,
            "face_quality_metrics": track.face_quality_metrics,
        }
        if include_session and record is not None:
            payload["enrollment_session"] = self._serialize_enrollment_session(record.enrollment_sessions.get(track.track_id))
        return payload

    def _frame_bundle_payload(
        self,
        frame_index: int,
        timestamp_ms: float,
        tracks: list[TrackSnapshot],
        events: list[dict],
        reconciled_entry_events: list[dict] | None = None,
        passage_decision: dict | None = None,
        entry_shadow_confirmation: dict | None = None,
        confirmed_inside_labels: list[str] | None = None,
    ) -> dict:
        payload = {
            "frame_index": frame_index,
            "timestamp_ms": round(timestamp_ms, 1),
            "track_count": len(tracks),
            "event_count": len(events),
            "tracks": [self._track_snapshot_payload(track) for track in tracks],
            "events": events,
            "reconciled_entry_events": reconciled_entry_events or [],
            "confirmed_inside_labels": list(confirmed_inside_labels or []),
        }
        if passage_decision is not None:
            payload["passage_decision"] = passage_decision
        if entry_shadow_confirmation is not None:
            payload["entry_shadow_confirmation"] = entry_shadow_confirmation
        return payload

    def get_frame_history(self, record: JobRecord, start: int = 0, limit: int = 1000) -> list[dict]:
        if limit <= 0:
            return []
        frame_log_path = record.frame_log_path or (record.job_dir / "output" / "frames.jsonl")
        if not frame_log_path.exists():
            return []

        frames: list[dict] = []
        with frame_log_path.open("r", encoding="utf-8") as frame_file:
            for index, line in enumerate(frame_file):
                if index < start:
                    continue
                if len(frames) >= limit:
                    break
                stripped = line.strip()
                if stripped:
                    frames.append(json.loads(stripped))
        return frames

    def get_tracks(self, record: JobRecord) -> list[dict]:
        with self._lock:
            return [self._track_snapshot_payload(track, include_session=True, record=record) for track in record.latest_tracks]

    def get_analysis(self, record: JobRecord) -> dict | None:
        with self._lock:
            if record.analysis is not None:
                return json.loads(json.dumps(record.analysis))
            return self._build_analysis_locked(record)

    def get_track_snapshot(self, record: JobRecord, track_id: int) -> TrackSnapshot | None:
        with self._lock:
            for track in record.latest_tracks:
                if track.track_id == track_id:
                    return track
        return None

    def start_enrollment_session(
        self,
        record: JobRecord,
        track_id: int,
        label: str,
        embedding_backend: str
    ) -> dict:
        label = label.strip()
        if not label:
            raise ValueError("Enrollment label cannot be empty")

        with self._lock:
            track = self._find_track_locked(record, track_id)
            if track is None:
                raise KeyError("Track not found")
            if track.embedding_backend is not None and track.embedding_backend != embedding_backend:
                raise ValueError("Track embedding backend does not match the selected enrollment backend")

            session = EnrollmentSessionRecord(
                track_id=track_id,
                label=label,
                embedding_backend=embedding_backend,
                min_face_size=int(record.config.get("face", {}).get("min_face_size", 70)),
                min_det_score=float(record.config.get("face", {}).get("min_det_score", 0.6)),
                min_blur_score=float(record.config.get("face", {}).get("min_blur_score", 20.0)),
                **self._pose_session_kwargs(record)
            )
            record.enrollment_sessions[track_id] = session
            self._advance_enrollment_session_locked(session, track, time.monotonic())
            return self._serialize_enrollment_session(session)

    def cancel_enrollment_session(self, record: JobRecord, track_id: int) -> dict:
        with self._lock:
            session = record.enrollment_sessions.get(track_id)
            if session is None:
                raise KeyError("Enrollment session not found")
            session.status = "canceled"
            session.instruction = "Enrollment canceled"
            session.latest_rejection_reason = "Enrollment canceled before saving"
            session.updated_at_monotonic = time.monotonic()
            return self._serialize_enrollment_session(session)

    def commit_enrollment_session(self, record: JobRecord, track_id: int, store: EnrollmentStore) -> dict:
        with self._lock:
            session = record.enrollment_sessions.get(track_id)
            if session is None:
                raise KeyError("Enrollment session not found")
            if session.status != "completed":
                raise ValueError("Enrollment session is not ready to save")
            if session.persisted:
                return self._serialize_enrollment_session(session)

            curated_samples, template_count = self._build_curated_enrollment_samples(session)
            store.upsert_samples(session.label, curated_samples, session.embedding_backend)
            session.persisted = True
            session.saved_embedding_count = len(curated_samples)
            session.template_embedding_count = template_count
            session.instruction = "Enrollment saved"
            session.latest_rejection_reason = None
            session.updated_at_monotonic = time.monotonic()
            return self._serialize_enrollment_session(session)

    def get_enrollment_session(self, record: JobRecord, track_id: int) -> dict | None:
        with self._lock:
            return self._serialize_enrollment_session(record.enrollment_sessions.get(track_id))

    def _bucket_counts(self, session: EnrollmentSessionRecord) -> dict[str, int]:
        counts = {bucket: 0 for bucket, _target, _instruction in ENROLLMENT_CAPTURE_PLAN}
        for sample in session.accepted_samples:
            counts[sample.bucket] = counts.get(sample.bucket, 0) + 1
        return counts

    def _current_bucket(self, accepted_count: int) -> tuple[str, int, str]:
        remaining = accepted_count
        for bucket, target, instruction in ENROLLMENT_CAPTURE_PLAN:
            if remaining < target:
                return bucket, target, instruction
            remaining -= target
        return ENROLLMENT_CAPTURE_PLAN[-1]

    def _serialize_coverage(self, session: EnrollmentSessionRecord) -> list[dict]:
        counts = self._bucket_counts(session)
        current_bucket, _target, _instruction = self._current_bucket(session.accepted_count)
        coverage: list[dict] = []
        for bucket, target, instruction in ENROLLMENT_CAPTURE_PLAN:
            accepted = counts.get(bucket, 0)
            coverage.append(
                {
                    "bucket": bucket,
                    "accepted": accepted,
                    "target": target,
                    "completed": accepted >= target,
                    "active": session.status == "collecting" and bucket == current_bucket and accepted < target,
                    "instruction": instruction
                }
            )
        return coverage

    def _pose_session_kwargs(self, record: JobRecord) -> dict[str, object]:
        face_config = record.config.get("face", {})
        pose_config = face_config.get("enrollment_pose") if isinstance(face_config, dict) else {}
        if not isinstance(pose_config, dict):
            pose_config = {}
        return {
            "pose_enabled": bool(pose_config.get("enabled", True)),
            "pose_frontal_yaw_max_deg": float(pose_config.get("frontal_yaw_max_deg", 12.0)),
            "pose_frontal_pitch_max_deg": float(pose_config.get("frontal_pitch_max_deg", 10.0)),
            "pose_frontal_roll_max_deg": float(pose_config.get("frontal_roll_max_deg", 12.0)),
            "pose_side_yaw_min_deg": float(pose_config.get("side_yaw_min_deg", 18.0)),
            "pose_side_pitch_max_deg": float(pose_config.get("side_pitch_max_deg", 14.0)),
            "pose_side_roll_max_deg": float(pose_config.get("side_roll_max_deg", 15.0)),
            "pose_vertical_pitch_min_deg": float(pose_config.get("vertical_pitch_min_deg", 12.0)),
            "pose_vertical_roll_max_deg": float(pose_config.get("vertical_roll_max_deg", 16.0)),
            "pose_depth_face_size_delta_ratio": float(pose_config.get("depth_face_size_delta_ratio", 0.12)),
            "pose_stability_frames": max(1, int(pose_config.get("pose_stability_frames", 2)))
        }

    def _frontal_baseline_face_size(self, session: EnrollmentSessionRecord) -> int | None:
        frontal_sizes = [sample.face_size for sample in session.accepted_samples if sample.bucket == "frontal" and sample.face_size > 0]
        if not frontal_sizes:
            return None
        return int(round(float(median(frontal_sizes))))

    def _pose_hint_for_target(self, target_bucket: str, track: TrackSnapshot) -> str:
        pose_bucket = track.pose_bucket
        if pose_bucket is None:
            if target_bucket == "frontal":
                return "Look straight at the camera"
            if target_bucket == "left_34":
                return "Turn partly left"
            if target_bucket == "right_34":
                return "Turn partly right"
            if target_bucket == "left":
                return "Turn farther left"
            if target_bucket == "right":
                return "Turn farther right"
            if target_bucket == "vertical":
                return "Tilt your head up a bit more"
            if target_bucket == "down":
                return "Lower your chin a bit more"
            return "Face the camera clearly"

        if target_bucket == "frontal":
            if pose_bucket == "frontal":
                return "Hold steady in a frontal pose"
            return "Turn back toward the camera"
        if target_bucket == "left":
            if pose_bucket == "left":
                return "Hold steady in a left pose"
            if pose_bucket == "right":
                return "Turn back left"
            if pose_bucket == "vertical":
                return "Level your face, then turn left"
            return "Turn farther left"
        if target_bucket == "right":
            if pose_bucket == "right":
                return "Hold steady in a right pose"
            if pose_bucket == "left":
                return "Turn back right"
            if pose_bucket == "vertical":
                return "Level your face, then turn right"
            return "Turn farther right"
        if target_bucket == "left_34":
            if pose_bucket == "left":
                return "Hold steady in a partial left pose"
            if pose_bucket == "right":
                return "Turn back left"
            if pose_bucket == "vertical":
                return "Level your face, then turn partly left"
            return "Turn partly left"
        if target_bucket == "right_34":
            if pose_bucket == "right":
                return "Hold steady in a partial right pose"
            if pose_bucket == "left":
                return "Turn back right"
            if pose_bucket == "vertical":
                return "Level your face, then turn partly right"
            return "Turn partly right"
        if target_bucket == "vertical":
            if track.pose_pitch_deg is not None and float(track.pose_pitch_deg) >= session.pose_vertical_pitch_min_deg:
                return "Hold steady with your chin lifted"
            return "Tilt your head up a bit more"
        if target_bucket == "down":
            if track.pose_pitch_deg is not None and float(track.pose_pitch_deg) <= -session.pose_vertical_pitch_min_deg:
                return "Hold steady with your chin lowered"
            return "Lower your chin a bit more"
        return "Face the camera clearly"

    def _pose_verified_for_target(
        self,
        session: EnrollmentSessionRecord,
        track: TrackSnapshot,
        target_bucket: str
    ) -> bool:
        session.pose_target_bucket = target_bucket
        session.pose_bucket = track.pose_bucket
        session.pose_verified = False
        session.pose_yaw_deg = track.pose_yaw_deg
        session.pose_pitch_deg = track.pose_pitch_deg
        session.pose_roll_deg = track.pose_roll_deg
        session.pose_face_size = track.pose_face_size

        if not session.pose_enabled:
            session.pose_verified = True
            session.pose_reason = "Pose verification disabled"
            return True

        # If the active face backend couldn't extract landmarks for this face crop,
        # pose_bucket will be None or 'unknown'. Accept the sample without pose
        # guidance rather than blocking enrollment forever — the user still moves
        # through the bucket plan by count, just without verified orientation.
        if track.pose_bucket is None or track.pose_bucket == "unknown":
            session.pose_verified = True
            session.pose_reason = "Pose estimation unavailable; accepting without orientation guidance"
            return True

        if target_bucket == "left_34":
            verified = self._track_yaw_in_range(track, -30.0, -14.0)
        elif target_bucket == "right_34":
            verified = self._track_yaw_in_range(track, 14.0, 30.0)
        elif target_bucket == "left":
            verified = self._track_yaw_in_range(track, -58.0, -38.0)
        elif target_bucket == "right":
            verified = self._track_yaw_in_range(track, 38.0, 58.0)
        elif target_bucket == "vertical":
            verified = (
                track.pose_pitch_deg is not None
                and float(track.pose_pitch_deg) >= session.pose_vertical_pitch_min_deg
                and bool(track.pose_verified)
            )
        elif target_bucket == "down":
            verified = (
                track.pose_pitch_deg is not None
                and float(track.pose_pitch_deg) <= -session.pose_vertical_pitch_min_deg
                and bool(track.pose_verified)
            )
        else:
            verified = track.pose_bucket == target_bucket and bool(track.pose_verified)

        session.pose_verified = verified
        session.pose_reason = track.pose_reason if verified else self._pose_hint_for_target(target_bucket, track)
        return verified

    @staticmethod
    def _track_yaw_in_range(track: TrackSnapshot, low: float, high: float) -> bool:
        if track.pose_yaw_deg is None:
            return False
        return low <= float(track.pose_yaw_deg) <= high and bool(track.pose_verified)

    def _sample_quality_score(self, session: EnrollmentSessionRecord, track: TrackSnapshot) -> tuple[float, int]:
        face_size = 0
        if track.face_bbox is not None:
            x1, y1, x2, y2 = track.face_bbox
            face_size = max(0, min(x2 - x1, y2 - y1))

        size_score = min(1.0, face_size / max(float(session.min_face_size * 2), 1.0))
        conf_floor = session.min_det_score
        confidence_score = max(0.0, min(1.0, (track.face_confidence - conf_floor) / max(1e-6, 1.0 - conf_floor)))
        blur_floor = session.min_blur_score
        blur_score = max(0.0, min(1.0, (track.face_blur_score - blur_floor) / max(1.0, blur_floor * 2.0)))
        brightness_score = max(0.0, 1.0 - (abs(track.face_brightness_score - 135.0) / 135.0))
        total = (
            confidence_score * 0.3
            + blur_score * 0.25
            + size_score * 0.25
            + brightness_score * 0.2
        )
        return total, face_size

    def _build_curated_enrollment_samples(self, session: EnrollmentSessionRecord) -> tuple[list[EnrollmentSample], int]:
        if not session.accepted_samples:
            return [], 0

        selected_samples = sorted(session.accepted_samples, key=lambda sample: sample.quality_score, reverse=True)
        if len(selected_samples) > 1:
            centroid = l2_normalize(np.mean(np.stack([sample.embedding for sample in selected_samples]), axis=0))
            pruned_samples = [
                sample
                for sample in selected_samples
                if cosine_similarity(sample.embedding, centroid) >= ENROLLMENT_OUTLIER_SIMILARITY
            ]
            if len(pruned_samples) >= max(4, len(selected_samples) - 1):
                selected_samples = pruned_samples
        curated_samples = [_enrollment_sample_from_session_sample(sample, is_template=False) for sample in selected_samples]
        template_count = 0
        if len(curated_samples) > 1:
            centroid = l2_normalize(np.mean(np.stack([sample.embedding for sample in curated_samples]), axis=0))
            curated_samples.append(
                EnrollmentSample(
                    embedding=np.asarray(centroid, dtype=np.float32),
                    quality_score=float(np.mean([sample.quality_score or 0.0 for sample in curated_samples])),
                    usefulness=float(np.mean([sample.usefulness or sample.quality_score or 0.0 for sample in curated_samples])),
                    liveness_status="template",
                    liveness_score=None,
                    embedding_norm=None,
                    pose_bucket="template",
                    face_size=None,
                    frame_index=None,
                    timestamp_ms=None,
                    source_track_id=session.track_id,
                    bucket="template",
                    is_template=True,
                )
            )
            template_count = 1
        return curated_samples, template_count

    def _make_frame_bundle_writer(
        self,
        record: JobRecord,
        event_file,
        frame_log_file,
        pipeline: DoorwayPipeline | None = None,
        *,
        occupancy_records: list[JobRecord] | None = None,
    ):
        def writer(rendered_frame: np.ndarray, snapshots: list[TrackSnapshot], events: list[DoorEvent], frame_index: int, timestamp_ms: float) -> None:
            if events:
                for event in events:
                    event_file.write(json.dumps(asdict(event)) + "\n")
                event_file.flush()

            reconciled_entry_events = [
                event.to_dict()
                for event in (getattr(pipeline, "last_reconciled_entry_events", []) if pipeline is not None else [])
            ]
            shadow_confirmation = None if pipeline is None else getattr(
                pipeline, "last_entry_shadow_confirmation", None
            )
            entry_shadow_confirmation = None if shadow_confirmation is None else dict(shadow_confirmation)
            doorway = None if pipeline is None else getattr(pipeline, "doorway", None)
            passage_decisions = [] if doorway is None else getattr(doorway, "decisions", [])
            latest_passage_decision = asdict(passage_decisions[-1]) if passage_decisions else None
            passage_decision = (
                latest_passage_decision
                if latest_passage_decision is not None
                and int(latest_passage_decision.get("frame_index", -1)) == int(frame_index)
                else None
            )
            frame_shadow_confirmation = (
                entry_shadow_confirmation
                if entry_shadow_confirmation is not None
                and int(entry_shadow_confirmation.get("frame_index", -1)) == int(frame_index)
                else None
            )

            with self._lock:
                related_records = occupancy_records or [record]
                enrollment_store = None if pipeline is None else getattr(pipeline, "enrollment_store", None)
                if enrollment_store is not None and hasattr(enrollment_store, "labels"):
                    valid_identity_labels = set(enrollment_store.labels())
                    for related_record in related_records:
                        related_record.confirmed_inside_labels[:] = [
                            label
                            for label in related_record.confirmed_inside_labels
                            if label in valid_identity_labels
                        ]
                confirmed_labels: list[str] = []
                known_labels: set[str] = set()
                for related_record in related_records:
                    for label in related_record.confirmed_inside_labels:
                        if label not in known_labels:
                            known_labels.add(label)
                            confirmed_labels.append(label)
                for label in self._inside_identity_labels(pipeline, snapshots):
                    if label not in known_labels:
                        known_labels.add(label)
                        confirmed_labels.append(label)
                for reconciled_event in reconciled_entry_events:
                    if str(reconciled_event.get("status") or "").lower() != "confirmed":
                        continue
                    if str(reconciled_event.get("direction") or "entry").lower() != "entry":
                        continue
                    label = str(reconciled_event.get("label") or "").strip()
                    identity_key = str(reconciled_event.get("identity_key") or "").strip().lower()
                    normalized_label = label.lower()
                    if (
                        not label
                        or normalized_label.startswith("unknown")
                        or normalized_label.startswith("guest")
                        or identity_key.startswith("guest:")
                        or identity_key.startswith("unknown")
                    ):
                        continue
                    if label not in known_labels:
                        known_labels.add(label)
                        confirmed_labels.append(label)
                for related_record in related_records:
                    related_known_labels = set(related_record.confirmed_inside_labels)
                    related_record.confirmed_inside_labels.extend(
                        label for label in confirmed_labels if label not in related_known_labels
                    )
                confirmed_inside_labels = list(record.confirmed_inside_labels)

            if frame_log_file is not None:
                frame_log_file.write(
                    json.dumps(
                        self._frame_bundle_payload(
                            frame_index,
                            timestamp_ms,
                            snapshots,
                            [asdict(event) for event in events],
                            reconciled_entry_events,
                            passage_decision=passage_decision,
                            entry_shadow_confirmation=frame_shadow_confirmation,
                            confirmed_inside_labels=confirmed_inside_labels,
                        )
                    )
                    + "\n"
                )

            latest_stage_frame = np.asarray(rendered_frame)
            latest_stage_frame.setflags(write=False)
            with self._lock:
                record.latest_tracks = snapshots
                record.latest_reconciled_entry_events = reconciled_entry_events
                shadow_confirmation = None if pipeline is None else getattr(
                    pipeline, "last_entry_shadow_confirmation", None
                )
                record.latest_entry_shadow_confirmation = (
                    None if shadow_confirmation is None else dict(shadow_confirmation)
                )
                doorway = None if pipeline is None else getattr(pipeline, "doorway", None)
                passage_decisions = [] if doorway is None else getattr(doorway, "decisions", [])
                if passage_decisions:
                    record.latest_passage_decision = asdict(passage_decisions[-1])
                record.latest_stage_frame = latest_stage_frame
                record.latest_stage_frame_index = int(frame_index)
                record.latest_frame_bytes_dirty = True
                record.frame_count = frame_index + 1
                self._record_track_observations_locked(record, snapshots)
                self._advance_enrollment_sessions_locked(record, snapshots)
                # Keep pipeline cap-bypass set in sync with actively collecting sessions
                if pipeline is not None:
                    pipeline.active_enrollment_track_ids = {
                        tid for tid, session in record.enrollment_sessions.items()
                        if session.status == "collecting"
                    }

        return writer

    @staticmethod
    def _inside_identity_labels(
        pipeline: DoorwayPipeline | None,
        snapshots: list[TrackSnapshot],
    ) -> list[str]:
        """Return named identities visibly established on the inside stream.

        Cross-camera passage confirmation and current inside presence are
        different evidence. Occupancy should retain a known person once the
        inside camera itself has accepted their identity, even when ByteTrack
        later loses that person for a few frames.
        """
        config = None if pipeline is None else getattr(pipeline, "config", None)
        camera = None if config is None else getattr(config, "camera", None)
        if camera is None or getattr(camera, "camera_role", "") != "inside_cam":
            return []

        labels: list[str] = []
        seen: set[str] = set()
        for snapshot in snapshots:
            accepted_label = (
                getattr(snapshot, "decision_label", None)
                if getattr(snapshot, "decision_status", "") == "accepted"
                else None
            )
            label = str(
                accepted_label
                or (getattr(snapshot, "label", "") if getattr(snapshot, "is_known", False) else "")
                or ""
            ).strip()
            normalized = label.lower()
            if (
                not label
                or normalized.startswith("unknown")
                or normalized.startswith("guest")
                or label in seen
            ):
                continue
            seen.add(label)
            labels.append(label)
        return labels

    def _make_frame_writer(self, record: JobRecord):
        counter = {"value": 0}

        def writer(frame, frame_index: int, timestamp_ms: float) -> None:
            counter["value"] += 1
            if counter["value"] % 3 != 0:
                return

            with self._lock:
                latest_stage_frame = np.asarray(frame)
                latest_stage_frame.setflags(write=False)
                record.latest_stage_frame = latest_stage_frame
                record.latest_stage_frame_index = int(frame_index)
                record.latest_frame_bytes_dirty = True

        return writer

    def _update_tracks(self, record: JobRecord):
        def updater(tracks: list[TrackSnapshot]) -> None:
            with self._lock:
                record.latest_tracks = tracks
                self._record_track_observations_locked(record, tracks)
                self._advance_enrollment_sessions_locked(record, tracks)

        return updater

    def _record_track_observations_locked(self, record: JobRecord, tracks: list[TrackSnapshot]) -> None:
        for track in tracks:
            previous_hits = record.last_observed_face_hits.get(track.track_id, 0)
            current_hits = track.face_hits
            if current_hits <= previous_hits:
                continue

            record.last_observed_face_hits[track.track_id] = current_hits
            observations = record.track_observations.setdefault(track.track_id, [])

            observations.append(
                {
                    "frame_index": track.frame_index,
                    "timestamp_ms": round(track.timestamp_ms, 1),
                    "candidate_label": track.candidate_label,
                    "candidate_score": track.candidate_score,
                    "second_candidate_label": track.second_candidate_label,
                    "second_candidate_score": track.second_candidate_score,
                    "candidate_margin": track.candidate_margin,
                    "face_match_status": track.face_match_status,
                    "decision_status": track.decision_status,
                    "decision_label": track.decision_label,
                    "decision_score": track.decision_score,
                    "decision_reason": track.decision_reason,
                    "face_confidence": round(track.face_confidence, 4),
                    "face_blur_score": round(track.face_blur_score, 2),
                    "face_brightness_score": round(track.face_brightness_score, 1),
                    "face_rejection_reason": track.face_rejection_reason,
                    "face_quality_score": track.face_quality_score,
                    "face_quality_reasons": track.face_quality_reasons,
                    "pose_bucket": track.pose_bucket,
                    "pose_verified": track.pose_verified,
                    "pose_yaw_deg": track.pose_yaw_deg,
                    "pose_pitch_deg": track.pose_pitch_deg,
                    "pose_roll_deg": track.pose_roll_deg,
                    "pose_face_size": track.pose_face_size,
                    "pose_reason": track.pose_reason,
                    "emitted_label": track.label,
                    "is_known": track.is_known
                }
            )
            # Cap per-track observation list so a loitering person can't grow
            # RAM without bound during 24/7 operation.
            if len(observations) > _MAX_TRACK_OBSERVATIONS_PER_TRACK:
                del observations[: len(observations) - _MAX_TRACK_OBSERVATIONS_PER_TRACK]

    def _release_job_memory_locked(self, record: JobRecord) -> None:
        """Drop heavy per-frame fields from a completed job.

        Called immediately after analysis is built.  The analysis dict already
        contains the distilled per-track summary so the raw observation lists
        are no longer needed in RAM (they were already written to the events
        file on disk if applicable).
        """
        record.latest_stage_frame = None
        record.latest_frame_bytes = None
        record.track_observations.clear()
        record.last_observed_face_hits.clear()
        record.timing_samples.clear()
        record.latest_tracks = []

    def _prune_completed_jobs_locked(self) -> None:
        """Evict old completed / failed / stopped jobs from _jobs.

        Keeps at most _MAX_COMPLETED_JOBS_RETAINED finished jobs so the dict
        doesn't accumulate indefinitely across overnight pipeline restarts.
        Active (queued / running / stopping) jobs are never evicted.
        """
        terminal_statuses = {"completed", "stopped", "failed"}
        finished = [
            (job_id, record)
            for job_id, record in self._jobs.items()
            if record.status in terminal_statuses
        ]
        if len(finished) <= _MAX_COMPLETED_JOBS_RETAINED:
            return
        # Dictionaries preserve job creation order; UUID4 values do not encode
        # time and must never be used as a chronology surrogate.
        to_remove = finished[: len(finished) - _MAX_COMPLETED_JOBS_RETAINED]
        for job_id, _ in to_remove:
            self._jobs.pop(job_id, None)


    def _build_analysis_locked(self, record: JobRecord) -> dict:
        threshold = None
        hold_threshold = None
        match_margin = None
        face_config = record.config.get("face") if isinstance(record.config, dict) else None
        if isinstance(face_config, dict):
            threshold = face_config.get("match_threshold")
            hold_threshold = face_config.get("hold_threshold")
            match_margin = face_config.get("match_margin")

        final_track_map = {track.track_id: track for track in record.latest_tracks}
        track_summaries: list[dict] = []
        for track_id in sorted(set(record.track_observations) | set(final_track_map)):
            observations = record.track_observations.get(track_id, [])
            final_track = final_track_map.get(track_id)
            best_observation = None
            accepted_observation = None
            first_threshold_observation = None

            for observation in observations:
                score = observation.get("candidate_score")
                if score is not None and (best_observation is None or score > best_observation["candidate_score"]):
                    best_observation = observation
                if observation.get("face_match_status") == "accepted":
                    accepted_score = None if accepted_observation is None else accepted_observation.get("candidate_score")
                    if accepted_observation is None or (
                        score is not None and (accepted_score is None or score > accepted_score)
                    ):
                        accepted_observation = observation
                if (
                    threshold is not None
                    and observation.get("candidate_score") is not None
                    and observation["candidate_score"] >= threshold
                    and first_threshold_observation is None
                ):
                    first_threshold_observation = observation

            track_summaries.append(
                {
                    "track_id": track_id,
                    "final_label": final_track.label if final_track is not None else None,
                    "final_is_known": final_track.is_known if final_track is not None else False,
                    "decision_status": final_track.decision_status if final_track is not None else "unknown",
                    "decision_label": final_track.decision_label if final_track is not None else None,
                    "decision_score": final_track.decision_score if final_track is not None else None,
                    "decision_reason": final_track.decision_reason if final_track is not None else "No decision yet",
                    "usable_samples": final_track.face_hits if final_track is not None else len(observations),
                    "face_checks": final_track.face_checks if final_track is not None else None,
                    "best_candidate_label": None if best_observation is None else best_observation["candidate_label"],
                    "best_candidate_score": None if best_observation is None else best_observation["candidate_score"],
                    "second_candidate_label": None if best_observation is None else best_observation["second_candidate_label"],
                    "second_candidate_score": None if best_observation is None else best_observation["second_candidate_score"],
                    "candidate_margin": None if best_observation is None else best_observation["candidate_margin"],
                    "first_threshold_frame": None if first_threshold_observation is None else first_threshold_observation["frame_index"],
                    "first_threshold_timestamp_ms": None if first_threshold_observation is None else first_threshold_observation["timestamp_ms"],
                    "accepted_candidate_score": None if accepted_observation is None else accepted_observation["candidate_score"],
                    "observations": observations
                }
            )

        event_directions: list[str] = []
        if record.events_path is not None and record.events_path.exists():
            for event in self.read_events(record):
                direction = event.get("direction")
                if direction:
                    event_directions.append(direction)

        return {
            "threshold": threshold,
            "hold_threshold": hold_threshold,
            "match_margin": match_margin,
            "frame_count": record.frame_count,
            "tracks": track_summaries,
            "event_count": len(event_directions),
            "event_directions": event_directions
        }

    def _advance_enrollment_sessions_locked(self, record: JobRecord, tracks: list[TrackSnapshot]) -> None:
        track_map = {track.track_id: track for track in tracks}
        now = time.monotonic()
        for session in record.enrollment_sessions.values():
            if session.status in {"completed", "failed", "canceled"}:
                continue
            track = track_map.get(session.track_id)
            if track is None:
                if now - session.started_at_monotonic >= session.duration_seconds:
                    session.status = "failed"
                    session.instruction = "Restart enrollment"
                    session.latest_rejection_reason = "Track left the frame before enrollment completed"
                else:
                    session.instruction = "Return face to frame"
                    session.latest_rejection_reason = "Track not visible"
                session.updated_at_monotonic = now
                continue
            self._advance_enrollment_session_locked(session, track, now)

    def _advance_enrollment_session_locked(
        self,
        session: EnrollmentSessionRecord,
        track: TrackSnapshot,
        now: float
    ) -> None:
        if session.status in {"completed", "failed", "canceled"}:
            return

        if now - session.started_at_monotonic >= session.duration_seconds and session.accepted_count < session.target_samples:
            session.status = "failed"
            session.instruction = "Restart enrollment"
            session.latest_rejection_reason = "Timed out before collecting enough diverse face samples"
            session.updated_at_monotonic = now
            return

        current_bucket, _bucket_target, bucket_instruction = self._current_bucket(session.accepted_count)
        if session.pose_target_bucket != current_bucket:
            session.pose_target_bucket = current_bucket
            session.pose_streak_count = 0

        if track.embedding is None or track.embedding_backend is None:
            session.instruction = bucket_instruction
            session.latest_rejection_reason = "No usable face embedding yet"
            session.updated_at_monotonic = now
            return

        if track.embedding_backend != session.embedding_backend:
            session.status = "failed"
            session.instruction = "Restart enrollment"
            session.latest_rejection_reason = "Track backend changed during enrollment"
            session.updated_at_monotonic = now
            return

        if track.sample_state not in {"live", "recent"}:
            session.instruction = bucket_instruction
            session.latest_rejection_reason = "Waiting for a fresh face sample"
            session.updated_at_monotonic = now
            return

        if session.last_sample_at_monotonic is not None and now - session.last_sample_at_monotonic < ENROLLMENT_MIN_SAMPLE_GAP_SECONDS:
            session.instruction = "Hold steady for the next sample"
            session.latest_rejection_reason = "Sample arrived too soon after the previous one"
            session.updated_at_monotonic = now
            return

        if not self._pose_verified_for_target(session, track, current_bucket):
            session.pose_streak_count = 0
            session.instruction = self._pose_hint_for_target(current_bucket, track)
            session.latest_rejection_reason = session.pose_reason or "Pose not verified"
            session.updated_at_monotonic = now
            return

        session.pose_streak_count += 1
        if session.pose_streak_count < session.pose_stability_frames:
            remaining = session.pose_stability_frames - session.pose_streak_count
            session.instruction = "Hold steady for the next sample"
            session.latest_rejection_reason = f"Need {remaining} more stable {current_bucket} pose frame{'s' if remaining != 1 else ''}"
            session.updated_at_monotonic = now
            return

        max_similarity = max(
            (cosine_similarity(track.embedding, accepted_embedding) for accepted_embedding in session.accepted_embeddings),
            default=None
        )
        if max_similarity is not None and max_similarity >= ENROLLMENT_DUPLICATE_SIMILARITY:
            session.instruction = bucket_instruction
            session.latest_rejection_reason = "Need a different angle before saving another sample"
            session.updated_at_monotonic = now
            return

        if current_bucket != "frontal" and max_similarity is not None and max_similarity >= ENROLLMENT_BUCKET_DIVERSITY_SIMILARITY:
            session.instruction = bucket_instruction
            session.latest_rejection_reason = f"Need a clearer {current_bucket} angle before saving another sample"
            session.updated_at_monotonic = now
            return

        quality_score, face_size = self._sample_quality_score(session, track)
        diversity_score = 0.0 if max_similarity is None else max(0.0, 1.0 - max_similarity)
        session.accepted_samples.append(
            EnrollmentAcceptedSample(
                embedding=np.array(track.embedding, dtype=np.float32, copy=True),
                bucket=current_bucket,
                quality_score=quality_score,
                diversity_score=diversity_score,
                face_confidence=track.face_confidence,
                blur_score=track.face_blur_score,
                brightness_score=track.face_brightness_score,
                embedding_norm=track.embedding_norm,
                liveness_status=track.liveness_status,
                liveness_score=track.liveness_score,
                liveness_variance=track.liveness_variance,
                face_size=face_size,
                frame_index=track.frame_index,
                timestamp_ms=track.timestamp_ms,
            )
        )
        session.last_sample_at_monotonic = now
        session.updated_at_monotonic = now
        session.latest_rejection_reason = None

        if session.accepted_count >= session.target_samples:
            session.status = "completed"
            session.instruction = "Review and save enrollment"
            return

        session.pose_streak_count = 0
        session.instruction = self._movement_prompt(session.accepted_count)

    def _find_track_locked(self, record: JobRecord, track_id: int) -> TrackSnapshot | None:
        for track in record.latest_tracks:
            if track.track_id == track_id:
                return track
        return None

    def _movement_prompt(self, accepted_count: int) -> str:
        _bucket, _target, instruction = self._current_bucket(accepted_count)
        return instruction

    def _instruction_for_count(self, accepted_count: int) -> str:
        if accepted_count == 0:
            return "Look forward until the face sample turns live"
        return self._movement_prompt(accepted_count)

    def _serialize_enrollment_session(self, session: EnrollmentSessionRecord | None) -> dict | None:
        if session is None:
            return None
        elapsed = max(0.0, time.monotonic() - session.started_at_monotonic)
        time_remaining = max(0.0, session.duration_seconds - elapsed)
        return {
            "track_id": session.track_id,
            "label": session.label,
            "embedding_backend": session.embedding_backend,
            "status": session.status,
            "accepted_count": session.accepted_count,
            "target_count": session.target_samples,
            "quality_score": round(float(sum(sample.quality_score for sample in session.accepted_samples) / len(session.accepted_samples)), 3)
            if session.accepted_samples
            else None,
            "saved_embedding_count": session.saved_embedding_count,
            "template_embedding_count": session.template_embedding_count,
            "coverage": self._serialize_coverage(session),
            "latest_rejection_reason": session.latest_rejection_reason,
            "instruction": session.instruction,
            "pose_target_bucket": session.pose_target_bucket,
            "pose_bucket": session.pose_bucket,
            "pose_verified": session.pose_verified,
            "pose_yaw_deg": None if session.pose_yaw_deg is None else round(float(session.pose_yaw_deg), 2),
            "pose_pitch_deg": None if session.pose_pitch_deg is None else round(float(session.pose_pitch_deg), 2),
            "pose_roll_deg": None if session.pose_roll_deg is None else round(float(session.pose_roll_deg), 2),
            "pose_face_size": session.pose_face_size,
            "pose_reason": session.pose_reason,
            "pose_streak_count": session.pose_streak_count,
            "persisted": session.persisted,
            "time_remaining_seconds": round(time_remaining, 1)
        }
