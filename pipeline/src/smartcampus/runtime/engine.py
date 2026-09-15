from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from .cameras import CameraDevice, discover_linux_cameras, select_two_cameras
from ..continuity import ContinuityOwner, ContinuityStream, ContinuityUpdate
from .doorway import recording_doorway_relevant
from .inference_batch import (
    DEFERRED_ANTI_SPOOF_BATCH_SIZE,
    DEFERRED_RECOGNITION_BATCH_SIZE,
    PRODUCTION_BATCH_EXECUTION_CONTRACT,
    build_model_batch_contract,
    capture_model_batch_input_metadata,
    finalize_model_batch_input_manifest,
    pop_pending_anti_spoof_batch,
    pop_pending_recognition_batch,
    process_model_batch,
    sha256_file,
    validate_model_batch_contract,
)
from ..config import ProductionConfig, load_production_config
from .ipc_contracts import ControlRequest, status_document
from .control_ipc import ControlServer
from .enrollment import EdgeEnrollmentService
from .gpu_queue import LowPriorityGpuQueue
from .frame_signal import FrameSignalGate
from .attendance import AttendanceStore
from .runtime_metrics import MetricSet, RollingMetric, RollingRate
from .preview_publish import PreviewItem, PreviewPublisher, prepared_detector_content
from .recording_publish import RecordingPublishItem, RecordingPublisher
from .recognition import PreparedRecognition, RecognitionPipeline, RecognitionSnapshot
from .scheduler import FramePacket, LatestFrameScheduler
from ..cameras.adaptive_exposure import AdaptiveExposureController
from ..cameras.camera_reader_process import CameraReaderProcess
from ..config import AppConfig
from ..face.identity import EnrollmentRegistry
from ..face.pose_face_crop import pose_face_geometry
from ..jetson_performance import JetsonPerformanceLease
from ..pipeline_contract import (
    CANONICAL_FACE_PATH_MODE,
    CANONICAL_TOPDOWN_POSE_BACKEND,
    CANONICAL_TOPDOWN_POSE_MODEL_SOURCE,
    CANONICAL_YOLO_TASK,
)
from .preview_ipc import default_ipc_dir, remove_ipc_files, write_status
from ..system_resources import (
    jetson_clock_snapshot,
    jetson_power_snapshot,
    jetson_thermal_snapshot,
    system_memory_snapshot,
    system_uptime_seconds,
)

if TYPE_CHECKING:
    from ..passage.features import SceneFeatureStream
    from ..passage.logic import PassageReconciler
    from ..passage.v30_runtime import V30PassageRuntime
    from ..person.body_reid import BodyReidQueue


logger = logging.getLogger(__name__)
SLOT_IDS = ("A", "B")
STATUS_INTERVAL_SECONDS = 0.5
HEALTH_LOG_INTERVAL_SECONDS = 10.0
RECORDING_SOURCE_FPS = 30.0
RECORDING_MAX_WIDTH = 960
RECORDING_MAX_HEIGHT = 540


def _assert_live_optional_perception_disabled(
    *,
    passage_enabled: bool,
    body_reid_enabled: bool,
) -> None:
    """Keep retired/unqualified optional perception out of the live engine."""

    if passage_enabled:
        raise RuntimeError(
            "production passage is retired and no successor is qualified; "
            "passage.enabled must remain false"
        )
    if body_reid_enabled:
        raise RuntimeError(
            "learned Body ReID is not qualified for current production; "
            "body_reid.enabled must remain false"
        )


@dataclass(slots=True)
class StreamRuntime:
    device: CameraDevice
    profile: Any
    capture: "CaptureWorker"
    recognition: RecognitionPipeline
    recognition_face_embedder: Any
    exposure: AdaptiveExposureController
    signal_gate: FrameSignalGate | None = None
    processed_rate: RollingRate = field(default_factory=RollingRate)
    latest_snapshots: list[RecognitionSnapshot] = field(default_factory=list)
    latest_frame_index: int = -1
    latest_captured_at: float = 0.0
    latest_frame_size: tuple[int, int] | None = None
    latest_auxiliary_detections: list[dict[str, Any]] = field(default_factory=list)
    exposure_capture_state: tuple[int, int] | None = None
    stage_metrics: MetricSet = field(
        default_factory=lambda: MetricSet(
            (
                "tracking_ms",
                "scrfd_ms",
                "face_candidate_ms",
                "pose_face_ms",
                "scrfd_fallback_ms",
                "pose_candidates",
                "scrfd_fallbacks",
                "scrfd_fallback_recovered",
                "quality_ms",
                "anti_spoof_prepare_ms",
                "anti_spoof_ms",
                "anti_spoof_live_score",
                "anti_spoof_spoof_score",
                "adaface_ms",
                "matching_ms",
                "exposure_ms",
            )
        )
    )


def _refresh_pose_metering_faces(
    stream: StreamRuntime,
    frame: Any,
    snapshots: list[RecognitionSnapshot],
) -> list[RecognitionSnapshot]:
    """Give Camera A a current pose-derived face ROI for exposure only."""
    if str(getattr(stream.profile, "role", "")).strip().lower() != "inside_cam":
        return snapshots
    embedder = stream.recognition_face_embedder
    calibration = getattr(embedder, "calibration", None)
    face_config = getattr(embedder, "face_config", None)
    if calibration is None or face_config is None:
        return snapshots
    for_stream = getattr(calibration, "for_stream", None)
    if callable(for_stream):
        calibration = for_stream(getattr(embedder, "stream_index", None))

    refreshed: list[RecognitionSnapshot] = []
    for snapshot in snapshots:
        if (
            snapshot.pose_keypoints is None
            or str(snapshot.pose_direction or "").upper() == "AWAY"
        ):
            refreshed.append(snapshot)
            continue
        geometry, _rejection = pose_face_geometry(
            snapshot,
            frame.shape,
            face_config,
            calibration,
        )
        if geometry is None:
            refreshed.append(snapshot)
            continue
        refreshed.append(
            replace(
                snapshot,
                metering_face_bbox=tuple(int(value) for value in geometry.bbox),
            )
        )
    return refreshed


def _sync_exposure_if_capture_changed(stream: StreamRuntime) -> bool:
    capture_state = (
        stream.capture.restart_count,
        stream.capture.reconnect_count,
    )
    if capture_state == stream.exposure_capture_state:
        return False
    stream.exposure.sync_from_device()
    stream.exposure_capture_state = capture_state
    return True


class CaptureWorker:
    """Restartable parent-side owner for one isolated camera process."""

    def __init__(
        self,
        slot_id: str,
        device: CameraDevice,
        config_payload: dict[str, Any],
        scheduler: LatestFrameScheduler,
        stop_event: threading.Event,
        stale_seconds: float,
        detector_max_side: int | None = None,
    ) -> None:
        self.slot_id = slot_id
        self.device = device
        self.config_payload = config_payload
        self.scheduler = scheduler
        self.stop_event = stop_event
        self.stale_seconds = stale_seconds
        self.detector_max_side = detector_max_side
        self.ready = threading.Event()
        self._reader: CameraReaderProcess | None = None
        self._reader_lock = threading.Lock()
        self._restart_lock = threading.Lock()
        self._restart_requested = threading.Event()
        self._state_lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._run,
            name=f"capture-{slot_id}",
            daemon=True,
        )
        self.capture_rate = RollingRate()
        self.parent_copy_ms = RollingMetric()
        self.capture_stage_metrics = MetricSet(
            ("read_ms", "normalize_ms", "shared_publish_ms", "detector_prepare_ms")
        )
        self.restart_count = 0
        self.reconnect_count = 0
        self._ready_generation = 0
        self._next_frame_index = 0
        self.last_error: str | None = None
        self.capture_info: dict[str, Any] = {}
        self.child_metrics: dict[str, Any] = {}

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        with self._reader_lock:
            reader = self._reader
        if reader is not None:
            reader.stop()
        if self._thread.ident is not None:
            self._thread.join(timeout=6.0)

    def controls(self) -> list[dict[str, Any]]:
        return self._require_reader().camera_controls()

    def read_control(self, name: str) -> int | float:
        return self._require_reader().read_control(name)

    def write_control(
        self,
        name: str,
        value: int | float | bool,
        *,
        trusted: bool = False,
    ) -> int | float:
        return self._require_reader().write_control(name, value, trusted=trusted)

    def restart(self, *, timeout: float = 15.0) -> None:
        """Reopen this camera without restarting the engine or its peer."""

        with self._restart_lock:
            previous = self._require_reader()
            with self._state_lock:
                previous_generation = self._ready_generation
            self._restart_requested.set()
            self.scheduler.set_slot_state(self.slot_id, "down")
            with self._state_lock:
                self.restart_count += 1
            previous.stop()
            deadline = time.monotonic() + max(1.0, float(timeout))
            while time.monotonic() < deadline and not self.stop_event.is_set():
                with self._reader_lock:
                    current = self._reader
                with self._state_lock:
                    ready = self._ready_generation > previous_generation
                if (
                    ready
                    and current is not None
                    and current is not previous
                    and current.is_alive()
                ):
                    return
                time.sleep(0.05)
        raise TimeoutError(f"Camera {self.slot_id} did not recover after restart")

    def _allocate_frame_index(self) -> int:
        frame_index = self._next_frame_index
        self._next_frame_index += 1
        return frame_index

    def _require_reader(self) -> CameraReaderProcess:
        with self._reader_lock:
            reader = self._reader
        if reader is None or not reader.is_alive():
            raise RuntimeError(f"Camera {self.slot_id} is not connected")
        return reader

    def _run(self) -> None:
        from ..person.ultralytics_tracker import prepare_detector_frame

        backoff = 0.25
        while not self.stop_event.is_set():
            reader = CameraReaderProcess(
                self.device.index,
                self.config_payload,
                startup_timeout=60.0,
            )
            with self._reader_lock:
                self._reader = reader
            try:
                capture_info = reader.start()
                with self._state_lock:
                    self.capture_info = capture_info
                    self.last_error = None
                    self._ready_generation += 1
                self.ready.set()
                backoff = 0.25
                sequence = -1
                previous_captured_at: float | None = None
                last_frame_received_at = time.monotonic()
                while not self.stop_event.is_set() and reader.is_alive():
                    lease, sequence, captured_at = reader.wait_frame_lease(
                        sequence,
                        timeout=0.25,
                    )
                    if lease is None:
                        if time.monotonic() - last_frame_received_at >= self.stale_seconds:
                            self.scheduler.set_slot_state(self.slot_id, "down")
                        self._merge_child_metrics(reader)
                        error = reader.check_error()
                        if error:
                            raise RuntimeError(error)
                        continue
                    frame = lease.frame
                    detector_prepare_started = time.perf_counter()
                    detector_frame = prepare_detector_frame(frame, self.detector_max_side)
                    self.capture_stage_metrics.add(
                        "detector_prepare_ms",
                        (time.perf_counter() - detector_prepare_started) * 1000.0,
                    )
                    copied_at = time.monotonic()
                    last_frame_received_at = copied_at
                    self.scheduler.set_slot_state(self.slot_id, "healthy")
                    self.parent_copy_ms.add(reader.last_copy_ms)
                    self.capture_rate.mark(now=copied_at)
                    observed_period = (
                        None
                        if previous_captured_at is None
                        else max(0.0, captured_at - previous_captured_at)
                    )
                    previous_captured_at = captured_at
                    frame_index = self._allocate_frame_index()
                    try:
                        self.scheduler.publish(
                            FramePacket(
                                slot_id=self.slot_id,
                                # Child-local sequences restart at zero after a
                                # capture-process recovery. Keep the engine-facing
                                # index monotonic so scheduler and recognition
                                # cadence cannot mistake recovered frames for old
                                # ones.
                                frame_index=frame_index,
                                captured_at=captured_at,
                                published_at=copied_at,
                                observed_period=observed_period,
                                frame=frame,
                                detector_frame=detector_frame,
                                lease=lease,
                            )
                        )
                    except Exception:
                        lease.release()
                        raise
                    self._merge_child_metrics(reader)
                if not self.stop_event.is_set():
                    if self._restart_requested.is_set():
                        self._restart_requested.clear()
                        continue
                    error = reader.check_error()
                    raise RuntimeError(error or "Camera process exited")
            except Exception as exc:
                self.scheduler.set_slot_state(self.slot_id, "down")
                with self._state_lock:
                    self.last_error = f"{type(exc).__name__}: {exc}"
                if not self.stop_event.is_set():
                    with self._state_lock:
                        self.restart_count += 1
                    logger.warning(
                        "Camera %s failed; retrying in %.2fs: %s",
                        self.slot_id,
                        backoff,
                        f"{type(exc).__name__}: {exc}",
                    )
                    self.stop_event.wait(backoff)
                    backoff = min(5.0, backoff * 2.0)
            finally:
                reader.stop()
                with self._reader_lock:
                    if self._reader is reader:
                        self._reader = None

    def _merge_child_metrics(self, reader: CameraReaderProcess) -> None:
        for payload in reader.drain_metrics():
            payload = dict(payload)
            reconnects = int(payload.get("camera_reconnects") or 0)
            timings = payload.pop("capture_timings", {}) or {}
            with self._state_lock:
                self.reconnect_count += reconnects
                self.child_metrics.update(payload)
            for name in ("read_ms", "normalize_ms", "shared_publish_ms"):
                for value in timings.get(name) or ():
                    self.capture_stage_metrics.add(name, float(value))

    def snapshot(
        self,
        *,
        now: float,
        include_percentiles: bool = True,
        metric_snapshot: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        latest = self.scheduler.latest(self.slot_id)
        with self._state_lock:
            state = {
                "reader_restarts": self.restart_count,
                "camera_reconnects": self.reconnect_count,
                "last_error": self.last_error,
                "capture_info": dict(self.capture_info),
                **self.child_metrics,
            }
        return {
            "capture": self.capture_rate.snapshot(now=now),
            "parent_copy_ms": (
                self.parent_copy_ms.snapshot(
                    now=now,
                    include_percentiles=include_percentiles,
                )
                if metric_snapshot is None
                else metric_snapshot["parent_copy_ms"]
            ),
            "capture_stages": (
                self.capture_stage_metrics.snapshot(
                    now=now,
                    include_percentiles=include_percentiles,
                )
                if metric_snapshot is None
                else metric_snapshot["capture_stages"]
            ),
            "latest_frame_age_ms": (
                None
                if latest is None
                else round(max(0.0, now - latest.captured_at) * 1000.0, 3)
            ),
            "replacements": self.scheduler.replaced_frames[self.slot_id],
            "scheduler_state": self.scheduler.slot_states()[self.slot_id],
            **state,
        }


class ProductionEngine:
    """Small production orchestrator: capture, one GPU owner, identity, and IPC."""

    def __init__(
        self,
        *,
        config_path: Path,
        registry_path: Path,
        ipc_dir: Path | None = None,
    ) -> None:
        self.config_path = Path(config_path)
        self.registry_path = Path(registry_path)
        self.ipc_dir = default_ipc_dir() if ipc_dir is None else Path(ipc_dir)
        self.effective_config_sha256: str | None = None
        self.started_at = time.monotonic()
        self.run_id = uuid4().hex
        self.stop_event = threading.Event()
        self.performance = JetsonPerformanceLease()
        self.config: AppConfig | None = None
        self.production_config: ProductionConfig | None = None
        self.raw_config: dict[str, Any] = {}
        self.registry: EnrollmentRegistry | None = None
        self.enrollment_store = None
        self.face_embedder = None
        self.anti_spoof = None
        self.tracker = None
        self.scheduler: LatestFrameScheduler | None = None
        self.streams: dict[str, StreamRuntime] = {}
        self._next_anti_spoof_stream_index = 0
        self._next_recognition_stream_index = 0
        self._anti_spoof_status_counts: dict[str, int] = {
            "live": 0,
            "suspicious": 0,
            "spoof": 0,
            "ambiguous": 0,
            "unavailable": 0,
        }
        self.preview: PreviewPublisher | None = None
        self.recording_preview: RecordingPublisher | None = None
        self.control: ControlServer | None = None
        self.global_metrics = MetricSet(
            (
                "yolo_ms",
                "yolo_call_ms",
                "yolo_preprocess_ms",
                "yolo_inference_ms",
                "yolo_postprocess_ms",
                "pose_decode_ms",
                "pose_preprocess_ms",
                "pose_inference_ms",
                "pose_postprocess_ms",
                "pose_fresh_count",
                "pose_cached_count",
                "tracking_ms",
                "recognition_prepare_ms",
                "inline_adaface_ms",
                "recognition_resolve_ms",
                "continuity_ms",
                "body_reid_prepare_ms",
                "body_reid_ms",
                "body_reid_batch_size",
                "passage_feature_ms",
                "anti_spoof_ms",
                "anti_spoof_batch_size",
                "deferred_adaface_ms",
                "deferred_matching_ms",
                "detection_count",
                "tracker_active_count",
                "tracker_lost_count",
                "batch_cycle_ms",
                "batch_total_ms",
                "batch_wait_ms",
                "batch_manifest_ms",
                "batch_model_ms",
                "batch_model_residual_ms",
                "batch_exposure_ms",
                "batch_preview_submit_ms",
                "batch_recording_hotpath_ms",
                "batch_other_ms",
                "preview_ms",
                "recording_prepare_ms",
                "recording_publish_ms",
                "batch_size",
                "enrollment_ms",
                "enrollment_scrfd_ms",
                "enrollment_adaface_ms",
                "passage_ms",
                "passage_personvit_ms",
                "passage_personvit_batch_size",
                "status_ms",
            )
        )
        self.batch_count = 0
        self.paired_batch_count = 0
        self.batch_rate = RollingRate()
        self.last_error: str | None = None
        self._registry_lock = threading.RLock()
        self.gpu_queue = LowPriorityGpuQueue()
        self._status_condition = threading.Condition()
        self._status_pending: tuple[str, str | None] | None = None
        self._status_stop = False
        self._status_started = False
        self._status_snapshot_count = 0
        self._status_metric_cache: dict[str, Any] | None = None
        self._status_thread = threading.Thread(
            target=self._run_status_publisher,
            name="status-publisher",
            daemon=True,
        )
        self.enrollment: EdgeEnrollmentService | None = None
        self.passage: PassageReconciler | None = None
        self.passage_v30: V30PassageRuntime | None = None
        self.body_reid_model: Any | None = None
        self.body_reid_queue: BodyReidQueue | None = None
        self.continuity: ContinuityOwner | None = None
        self.latest_continuity = ContinuityUpdate(sources=(), tracks=())
        self.passage_feature_stream: SceneFeatureStream | None = None
        self.latest_passage_features: tuple[float, ...] = ()
        self.attendance: AttendanceStore | None = None
        self._inflight_packets: list[FramePacket] = []
        self.model_batch_contract: dict[str, object] = {}
        self._last_model_batch_input_metadata: dict[str, object] | None = None

    def request_stop(self, *_args: Any) -> None:
        self.stop_event.set()
        if self.scheduler is not None:
            self.scheduler.close()

    def run(self) -> None:
        self._publish_status("starting")
        self._start_status_publisher()
        try:
            self.performance.acquire()
            self._initialize()
            self._run_inference()
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            self._request_status("failed", error=self.last_error)
            raise
        finally:
            self._shutdown()

    def _initialize(self) -> None:
        if not self.config_path.is_file():
            raise FileNotFoundError(f"SmartCampus config does not exist: {self.config_path}")
        self.production_config = load_production_config(self.config_path)
        self.raw_config = deepcopy(self.production_config.raw)
        self.config = self.production_config.app
        self.effective_config_sha256 = sha256_file(self.config_path)
        if self.config.model.face_backend != "adaface":
            raise ValueError("The production engine requires the AdaFace/SCRFD backend")
        passage_policy = self.production_config.passage
        body_reid_policy = self.production_config.body_reid
        _assert_live_optional_perception_disabled(
            passage_enabled=bool(passage_policy.enabled),
            body_reid_enabled=bool(body_reid_policy.enabled),
        )
        if body_reid_policy.enabled or passage_policy.enabled:
            self.continuity = ContinuityOwner(
                run_id=self.run_id,
                recent_pose_halo_ms=self.production_config.engine.recent_pose_halo_ms,
            )
        if passage_policy.enabled:
            from ..passage.features import SceneFeatureStream
            from ..passage.logic import HandoffZone
            from ..passage.v30_runtime import V30PassageRuntime

            self.passage_feature_stream = SceneFeatureStream()
            zones = {
                role: HandoffZone(*values)
                for role, values in passage_policy.handoff_zones.items()
            }
            self.passage_v30 = V30PassageRuntime(
                zones=zones,
                shadow_only=passage_policy.shadow_only,
                run_id=self.run_id,
            )
            self.passage = self.passage_v30.reconciler
        try:
            self.attendance = AttendanceStore(run_id=self.run_id)
        except Exception:
            # Attendance is an application journal, not a prerequisite for
            # camera inference. A broken/unwritable history path must not take
            # the classroom engine offline, and it must not depend on passage.
            logger.exception("Could not initialize attendance history")
            self.attendance = None
        devices = discover_linux_cameras(self.config.camera)
        selected = select_two_cameras(devices)
        nominal_fps = {
            slot_id: float(
                self.config.camera.resolved_for_device(device.name).active_profile(device.name).fps
                or 30.0
            )
            for slot_id, device in selected.items()
        }
        recognition_policy = self.production_config.recognition
        self.model_batch_contract = build_model_batch_contract(
            adapter_name="live-engine",
            stream_order=SLOT_IDS,
            stream_indices=range(len(SLOT_IDS)),
            frame_rates=[nominal_fps[slot_id] for slot_id in SLOT_IDS],
            face_path_mode=recognition_policy.face_path_mode,
            config_sha256=str(self.effective_config_sha256),
            adapter_source_sha256=sha256_file(Path(__file__)),
            shared_module_sha256=sha256_file(Path(__file__).with_name("inference_batch.py")),
            warmup_policy="model wrappers warm during engine initialization; no replay warmup",
            reset_policy="one tracker/recognition state per engine lifetime; enrollment revision resets matcher state",
            synchronization_policy=(
                "LatestFrameScheduler dispatches a bounded A+B observation batch; "
                "production pose faces are deferred and AdaFace B2 drains only when "
                "no fresh A+B pair is ready"
            ),
        )
        validate_model_batch_contract(
            self.model_batch_contract,
            expected_adapter="live-engine",
            expected_stream_order=SLOT_IDS,
        )
        self.scheduler = LatestFrameScheduler(
            SLOT_IDS,
            nominal_fps,
            pair_rate_fraction=self.production_config.engine.pair_rate_fraction,
        )
        remove_ipc_files(ipc_dir=self.ipc_dir)

        # Import native model wrappers only in the engine process. Live and
        # canonical replay use the same factory so model wiring cannot drift.
        from .backends import create_face_embedder, create_person_tracker
        from ..face.pose_face_crop import PoseFaceCalibration, PoseKeypointFaceEmbedder

        inside_stream_indices = {
            SLOT_IDS.index(slot_id)
            for slot_id, device in selected.items()
            if _passage_camera_role(device.role) == "inside"
        }
        self.tracker = create_person_tracker(
            self.config,
            frame_rates=[nominal_fps["A"], nominal_fps["B"]],
            inside_stream_indices=inside_stream_indices,
        )
        self.face_embedder = create_face_embedder(self.config)
        if body_reid_policy.enabled:
            from ..person.body_reid import BodyReidQueue
            from ..person.personvit_tensorrt import TensorRTPersonViT

            assert body_reid_policy.model_path is not None
            assert body_reid_policy.engine_path is not None
            self.body_reid_model = TensorRTPersonViT(
                body_reid_policy.engine_path,
                body_reid_policy.model_path,
            )
            # While frozen V32 is still the live passage implementation it owns
            # the sparse PersonViT schedule and publishes those exact embeddings
            # into the shared continuity owner. Running the generic slack queue
            # at the same time would execute PersonViT twice for the same camera
            # observations. Keep only one model owner during this migration.
            if not passage_policy.enabled:
                self.body_reid_queue = BodyReidQueue(
                    refresh_ms=body_reid_policy.refresh_ms,
                    max_request_age_ms=body_reid_policy.max_request_age_ms,
                    max_pending=body_reid_policy.max_pending,
                )
        anti_spoof_policy = self.production_config.anti_spoof
        if anti_spoof_policy.enabled:
            from ..face.anti_spoof import MiniFasRunner

            assert anti_spoof_policy.model_path is not None
            self.anti_spoof = MiniFasRunner(
                anti_spoof_policy.model_path,
                runtime=anti_spoof_policy.runtime,
                engine_path=anti_spoof_policy.engine_path,
            )
        self.registry = EnrollmentRegistry.load(self.registry_path)
        self.enrollment_store = self.registry.get_store(self.face_embedder.backend_id)
        self.enrollment = EdgeEnrollmentService.from_env(
            config_path=self.config_path,
            config=self.config,
            registry_path=self.registry_path,
            registry=self.registry,
            registry_lock=self._registry_lock,
            face_embedder=self.face_embedder,
            gpu_queue=self.gpu_queue,
            retry_seconds=self.production_config.enrollment.retry_seconds,
            memory_warning_mib=self.production_config.resources.memory_warning_mib,
            memory_critical_mib=self.production_config.resources.memory_critical_mib,
        )

        calibration_kwargs = dict(
            min_keypoint_confidence=recognition_policy.pose_min_keypoint_confidence,
            min_eye_span_ratio=recognition_policy.pose_min_eye_span_ratio,
            max_nose_offset_ratio=recognition_policy.pose_max_nose_offset_ratio,
            max_calibration_disagreement_ratio=(
                recognition_policy.pose_max_calibration_disagreement_ratio
            ),
        )
        pose_calibration = (
            PoseFaceCalibration.from_json(
                recognition_policy.pose_calibration_path,
                **calibration_kwargs,
            )
            if recognition_policy.pose_calibration_path is not None
            else PoseFaceCalibration(**calibration_kwargs)
        )
        for slot_id, device in selected.items():
            profile = self.config.camera.resolved_for_device(device.name).active_profile(device.name)
            capture = CaptureWorker(
                slot_id,
                device,
                self._camera_config_payload(device),
                self.scheduler,
                self.stop_event,
                self.production_config.engine.camera_stale_seconds,
                self.config.model.detector_max_side,
            )
            recognition_face_embedder = PoseKeypointFaceEmbedder(
                self.face_embedder,
                mode="pose",
                calibration=pose_calibration,
                stream_index=SLOT_IDS.index(slot_id),
            )
            recognition = RecognitionPipeline(
                self.config,
                self.enrollment_store,
                recognition_face_embedder,
                anti_spoof_policy=self.production_config.anti_spoof,
            )
            exposure = AdaptiveExposureController(
                device.index,
                profile,
                setter=lambda _index, name, value, worker=capture: worker.write_control(
                    name,
                    value,
                    trusted=True,
                ),
                getter=lambda _index, name, worker=capture: worker.read_control(name),
                exposure_bounds=(
                    int(profile.adaptive_exposure.min_exposure),
                    int(profile.adaptive_exposure.max_exposure),
                ),
            )
            self.streams[slot_id] = StreamRuntime(
                device=device,
                profile=profile,
                capture=capture,
                recognition=recognition,
                recognition_face_embedder=recognition_face_embedder,
                exposure=exposure,
                signal_gate=(
                    FrameSignalGate(
                        reject_below=self.production_config.engine.inside_detector_reject_luma,
                        resume_above=self.production_config.engine.inside_detector_resume_luma,
                        reject_contrast_below=(
                            self.production_config.engine.inside_detector_reject_contrast
                        ),
                        resume_contrast_above=(
                            self.production_config.engine.inside_detector_resume_contrast
                        ),
                        consecutive_frames=self.production_config.engine.inside_detector_signal_frames,
                    )
                    if str(profile.role).strip().lower() == "inside_cam"
                    else None
                ),
            )

        self.preview = PreviewPublisher(
            SLOT_IDS,
            ipc_dir=self.ipc_dir,
            max_width=self.production_config.preview.max_width,
            max_height=self.production_config.preview.max_height,
            bbox_smoothing_beta=self.production_config.preview.bbox_smoothing_beta,
            timing_callback=lambda value: self.global_metrics.add("preview_ms", value),
        )
        self.preview.start()
        self.recording_preview = RecordingPublisher(
            SLOT_IDS,
            ipc_dir=self.ipc_dir,
            max_width=RECORDING_MAX_WIDTH,
            max_height=RECORDING_MAX_HEIGHT,
            timing_callback=lambda value: self.global_metrics.add("recording_publish_ms", value),
            prepare_timing_callback=lambda value: self.global_metrics.add("recording_prepare_ms", value),
        )
        self.recording_preview.start()
        self.control = ControlServer(
            self.ipc_dir / "control.sock",
            handler=self._dispatch_control,
        )
        self.control.start()
        for stream in self.streams.values():
            stream.capture.start()
        # UVC controls persist on the device across restarts. Once each reader
        # is delivering frames, adopt its actual gain/shutter into the
        # exposure controller instead of trusting configured startup values.
        for stream in self.streams.values():
            if stream.capture.ready.wait(timeout=15.0):
                _sync_exposure_if_capture_changed(stream)
            else:
                logger.warning(
                    "Camera %s did not become ready in time to sync persisted "
                    "exposure controls; the controller keeps configured values",
                    stream.capture.slot_id,
                )
        if self.enrollment is not None:
            self.enrollment.start()
        self._request_status("starting")

    def _start_status_publisher(self) -> None:
        with self._status_condition:
            if self._status_started:
                return
            self._status_started = True
            self._status_thread.start()

    def _request_status(self, state: str, *, error: str | None = None) -> None:
        with self._status_condition:
            if not self._status_started or self._status_stop:
                self._publish_status(state, error=error)
                return
            # Status is telemetry, not a work queue. Keep only the newest
            # requested snapshot so a slow JSON/status read cannot backlog the
            # inference loop or make shutdown wait through stale updates.
            self._status_pending = (str(state), error)
            self._status_condition.notify()

    def _run_status_publisher(self) -> None:
        while True:
            with self._status_condition:
                self._status_condition.wait_for(
                    lambda: self._status_stop or self._status_pending is not None,
                )
                pending = self._status_pending
                self._status_pending = None
                should_stop = self._status_stop and pending is None
            if pending is not None:
                state, error = pending
                started = time.perf_counter()
                try:
                    self._publish_status(state, error=error)
                except Exception:
                    logger.exception("Status publication failed")
                finally:
                    self.global_metrics.add(
                        "status_ms",
                        (time.perf_counter() - started) * 1000.0,
                    )
            if should_stop:
                return

    def _stop_status_publisher(self) -> None:
        with self._status_condition:
            if not self._status_started:
                return
            self._status_stop = True
            self._status_condition.notify()
        self._status_thread.join(timeout=5.0)

    def _camera_config_payload(self, device: CameraDevice) -> dict[str, Any]:
        payload = deepcopy(self.raw_config)
        camera = payload.setdefault("camera", {})
        camera["profile_id"] = device.profile_id
        camera["camera_name"] = device.name
        return payload

    def _run_inference(self) -> None:
        assert self.scheduler is not None
        assert self.tracker is not None
        assert self.face_embedder is not None
        last_status_at = 0.0
        last_health_log_at = 0.0
        while not self.stop_event.is_set():
            packets, waited = self.scheduler.next_batch(stop_event=self.stop_event)
            if not packets:
                if not self.scheduler.has_ready_batch():
                    self._service_one_slack_unit()
                now = time.monotonic()
                if now - last_status_at >= STATUS_INTERVAL_SECONDS:
                    self._publish_status_timed("starting")
                    last_status_at = now
                continue
            self._inflight_packets = packets
            batch_started = time.perf_counter()
            stream_indices = [SLOT_IDS.index(packet.slot_id) for packet in packets]
            inference_enabled = [
                True if self.streams[packet.slot_id].signal_gate is None
                else self.streams[packet.slot_id].signal_gate.observe(packet.frame)
                for packet in packets
            ]
            # Capture current batch facts without retaining frames. The status
            # thread adds the diagnostic digest so JSON and SHA-256 work never
            # competes with fresh camera inference.
            manifest_started = time.perf_counter()
            self._last_model_batch_input_metadata = capture_model_batch_input_metadata(
                frames=[packet.frame for packet in packets],
                stream_indices=stream_indices,
                stream_order=[packet.slot_id for packet in packets],
                frame_indices=[packet.frame_index for packet in packets],
                timestamps_ms=[packet.captured_at * 1000.0 for packet in packets],
                frame_rates=[self.scheduler.nominal_fps[packet.slot_id] for packet in packets],
            )
            manifest_ms = (time.perf_counter() - manifest_started) * 1000.0
            model_started = time.perf_counter()
            processed = process_model_batch(
                self.tracker,
                [packet.frame for packet in packets],
                stream_indices,
                [self.streams[packet.slot_id].recognition for packet in packets],
                self.face_embedder,
                [packet.frame_index for packet in packets],
                [packet.captured_at * 1000.0 for packet in packets],
                detector_frames=[
                    packet.detector_frame if packet.detector_frame is not None else packet.frame
                    for packet in packets
                ],
                inference_enabled=inference_enabled,
            )
            model_ms = (time.perf_counter() - model_started) * 1000.0
            continuity_ms = 0.0
            passage_feature_ms = 0.0
            if self.continuity is not None:
                continuity_started = time.perf_counter()
                continuity_streams: list[ContinuityStream] = []
                for packet, tracked_result, enabled in zip(
                    packets,
                    processed.tracked,
                    inference_enabled,
                    strict=True,
                ):
                    if not enabled:
                        continue
                    role = _passage_camera_role(self.streams[packet.slot_id].device.role)
                    if role is None:
                        continue
                    continuity_streams.append(
                        ContinuityStream(
                            slot_id=packet.slot_id,
                            camera_role=role,
                            frame_index=packet.frame_index,
                            timestamp_ms=packet.captured_at * 1_000.0,
                            frame_size=(packet.frame.shape[1], packet.frame.shape[0]),
                            tracks=tuple(tracked_result.person_tracks),
                        )
                    )
                self.latest_continuity = self.continuity.observe(continuity_streams)
                continuity_ms = (time.perf_counter() - continuity_started) * 1000.0
                self.global_metrics.add("continuity_ms", continuity_ms)
                if self.body_reid_queue is not None and self.body_reid_model is not None:
                    reid_prepare_started = time.perf_counter()
                    self.body_reid_queue.observe(
                        self.latest_continuity,
                        frames_by_slot={
                            packet.slot_id: packet.frame
                            for packet, enabled in zip(packets, inference_enabled, strict=True)
                            if enabled
                        },
                        cropper=self.body_reid_model.crop,
                        max_new_requests=self.production_config.body_reid.max_batch_size,
                    )
                    self.global_metrics.add(
                        "body_reid_prepare_ms",
                        (time.perf_counter() - reid_prepare_started) * 1000.0,
                    )
                if self.passage_feature_stream is not None:
                    from ..passage.features import scene_frame_from_continuity

                    passage_feature_started = time.perf_counter()
                    sample = self.passage_feature_stream.observe(
                        scene_frame_from_continuity(
                            self.latest_continuity,
                            timestamp_ms=max(
                                (packet.captured_at * 1_000.0 for packet in packets),
                                default=0.0,
                            ),
                        )
                    )
                    if sample is not None:
                        self.latest_passage_features = sample.values
                    passage_feature_ms = (
                        time.perf_counter() - passage_feature_started
                    ) * 1000.0
                    self.global_metrics.add("passage_feature_ms", passage_feature_ms)
            # YOLO must describe model prediction only. track_frames also
            # performs pose transfer and tracking; timing that entire call
            # here double-counted tracking in the desktop diagnostics.
            self.global_metrics.add("yolo_ms", self.tracker.last_predict_ms)
            if self.tracker.last_predict_breakdown_ms:
                self.global_metrics.add("yolo_call_ms", self.tracker.last_predict_ms)
            for component in ("preprocess", "inference", "postprocess"):
                value = self.tracker.last_predict_breakdown_ms.get(component)
                if value is not None:
                    self.global_metrics.add(f"yolo_{component}_ms", value)
            self.global_metrics.add("pose_decode_ms", self.tracker.last_pose_decode_ms)
            self.global_metrics.add(
                "pose_preprocess_ms",
                float(getattr(self.tracker, "last_topdown_pose_preprocess_ms", 0.0)),
            )
            self.global_metrics.add(
                "pose_inference_ms",
                float(getattr(self.tracker, "last_topdown_pose_inference_ms", 0.0)),
            )
            self.global_metrics.add(
                "pose_postprocess_ms",
                float(getattr(self.tracker, "last_topdown_pose_postprocess_ms", 0.0)),
            )
            self.global_metrics.add(
                "pose_fresh_count",
                float(getattr(self.tracker, "last_topdown_pose_fresh_instances", 0)),
            )
            self.global_metrics.add(
                "pose_cached_count",
                float(getattr(self.tracker, "last_topdown_pose_cached_instances", 0)),
            )
            self.global_metrics.add("tracking_ms", self.tracker.last_tracking_ms)
            self.global_metrics.add("recognition_prepare_ms", processed.prepare_ms)
            self.global_metrics.add("inline_adaface_ms", processed.adaface_ms)
            self.global_metrics.add("recognition_resolve_ms", processed.matching_ms)
            self.global_metrics.add("batch_manifest_ms", manifest_ms)
            self.global_metrics.add("batch_model_ms", model_ms)
            known_model_ms = (
                float(self.tracker.last_predict_ms)
                + float(self.tracker.last_pose_decode_ms)
                + float(self.tracker.last_tracking_ms)
                + float(processed.prepare_ms)
                + float(processed.adaface_ms)
                + float(processed.matching_ms)
            )
            self.global_metrics.add(
                "batch_model_residual_ms",
                max(0.0, model_ms - known_model_ms),
            )
            self.global_metrics.add(
                "detection_count",
                sum(self.tracker.last_detection_counts),
            )
            self.global_metrics.add(
                "tracker_active_count",
                sum(active for active, _lost in self.tracker.last_tracker_state_counts),
            )
            self.global_metrics.add(
                "tracker_lost_count",
                sum(lost for _active, lost in self.tracker.last_tracker_state_counts),
            )
            self.global_metrics.add("batch_wait_ms", waited * 1000.0)
            self.global_metrics.add("batch_size", len(packets))
            self.batch_count += 1
            self.batch_rate.mark()
            if len(packets) > 1:
                self.paired_batch_count += 1

            prepared: list[tuple[FramePacket, PreparedRecognition]] = list(
                zip(packets, processed.prepared, strict=True)
            )
            for packet, item, tracked_result, tracking_ms in zip(
                packets,
                processed.prepared,
                processed.tracked,
                self.tracker.last_tracking_ms_by_stream,
                strict=True,
            ):
                stream = self.streams[packet.slot_id]
                stream.latest_auxiliary_detections = [
                    {
                        "bbox": [int(value) for value in auxiliary.bbox],
                        "confidence": float(auxiliary.confidence),
                        "class_id": int(auxiliary.class_id),
                        "class_name": str(auxiliary.class_name),
                    }
                    for auxiliary in getattr(tracked_result, "auxiliary_detections", ())
                ]
                stream.stage_metrics.add("tracking_ms", tracking_ms)
                # ``scrfd_ms`` is retained in the internal replay contract for
                # compatibility, but in pose mode it measures cheap candidate
                # preparation rather than SCRFD. Publish an honestly named
                # status metric for desktop-facing diagnostics.
                stream.stage_metrics.add("scrfd_ms", item.scrfd_ms)
                stream.stage_metrics.add("face_candidate_ms", item.scrfd_ms)
                for metric_name, metric_value in item.face_path_metrics.items():
                    stream.stage_metrics.add(metric_name, metric_value)
                stream.stage_metrics.add("quality_ms", item.quality_ms)

            batch_exposure_ms = 0.0
            batch_preview_submit_ms = 0.0
            batch_recording_hotpath_ms = 0.0
            recording_items: list[RecordingPublishItem] = []
            recording_dispatch_id = f"{self.run_id}:{self.batch_count}"
            total_candidate_count = sum(
                len(item.candidates) for item in processed.prepared
            )
            for packet, item, snapshots in zip(
                packets,
                processed.prepared,
                processed.snapshots,
                strict=True,
            ):
                snapshots = [
                    self._attach_passage_identity(packet.slot_id, snapshot)
                    for snapshot in snapshots
                ]
                candidate_count = len(item.candidates)
                stream = self.streams[packet.slot_id]
                if candidate_count:
                    stream.stage_metrics.add(
                        "adaface_ms",
                        processed.adaface_ms * candidate_count / total_candidate_count,
                    )
                if item.match_ms > 0.0:
                    stream.stage_metrics.add("matching_ms", item.match_ms)
                snapshots = _refresh_pose_metering_faces(
                    stream,
                    packet.frame,
                    snapshots,
                )
                _sync_exposure_if_capture_changed(stream)
                exposure_started = time.perf_counter()
                stream.exposure.update(
                    packet.frame,
                    snapshots,
                    now=time.monotonic(),
                    captured_at=packet.captured_at,
                )
                exposure_ms = (time.perf_counter() - exposure_started) * 1000.0
                stream.stage_metrics.add(
                    "exposure_ms",
                    exposure_ms,
                )
                batch_exposure_ms += exposure_ms
                stream.latest_snapshots = snapshots
                stream.latest_frame_index = packet.frame_index
                stream.latest_captured_at = packet.captured_at
                stream.latest_frame_size = (packet.frame.shape[1], packet.frame.shape[0])
                stream.processed_rate.mark()
                assert self.preview is not None
                preview_frame = packet.frame
                preview_scale = 1.0
                preview_lease = packet.retain()
                preview_copy_frame = True
                if packet.detector_frame is not None:
                    preview_frame, preview_scale = prepared_detector_content(
                        packet.detector_frame,
                        packet.frame.shape,
                    )
                    # detector_frame is a unique per-capture allocation whose
                    # model use has completed. Transfer that view directly to
                    # the preview worker instead of copying ~1.4 MiB per camera
                    # on the inference thread. The NumPy view keeps its base
                    # allocation alive after this FramePacket is released.
                    preview_copy_frame = False
                    if preview_lease is not None:
                        preview_lease.release()
                        preview_lease = None
                preview_submit_started = time.perf_counter()
                self.preview.submit(
                    PreviewItem(
                        slot_id=packet.slot_id,
                        frame_index=packet.frame_index,
                        captured_at=packet.captured_at,
                        frame=preview_frame,
                        snapshots=tuple(snapshots),
                        annotation_scale=preview_scale,
                        lease=preview_lease,
                        copy_frame=preview_copy_frame,
                    )
                )
                batch_preview_submit_ms += (
                    time.perf_counter() - preview_submit_started
                ) * 1000.0
                # Recording keeps the genuinely higher-detail 1080p source,
                # but the 960x540 resize no longer belongs on the inference
                # thread. The active batch already pins these camera pixels;
                # give the latest-only recording worker one extra reference so
                # it can resize and publish in parallel with the model work.
                assert self.recording_preview is not None
                recording_hotpath_started = time.perf_counter()
                recording_lease = packet.retain()
                recording_items.append(
                    RecordingPublishItem(
                        slot_id=packet.slot_id,
                        frame_index=packet.frame_index,
                        captured_at=packet.captured_at,
                        frame=packet.frame,
                        source_frame_size=(packet.frame.shape[1], packet.frame.shape[0]),
                        snapshots=tuple(snapshots),
                        engine_run_id=self.run_id,
                        dispatch_id=recording_dispatch_id,
                        lease=recording_lease,
                    )
                )
                batch_recording_hotpath_ms += (
                    time.perf_counter() - recording_hotpath_started
                ) * 1000.0
            if recording_items:
                recording_submit_started = time.perf_counter()
                self.recording_preview.submit_batch(recording_items)
                batch_recording_hotpath_ms += (
                    time.perf_counter() - recording_submit_started
                ) * 1000.0
            self.global_metrics.add("batch_exposure_ms", batch_exposure_ms)
            self.global_metrics.add("batch_preview_submit_ms", batch_preview_submit_ms)
            self.global_metrics.add(
                "batch_recording_hotpath_ms",
                batch_recording_hotpath_ms,
            )
            passage_ms = self._service_passage(
                [
                    item
                    for item, enabled in zip(prepared, inference_enabled, strict=True)
                    if enabled
                ]
            )
            self._release_inflight_packets()
            batch_total_ms = (time.perf_counter() - batch_started) * 1000.0
            batch_accounted_ms = (
                manifest_ms
                + model_ms
                + continuity_ms
                + passage_feature_ms
                + batch_exposure_ms
                + batch_preview_submit_ms
                + batch_recording_hotpath_ms
                + passage_ms
            )
            self.global_metrics.add("batch_total_ms", batch_total_ms)
            self.global_metrics.add(
                "batch_cycle_ms",
                (waited * 1000.0) + batch_total_ms,
            )
            self.global_metrics.add(
                "batch_other_ms",
                max(0.0, batch_total_ms - batch_accounted_ms),
            )
            if not self.scheduler.has_ready_batch():
                self._service_one_slack_unit()

            now = time.monotonic()
            if now - last_status_at >= STATUS_INTERVAL_SECONDS:
                self._publish_status_timed("running")
                last_status_at = now
            if now - last_health_log_at >= HEALTH_LOG_INTERVAL_SECONDS:
                combined_fps = sum(
                    stream.processed_rate.snapshot(now=now)["current_2s"]
                    for stream in self.streams.values()
                )
                logger.info(
                    "health %s",
                    json.dumps(
                        {
                            "event": "engine_health",
                            "uptime_seconds": round(now - self.started_at, 1),
                            "combined_fps": round(combined_fps, 2),
                            "pairing_ratio": round(self._pairing_ratio(), 4),
                            "batch_ms": round(
                                (time.perf_counter() - batch_started) * 1000.0,
                                2,
                            ),
                            "memory_pressure": self._memory_snapshot().get(
                                "memory_pressure"
                            ),
                            "camera_states": self.scheduler.slot_states(),
                        },
                        separators=(",", ":"),
                    ),
                )
                last_health_log_at = now

    def _release_inflight_packets(self) -> None:
        packets = self._inflight_packets
        self._inflight_packets = []
        for packet in packets:
            packet.release()

    def _service_one_slack_unit(self) -> bool:
        """Run at most one bounded ancillary model unit before rechecking capture."""
        assert self.scheduler is not None
        if self.scheduler.has_ready_batch():
            return False
        if self._service_anti_spoof():
            return True
        if self.scheduler.has_ready_batch():
            return False
        if self._service_recognition_gpu():
            return True
        if self.scheduler.has_ready_batch():
            return False
        if self._service_body_reid():
            return True
        if self.scheduler.has_ready_batch():
            return False
        return self._service_enrollment_gpu()

    def _service_body_reid(self) -> bool:
        """Run one bounded latest-only body-ReID batch in camera slack."""
        if (
            self.body_reid_model is None
            or self.body_reid_queue is None
            or self.continuity is None
            or self.production_config is None
        ):
            return False
        latest_ms = max(
            (source.timestamp_ms for source in self.latest_continuity.sources),
            default=time.monotonic() * 1_000.0,
        )
        requests = self.body_reid_queue.pop_batch(
            now_ms=latest_ms,
            max_batch_size=self.production_config.body_reid.max_batch_size,
        )
        if not requests:
            return False
        started = time.perf_counter()
        vectors = self.body_reid_model.embed_crops([request.crop for request in requests])
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if len(vectors) != len(requests):
            raise RuntimeError("PersonViT did not return one embedding per body ReID request")
        self.global_metrics.add("body_reid_ms", elapsed_ms)
        self.global_metrics.add("body_reid_batch_size", len(requests))
        for request, vector in zip(requests, vectors, strict=True):
            self.continuity.record_body_embedding(
                request.continuity_id,
                timestamp_ms=request.timestamp_ms,
                embedding=vector,
            )
            self.body_reid_queue.mark_completed(request)
        return True

    def _service_anti_spoof(self) -> bool:
        """Use one observation-slack slot for at most one no-wait MiniFAS B6 batch."""
        if self.anti_spoof is None or self.production_config is None or not self.streams:
            return False
        policy = self.production_config.anti_spoof
        slot_ids = list(SLOT_IDS)
        popped, self._next_anti_spoof_stream_index = pop_pending_anti_spoof_batch(
            [self.streams[slot_id].recognition for slot_id in slot_ids],
            batch_size=min(policy.max_batch_size, DEFERRED_ANTI_SPOOF_BATCH_SIZE),
            start_index=self._next_anti_spoof_stream_index,
        )
        work = [
            (slot_ids[index], self.streams[slot_ids[index]], candidate)
            for index, candidate in popped
        ]
        if not work:
            return False
        started = time.perf_counter()
        results = self.anti_spoof.predict_batch(
            [candidate.crop for _slot_id, _stream, candidate in work]
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.global_metrics.add("anti_spoof_ms", elapsed_ms)
        self.global_metrics.add("anti_spoof_batch_size", len(work))
        if len(results) != len(work):
            raise RuntimeError("MiniFAS did not return one PAD result per pending face")
        share_ms = elapsed_ms / len(work)
        for (_slot_id, stream, candidate), result in zip(work, results, strict=True):
            status = stream.recognition.resolve_anti_spoof(candidate, result)
            stream.stage_metrics.add("anti_spoof_ms", share_ms)
            stream.stage_metrics.add("anti_spoof_live_score", result.live_score)
            stream.stage_metrics.add("anti_spoof_spoof_score", result.spoof_score)
            self._anti_spoof_status_counts[status] = (
                self._anti_spoof_status_counts.get(status, 0) + 1
            )
        return True

    def _service_recognition_gpu(self) -> bool:
        """Use an idle GPU slot for at most one measured-sweet-spot B2 face batch."""
        if self.face_embedder is None or not self.streams:
            return False
        slot_ids = list(SLOT_IDS)
        popped, self._next_recognition_stream_index = pop_pending_recognition_batch(
            [self.streams[slot_id].recognition for slot_id in slot_ids],
            batch_size=DEFERRED_RECOGNITION_BATCH_SIZE,
            start_index=self._next_recognition_stream_index,
        )
        work = [
            (slot_ids[index], self.streams[slot_ids[index]], candidate)
            for index, candidate in popped
        ]
        if not work:
            return False

        embed_started = time.perf_counter()
        observations = self.face_embedder.embed_detections_batch(
            [candidate.detection for _slot_id, _stream, candidate in work]
        )
        adaface_ms = (time.perf_counter() - embed_started) * 1000.0
        self.global_metrics.add("deferred_adaface_ms", adaface_ms)
        if len(observations) != len(work):
            raise RuntimeError("AdaFace did not return one observation per pending face")
        share_ms = adaface_ms / len(work)
        deferred_matching_ms = 0.0
        for (slot_id, stream, candidate), observation in zip(work, observations, strict=True):
            match_started = time.perf_counter()
            stream.recognition.resolve_candidate(candidate, observation)
            match_ms = (time.perf_counter() - match_started) * 1000.0
            deferred_matching_ms += match_ms
            stream.stage_metrics.add(
                "matching_ms",
                match_ms,
            )
            stream.stage_metrics.add("adaface_ms", share_ms)
            state = candidate.evidence
            if state.locked_label is not None:
                self._record_identity_observation(
                    slot_id=slot_id,
                    track_id=candidate.track.track_id,
                    label=state.locked_label,
                    timestamp_ms=(
                        candidate.timestamp_ms
                        if candidate.timestamp_ms is not None
                        else stream.latest_captured_at * 1_000.0
                    ),
                    confidence=state.locked_score or state.last_match_score,
                )
        self.global_metrics.add("deferred_matching_ms", deferred_matching_ms)
        return True

    def _record_identity_observation(
        self,
        *,
        slot_id: str,
        track_id: int,
        label: str,
        timestamp_ms: float,
        confidence: float | None,
    ) -> None:
        camera_role = _passage_camera_role(self.streams[slot_id].device.role)
        if self.attendance is not None and camera_role is not None:
            self.attendance.record_presence(
                label=label,
                camera_role=camera_role,
                track_id=track_id,
                timestamp_ms=timestamp_ms,
                confidence=confidence,
            )
        # Presence/attendance is a face-recognition side effect and must not
        # depend on passage being enabled. Passage may additionally consume
        # the hard identity when its deferred subsystem is active.
        if self.passage is None:
            return
        runtime = self.passage_v30
        if runtime is None:
            return
        passage_track_id = track_id
        stable_id = runtime.stable_id_for_raw(slot_id, track_id)
        if stable_id is not None:
            passage_track_id = stable_id
        passage_changed = runtime.resolve_identity(
            slot_id,
            track_id,
            label,
            timestamp_ms=timestamp_ms,
        )
        if camera_role == "inside":
            self.passage.ensure_inside_identity(
                label,
                timestamp_ms=timestamp_ms,
                confidence=confidence,
                arrival_slot_id=slot_id,
                arrival_track_id=passage_track_id,
            )
        elif camera_role == "outside":
            self.passage.ensure_outside_identity(label)
        if passage_changed and self.attendance is not None:
            # A face can resolve after a crossing. Re-queue the bounded recent
            # passage history so the persistent record converges to the exact
            # track-linked identity instead of keeping an anonymous duplicate.
            for event in self.passage.events[-20:]:
                self.attendance.record_passage(event)

    def _service_enrollment_gpu(self) -> bool:
        if self.face_embedder is None:
            return False
        started = time.perf_counter()
        method = self.gpu_queue.process_one(self.face_embedder)
        if method is None:
            return False
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.global_metrics.add("enrollment_ms", elapsed_ms)
        if method in {"detect_best", "forward_prepared_detection_batch"}:
            self.global_metrics.add("enrollment_scrfd_ms", elapsed_ms)
        elif method in {"embed_detection", "embed_detections_batch"}:
            self.global_metrics.add("enrollment_adaface_ms", elapsed_ms)
        return True

    def _service_passage(
        self,
        prepared: list[tuple[FramePacket, PreparedRecognition]],
    ) -> float:
        runtime = self.passage_v30
        if runtime is None or self.body_reid_model is None:
            return 0.0
        from ..passage.runtime_cycle import PassageCycleStream, service_passage_cycle

        streams: list[PassageCycleStream] = []
        for packet, _item in prepared:
            stream = self.streams[packet.slot_id]
            role = _passage_camera_role(stream.device.role)
            if role is None:
                continue
            streams.append(
                PassageCycleStream(
                    slot_id=packet.slot_id,
                    camera_role=role,
                    frame=packet.frame,
                    snapshots=tuple(stream.latest_snapshots),
                    captured_at=float(packet.captured_at),
                )
            )
        result = service_passage_cycle(
            runtime,
            self.body_reid_model,
            streams,
            continuity=self.continuity,
        )
        if result.personvit_batch_size:
            self.global_metrics.add("passage_personvit_ms", result.personvit_ms)
            self.global_metrics.add("passage_personvit_batch_size", result.personvit_batch_size)
        if self.attendance is not None:
            for event in result.emitted:
                self.attendance.record_passage(event)
        for (slot_id, track_id), snapshot in result.snapshots_by_track.items():
            if snapshot.is_known and snapshot.decision_status == "accepted" and snapshot.decision_label:
                self._record_identity_observation(
                    slot_id=slot_id,
                    track_id=track_id,
                    label=snapshot.decision_label,
                    timestamp_ms=snapshot.timestamp_ms,
                    confidence=(
                        snapshot.decision_score
                        if snapshot.decision_score is not None
                        else snapshot.confidence
                    ),
                )
        self.global_metrics.add("passage_ms", result.elapsed_ms)
        if result.emitted:
            logger.info(
                "passage %s",
                json.dumps(
                    {
                        "event": "passage_update",
                        "mode": runtime.mode,
                        "events": [event.payload() for event in result.emitted],
                    },
                    separators=(",", ":"),
                ),
            )
        return result.elapsed_ms

    def _attach_passage_identity(
        self,
        slot_id: str,
        snapshot: RecognitionSnapshot,
    ) -> RecognitionSnapshot:
        if self.passage is None:
            return snapshot
        link = (
            self.passage_v30.track_identity_link(slot_id, snapshot.track_id)
            if self.passage_v30 is not None
            else self.passage.track_identity_link(slot_id, snapshot.track_id)
        )
        if link is None:
            return snapshot
        return replace(
            snapshot,
            passage_identity_label=str(link["label"]),
            passage_identity_status=str(link["status"]),
            passage_identity_confidence=float(link["confidence"]),
            passage_identity_event_id=str(link["event_id"]),
        )

    def _status_track_payload(
        self,
        slot_id: str,
        snapshot: RecognitionSnapshot,
    ) -> dict[str, Any]:
        payload = snapshot.payload()
        link = (
            None
            if self.passage is None
            else self.passage.track_identity_link(slot_id, snapshot.track_id)
        )
        if link is not None:
            # Passage identity is diagnostic evidence only. Keep the normal
            # recognition label/is_known contract untouched.
            payload["passage_identity"] = link
        stream = self.streams.get(slot_id)
        if stream is not None and stream.latest_frame_size is not None:
            camera_role = _passage_camera_role(stream.device.role)
            payload["doorway_recording_relevant"] = (
                False
                if camera_role is None
                else recording_doorway_relevant(
                    camera_role,
                    snapshot.bbox,
                    stream.latest_frame_size,
                    has_pose=bool(snapshot.pose_keypoints),
                )
            )
        return payload

    def _pairing_ratio(self) -> float:
        return 0.0 if not self.batch_count else self.paired_batch_count / self.batch_count

    def _publish_status_timed(self, state: str) -> None:
        self._request_status(state)

    def _publish_status(self, state: str, *, error: str | None = None) -> None:
        now = time.monotonic()
        if self.attendance is not None:
            try:
                self.attendance.flush()
            except Exception:
                logger.exception("Could not flush attendance history")
        self._status_snapshot_count += 1
        # Current/lifetime counters stay fresh on every snapshot. Percentiles
        # are telemetry and need not sort up to 30 seconds of samples twice a
        # second; the complete metric snapshots refresh every two seconds
        # while frame/state fields continue updating in between.
        include_percentiles = self._status_snapshot_count % 2 == 1
        cached_streams = (
            {}
            if self._status_metric_cache is None
            else self._status_metric_cache["streams"]
        )
        refresh_metrics = (
            self._status_metric_cache is None
            or self._status_snapshot_count % 4 == 1
            or set(cached_streams) != set(self.streams)
        )
        if refresh_metrics:
            self._status_metric_cache = {
                "global_stages": self.global_metrics.snapshot(
                    now=now,
                    include_percentiles=include_percentiles,
                ),
                "streams": {
                    slot_id: {
                        "capture": {
                            "parent_copy_ms": stream.capture.parent_copy_ms.snapshot(
                                now=now,
                                include_percentiles=include_percentiles,
                            ),
                            "capture_stages": stream.capture.capture_stage_metrics.snapshot(
                                now=now,
                                include_percentiles=include_percentiles,
                            ),
                        },
                        "stages": stream.stage_metrics.snapshot(
                            now=now,
                            include_percentiles=include_percentiles,
                        ),
                    }
                    for slot_id, stream in self.streams.items()
                },
            }
        assert self._status_metric_cache is not None
        model_config = None if self.config is None else self.config.model
        configured_pose_backend = (
            CANONICAL_TOPDOWN_POSE_BACKEND
            if model_config is None
            else model_config.topdown_pose_backend
        )
        model_batch_input = (
            None
            if self._last_model_batch_input_metadata is None
            else finalize_model_batch_input_manifest(
                self._last_model_batch_input_metadata
            )
        )
        streams: dict[str, Any] = {}
        for slot_id, stream in self.streams.items():
            cached_stream = self._status_metric_cache["streams"][slot_id]
            streams[slot_id] = {
                "camera": stream.device.payload(),
                "processed": stream.processed_rate.snapshot(now=now),
                "capture_health": stream.capture.snapshot(
                    now=now,
                    include_percentiles=include_percentiles,
                    metric_snapshot=cached_stream["capture"],
                ),
                "stages": cached_stream["stages"],
                "face_path": (
                    stream.recognition_face_embedder.path_metrics_snapshot()
                    if hasattr(stream.recognition_face_embedder, "path_metrics_snapshot")
                    else {"mode": "scrfd"}
                ),
                "tracks": [
                    self._status_track_payload(slot_id, snapshot)
                    for snapshot in stream.latest_snapshots
                ],
                "anti_spoof_auxiliary_detections": list(
                    stream.latest_auxiliary_detections
                ),
                "frame_index": stream.latest_frame_index,
                "frame_size": stream.latest_frame_size,
                # Exposure metering stays on the current camera frame, but
                # payload serialization is status work rather than inference
                # work. Avoid rebuilding the telemetry dataclass every 30 FPS.
                "exposure": stream.exposure.telemetry(),
                "detector_signal": (
                    {"enabled": False, "usable": True}
                    if stream.signal_gate is None
                    else stream.signal_gate.payload()
                ),
                "preview_frame_index": (
                    -1
                    if self.preview is None
                    else self.preview.last_frame_indices[slot_id]
                ),
                "recording_frame_index": (
                    -1
                    if self.recording_preview is None
                    else self.recording_preview.last_frame_indices[slot_id]
                ),
            }
        memory = self._memory_snapshot()
        jetson_power = jetson_power_snapshot()
        health = {
            "uptime_seconds": round(max(0.0, now - self.started_at), 3),
            "system_uptime_seconds": system_uptime_seconds(),
            "pipeline_execution_contract": PRODUCTION_BATCH_EXECUTION_CONTRACT,
            "model_batch_contract": self.model_batch_contract,
            "last_model_batch_input": model_batch_input,
            "yolo_task": CANONICAL_YOLO_TASK if model_config is None else model_config.yolo_task,
            "yolo_model": None if model_config is None else model_config.yolo_model,
            "yolo_runtime": (
                None
                if self.tracker is None
                else getattr(self.tracker, "detector_runtime", None)
            ),
            "yolo_runtime_artifact": (
                None
                if self.tracker is None
                else getattr(self.tracker, "detector_runtime_artifact", None)
            ),
            "human_pose_backend": (
                configured_pose_backend
                if self.tracker is None
                else getattr(
                    self.tracker,
                    "pose_backend",
                    "yolo_pose" if getattr(self.tracker, "task", None) == "pose" else None,
                )
            ),
            "topdown_pose_model": (
                CANONICAL_TOPDOWN_POSE_MODEL_SOURCE
                if model_config is None
                else model_config.topdown_pose_model
            ),
            "topdown_pose_runtime_artifact": (
                None
                if self.tracker is None or not hasattr(self.tracker, "pose")
                else getattr(self.tracker.pose, "runtime_artifact", None)
            ),
            "topdown_pose_runtime": (
                None
                if self.tracker is None or not hasattr(self.tracker, "pose")
                else getattr(self.tracker.pose, "runtime", None)
            ),
            "pose_gate_floor_ratio_by_slot": (
                None
                if self.tracker is None or not hasattr(self.tracker, "pose_gate_floor_ratios")
                else {
                    slot_id: getattr(self.tracker, "pose_gate_floor_ratios").get(index)
                    for index, slot_id in enumerate(SLOT_IDS)
                }
            ),
            "effective_config_sha256": self.effective_config_sha256,
            "face_path_mode": (
                CANONICAL_FACE_PATH_MODE
                if self.production_config is None
                else self.production_config.recognition.face_path_mode
            ),
            "adaface_runtime": (
                None
                if self.face_embedder is None
                else getattr(self.face_embedder, "embedding_runtime", "pytorch")
            ),
            "anti_spoof": (
                {"enabled": False, "mode": "shadow", "runtime": None}
                if self.production_config is None
                else {
                    "enabled": self.production_config.anti_spoof.enabled,
                    "mode": self.production_config.anti_spoof.mode,
                    "model": self.production_config.anti_spoof.model,
                    "live_threshold": self.production_config.anti_spoof.live_threshold,
                    "spoof_threshold": self.production_config.anti_spoof.spoof_threshold,
                    "confirm_spoof_hits": self.production_config.anti_spoof.confirm_spoof_hits,
                    "retry_ms": self.production_config.anti_spoof.retry_ms,
                    "runtime": (
                        None
                        if self.anti_spoof is None
                        else getattr(self.anti_spoof, "runtime_name", None)
                    ),
                    "max_batch_size": self.production_config.anti_spoof.max_batch_size,
                    "pending": sum(
                        stream.recognition.pending_anti_spoof_count()
                        for stream in self.streams.values()
                    ),
                    "approved_for_id": sum(
                        stream.recognition.approved_face_count()
                        for stream in self.streams.values()
                    ),
                    "status_counts": dict(self._anti_spoof_status_counts),
                    "track_states": {
                        state: sum(
                            snapshot.pad_status == state
                            for stream in self.streams.values()
                            for snapshot in stream.latest_snapshots
                        )
                        for state in (
                            "untested",
                            "live",
                            "suspicious",
                            "spoof",
                            "ambiguous",
                            "unavailable",
                        )
                    },
                    "display_overlap_tracks": sum(
                        snapshot.pad_device_overlap > 0.0
                        for stream in self.streams.values()
                        for snapshot in stream.latest_snapshots
                    ),
                    "auxiliary_display_detections": sum(
                        len(stream.latest_auxiliary_detections)
                        for stream in self.streams.values()
                    ),
                    "max_display_overlap": max(
                        (
                            snapshot.pad_device_overlap
                            for stream in self.streams.values()
                            for snapshot in stream.latest_snapshots
                        ),
                        default=0.0,
                    ),
                }
            ),
            "body_reid": (
                {"enabled": False, "runtime": None, "pending": 0}
                if self.production_config is None
                or not self.production_config.body_reid.enabled
                else {
                    "enabled": True,
                    "model": self.production_config.body_reid.model,
                    "runtime": (
                        None
                        if self.body_reid_model is None
                        else getattr(self.body_reid_model, "runtime_name", None)
                    ),
                    "max_batch_size": self.production_config.body_reid.max_batch_size,
                    "execution_owner": (
                        "v32_passage"
                        if self.passage_v30 is not None
                        else "shared_slack_queue"
                        if self.body_reid_queue is not None
                        else None
                    ),
                    **(
                        {
                            "pending": 0,
                            "refresh_ms": self.production_config.body_reid.refresh_ms,
                            "max_request_age_ms": (
                                self.production_config.body_reid.max_request_age_ms
                            ),
                            "max_pending": self.production_config.body_reid.max_pending,
                            "sampled_lineages": 0,
                            "dropped_stale": 0,
                            "dropped_capacity": 0,
                            "replaced_stale": 0,
                        }
                        if self.body_reid_queue is None
                        else self.body_reid_queue.snapshot()
                    ),
                }
            ),
            "enrollment_scrfd_batch_max": (
                None
                if self.face_embedder is None
                else int(getattr(self.face_embedder, "max_detection_batch_size", 1))
            ),
            "enrollment_scrfd_artifact": (
                None
                if self.face_embedder is None
                else str(getattr(getattr(self.face_embedder, "detector", None), "model_path", "") or "")
            ),
            "batching_ratio": round(self._pairing_ratio(), 4),
            "batch_rate": self.batch_rate.snapshot(now=now),
            "target_pair_fps": (
                None if self.scheduler is None else self.scheduler.target_pair_fps
            ),
            "preview_overlays": (
                {"boxes": True, "pose": False, "labels": True}
                if self.preview is None
                else self.preview.overlay_options()
            ),
            "recording_source_fps": RECORDING_SOURCE_FPS,
            "recording_source_max_size": [RECORDING_MAX_WIDTH, RECORDING_MAX_HEIGHT],
            "recording_source_error": (
                None if self.recording_preview is None else self.recording_preview.error
            ),
            "preview_source_error": (
                None if self.preview is None else self.preview.error
            ),
            "global_stages": self._status_metric_cache["global_stages"],
            "board_power_w": jetson_power.get("board_power_w"),
            "performance_profile_active": self.performance.acquired,
            "performance_gpu_profile": self.performance.initial_gpu_profile,
            "performance_oc3_fallback_mhz": self.performance.oc3_fallback_mhz,
            **memory,
            **jetson_thermal_snapshot(),
            **jetson_clock_snapshot(),
        }
        active_backend = (
            None
            if self.face_embedder is None
            else str(getattr(self.face_embedder, "backend_id", ""))
        )
        stored_backends: list[str] = []
        inactive_backends: list[dict[str, Any]] = []
        if self.registry is not None:
            with self._registry_lock:
                stored_backends = sorted(str(backend) for backend in self.registry.stores)
                inactive_backends = [
                    {
                        "backend": backend,
                        "identity_count": store.identity_count(),
                    }
                    for backend, store in sorted(self.registry.stores.items())
                    if backend != active_backend and store.identity_count() > 0
                ]
        enrollment = {
            "state": "disabled" if self.enrollment is None else "running",
            "active_backend": active_backend,
            "stored_backends": stored_backends,
            "inactive_backends": inactive_backends,
            "identity_count": (
                0
                if self.enrollment_store is None
                else self.enrollment_store.identity_count()
            ),
            "enabled_identity_count": (
                0
                if self.enrollment_store is None
                else self.enrollment_store.enabled_identity_count()
            ),
            "identities": (
                []
                if self.enrollment_store is None
                else self.enrollment_store.labels()
            ),
            "identity_states": (
                []
                if self.enrollment_store is None
                else self.enrollment_store.identity_states()
            ),
            **({} if self.enrollment is None else self.enrollment.snapshot()),
        }
        document = status_document(
            state=state,
            pid=os.getpid(),
            started_at=self.started_at,
            streams=streams,
            health=health,
            enrollment=enrollment,
            passage=(
                {
                    "enabled": False,
                    "shadow_only": True,
                    "mode": "disabled",
                    "pending": 0,
                    "events": [],
                    "last_event": None,
                    "occupancy": {
                        "total": 0,
                        "named": [],
                        "named_details": [],
                        "anonymous": 0,
                        "uncertain": [],
                    },
                }
                if self.passage is None
                else self.passage_v30.snapshot()
                if self.passage_v30 is not None
                else self.passage.snapshot()
            ),
            engine_run_id=self.run_id,
            error=error,
        )
        write_status(document, ipc_dir=self.ipc_dir)

    def _memory_snapshot(self) -> dict[str, Any]:
        if self.production_config is None:
            return system_memory_snapshot()
        return system_memory_snapshot(
            warning_mib=self.production_config.resources.memory_warning_mib,
            critical_mib=self.production_config.resources.memory_critical_mib,
        )

    def _dispatch_control(self, request: ControlRequest) -> dict[str, Any]:
        params = request.params
        if request.action == "preview.overlay.set":
            if self.preview is None:
                raise RuntimeError("preview publisher is not running")
            name = str(params.get("name") or "").strip().lower()
            if not isinstance(params.get("enabled"), bool):
                raise ValueError("enabled must be a boolean")
            options = self.preview.set_overlay_enabled(name, bool(params["enabled"]))
            self._request_status("running")
            return {"name": name, "enabled": options[name], "overlays": options}
        if request.action.startswith("camera."):
            slot_id = str(params.get("slot_id") or "").upper()
            if slot_id not in self.streams:
                raise ValueError("slot_id must be A or B")
            stream = self.streams[slot_id]
            if request.action == "camera.controls.get":
                return {"controls": stream.capture.controls()}
            if request.action == "camera.controls.set":
                name = str(params.get("name") or "").strip()
                if not name:
                    raise ValueError("name is required")
                if "value" not in params:
                    raise ValueError("value is required")
                stream.exposure.set_enabled(False)
                readback = stream.capture.write_control(name, params["value"])
                stream.exposure.set_current_control(name, readback)
                return {
                    "slot_id": slot_id,
                    "name": name,
                    "readback": readback,
                    "face_priority_exposure": False,
                }
            if request.action == "camera.exposure.set_enabled":
                enabled = bool(params.get("enabled"))
                recovered_capture = False
                if enabled and str(stream.profile.role).strip().lower() == "inside_cam":
                    # The ELP can retain a 10 FPS timing state after aperture
                    # priority or dynamic-framerate experiments even when the
                    # shutter control reads back at its safe manual value.
                    # Reopening only this reader reapplies the configured
                    # manual controls and renegotiates the 30 FPS stream.
                    stream.exposure.set_enabled(False)
                    stream.capture.restart()
                    stream.exposure.sync_from_device()
                    stream.exposure_capture_state = (
                        stream.capture.restart_count,
                        stream.capture.reconnect_count,
                    )
                    recovered_capture = True
                stream.exposure.set_enabled(enabled)
                return {
                    "slot_id": slot_id,
                    "enabled": enabled,
                    "capture_restarted": recovered_capture,
                }
            if request.action == "camera.profile.save":
                controls = params.get("controls")
                if not isinstance(controls, dict) or not controls:
                    raise ValueError("controls must be a non-empty object")
                self._persist_camera_controls(stream.device.profile_id, controls)
                return {"slot_id": slot_id, "saved": sorted(controls)}
        if request.action == "identity.rename":
            old_label = str(params.get("old_label") or "")
            new_label = str(params.get("new_label") or "")
            if self.enrollment is not None:
                self.enrollment.rename_identity(
                    self.face_embedder.backend_id,
                    old_label,
                    new_label,
                )
                if self.attendance is not None:
                    try:
                        self.attendance.rename_identity(old_label, new_label)
                    except Exception:
                        logger.exception("Could not rename saved attendance history")
                return {"renamed": True}
            with self._registry_lock:
                changed = self.enrollment_store.rename(old_label, new_label)
                if changed:
                    self.registry.save(self.registry_path)
            if changed and self.attendance is not None:
                try:
                    self.attendance.rename_identity(old_label, new_label)
                except Exception:
                    logger.exception("Could not rename saved attendance history")
            return {"renamed": changed}
        if request.action == "identity.delete":
            label = str(params.get("label") or "")
            if self.enrollment is not None:
                self.enrollment.delete_identity(self.face_embedder.backend_id, label)
                return {"deleted": True}
            with self._registry_lock:
                changed = self.enrollment_store.delete(label)
                if changed:
                    self.registry.save(self.registry_path)
                    self._record_tombstone(label)
            return {"deleted": changed}
        if request.action == "identity.set_enabled":
            label = str(params.get("label") or "").strip()
            if not label:
                raise ValueError("label is required")
            if not isinstance(params.get("enabled"), bool):
                raise ValueError("enabled must be a boolean")
            enabled = bool(params["enabled"])
            if self.enrollment is not None:
                self.enrollment.set_identity_enabled(
                    self.face_embedder.backend_id,
                    label,
                    enabled,
                )
                return {"label": label, "enabled": enabled}
            with self._registry_lock:
                found = self.enrollment_store.set_enabled(label, enabled)
                if found:
                    self.registry.save(self.registry_path)
            if not found:
                raise KeyError("Identity not found")
            return {"label": label, "enabled": enabled}
        if request.action == "identity.set_role":
            label = str(params.get("label") or "").strip()
            role = str(params.get("role") or "").strip().lower()
            if not label:
                raise ValueError("label is required")
            if self.enrollment is not None:
                self.enrollment.set_identity_role(
                    self.face_embedder.backend_id,
                    label,
                    role,
                )
                return {"label": label, "role": role}
            with self._registry_lock:
                found = self.enrollment_store.set_role(label, role)
                if found:
                    self.registry.save(self.registry_path)
            if not found:
                raise KeyError("Identity not found")
            return {"label": label, "role": role}
        if request.action == "identity.set_roles":
            label = str(params.get("label") or "").strip()
            raw_roles = params.get("roles")
            if not label:
                raise ValueError("label is required")
            if not isinstance(raw_roles, list):
                raise ValueError("roles must be a list")
            roles = [str(role).strip().lower() for role in raw_roles]
            if self.enrollment is not None:
                self.enrollment.set_identity_roles(
                    self.face_embedder.backend_id,
                    label,
                    roles,
                )
                return {"label": label, "roles": roles}
            with self._registry_lock:
                found = self.enrollment_store.set_roles(label, roles)
                if found:
                    self.registry.save(self.registry_path)
            if not found:
                raise KeyError("Identity not found")
            return {"label": label, "roles": roles}
        if request.action == "enrollment.retry":
            if self.enrollment is None:
                return {"queued": False, "reason": "Enrollment sync is not configured"}
            self.enrollment.retry(str(params.get("session_id") or ""))
            return {"queued": True}
        raise ValueError(f"Unsupported control action: {request.action}")

    def _persist_camera_controls(self, profile_id: str, controls: dict[str, Any]) -> None:
        payload = json.loads(self.config_path.read_text(encoding="utf-8"))
        camera = payload.setdefault("camera", {})
        target = (
            camera.setdefault("uvc_controls", {})
            if profile_id == "default"
            else camera.setdefault("profiles", {})
            .setdefault(profile_id, {})
            .setdefault("uvc_controls", {})
        )
        target.update(controls)
        self._atomic_write_json(self.config_path, payload)

    def _record_tombstone(self, label: str) -> None:
        path = self.registry_path.with_name("identity_tombstones.json")
        try:
            payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        except (OSError, ValueError, TypeError):
            payload = {}
        tombstones = payload.setdefault("labels", {})
        tombstones[label] = time.time()
        self._atomic_write_json(path, payload)

    @staticmethod
    def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(payload, handle, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def _shutdown(self) -> None:
        self.stop_event.set()
        if self.scheduler is not None:
            self.scheduler.close()
        self._stop_status_publisher()
        if self.attendance is not None:
            try:
                self.attendance.flush()
            except Exception:
                logger.exception("Could not flush final attendance history")
        self._release_inflight_packets()
        self.gpu_queue.close()
        if self.enrollment is not None:
            self.enrollment.close()
        if self.control is not None:
            self.control.stop()
        for stream in self.streams.values():
            stream.exposure.close()
        if self.preview is not None:
            self.preview.close()
        if self.recording_preview is not None:
            self.recording_preview.close()
        for stream in self.streams.values():
            stream.capture.close()
            stream.recognition.close()
        tracker_close = getattr(self.tracker, "close", None)
        if callable(tracker_close):
            tracker_close()
        if self.face_embedder is not None:
            self.face_embedder.close()
        if self.anti_spoof is not None:
            self.anti_spoof.close()
            self.anti_spoof = None
        if self.body_reid_model is not None:
            self.body_reid_model.close()
            self.body_reid_model = None
        if self.body_reid_queue is not None:
            self.body_reid_queue.clear()
            self.body_reid_queue = None
        self.performance.release()
        if self.streams:
            try:
                self._publish_status("stopped", error=self.last_error)
            except OSError:
                logger.exception("Could not publish final engine status")


def _passage_camera_role(role: str) -> str | None:
    """Map deployment-specific camera roles to the two passage viewpoints."""
    normalized = role.casefold().replace("-", "_").replace(" ", "_")
    if "inside" in normalized:
        return "inside"
    if "outside" in normalized:
        return "outside"
    return None
