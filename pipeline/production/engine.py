from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import TYPE_CHECKING, Any, Callable
from uuid import uuid4

from pipeline.production.cameras.devices import (
    CameraDevice,
    discover_linux_cameras,
    select_two_cameras,
)
from pipeline.production.doorway import touches_bottom
from pipeline.production.inference_batch import (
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
from pipeline.production.config import ProductionConfig, load_production_config
from pipeline.production.ipc_contracts import ControlRequest, status_document
from pipeline.production.control_ipc import ControlServer
from pipeline.production.recognition.enrollment import EdgeEnrollmentService
from pipeline.production.gpu_queue import LowPriorityGpuQueue
from pipeline.production.frame_signal import FrameSignalGate
from pipeline.production.attendance.store import AttendanceStore
from pipeline.production.presence import live_room_presence
from pipeline.production.passage_publish import (
    PassageObservationBatch,
    PassageProcessWorker,
    PassageWorker,
    PassageStreamObservation,
)
from pipeline.production.runtime_metrics import MetricSet, RollingMetric, RollingRate
from pipeline.production.preview.publish import (
    PreviewItem,
    PreviewPublisher,
    prepared_detector_content,
)
from pipeline.production.recording.publish import RecordingPublishItem, RecordingPublisher
from pipeline.production.recognition.live import RecognitionPipeline, RecognitionSnapshot
from pipeline.production.scheduler import FramePacket, LatestFrameScheduler
from pipeline.production.tracking.tracker import AuxiliaryDetection
from pipeline.production.detection.prepare import detector_to_original_xyxy
from pipeline.production.cameras.adaptive_exposure import AdaptiveExposureController
from pipeline.production.cameras.camera_reader_process import CameraReaderProcess
from pipeline.production.config import AppConfig
from pipeline.production.recognition.identity import EnrollmentRegistry
from pipeline.production.recognition.candidate_gallery import CandidateFaceStore
from pipeline.production.recognition.candidate_profiles import capture_view
from pipeline.production.types import track_association_is_ambiguous
from pipeline.production.jetson_performance import JetsonPerformanceLease, is_jetson
from pipeline.production.config import (
    DEFAULT_FACE_PATH_MODE,
    DEFAULT_TOPDOWN_POSE_BACKEND,
    DEFAULT_YOLO_TASK,
    DEFAULT_TOPDOWN_POSE_ENGINE_BATCH,
)
from pipeline.production.preview.ipc import default_ipc_dir, remove_ipc_files, write_status
from pipeline.production.system_resources import (
    jetson_clock_snapshot,
    jetson_power_snapshot,
    jetson_thermal_snapshot,
    system_memory_snapshot,
    system_uptime_seconds,
)

if TYPE_CHECKING:
    pass


logger = logging.getLogger(__name__)
SLOT_IDS = ("A", "B")
SLOT_INDEX = {slot_id: index for index, slot_id in enumerate(SLOT_IDS)}
STATUS_INTERVAL_SECONDS = 0.5
STATUS_RESOURCE_INTERVAL_SECONDS = 2.0
HEALTH_LOG_INTERVAL_SECONDS = 10.0
RECORDING_SOURCE_FPS = 30.0
RECORDING_MAX_WIDTH = 960
RECORDING_MAX_HEIGHT = 540
FACE_GPU_MAX_DEFER_SECONDS = 0.5


def _engine_manifest_evidence(engine_path: str | None) -> dict[str, Any] | None:
    """Bind the runtime TensorRT bytes to their builder-owned manifest."""
    if not engine_path:
        return None
    artifact_path = Path(engine_path)
    manifest_path = artifact_path.with_suffix(".engine.json")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or not artifact_path.is_file():
        return None
    return {
        "artifact": str(artifact_path),
        "artifact_sha256": sha256_file(artifact_path),
        "path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "payload": payload,
    }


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
    latest_snapshots: tuple[RecognitionSnapshot, ...] = ()
    latest_frame_index: int = -1
    latest_captured_at: float = 0.0
    last_bottom_contact_at_ns: int = 0
    latest_frame_size: tuple[int, int] | None = None
    latest_auxiliary_detections: tuple[AuxiliaryDetection, ...] = ()
    exposure_capture_state: tuple[int, int] | None = None
    stage_metrics: MetricSet = field(
        default_factory=lambda: MetricSet(
            (
                "tracking_ms",
                "face_candidate_ms",
                "pose_face_ms",
                "pose_candidates",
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


def _update_bottom_contact(stream: StreamRuntime, packet: FramePacket, tracked_result: Any) -> None:
    """Remember brief source contacts between the slower status publications."""
    rows = getattr(tracked_result, "detection_rows", None)
    if rows is None or not len(rows):
        return
    bbox = rows[int(rows[:, 3].argmax()), :4]
    detector_shape = tracked_result.detection_frame_shape
    if detector_shape is not None:
        bbox = detector_to_original_xyxy(bbox, detector_shape, packet.frame.shape[:2])
    if touches_bottom(bbox, packet.frame.shape[0]):
        stream.last_bottom_contact_at_ns = int(packet.captured_at * 1_000_000_000)


def _refresh_exposure_metering_faces(
    stream: StreamRuntime,
    snapshots: list[RecognitionSnapshot],
) -> list[RecognitionSnapshot]:
    """Give Camera A only current recognition-owned face ROIs for exposure.

    The room owns normal indoor exposure.  A face is allowed to pull exposure
    down only while the recognition path is actively working with a current
    usable face opportunity.  Do not solve an extra exposure-only face, and do
    not keep a projected/stale face alive after recognition work is finished.
    """
    if str(getattr(stream.profile, "role", "")).strip().lower() != "inside_cam":
        return snapshots

    refreshed: list[RecognitionSnapshot] = []
    for snapshot in snapshots:
        current_pose_face_bbox = getattr(snapshot, "current_pose_face_bbox", None)
        if current_pose_face_bbox is not None:
            refreshed.append(
                replace(
                    snapshot,
                    metering_face_bbox=tuple(
                        int(value) for value in current_pose_face_bbox
                    ),
                )
            )
            continue
        current_face_bbox = (
            getattr(snapshot, "face_bbox", None)
            if getattr(snapshot, "face_age_frames", None) == 0
            else None
        )
        refreshed.append(
            replace(
                snapshot,
                metering_face_bbox=(
                    None
                    if current_face_bbox is None
                    else tuple(int(value) for value in current_face_bbox)
                ),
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
        signal_gate: FrameSignalGate | None = None,
        frame_transform: Callable[[Any, float], Any] | None = None,
        native_yuyv: bool = False,
    ) -> None:
        self.slot_id = slot_id
        self.device = device
        self.config_payload = config_payload
        self.scheduler = scheduler
        self.stop_event = stop_event
        self.stale_seconds = stale_seconds
        self.detector_max_side = detector_max_side
        self.signal_gate = signal_gate
        self.frame_transform = frame_transform
        self.native_yuyv = bool(native_yuyv)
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
            ("read_ms", "normalize_ms", "shared_publish_ms", "detector_prepare_ms", "capture_sequence_gap")
        )
        self.restart_count = 0
        self.reconnect_count = 0
        self._ready_generation = 0
        self._next_frame_index = 0
        self.capture_sequence_missing_total = 0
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

    def _record_capture_sequence_gap(self, previous: int | None, current: int) -> None:
        """Account for child-published frames not borrowed by the parent."""
        missing = max(0, current - previous - 1) if previous is not None else 0
        self.capture_stage_metrics.add("capture_sequence_gap", float(missing))
        if missing:
            with self._state_lock:
                self.capture_sequence_missing_total += missing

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
        from pipeline.production.detection.prepare import prepare_detector_frame
        from pipeline.production.cameras.yuyv import (
            is_yuyv_frame,
            prepare_qualified_detector_frame,
        )
        if self.native_yuyv:
            from pipeline.production.cameras.native_yuyv import warm_native_yuyv

            warm_native_yuyv()

        backoff = 0.25
        while not self.stop_event.is_set():
            reader = CameraReaderProcess(
                self.device.index,
                self.config_payload,
                native_yuyv=self.native_yuyv,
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
                previous_sequence: int | None = None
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
                    # Count frames the camera child published but the parent
                    # never borrowed. A child restart resets the sequence;
                    # do not mistake that reset for missing frames.
                    self._record_capture_sequence_gap(previous_sequence, sequence)
                    previous_sequence = sequence
                    frame = lease.frame
                    if self.frame_transform is not None:
                        try:
                            frame = self.frame_transform(frame, captured_at)
                        except BaseException:
                            lease.release()
                            raise
                    inference_enabled = True
                    detector_signal = None
                    if self.signal_gate is not None:
                        inference_enabled = self.signal_gate.observe(frame)
                        detector_signal = self.signal_gate.payload()
                    detector_prepare_started = time.perf_counter()
                    if not inference_enabled:
                        detector_frame = None
                    elif is_yuyv_frame(frame):
                        detector_frame = prepare_qualified_detector_frame(
                            frame,
                            int(self.detector_max_side or 0),
                        )
                    else:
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
                                inference_enabled=inference_enabled,
                                detector_signal=detector_signal,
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
                "capture_sequence_missing_total": self.capture_sequence_missing_total,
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
        capture_factory: Callable[..., CaptureWorker] = CaptureWorker,
        attendance_path: Path | None = None,
        enrollment_env_paths: list[Path] | None = None,
    ) -> None:
        self.config_path = Path(config_path)
        self.registry_path = Path(registry_path)
        self.ipc_dir = default_ipc_dir() if ipc_dir is None else Path(ipc_dir)
        self.capture_factory = capture_factory
        self.attendance_path = attendance_path
        self.enrollment_env_paths = enrollment_env_paths
        self.effective_config_sha256: str | None = None
        self.recording_evidence: dict[str, Any] = {}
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
        self._pose_tail_seconds = .003
        self.scheduler: LatestFrameScheduler | None = None
        self.streams: dict[str, StreamRuntime] = {}
        self._next_anti_spoof_stream_index = 0
        self._next_recognition_stream_index = 0
        self._anti_spoof_status_counts: dict[str, int] = {
            "live": 0,
            "spoof": 0,
            "ambiguous": 0,
        }
        self.preview: PreviewPublisher | None = None
        self.recording_preview: RecordingPublisher | None = None
        self.passage: Any | None = None
        self.passage_worker: PassageWorker | None = None
        self.control: ControlServer | None = None
        self.global_metrics = MetricSet(
            (
                "yolo_ms",
                "yolo_preprocess_ms",
                "yolo_inference_ms",
                "yolo_postprocess_ms",
                "yolo_output_copy_ms",
                "yolo_rows_decode_ms",
                "pose_decode_ms",
                "pose_preprocess_ms",
                "pose_inference_ms",
                "pose_postprocess_ms",
                "pose_batch_size",
                "pose_fresh_count",
                "pose_cached_count",
                "tracking_ms",
                "recognition_ms",
                "recognition_prepare_ms",
                "inline_adaface_ms",
                "recognition_resolve_ms",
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
                "batch_model_overlap_ms",
                "batch_exposure_ms",
                "batch_preview_submit_ms",
                "batch_recording_hotpath_ms",
                "batch_other_ms",
                "detector_prefetch_launch_ms",
                "detector_prefetch_finish_ms",
                "detector_prefetch_hit",
                "detector_prefetch_waste",
                "preview_ms",
                "recording_prepare_ms",
                "recording_publish_ms",
                "passage_ms",
                "batch_size",
                "enrollment_ms",
                "enrollment_pose_ms",
                "enrollment_adaface_ms",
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
        self._status_resource_cache: dict[str, Any] | None = None
        self._status_resource_cache_at = 0.0
        self._last_recognition_service_at = 0.0
        self._last_anti_spoof_service_at = 0.0
        self._status_thread = threading.Thread(
            target=self._run_status_publisher,
            name="status-publisher",
            daemon=True,
        )
        self.enrollment: EdgeEnrollmentService | None = None
        self.attendance: AttendanceStore | None = None
        self.face_gallery: CandidateFaceStore | None = None
        self._inflight_packets: list[FramePacket] = []
        self._detector_prefetch: Any | None = None
        self._detector_prefetch_key: tuple[tuple[str, int], ...] | None = None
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
            raise ValueError("The production engine requires the AdaFace backend")
        passage_policy = self.production_config.passage
        if passage_policy.enabled:
            from pipeline.passage.scene_crossing import SceneCrossingRuntime

            if is_jetson():
                self.passage_worker = PassageProcessWorker(
                    SceneCrossingRuntime,
                    runtime_kwargs={
                        "checkpoint_path": passage_policy.model_path,
                        "run_id": self.run_id,
                    },
                )
            else:
                self.passage_worker = PassageWorker(SceneCrossingRuntime(
                    checkpoint_path=passage_policy.model_path,
                    run_id=self.run_id,
                ))
            self.passage_worker.start()
            self.passage = self.passage_worker
        try:
            self.attendance = AttendanceStore(path=self.attendance_path, run_id=self.run_id)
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
                "detector inference completes first, then same-frame pose GPU work overlaps "
                "TrackTrack CPU association and joins before recognition/publication; "
                "production pose faces are deferred and ancillary GPU work drains only "
                "when no fresh A+B pair is ready and the nominal camera deadline leaves "
                "enough measured headroom"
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
        from pipeline.production.backends import create_face_embedder, create_person_tracker
        from pipeline.production.recognition.pose_face_crop import (
            PoseEnrollmentDetector,
            PoseFaceCalibration,
            PoseKeypointFaceEmbedder,
        )

        self.tracker = create_person_tracker(
            self.config,
            frame_rates=[nominal_fps["A"], nominal_fps["B"]],
        )
        self.face_embedder = create_face_embedder(self.config)
        anti_spoof_policy = self.production_config.anti_spoof
        if anti_spoof_policy.enabled:
            from pipeline.production.recognition.anti_spoof import MiniFasRunner

            assert anti_spoof_policy.model_path is not None
            self.anti_spoof = MiniFasRunner(
                anti_spoof_policy.model_path,
                runtime=anti_spoof_policy.runtime,
                engine_path=anti_spoof_policy.engine_path,
            )
        self.registry = EnrollmentRegistry.load(self.registry_path)
        self.enrollment_store = self.registry.get_store(self.face_embedder.backend_id)
        gallery_policy = self.production_config.face_gallery
        if gallery_policy.enabled:
            self.face_gallery = CandidateFaceStore(
                self.registry_path.with_name("candidate_faces.sqlite3"),
                backend_id=self.face_embedder.backend_id,
                enrolled_hold_threshold=self.config.face.hold_threshold,
                min_interval_seconds=gallery_policy.min_interval_seconds,
                max_captures=gallery_policy.max_captures,
                max_captures_per_encounter=(
                    gallery_policy.max_captures_per_encounter
                ),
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
        native_pose_geometry_ready = False
        if is_jetson():
            # Build/load before camera processing starts so the first crowded
            # frame never pays compiler or dynamic-loader latency. Failure is
            # non-fatal: pose_face_geometries preserves the exact scalar path.
            from pipeline.production.recognition.native_pose_geometry import (
                warm_native_pose_geometry,
            )

            native_pose_geometry_ready = warm_native_pose_geometry()
        # Record policy once per run, separately from exact-frame evidence.
        # Face settings contain no credentials or enrollment data.
        from pipeline.production.recognition.pose_face_crop import (
            MIN_POSE_EYE_SPAN_PX,
            NATIVE_POSE_GEOMETRY_MIN_TRACKS,
        )

        self.recording_evidence = {
            "schema_version": 1,
            "config_sha256": self.effective_config_sha256,
            "runtime_source_sha256": sha256_file(Path(__file__)),
            "tracking_policy": self.tracker.base.tracker_settings(),
            "tracker_backend": getattr(self.tracker, "tracker_backend", None),
            "tracker_runtime_artifact": getattr(
                self.tracker, "tracker_runtime_artifact", None
            ),
            "perception_sources": {
                relative: sha256_file(Path(__file__).parent / relative)
                for relative in (
                    "tracking/tracktrack.yaml", "tracking/tracker.py",
                    "tracking/native_tracktrack.py",
                    "tracking/native_tracktrack.cpp",
                    "pose/topdown_pose.py", "pose/yolo_pose_frame.py",
                    "recognition/pose_face_crop.py",
                    "recognition/native_pose_geometry.py",
                    "recognition/native_pose_geometry.cpp",
                    "recognition/live.py",
                )
                if (Path(__file__).parent / relative).is_file()
            },
            "models": {
                **asdict(self.config.model),
                "face_backend_id": self.face_embedder.backend_id,
            },
            "engine_manifests": {
                name: evidence
                for name, engine_path in (
                    ("detector", self.config.model.yolo_engine_path),
                    ("pose", self.config.model.topdown_pose_engine_path),
                )
                if (evidence := _engine_manifest_evidence(engine_path)) is not None
            },
            "face_path": recognition_policy.face_path_mode,
            "face_policy": asdict(self.config.face),
            "pose_face_geometry": {
                **asdict(pose_calibration),
                "min_eye_span_px": MIN_POSE_EYE_SPAN_PX,
                "dense_backend": (
                    "native_opencv_batch"
                    if native_pose_geometry_ready
                    else "scalar_opencv"
                ),
                "native_min_tracks": NATIVE_POSE_GEOMETRY_MIN_TRACKS,
            },
            "anti_spoof_policy": {
                key: value for key, value in asdict(anti_spoof_policy).items()
                if key not in ("model_path", "engine_path")
            },
        }
        self.tracker.enrollment_gpu_queue = self.gpu_queue
        self.tracker.enrollment_pose_capacity = self._enrollment_pose_capacity
        self.enrollment = EdgeEnrollmentService.from_env(
            config_path=self.config_path,
            config=self.config,
            registry_path=self.registry_path,
            registry=self.registry,
            registry_lock=self._registry_lock,
            face_embedder=self.face_embedder,
            pose_detector=PoseEnrollmentDetector(
                self.tracker.pose,
                self.config.face,
                pose_calibration,
                person_confidence=self.config.model.person_confidence,
            ),
            gpu_queue=self.gpu_queue,
            retry_seconds=self.production_config.enrollment.retry_seconds,
            memory_warning_mib=self.production_config.resources.memory_warning_mib,
            memory_critical_mib=self.production_config.resources.memory_critical_mib,
            env_paths=self.enrollment_env_paths,
        )
        for slot_id, device in selected.items():
            profile = self.config.camera.resolved_for_device(device.name).active_profile(device.name)
            role = str(profile.role).strip().lower()
            preferred_resolution = (
                tuple(int(value) for value in profile.preferred_resolutions[0])
                if profile.preferred_resolutions
                else None
            )
            configured_fps = (
                profile.forced_fps
                if profile.forced_fps is not None
                else profile.fps
            )
            signal_gate = (
                FrameSignalGate(
                    reject_below=self.production_config.engine.inside_detector_reject_luma,
                    resume_above=self.production_config.engine.inside_detector_resume_luma,
                    consecutive_frames=self.production_config.engine.inside_detector_signal_frames,
                )
                if role == "inside_cam"
                else None
            )
            native_yuyv = (
                role == "outside_cam"
                and preferred_resolution == (1920, 1080)
                and configured_fps is not None
                and abs(float(configured_fps) - 30.0) < 1e-6
                and int(self.config.model.detector_max_side or 0) == 640
                and not bool(profile.flip_vertical)
                and not bool(profile.flip_horizontal)
            )
            capture = self.capture_factory(
                slot_id,
                device,
                self._camera_config_payload(device),
                self.scheduler,
                self.stop_event,
                self.production_config.engine.camera_stale_seconds,
                self.config.model.detector_max_side,
                signal_gate,
                native_yuyv=native_yuyv,
            )
            recognition_face_embedder = PoseKeypointFaceEmbedder(
                self.face_embedder,
                calibration=pose_calibration,
                stream_index=SLOT_INDEX[slot_id],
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
                signal_gate=signal_gate,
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
        previous_batch_started: float | None = None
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
            detector_results = None
            if self._detector_prefetch is not None:
                prefetch = self._detector_prefetch
                prefetch_key = self._detector_prefetch_key
                self._detector_prefetch = None
                self._detector_prefetch_key = None
                actual_key = tuple((packet.slot_id, packet.frame_index) for packet in packets)
                prefetch_finish_started = time.perf_counter()
                completed_prefetch = self.tracker.finish_prelaunched_frames(prefetch)
                self.global_metrics.add(
                    "detector_prefetch_finish_ms",
                    (time.perf_counter() - prefetch_finish_started) * 1000.0,
                )
                if prefetch_key == actual_key:
                    detector_results = completed_prefetch
                    self.global_metrics.add("detector_prefetch_hit", 1.0)
                else:
                    self.global_metrics.add("detector_prefetch_waste", 1.0)
            batch_started = time.perf_counter()
            # Dispatch cadence includes fresh-frame waits and all work between
            # batches, including bounded recognition and enrollment service.
            if previous_batch_started is not None:
                self.global_metrics.add(
                    "batch_cycle_ms", (batch_started - previous_batch_started) * 1000.0,
                )
            previous_batch_started = batch_started
            stream_indices = [SLOT_INDEX[packet.slot_id] for packet in packets]
            frames = [packet.frame for packet in packets]
            frame_indices = [packet.frame_index for packet in packets]
            timestamps_ms = [packet.captured_at * 1000.0 for packet in packets]
            from pipeline.production.detection.prepare import prepare_detector_frame

            detector_frames = [
                (
                    packet.detector_frame
                    if packet.detector_frame is not None
                    else prepare_detector_frame(
                        packet.frame,
                        self.config.model.detector_max_side,
                    )
                )
                if packet.inference_enabled
                else packet.frame
                for packet in packets
            ]
            recognition_pipelines = [
                self.streams[packet.slot_id].recognition for packet in packets
            ]
            inference_enabled = [packet.inference_enabled for packet in packets]
            # Capture current batch facts without retaining frames. The status
            # thread adds the diagnostic digest so JSON and SHA-256 work never
            # competes with fresh camera inference.
            manifest_started = time.perf_counter()
            self._last_model_batch_input_metadata = capture_model_batch_input_metadata(
                frames=frames,
                stream_indices=stream_indices,
                stream_order=[packet.slot_id for packet in packets],
                frame_indices=frame_indices,
                timestamps_ms=timestamps_ms,
                frame_rates=[self.scheduler.nominal_fps[packet.slot_id] for packet in packets],
            )
            manifest_ms = (time.perf_counter() - manifest_started) * 1000.0
            model_started = time.perf_counter()
            pose_finished_before = self.tracker.pose.last_finished_at
            processed = process_model_batch(
                self.tracker,
                frames,
                stream_indices,
                recognition_pipelines,
                self.face_embedder,
                frame_indices,
                timestamps_ms,
                detector_frames=detector_frames,
                detector_results=detector_results,
                inference_enabled=inference_enabled,
            )
            model_finished_at = time.monotonic()
            model_ms = (time.perf_counter() - model_started) * 1000.0
            # If camera children have already prepared the next complete pair,
            # launch only its detector graph now so GPU work overlaps the current
            # batch's CPU-only publication/exposure tail. The scheduler still
            # chooses the actual newest pair later; a replaced speculative pair
            # is finished and discarded instead of being processed.
            next_packets = self.scheduler.peek_batch()
            if (
                self._detector_prefetch is None
                and len(next_packets) == len(SLOT_IDS)
                and all(packet.inference_enabled for packet in next_packets)
                and all(packet.detector_frame is not None for packet in next_packets)
            ):
                prefetch_launch_started = time.perf_counter()
                prefetch = self.tracker.prelaunch_prepared_frames(
                    [packet.detector_frame for packet in next_packets]
                )
                self.global_metrics.add(
                    "detector_prefetch_launch_ms",
                    (time.perf_counter() - prefetch_launch_started) * 1000.0,
                )
                if prefetch is not None:
                    self._detector_prefetch = prefetch
                    self._detector_prefetch_key = tuple(
                        (packet.slot_id, packet.frame_index) for packet in next_packets
                    )
            # YOLO must describe model prediction only. track_frames also
            # performs pose transfer and tracking; timing that entire call
            # here double-counted tracking in the desktop diagnostics.
            self.global_metrics.add("yolo_ms", self.tracker.last_predict_ms)
            for component in ("preprocess", "inference", "postprocess", "output_copy", "rows_decode"):
                value = self.tracker.last_predict_breakdown_ms.get(component)
                if value is not None:
                    self.global_metrics.add(f"yolo_{component}_ms", value)
            # Model-call costs exclude idle camera updates and detector decoding.
            # Otherwise occasional pose calls appear cheap with a rounded zero batch.
            pose_batch_size = int(getattr(self.tracker, "last_topdown_pose_batch_size", 0))
            if any(inference_enabled) and pose_batch_size > 0:
                pose_ms = 0.0
                for component in ("preprocess", "inference", "postprocess"):
                    elapsed_ms = float(getattr(self.tracker, f"last_topdown_pose_{component}_ms", 0.0))
                    self.global_metrics.add(f"pose_{component}_ms", elapsed_ms)
                    pose_ms += elapsed_ms
                self.global_metrics.add("pose_decode_ms", pose_ms)
                self.global_metrics.add("pose_batch_size", pose_batch_size)
            self.global_metrics.add(
                "pose_fresh_count",
                float(getattr(self.tracker, "last_topdown_pose_fresh_instances", 0)),
            )
            self.global_metrics.add(
                "pose_cached_count",
                float(getattr(self.tracker, "last_topdown_pose_cached_instances", 0)),
            )
            self.global_metrics.add("tracking_ms", self.tracker.last_tracking_ms)
            recognition_active = any(
                bool(item.tracks) or bool(item.candidates)
                for item in processed.prepared
            )
            recognition_ms = (
                float(processed.prepare_ms)
                + float(processed.adaface_ms)
                + float(processed.matching_ms)
                if recognition_active
                else 0.0
            )
            self.global_metrics.add("recognition_ms", recognition_ms)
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
                "batch_model_overlap_ms",
                max(0.0, known_model_ms - model_ms),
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
            tracker_lifecycle_by_slot = {
                packet.slot_id: {
                    "active_track_ids": tuple(
                        getattr(tracked_result, "tracker_active_ids", ())
                    ),
                    "lost_track_ids": tuple(
                        getattr(tracked_result, "tracker_lost_ids", ())
                    ),
                }
                for packet, tracked_result in zip(
                    packets, processed.tracked, strict=True
                )
            }
            passage_ms = 0.0
            if self.passage is not None:
                passage_started = time.perf_counter()
                observations: list[PassageStreamObservation] = []
                for packet, tracked_result in zip(
                    packets,
                    processed.tracked,
                    strict=True,
                ):
                    role = _camera_role(self.streams[packet.slot_id].profile.role)
                    if role is None:
                        continue
                    lifecycle = tracker_lifecycle_by_slot[packet.slot_id]
                    observations.append(
                        PassageStreamObservation(
                            slot_id=packet.slot_id,
                            camera_role=role,
                            timestamp_ms=packet.captured_at * 1_000.0,
                            frame_index=packet.frame_index,
                            frame_size=(packet.frame.shape[1], packet.frame.shape[0]),
                            person_tracks=tuple(tracked_result.person_tracks),
                            tracker_lifecycle={
                                "active_track_ids": tuple(lifecycle["active_track_ids"]),
                                "lost_track_ids": tuple(lifecycle["lost_track_ids"]),
                            },
                        )
                    )
                self.passage_worker.submit(
                    PassageObservationBatch(
                        streams=tuple(observations),
                        advance_timestamp_ms=max(
                            packet.captured_at * 1_000.0 for packet in packets
                        ),
                        submitted_at=time.monotonic(),
                    )
                )
                passage_ms = (time.perf_counter() - passage_started) * 1_000.0
                self.global_metrics.add("passage_ms", passage_ms)
            self.global_metrics.add("batch_wait_ms", waited * 1000.0)
            self.global_metrics.add("batch_size", len(packets))
            self.batch_count += 1
            self.batch_rate.mark()
            if len(packets) > 1:
                self.paired_batch_count += 1

            for packet, item, tracked_result, tracking_ms in zip(
                packets,
                processed.prepared,
                processed.tracked,
                self.tracker.last_tracking_ms_by_stream,
                strict=True,
            ):
                stream = self.streams[packet.slot_id]
                stream.latest_auxiliary_detections = tuple(
                    getattr(tracked_result, "auxiliary_detections", ())
                )
                stream.stage_metrics.add("tracking_ms", tracking_ms)
                stream.stage_metrics.add("face_candidate_ms", item.face_candidate_ms)
                for metric_name, metric_value in item.face_path_metrics.items():
                    stream.stage_metrics.add(metric_name, metric_value)
                stream.stage_metrics.add("quality_ms", item.quality_ms)

            batch_exposure_ms = 0.0
            batch_preview_submit_ms = 0.0
            batch_recording_hotpath_ms = 0.0
            recording_items: list[RecordingPublishItem] = []
            assert self.recording_preview is not None
            recording_dispatch_id = f"{self.run_id}:{self.batch_count}"
            total_candidate_count = sum(
                len(item.candidates) for item in processed.prepared
            )
            for packet, item, snapshots, detector_signal_usable, tracked_result in zip(
                packets,
                processed.prepared,
                processed.snapshots,
                inference_enabled,
                processed.tracked,
                strict=True,
            ):
                candidate_count = len(item.candidates)
                stream = self.streams[packet.slot_id]
                if candidate_count:
                    stream.stage_metrics.add(
                        "adaface_ms",
                        processed.adaface_ms * candidate_count / total_candidate_count,
                    )
                if item.match_ms > 0.0:
                    stream.stage_metrics.add("matching_ms", item.match_ms)
                snapshots = _refresh_exposure_metering_faces(
                    stream,
                    snapshots,
                )
                snapshot_tuple = tuple(snapshots)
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
                stream.latest_snapshots = snapshot_tuple
                stream.latest_frame_index = packet.frame_index
                stream.latest_captured_at = packet.captured_at
                stream.latest_frame_size = (packet.frame.shape[1], packet.frame.shape[0])
                _update_bottom_contact(stream, packet, tracked_result)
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
                detector_boxes = ()
                if self.preview.overlay_options()["diagnostics"]:
                    rows = getattr(tracked_result, "detection_rows", None)
                    shape = getattr(tracked_result, "detection_frame_shape", None)
                    if rows is not None:
                        detector_boxes = tuple(
                            tuple(detector_to_original_xyxy(row[:4], shape, packet.frame.shape[:2])) + (float(row[4]),)
                            if shape is not None else tuple(float(v) for v in row[:5])
                            for row in rows
                        )
                self.preview.submit(
                    PreviewItem(
                        slot_id=packet.slot_id,
                        frame_index=packet.frame_index,
                        captured_at=packet.captured_at,
                        frame=preview_frame,
                        snapshots=snapshot_tuple,
                        annotation_scale=preview_scale,
                        lease=preview_lease,
                        copy_frame=preview_copy_frame,
                        detector_boxes=detector_boxes,
                        tracker_lost_ids=tracked_result.tracker_lost_ids,
                    )
                )
                batch_preview_submit_ms += (
                    time.perf_counter() - preview_submit_started
                ) * 1000.0
                # Recording keeps the genuinely higher-detail 1080p source,
                # but the 960x540 resize no longer belongs on the inference
                # thread. The active batch already pins these camera pixels;
                # give the recording worker one extra reference so it can
                # resize and publish in parallel with later engine work.
                recording_hotpath_started = time.perf_counter()
                detector_signal = packet.detector_signal
                recording_available = detector_signal_usable
                # A dark/flat inside frame is intentionally not evidence. Do
                # not pin those full-resolution camera pixels merely to write
                # them to disk; the recorder publisher emits a synchronized
                # blank placeholder carrying this exact gate decision instead.
                recording_lease = packet.retain() if recording_available else None
                recording_items.append(
                    RecordingPublishItem(
                        slot_id=packet.slot_id,
                        frame_index=packet.frame_index,
                        captured_at=packet.captured_at,
                        frame=packet.frame if recording_available else None,
                        source_frame_size=(packet.frame.shape[1], packet.frame.shape[0]),
                        snapshots=snapshot_tuple if recording_available else (),
                        person_tracks=(
                            tuple(tracked_result.person_tracks)
                            if recording_available
                            else ()
                        ),
                        detection_rows=(
                            getattr(tracked_result, "detection_rows", None)
                            if recording_available
                            else None
                        ),
                        detection_frame_shape=getattr(
                            tracked_result,
                            "detection_frame_shape",
                            None,
                        ),
                        engine_run_id=self.run_id,
                        dispatch_id=recording_dispatch_id,
                        recording_available=recording_available,
                        recording_unavailable_reason=(
                            None if recording_available else "low_light"
                        ),
                        detector_signal=detector_signal,
                        tracker_lifecycle=tracker_lifecycle_by_slot[packet.slot_id],
                        exposure=stream.exposure.recording_telemetry(),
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
            self._release_inflight_packets()
            self._update_pose_tail(pose_finished_before, model_finished_at)
            batch_total_ms = (time.perf_counter() - batch_started) * 1000.0
            batch_accounted_ms = (
                manifest_ms
                + model_ms
                + passage_ms
                + batch_exposure_ms
                + batch_preview_submit_ms
                + batch_recording_hotpath_ms
            )
            self.global_metrics.add("batch_total_ms", batch_total_ms)
            self.global_metrics.add(
                "batch_other_ms",
                max(0.0, batch_total_ms - batch_accounted_ms),
            )
            # Camera preparation can overlap inference, leaving a fresh pair
            # ready after every batch. Still advance overdue face/enrollment
            # work; otherwise a continuously ready camera starves identity.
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
        if (
            self.gpu_queue.has_overdue_pending(FACE_GPU_MAX_DEFER_SECONDS)
            and self._service_enrollment_gpu(force_progress_only=True)
        ):
            return True
        recognition_count = sum(
            stream.recognition.approved_face_count()
            for stream in self.streams.values()
        )
        recognition_capacity = (
            self._gpu_batch_capacity(
                self.face_embedder,
                min(recognition_count, DEFERRED_RECOGNITION_BATCH_SIZE),
            )
            if recognition_count else 0
        )
        recognition_due = (
            recognition_count > 0
            and time.monotonic() - self._last_recognition_service_at
            >= FACE_GPU_MAX_DEFER_SECONDS
        )
        if recognition_capacity or recognition_due:
            if self._service_recognition_gpu(batch_size=recognition_capacity or 1):
                self._last_recognition_service_at = time.monotonic()
                return True

        # Finish an already-cleared face before another PAD sample. Ambiguous
        # presentations can generate PAD work every camera tick; giving them
        # unconditional priority strands usable faces until they leave view.
        pad_count = sum(
            stream.recognition.pending_anti_spoof_count()
            for stream in self.streams.values()
        )
        pad_capacity = (
            self._gpu_batch_capacity(
                self.anti_spoof,
                min(pad_count, DEFERRED_ANTI_SPOOF_BATCH_SIZE),
            )
            if pad_count else 0
        )
        pad_due = (
            pad_count > 0
            and time.monotonic() - self._last_anti_spoof_service_at
            >= FACE_GPU_MAX_DEFER_SECONDS
        )
        if pad_capacity or pad_due:
            # The qualified MiniFAS engine is optimized for B2: saved Jetson
            # traces show B2 is no slower than B1, while overload otherwise
            # forces one overdue PAD face every defer interval and strands the
            # rest of the already-admitted queue. Keep the forced batch small
            # so camera work remains bounded; normal slack still controls
            # larger opportunistic batches above.
            overdue_batch = min(pad_count, 2)
            if self._service_anti_spoof(
                batch_size=pad_capacity or overdue_batch
            ):
                self._last_anti_spoof_service_at = time.monotonic()
                return True
        if any(
            stream.recognition.pending_anti_spoof_count() > 0
            or stream.recognition.approved_face_count() > 0
            for stream in self.streams.values()
        ):
            return False

        if not self.scheduler.has_nominal_slack(0.0):
            return False
        return self._service_enrollment_gpu()

    def _service_anti_spoof(self, *, batch_size: int = DEFERRED_ANTI_SPOOF_BATCH_SIZE) -> bool:
        """Use one observation-slack slot for at most one no-wait MiniFAS B6 batch."""
        if self.anti_spoof is None or self.production_config is None or not self.streams:
            return False
        policy = self.production_config.anti_spoof
        slot_ids = list(SLOT_IDS)
        popped, self._next_anti_spoof_stream_index = pop_pending_anti_spoof_batch(
            [self.streams[slot_id].recognition for slot_id in slot_ids],
            batch_size=min(policy.max_batch_size, batch_size),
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

    def _service_recognition_gpu(self, *, batch_size: int = DEFERRED_RECOGNITION_BATCH_SIZE) -> bool:
        """Run one ready face batch sized to the available camera slack."""
        if self.face_embedder is None or not self.streams:
            return False
        slot_ids = list(SLOT_IDS)
        popped, self._next_recognition_stream_index = pop_pending_recognition_batch(
            [self.streams[slot_id].recognition for slot_id in slot_ids],
            batch_size=batch_size,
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
            if self.face_gallery is not None:
                try:
                    self.face_gallery.record(
                        run_id=self.run_id,
                        slot_id=slot_id,
                        camera_role=_camera_role(stream.device.role),
                        track_id=candidate.track.track_id,
                        track_epoch_frame_index=candidate.track_epoch_frame_index,
                        frame_index=int(candidate.frame_index or 0),
                        timestamp_ms=float(
                            candidate.timestamp_ms
                            if candidate.timestamp_ms is not None
                            else stream.latest_captured_at * 1_000.0
                        ),
                        embedding=observation.embedding,
                        embedding_norm=observation.embedding_norm,
                        aligned_face=candidate.detection.aligned,
                        pad_status=state.pad_status,
                        pad_live_score=state.pad_last_live_score,
                        decision_status=state.decision_status,
                        best_score=state.last_match_score,
                        face_bbox=state.last_face_bbox,
                        track_bbox=candidate.track.bbox,
                        quality_metrics={
                            **candidate.detection.metrics,
                            "face_confidence": float(candidate.detection.confidence),
                            "capture_view": capture_view(candidate.detection.source_landmarks),
                            "source_face_landmarks": (
                                candidate.detection.source_landmarks.tolist()
                                if candidate.detection.source_landmarks is not None else None
                            ),
                            "head_keypoints": (
                                [list(point) for point in candidate.track.pose_keypoints[:7]]
                                if candidate.track.pose_keypoints is not None else None
                            ),
                            "body_pose_direction": candidate.track.pose_direction,
                        },
                        association_ambiguous=track_association_is_ambiguous(
                            candidate.track,
                            minimum_margin=0.0,
                        ),
                    )
                except Exception:
                    logger.exception("Could not retain candidate face capture")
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
        camera_role = _camera_role(self.streams[slot_id].device.role)
        if self.attendance is not None and camera_role is not None:
            self.attendance.record_presence(
                label=label,
                camera_role=camera_role,
                track_id=track_id,
                timestamp_ms=timestamp_ms,
                confidence=confidence,
            )

    def _service_enrollment_gpu(self, *, force_progress_only: bool = False) -> bool:
        if self.face_embedder is None:
            return False
        started = time.perf_counter()
        method = self.gpu_queue.process_one(
            self.face_embedder,
            pose_runner=self.tracker.pose,
            pose_capacity=(
                0 if force_progress_only else self._enrollment_pose_capacity(0)
            ),
            embedding_capacity=(
                0
                if force_progress_only
                else self._gpu_batch_capacity(self.face_embedder)
            ),
            # Camera frames always take priority. Live faces keep normal
            # priority; force_progress_only is used only after this request
            # has made no progress for the bounded defer interval.
            max_defer_seconds=(
                FACE_GPU_MAX_DEFER_SECONDS
                if force_progress_only or not self.scheduler.has_waiting_frame()
                else None
            ),
        )
        if method is None:
            return False
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.global_metrics.add("enrollment_ms", elapsed_ms)
        if method == "pose":
            self.global_metrics.add("enrollment_pose_ms", elapsed_ms)
        elif method in {"embed_detection", "embed_detections_batch"}:
            self.global_metrics.add("enrollment_adaface_ms", elapsed_ms)
        return True

    def _update_pose_tail(self, previous_pose_finish: float, model_finished_at: float) -> None:
        """Keep a recent CPU reserve even when an empty scene does not run pose."""
        assert self.tracker is not None
        pose_finished_at = self.tracker.pose.last_finished_at
        tail_started_at = (
            pose_finished_at if pose_finished_at > previous_pose_finish else model_finished_at
        )
        self._pose_tail_seconds = max(
            .002, self._pose_tail_seconds * .98, time.monotonic() - tail_started_at
        )

    def _enrollment_pose_capacity(self, camera_count: int) -> int:
        """Spend remaining camera time on ready enrollment images, never wait."""
        assert self.scheduler is not None
        assert self.tracker is not None
        if any(
            stream.recognition.pending_anti_spoof_count() > 0
            or stream.recognition.approved_face_count() > 0
            for stream in self.streams.values()
        ):
            return 0
        for batch in range(DEFAULT_TOPDOWN_POSE_ENGINE_BATCH, camera_count, -1):
            seconds = self.tracker.pose.batch_seconds.get(batch)
            required = None if seconds is None else seconds + self.tracker.pose.enrollment_prepare_seconds + self._pose_tail_seconds
            if required is not None and self.scheduler.has_nominal_slack(required):
                return batch - camera_count
        return 0

    def _gpu_batch_capacity(self, runner: Any, max_batch_size: int = 4) -> int:
        """Admit ready PAD or embedding batches using their measured device cost."""
        assert self.scheduler is not None
        if runner is None:
            return 0
        for batch in range(max_batch_size, 0, -1):
            seconds = runner.batch_seconds.get(batch)
            if seconds is not None and self.scheduler.has_nominal_slack(seconds + .002):
                return batch
        return 0

    def _pairing_ratio(self) -> float:
        return 0.0 if not self.batch_count else self.paired_batch_count / self.batch_count

    def _publish_status_timed(self, state: str) -> None:
        self._request_status(state)

    def _status_resources(self, now: float) -> dict[str, Any]:
        if (
            self._status_resource_cache is None
            or now - self._status_resource_cache_at >= STATUS_RESOURCE_INTERVAL_SECONDS
        ):
            self._status_resource_cache = {
                "memory": self._memory_snapshot(),
                "power": jetson_power_snapshot(),
                "thermal": jetson_thermal_snapshot(),
                "clocks": jetson_clock_snapshot(),
            }
            self._status_resource_cache_at = now
        return self._status_resource_cache

    def _publish_status(self, state: str, *, error: str | None = None) -> None:
        now = time.monotonic()
        if self.attendance is not None:
            try:
                self.attendance.flush()
            except Exception:
                logger.exception("Could not flush attendance history")
        if self.face_gallery is not None:
            try:
                self.face_gallery.flush()
            except Exception:
                logger.exception("Could not flush candidate face evidence")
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
            DEFAULT_TOPDOWN_POSE_BACKEND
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
                    else {"crop_source": "pose"}
                ),
                "tracks": [
                    snapshot.payload()
                    for snapshot in stream.latest_snapshots
                ],
                "recognition_progress": stream.recognition.progress_snapshot(
                    now_ms=now * 1_000.0,
                ),
                "anti_spoof_auxiliary_detections": [
                    {
                        "bbox": [int(value) for value in auxiliary.bbox],
                        "confidence": float(auxiliary.confidence),
                        "class_id": int(auxiliary.class_id),
                        "class_name": str(auxiliary.class_name),
                    }
                    for auxiliary in stream.latest_auxiliary_detections
                ],
                "frame_index": stream.latest_frame_index,
                "last_bottom_contact_at_ns": stream.last_bottom_contact_at_ns,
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
        resources = self._status_resources(now)
        memory = resources["memory"]
        jetson_power = resources["power"]
        health = {
            "uptime_seconds": round(max(0.0, now - self.started_at), 3),
            "system_uptime_seconds": system_uptime_seconds(),
            "pipeline_execution_contract": PRODUCTION_BATCH_EXECUTION_CONTRACT,
            "model_batch_contract": self.model_batch_contract,
            "last_model_batch_input": model_batch_input,
            "yolo_task": DEFAULT_YOLO_TASK if model_config is None else model_config.yolo_task,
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
            "tracker_backend": (
                None
                if self.tracker is None
                else getattr(self.tracker, "tracker_backend", None)
            ),
            "tracker_runtime_artifact": (
                None
                if self.tracker is None
                else getattr(self.tracker, "tracker_runtime_artifact", None)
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
                None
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
            "effective_config_sha256": self.effective_config_sha256,
            "recording_evidence": self.recording_evidence,
            "face_path_mode": (
                DEFAULT_FACE_PATH_MODE
                if self.production_config is None
                else self.production_config.recognition.face_path_mode
            ),
            "adaface_runtime": (
                None
                if self.face_embedder is None
                else getattr(self.face_embedder, "embedding_runtime", "pytorch")
            ),
            "anti_spoof": (
                {"enabled": False, "runtime": None}
                if self.production_config is None
                else {
                    "enabled": self.production_config.anti_spoof.enabled,
                    "model": self.production_config.anti_spoof.model,
                    "live_threshold": self.production_config.anti_spoof.live_threshold,
                    "spoof_threshold": self.production_config.anti_spoof.spoof_threshold,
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
                            "spoof",
                            "ambiguous",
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
            "face_gallery": (
                {"mode": "off", "enabled": False}
                if self.production_config is None
                else {
                    "mode": self.production_config.face_gallery.mode,
                    **(
                        {"enabled": False}
                        if self.face_gallery is None
                        else self.face_gallery.status()
                    ),
                }
            ),
            "enrollment_pose_batch_max": (
                None
                if self.tracker is None
                else DEFAULT_TOPDOWN_POSE_ENGINE_BATCH
            ),
            "enrollment_pose_artifact": (
                None
                if self.tracker is None
                else self.tracker.pose.runtime_artifact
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
            **resources["thermal"],
            **resources["clocks"],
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
            presence=live_room_presence(streams),
            passage=(
                {"enabled": False, "mode": "disabled"}
                if self.passage is None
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
        if request.action == "face_gallery.promote":
            if self.face_gallery is None:
                raise RuntimeError("Candidate face capture is not enabled")
            if self.enrollment is None:
                raise RuntimeError("Enrollment sync is not configured")
            encounter_id = str(params.get("encounter_id") or "").strip()
            label = str(params.get("label") or "").strip()
            if not encounter_id:
                raise ValueError("encounter_id is required")
            if not label:
                raise ValueError("label is required")
            self.face_gallery.flush()
            options = {}
            if "confirmed_encounter_ids" in params:
                members = params.get("confirmed_encounter_ids")
                capture_ids = params.get("capture_ids")
                if (
                    not isinstance(members, list)
                    or not members
                    or len(members) > self.production_config.face_gallery.max_captures
                    or not all(isinstance(value, str) and value for value in members)
                    or not isinstance(capture_ids, list)
                    or not capture_ids
                    or len(capture_ids) > self.production_config.face_gallery.max_captures
                    or not all(isinstance(value, str) and value for value in capture_ids)
                ):
                    raise ValueError("naming requires the reviewed encounter and source-face IDs")
                options = {"confirmed_encounter_ids": members, "capture_ids": capture_ids}
            result = self.enrollment.promote_candidate(
                self.face_gallery.path,
                encounter_id,
                label,
                **options,
            )
            self.face_gallery.flush()
            self._request_status("running")
            return result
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
        def timed(name: str, action: Callable[[], None]) -> None:
            started = time.perf_counter()
            try:
                action()
            finally:
                logger.info(
                    "Shutdown stage %s completed in %.3f s",
                    name,
                    time.perf_counter() - started,
                )

        self.stop_event.set()
        if self.scheduler is not None:
            timed("scheduler", self.scheduler.close)
        if self.passage_worker is not None:
            timed("passage", self.passage_worker.close)
        timed("status_publisher", self._stop_status_publisher)
        if self.attendance is not None:
            try:
                timed("attendance", self.attendance.flush)
            except Exception:
                logger.exception("Could not flush final attendance history")
        if self.face_gallery is not None:
            try:
                timed("face_gallery", self.face_gallery.close)
            except Exception:
                logger.exception("Could not flush final candidate face evidence")
        timed("inflight_packets", self._release_inflight_packets)
        timed("gpu_queue", self.gpu_queue.close)
        if self.enrollment is not None:
            timed("enrollment", self.enrollment.close)
        if self.control is not None:
            timed("control", self.control.stop)
        for slot_id, stream in self.streams.items():
            timed(f"exposure_{slot_id}", stream.exposure.close)
        if self.preview is not None:
            timed("preview", self.preview.close)
        if self.recording_preview is not None:
            timed("recording_preview", self.recording_preview.close)
        for slot_id, stream in self.streams.items():
            timed(f"capture_{slot_id}", stream.capture.close)
            timed(f"recognition_{slot_id}", stream.recognition.close)
        tracker_close = getattr(self.tracker, "close", None)
        if callable(tracker_close):
            timed("tracker", tracker_close)
        if self.face_embedder is not None:
            timed("face_embedder", self.face_embedder.close)
        if self.anti_spoof is not None:
            timed("anti_spoof", self.anti_spoof.close)
            self.anti_spoof = None
        timed("performance", self.performance.release)
        if self.streams:
            try:
                self._publish_status("stopped", error=self.last_error)
            except OSError:
                logger.exception("Could not publish final engine status")


def _camera_role(role: str) -> str | None:
    """Normalize deployment-specific camera roles for attendance/doorway policy."""
    normalized = role.casefold().replace("-", "_").replace(" ", "_")
    if "inside" in normalized:
        return "inside"
    if "outside" in normalized:
        return "outside"
    return None
