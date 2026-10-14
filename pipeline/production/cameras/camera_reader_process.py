"""Latest-frame camera capture in an isolated process.

OpenCV camera reads can include MJPEG decode and large color conversions.  On
Jetson those operations contend with Ultralytics preprocessing when they run in
Python threads.  This module keeps capture in a spawned process and publishes
only the latest complete native frame through a reader-pinned five-slot shared
memory ring.

The writer never touches the published slot or any slot pinned by a reader.
The reader can pin up to two of five slots, so the next image can be
prepared while an older image is still in inference or preview. Every pin is
released by its final consumer; no shared-memory pixels are overwritten while
borrowed. At least one slot remains available for the writer.
"""
from __future__ import annotations

from dataclasses import asdict
import logging
import multiprocessing
from multiprocessing import shared_memory
import queue
import sys
import threading
import time
from typing import Any
import zlib

import cv2
import numpy as np

from pipeline.production.cameras.frame_lease import FrameLease

logger = logging.getLogger(__name__)

_FRAME_SLOT_COUNT = 5
# One frame may still be in downstream work while the next prepared frame is
# borrowed. More depth only queues extra CPU preparation behind the live pair.
_MAX_ACTIVE_LEASES = 2
_NO_SLOT = -1
_READ_FAILURES_BEFORE_RECONNECT = 3
_STARTUP_ATTEMPTS = 20
_RECONNECT_INITIAL_SECONDS = 0.25
_RECONNECT_MAX_SECONDS = 5.0
_CAPTURE_METRIC_WINDOW_SECONDS = 2.0


def _next_write_slot(published_slot: int, protected_slots_mask: int) -> int | None:
    """Find a free slot without touching the current image or any borrower."""
    for slot in range(_FRAME_SLOT_COUNT):
        if slot != published_slot and not (protected_slots_mask & (1 << slot)):
            return slot
    return None


class _CaptureTimingWindow:
    def __init__(self) -> None:
        self.values = {
            "read_ms": [],
            "normalize_ms": [],
            "shared_publish_ms": [],
        }

    def add(self, *, read_ms: float, normalize_ms: float, shared_publish_ms: float) -> None:
        self.values["read_ms"].append(round(float(read_ms), 3))
        self.values["normalize_ms"].append(round(float(normalize_ms), 3))
        self.values["shared_publish_ms"].append(round(float(shared_publish_ms), 3))

    def take(self) -> dict[str, list[float]]:
        payload = self.values
        self.values = {name: [] for name in payload}
        return payload


def _capture_cpu_per_frame(
    previous: tuple[int, int, int], current: tuple[int, int, int]
) -> dict[str, float] | None:
    """Report actual child-process CPU, including native decoder threads."""
    frames = current[2] - previous[2]
    if frames <= 0:
        return None
    return {
        "all_threads_ms": round((current[0] - previous[0]) / (frames * 1e6), 3),
        "caller_thread_ms": round((current[1] - previous[1]) / (frames * 1e6), 3),
    }


class _CaptureFreshnessMeter:
    """Measure camera delivery/freshness without retaining another full frame."""

    def __init__(self, *, started_at: float, window_seconds: float = _CAPTURE_METRIC_WINDOW_SECONDS) -> None:
        self.started_at = float(started_at)
        self.window_started_at = float(started_at)
        self.window_seconds = max(0.1, float(window_seconds))
        self.total_frames = 0
        self.unique_frames = 0
        self.repeated_frames = 0
        self.max_repeat_run = 0
        self._window_frames = 0
        self._window_unique_frames = 0
        self._repeat_run = 0
        self._last_signature: int | None = None

    @staticmethod
    def _signature(frame: np.ndarray) -> int:
        height, width = frame.shape[:2]
        row_step = max(1, height // 32)
        column_step = max(1, width // 32)
        sample = np.ascontiguousarray(frame[::row_step, ::column_step])
        return int(zlib.crc32(sample))

    def update(self, frame: np.ndarray, captured_at: float) -> dict[str, float | int] | None:
        signature = self._signature(frame)
        repeated = self._last_signature is not None and signature == self._last_signature
        self._last_signature = signature
        self.total_frames += 1
        self._window_frames += 1
        if repeated:
            self.repeated_frames += 1
            self._repeat_run += 1
            self.max_repeat_run = max(self.max_repeat_run, self._repeat_run)
        else:
            self.unique_frames += 1
            self._window_unique_frames += 1
            self._repeat_run = 0

        window_elapsed = max(0.0, float(captured_at) - self.window_started_at)
        if window_elapsed < self.window_seconds:
            return None
        total_elapsed = max(0.001, float(captured_at) - self.started_at)
        payload: dict[str, float | int] = {
            "current_delivered_fps": round(self._window_frames / window_elapsed, 2),
            "delivered_fps": round(self.total_frames / total_elapsed, 2),
            "current_unique_fps": round(self._window_unique_frames / window_elapsed, 2),
            "unique_fps": round(self.unique_frames / total_elapsed, 2),
            "total_frames": self.total_frames,
            "unique_frames": self.unique_frames,
            "repeated_frames": self.repeated_frames,
            "repeat_ratio": round(self.repeated_frames / self.total_frames, 4),
            "max_repeat_run": self.max_repeat_run,
        }
        self.window_started_at = float(captured_at)
        self._window_frames = 0
        self._window_unique_frames = 0
        return payload


def _put_latest(channel: Any, payload: dict[str, Any]) -> None:
    """Best-effort bounded-channel write, replacing obsolete telemetry."""
    try:
        channel.put_nowait(payload)
        return
    except queue.Full:
        pass
    except Exception:
        return
    try:
        channel.get_nowait()
    except Exception:
        pass
    try:
        channel.put_nowait(payload)
    except Exception:
        pass


def _read_capture_frame(capture: Any, destination: np.ndarray | None) -> tuple[bool, np.ndarray | None]:
    """Let OpenCV decode into an unpublished ring slot when one is available."""
    if destination is None:
        return capture.read()
    try:
        return capture.read(image=destination)
    except (TypeError, cv2.error):
        # Older capture interfaces can reject the optional output argument.
        return capture.read()


def _fill_ring_slot(destination: np.ndarray, frame: np.ndarray) -> None:
    """Copy only when OpenCV did not use the requested output layout."""
    if frame.ctypes.data != destination.ctypes.data or frame.strides != destination.strides:
        destination[:] = frame


def _handle_control_command(camera_index: int, request: dict[str, Any]) -> dict[str, Any]:
    """Run one V4L2 control operation inside the process that owns capture."""
    from pipeline.production.cameras.camera_controls import (
        list_camera_controls,
        read_camera_control,
        set_camera_control,
        write_camera_control,
    )

    action = str(request.get("action", ""))
    name = str(request.get("name", ""))
    if action == "list":
        result: Any = list_camera_controls(camera_index)
    elif action == "read":
        if not name:
            raise ValueError("Camera control name is required")
        result = read_camera_control(camera_index, name)
    elif action in {"set", "write"}:
        if not name:
            raise ValueError("Camera control name is required")
        value = request.get("value")
        if action == "set":
            set_camera_control(camera_index, name, value)
        else:
            write_camera_control(camera_index, name, value)
        result = read_camera_control(camera_index, name)
    else:
        raise ValueError(f"Unsupported camera control action: {action}")
    return {"id": request.get("id"), "ok": True, "result": result}


def _drain_control_commands(
    camera_index: int,
    command_queue: Any,
    response_queue: Any,
) -> None:
    while True:
        try:
            request = command_queue.get_nowait()
        except queue.Empty:
            return
        try:
            response = _handle_control_command(camera_index, request)
        except Exception as exc:
            response = {
                "id": request.get("id"),
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        try:
            response_queue.put(response, timeout=0.1)
        except (queue.Full, OSError, ValueError):
            return


def _open_valid_camera(
    camera_index: int,
    camera_cfg: Any,
    stop_event: Any,
    native_yuyv: bool = False,
) -> tuple[Any, np.ndarray, Any] | None:
    """Open and probe a configured camera, remaining responsive to shutdown."""
    if sys.platform.startswith("linux"):
        from pipeline.production.cameras.linux_camera_capture import normalize_frame, open_linux_camera

        opened = open_linux_camera(camera_index, camera_cfg, native_yuyv=native_yuyv)
        if opened is None:
            return None
        capture, frame, negotiation = opened
        if native_yuyv and frame.ndim == 3 and frame.shape[2] == 2:
            normalized = frame
        else:
            normalized = normalize_frame(frame, camera_cfg)
        return capture, normalized, (negotiation, time.monotonic())

    from pipeline.production.cameras.camera_capture import (
        frame_has_signal,
        normalize_camera_frame,
        open_video_capture,
    )

    candidate = None
    try:
        candidate, negotiation = open_video_capture(camera_index, camera_cfg)
        if not candidate.isOpened():
            candidate.release()
            return None
        for _ in range(10):
            if stop_event.is_set():
                candidate.release()
                return None
            ok, raw_frame = candidate.read()
            captured_at = time.monotonic()
            if ok and raw_frame is not None and raw_frame.size:
                frame = normalize_camera_frame(raw_frame, camera_cfg)
                if frame_has_signal(frame):
                    return candidate, frame, (negotiation, captured_at)
            stop_event.wait(0.02)
    except Exception:
        if candidate is not None:
            try:
                candidate.release()
            except Exception:
                pass
        raise
    if candidate is not None:
        candidate.release()
    return None


def _camera_reader_child(
    camera_index: int,
    config_payload: dict[str, Any],
    ready_queue: Any,
    error_queue: Any,
    metrics_queue: Any,
    command_queue: Any,
    response_queue: Any,
    stop_event: Any,
    frame_event: Any,
    published_seq: Any,
    published_slot: Any,
    published_at_ns: Any,
    protected_slots_mask: Any,
    metadata_lock: Any,
    native_yuyv: bool = False,
) -> None:
    """Capture-process entry point.  Must stay module-level for ``spawn``."""
    from pipeline.production.config import load_config_payload
    if sys.platform.startswith("linux"):
        from pipeline.production.cameras.linux_camera_capture import (
            normalize_frame as normalize_camera_frame,
        )
    else:
        from pipeline.production.cameras.camera_capture import normalize_camera_frame

    capture = None
    region: shared_memory.SharedMemory | None = None
    try:
        camera_cfg = load_config_payload(config_payload).camera
        opened = None
        delay = _RECONNECT_INITIAL_SECONDS
        for attempt in range(1, _STARTUP_ATTEMPTS + 1):
            if stop_event.is_set():
                return
            try:
                opened = _open_valid_camera(camera_index, camera_cfg, stop_event, native_yuyv)
            except Exception as exc:
                _put_latest(
                    metrics_queue,
                    {
                        "camera_connection_state": "connecting",
                        "camera_last_error": f"{type(exc).__name__}: {exc}",
                        "camera_reconnect_attempts": attempt,
                    },
                )
            if opened is not None:
                break
            stop_event.wait(delay)
            delay = min(_RECONNECT_MAX_SECONDS, delay * 2.0)
        if opened is None:
            error_queue.put_nowait(
                f"Camera {camera_index} reader could not open a valid stream after "
                f"{_STARTUP_ATTEMPTS} attempts"
            )
            return

        capture, first_frame, open_info = opened
        negotiation, first_captured_at = open_info
        frame_shape = tuple(int(value) for value in first_frame.shape)
        frame_dtype = first_frame.dtype
        frame_nbytes = int(first_frame.nbytes)
        region = shared_memory.SharedMemory(
            create=True,
            size=_FRAME_SLOT_COUNT * frame_nbytes,
        )
        slots = np.ndarray(
            (_FRAME_SLOT_COUNT, *frame_shape),
            dtype=frame_dtype,
            buffer=region.buf,
        )
        slots[0][:] = first_frame
        with metadata_lock:
            published_slot.value = 0
            published_at_ns.value = int(first_captured_at * 1_000_000_000)
            published_seq.value = 1
        frame_event.set()

        negotiation_payload = (
            dict(negotiation)
            if isinstance(negotiation, dict)
            else asdict(negotiation)
            if negotiation is not None
            else None
        )
        native_yuyv_active = bool(
            native_yuyv
            and len(frame_shape) == 3
            and frame_shape[2] == 2
            and isinstance(negotiation_payload, dict)
            and negotiation_payload.get("pixel_format") == "YUYV/uint8/HWC2"
        )
        ready_queue.put_nowait(
            {
                "shm_name": region.name,
                "frame_shape": list(frame_shape),
                "frame_dtype": frame_dtype.str,
                "fps": float(capture.get(5) or 30.0),
                "width": frame_shape[1],
                "height": frame_shape[0],
                "native_yuyv_requested": bool(native_yuyv),
                "native_yuyv_active": native_yuyv_active,
                "capture_info": negotiation_payload,
            }
        )
        _put_latest(metrics_queue, {"camera_connection_state": "connected"})
        freshness_meter = _CaptureFreshnessMeter(started_at=first_captured_at)
        timing_window = _CaptureTimingWindow()
        freshness_meter.update(first_frame, first_captured_at)
        cpu_at = (time.process_time_ns(), time.thread_time_ns(), freshness_meter.total_frames)

        def cpu_window() -> dict[str, float] | None:
            nonlocal cpu_at
            now = (time.process_time_ns(), time.thread_time_ns(), freshness_meter.total_frames)
            costs = _capture_cpu_per_frame(cpu_at, now)
            cpu_at = now
            return costs

        ring_no_free_slots = 0
        profile = camera_cfg.active_profile()
        direct_read = not (profile.flip_vertical or profile.flip_horizontal)

        next_seq = 2
        failures = 0
        reconnect_attempts = 0
        while not stop_event.is_set():
            _drain_control_commands(camera_index, command_queue, response_queue)
            # Reserve an unpublished, unleased slot before blocking on the
            # next camera frame. Protected parent slots are never overwritten.
            with metadata_lock:
                write_slot = _next_write_slot(
                    int(published_slot.value), int(protected_slots_mask.value),
                )
            read_destination = slots[write_slot] if direct_read and write_slot is not None else None
            read_started = time.perf_counter()
            try:
                ok, raw_frame = _read_capture_frame(capture, read_destination)
            except Exception:
                ok, raw_frame = False, None
            read_ms = (time.perf_counter() - read_started) * 1000.0
            captured_at = time.monotonic()
            layout_error = None
            if ok and raw_frame is not None and raw_frame.size:
                if raw_frame.shape != frame_shape or raw_frame.dtype != frame_dtype:
                    layout_error = (
                        f"Camera {camera_index} changed frame layout from "
                        f"{frame_shape}/{frame_dtype} to {raw_frame.shape}/{raw_frame.dtype}"
                    )
            read_problem = not ok or raw_frame is None or not raw_frame.size or layout_error is not None
            if read_problem:
                failures = (
                    _READ_FAILURES_BEFORE_RECONNECT
                    if layout_error is not None
                    else failures + 1
                )
                if layout_error is not None:
                    _put_latest(
                        metrics_queue,
                        {
                            "camera_connection_state": "reconnecting",
                            "camera_last_error": layout_error,
                        },
                    )
                if failures < _READ_FAILURES_BEFORE_RECONNECT:
                    stop_event.wait(0.05)
                    continue
                try:
                    capture.release()
                except Exception:
                    pass
                capture = None
                _put_latest(metrics_queue, {"camera_connection_state": "reconnecting"})
                delay = _RECONNECT_INITIAL_SECONDS
                while not stop_event.is_set():
                    reconnect_attempts += 1
                    stop_event.wait(delay)
                    if stop_event.is_set():
                        break
                    try:
                        reopened = _open_valid_camera(camera_index, camera_cfg, stop_event, native_yuyv)
                    except Exception as exc:
                        reopened = None
                        _put_latest(
                            metrics_queue,
                            {
                                "camera_connection_state": "reconnecting",
                                "camera_last_error": f"{type(exc).__name__}: {exc}",
                                "camera_reconnect_attempts": reconnect_attempts,
                            },
                        )
                    if reopened is not None:
                        candidate, recovered, recovered_info = reopened
                        if recovered.shape == frame_shape and recovered.dtype == frame_dtype:
                            capture = candidate
                            raw_frame = recovered
                            captured_at = float(recovered_info[1])
                            ok = True
                            failures = 0
                            _put_latest(
                                metrics_queue,
                                {
                                    "camera_connection_state": "connected",
                                    "camera_reconnects": 1,
                                    "camera_reconnect_attempts": reconnect_attempts,
                                },
                            )
                            break
                        candidate.release()
                        if (
                            native_yuyv
                            and len(frame_shape) == 3
                            and len(recovered.shape) == 3
                            and recovered.shape[2] != frame_shape[2]
                        ):
                            error_queue.put_nowait(
                                f"Camera {camera_index} changed pixel format from "
                                f"{frame_shape}/{frame_dtype} to {recovered.shape}/{recovered.dtype}; "
                                "restart required to allocate a new frame ring"
                            )
                            return
                        _put_latest(
                            metrics_queue,
                            {
                                "camera_connection_state": "reconnecting",
                                "camera_last_error": (
                                    f"Camera {camera_index} changed frame layout from "
                                    f"{frame_shape}/{frame_dtype} to {recovered.shape}/{recovered.dtype}"
                                ),
                            },
                        )
                    delay = min(_RECONNECT_MAX_SECONDS, delay * 2.0)
                if capture is None:
                    if stop_event.is_set():
                        break
                    error_queue.put_nowait(f"Camera {camera_index} could not reconnect")
                    return
                frame = raw_frame
                normalize_ms = 0.0
            else:
                failures = 0
                if direct_read:
                    # The active profile has no flips; normalization is an
                    # identity transform. Keep the original pixel buffer.
                    frame = raw_frame
                    normalize_ms = 0.0
                else:
                    normalize_started = time.perf_counter()
                    frame = normalize_camera_frame(raw_frame, camera_cfg)
                    normalize_ms = (time.perf_counter() - normalize_started) * 1000.0

            if write_slot is None:
                # Capture must never wait for a consumer. A slow inference or
                # preview consumer already implies latest-frame dropping, so
                # dropping this unpublished ring write preserves freshness and
                # keeps the camera process alive under backpressure.
                ring_no_free_slots += 1
                # Sequence IDs count captured frames, not only publications.
                # The next published frame now exposes this loss to the
                # parent's independent sequence-gap accounting as well.
                next_seq += 1
                freshness_metrics = freshness_meter.update(frame, captured_at)
                if freshness_metrics is not None:
                    _put_latest(
                        metrics_queue,
                        {
                            "capture_freshness": freshness_metrics,
                            "capture_timings": timing_window.take(),
                            "capture_cpu": cpu_window(),
                            "ring_no_free_slots": ring_no_free_slots,
                        },
                    )
                continue
            publish_started = time.perf_counter()
            _fill_ring_slot(slots[write_slot], frame)
            with metadata_lock:
                published_slot.value = write_slot
                published_at_ns.value = int(captured_at * 1_000_000_000)
                published_seq.value = next_seq
            publish_ms = (time.perf_counter() - publish_started) * 1000.0
            timing_window.add(
                read_ms=read_ms,
                normalize_ms=normalize_ms,
                shared_publish_ms=publish_ms,
            )
            next_seq += 1
            frame_event.set()
            freshness_metrics = freshness_meter.update(frame, captured_at)
            if freshness_metrics is not None:
                _put_latest(
                    metrics_queue,
                    {
                        "capture_freshness": freshness_metrics,
                        "capture_timings": timing_window.take(),
                        "capture_cpu": cpu_window(),
                        "ring_no_free_slots": ring_no_free_slots,
                    },
                )
    except Exception as exc:
        try:
            error_queue.put_nowait(f"{type(exc).__name__}: {exc}")
        except Exception:
            pass
    finally:
        if capture is not None:
            try:
                capture.release()
            except Exception:
                pass
        if region is not None:
            region.close()


class CameraReaderProcess:
    """Parent-side lifecycle and latest-frame access for one camera process."""

    def __init__(
        self,
        camera_index: int,
        config_payload: dict[str, Any],
        *,
        native_yuyv: bool = False,
        startup_timeout: float = 60.0,
    ) -> None:
        self.camera_index = int(camera_index)
        self.startup_timeout = float(startup_timeout)
        context = multiprocessing.get_context("spawn")
        self._ready_queue = context.Queue(maxsize=1)
        self._error_queue = context.Queue(maxsize=4)
        self._metrics_queue = context.Queue(maxsize=8)
        self._command_queue = context.Queue(maxsize=8)
        self._response_queue = context.Queue(maxsize=8)
        self._stop_event = context.Event()
        self._frame_event = context.Event()
        self._published_seq = context.RawValue("Q", 0)
        self._published_slot = context.RawValue("i", _NO_SLOT)
        self._published_at_ns = context.RawValue("Q", 0)
        self._protected_slots_mask = context.RawValue("I", 0)
        self._metadata_lock = context.Lock()
        self._process = context.Process(
            target=_camera_reader_child,
            args=(
                self.camera_index,
                config_payload,
                self._ready_queue,
                self._error_queue,
                self._metrics_queue,
                self._command_queue,
                self._response_queue,
                self._stop_event,
                self._frame_event,
                self._published_seq,
                self._published_slot,
                self._published_at_ns,
                self._protected_slots_mask,
                self._metadata_lock,
                bool(native_yuyv),
            ),
            daemon=True,
            name=f"camera-reader-{self.camera_index}",
        )
        self._region: shared_memory.SharedMemory | None = None
        self._slots: np.ndarray | None = None
        self._started = False
        self._stopped = False
        self._stop_lock = threading.Lock()
        self._lease_condition = threading.Condition()
        self._active_leases = 0
        self._pin_counts: dict[int, int] = {}
        self._command_lock = threading.Lock()
        self._next_command_id = 1
        self.last_copy_ms = 0.0

    def start(self) -> dict[str, Any]:
        if self._stop_event.is_set():
            raise RuntimeError(f"Camera {self.camera_index} reader was stopped before startup")
        self._process.start()
        self._started = True
        deadline = time.monotonic() + self.startup_timeout
        payload = None
        error = None
        while time.monotonic() < deadline and not self._stop_event.is_set():
            try:
                payload = self._ready_queue.get(timeout=0.1)
                break
            except queue.Empty:
                error = self.check_error()
                if error is not None or not self._process.is_alive():
                    break
        if payload is None:
            self.stop()
            detail = f": {error}" if error else ""
            raise RuntimeError(
                f"Camera {self.camera_index} reader did not become ready within "
                f"{self.startup_timeout:.0f}s{detail}"
            )
        self._region = shared_memory.SharedMemory(name=str(payload["shm_name"]))
        shape = tuple(int(value) for value in payload["frame_shape"])
        dtype = np.dtype(payload["frame_dtype"])
        self._slots = np.ndarray(
            (_FRAME_SLOT_COUNT, *shape),
            dtype=dtype,
            buffer=self._region.buf,
        )
        return payload

    def _reserve_latest(
        self,
        last_seq: int,
    ) -> tuple[np.ndarray | None, int, float, int | None]:
        if self._slots is None:
            return None, last_seq, 0.0, None
        with self._metadata_lock:
            sequence = int(self._published_seq.value)
            slot = int(self._published_slot.value)
            if sequence <= last_seq or slot == _NO_SLOT:
                return None, last_seq, 0.0, None
            captured_at = float(self._published_at_ns.value) / 1_000_000_000.0
            self._pin_counts[slot] = self._pin_counts.get(slot, 0) + 1
            self._protected_slots_mask.value |= 1 << slot
            return self._slots[slot], sequence, captured_at, slot

    def _clear_reserved_slot(self, slot: int) -> None:
        with self._metadata_lock:
            count = self._pin_counts.get(slot, 0)
            if count <= 1:
                self._pin_counts.pop(slot, None)
                self._protected_slots_mask.value &= ~(1 << slot)
            else:
                self._pin_counts[slot] = count - 1

    def _release_reserved_slot(self, slot: int) -> None:
        with self._lease_condition:
            self._clear_reserved_slot(slot)
            self._active_leases = max(0, self._active_leases - 1)
            self._lease_condition.notify_all()

    def _borrow_latest(self, last_seq: int) -> tuple[FrameLease | None, int, float]:
        with self._lease_condition:
            # A few independent pins let the next frame prepare while the
            # engine/preview still uses the previous one. Reserve one free
            # writer slot; never turn slow consumers into an unbounded queue.
            if self._stopped or self._active_leases >= _MAX_ACTIVE_LEASES:
                return None, last_seq, 0.0
            frame, sequence, captured_at, slot = self._reserve_latest(last_seq)
            if frame is None or slot is None:
                return None, last_seq, 0.0
            # Consumers receive a borrowed read-only view. A fresh subview is
            # created on each borrow, so this does not change the writer's
            # child-owned ndarray flags.
            frame.flags.writeable = False
            self._active_leases += 1
        lease = FrameLease(frame, lambda: self._release_reserved_slot(slot))
        return lease, sequence, captured_at

    def _copy_latest(self, last_seq: int) -> tuple[np.ndarray | None, int, float]:
        with self._lease_condition:
            while self._active_leases:
                self._lease_condition.wait(timeout=0.1)
            frame, sequence, captured_at, slot = self._reserve_latest(last_seq)
            if frame is None or slot is None:
                return None, last_seq, 0.0
            try:
                copy_started = time.perf_counter()
                copied = frame.copy()
                self.last_copy_ms = (time.perf_counter() - copy_started) * 1000.0
            finally:
                self._clear_reserved_slot(slot)
        return copied, sequence, captured_at

    def wait_frame(
        self,
        last_seq: int,
        *,
        timeout: float = 0.1,
    ) -> tuple[np.ndarray | None, int, float]:
        frame, sequence, captured_at = self._copy_latest(last_seq)
        if frame is not None:
            return frame, sequence, captured_at
        self._frame_event.clear()
        frame, sequence, captured_at = self._copy_latest(last_seq)
        if frame is not None:
            return frame, sequence, captured_at
        self._frame_event.wait(max(0.0, timeout))
        return self._copy_latest(last_seq)

    def wait_frame_lease(
        self,
        last_seq: int,
        *,
        timeout: float = 0.1,
    ) -> tuple[FrameLease | None, int, float]:
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            lease, sequence, captured_at = self._borrow_latest(last_seq)
            if lease is not None:
                return lease, sequence, captured_at
            if self._stopped:
                return None, last_seq, 0.0
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return None, last_seq, 0.0

            self._frame_event.clear()
            lease, sequence, captured_at = self._borrow_latest(last_seq)
            if lease is not None:
                return lease, sequence, captured_at
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return None, last_seq, 0.0

            # Only wait for a released lease if the bounded pin limit was
            # reached. Otherwise sleep for a new camera frame, not for work
            # on the previous frame to finish.
            with self._lease_condition:
                if self._active_leases >= _MAX_ACTIVE_LEASES:
                    self._lease_condition.wait(timeout=remaining)
                    continue
            self._frame_event.wait(remaining)

    def drain_metrics(self) -> list[dict[str, Any]]:
        payloads: list[dict[str, Any]] = []
        while True:
            try:
                payloads.append(self._metrics_queue.get_nowait())
            except queue.Empty:
                return payloads

    def check_error(self) -> str | None:
        try:
            return str(self._error_queue.get_nowait())
        except queue.Empty:
            return None

    def camera_controls(self, *, timeout: float = 4.0) -> list[dict[str, Any]]:
        result = self._command({"action": "list"}, timeout=timeout)
        return list(result)

    def read_control(self, name: str, *, timeout: float = 4.0) -> int | float:
        result = self._command({"action": "read", "name": str(name)}, timeout=timeout)
        if not isinstance(result, (int, float)):
            raise RuntimeError(f"Camera control '{name}' returned an invalid value")
        return result

    def write_control(
        self,
        name: str,
        value: int | float | bool,
        *,
        trusted: bool = False,
        timeout: float = 4.0,
    ) -> int | float:
        result = self._command(
            {
                "action": "write" if trusted else "set",
                "name": str(name),
                "value": value,
            },
            timeout=timeout,
        )
        if not isinstance(result, (int, float)):
            raise RuntimeError(f"Camera control '{name}' returned an invalid readback")
        return result

    def _command(self, request: dict[str, Any], *, timeout: float) -> Any:
        if not self._started or self._stopped or not self._process.is_alive():
            raise RuntimeError(f"Camera {self.camera_index} reader is not running")
        with self._command_lock:
            request_id = self._next_command_id
            self._next_command_id += 1
            payload = {**request, "id": request_id}
            try:
                self._command_queue.put(payload, timeout=max(0.1, min(timeout, 1.0)))
            except queue.Full as exc:
                raise TimeoutError(f"Camera {self.camera_index} control queue is busy") from exc
            deadline = time.monotonic() + max(0.1, float(timeout))
            while time.monotonic() < deadline:
                if not self._process.is_alive():
                    raise RuntimeError(f"Camera {self.camera_index} reader stopped during control request")
                try:
                    response = self._response_queue.get(
                        timeout=min(0.1, max(0.0, deadline - time.monotonic()))
                    )
                except queue.Empty:
                    continue
                if int(response.get("id", -1)) != request_id:
                    continue
                if not bool(response.get("ok")):
                    raise RuntimeError(str(response.get("error") or "Camera control failed"))
                return response.get("result")
        raise TimeoutError(f"Camera {self.camera_index} control request timed out")

    def is_alive(self) -> bool:
        return self._process.is_alive()

    def stop(self) -> None:
        with self._stop_lock:
            if self._stopped:
                return
            with self._lease_condition:
                self._stopped = True
                self._lease_condition.notify_all()
            self._stop_event.set()
            self._frame_event.set()
            if self._started:
                self._process.join(timeout=5.0)
                if self._process.is_alive():
                    self._process.kill()
                    self._process.join(timeout=2.0)
            if self._region is not None:
                with self._lease_condition:
                    drain_deadline = time.monotonic() + 2.0
                    while self._active_leases and time.monotonic() < drain_deadline:
                        self._lease_condition.wait(timeout=0.1)
                    leases_drained = self._active_leases == 0
                if leases_drained:
                    try:
                        self._region.close()
                    finally:
                        try:
                            self._region.unlink()
                        except FileNotFoundError:
                            pass
                    self._region = None
                    self._slots = None
                else:
                    # Unmapping a borrowed NumPy view can invalidate memory in
                    # another thread. Remove the shared-memory name so the OS
                    # can reclaim it later, but keep this reader and mapping
                    # alive for the outstanding lease's lifetime.
                    logger.error(
                        "Camera %d shutdown timed out with %d frame lease(s) still held; "
                        "leaving the mapping open for safe deferred cleanup",
                        self.camera_index,
                        self._active_leases,
                    )
                    try:
                        self._region.unlink()
                    except FileNotFoundError:
                        pass
            for channel in (
                self._ready_queue,
                self._error_queue,
                self._metrics_queue,
                self._command_queue,
                self._response_queue,
            ):
                try:
                    channel.close()
                    channel.join_thread()
                except (OSError, ValueError):
                    pass

    def __enter__(self) -> "CameraReaderProcess":
        self.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self.stop()
