from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Any, Callable, Mapping

import cv2
import numpy as np

from pipeline.cameras.frame_lease import FrameLease
from pipeline.cameras.native_yuyv import prepare_recording_frame_native
from pipeline.cameras.yuyv import is_yuyv_frame, yuyv_to_bgr
from pipeline.runtime.types import PersonTrack
from pipeline.detection.prepare import (
    detector_to_original_xyxy,
    detector_to_original_xyxy_batch,
)
from pipeline.preview.publish import resize_preview
from pipeline.recognition.live import RecognitionSnapshot
from pipeline.recording.ipc import RecordingStreamWriter, REQUEST_FILENAME


@dataclass(frozen=True, slots=True)
class RecordingPublishItem:
    slot_id: str
    frame_index: int
    captured_at: float
    frame: np.ndarray | None
    source_frame_size: tuple[int, int]
    snapshots: tuple[RecognitionSnapshot, ...]
    engine_run_id: str | None = None
    dispatch_id: str | None = None
    recording_available: bool = True
    recording_unavailable_reason: str | None = None
    detector_signal: Mapping[str, Any] | None = None
    tracker_lifecycle: Mapping[str, Any] | None = None
    exposure: Mapping[str, Any] | None = None
    lease: FrameLease | None = None
    person_tracks: tuple[PersonTrack, ...] = ()
    detection_rows: np.ndarray | None = None
    detection_frame_shape: tuple[int, int] | None = None

    def release(self) -> None:
        if self.lease is not None:
            self.lease.release()

    def track_payloads(self) -> list[dict[str, Any]]:
        """Keep Passage's tracker inputs, enriched with available face evidence."""
        payloads = {snapshot.track_id: snapshot.payload() for snapshot in self.snapshots}
        for track in self.person_tracks:
            if track.track_id in payloads:
                if track.appearance is not None:
                    payloads[track.track_id]["appearance"] = track.appearance
                continue
            payloads[track.track_id] = {
                "track_id": track.track_id,
                "frame_index": self.frame_index,
                "timestamp_ms": self.captured_at * 1000.0,
                "bbox": list(track.bbox),
                "confidence": track.confidence,
                "pose_keypoints": track.pose_keypoints,
                "pose_direction": track.pose_direction,
                "decision_reason": "No recognition snapshot for this frame",
                "track_association": {
                    "stage": track.association_stage,
                    "cost": track.association_cost,
                    "margin": track.association_margin,
                    "reciprocal": track.association_reciprocal,
                },
            }
            if track.appearance is not None:
                payloads[track.track_id]["appearance"] = track.appearance
        return list(payloads.values())

    def compact_track_snapshot(self) -> dict[str, Any]:
        """Lightweight 30 FPS track/bbox/pose snapshot carried on skipped video frames."""
        tracks: list[dict[str, Any]] = []
        if self.person_tracks:
            for track in self.person_tracks:
                entry: dict[str, Any] = {
                    "track_id": track.track_id,
                    "bbox": [round(float(v), 1) for v in track.bbox],
                    "confidence": round(float(track.confidence), 4),
                }
                if track.pose_keypoints is not None:
                    entry["pose_keypoints"] = track.pose_keypoints
                if track.pose_direction is not None:
                    entry["pose_direction"] = track.pose_direction
                if track.appearance is not None:
                    entry["appearance"] = track.appearance
                tracks.append(entry)
        elif self.snapshots:
            for snap in self.snapshots:
                p = snap.payload()
                entry = {
                    "track_id": p["track_id"],
                    "bbox": [round(float(v), 1) for v in p["bbox"]],
                    "confidence": round(float(p["confidence"]), 4),
                }
                if p.get("pose_keypoints") is not None:
                    entry["pose_keypoints"] = p["pose_keypoints"]
                if p.get("pose_direction") is not None:
                    entry["pose_direction"] = p["pose_direction"]
                tracks.append(entry)
        payload: dict[str, Any] = {
            "frame_index": self.frame_index,
            "captured_at_ns": int(self.captured_at * 1_000_000_000),
            "tracks": tracks,
        }
        if self.dispatch_id:
            payload["dispatch_id"] = self.dispatch_id
        return payload


def tracker_lifecycle_snapshot(tracker: object) -> dict[str, list[int]]:
    """Return anonymous production tracker membership for recording evidence."""

    def ids(name: str) -> list[int]:
        tracks = getattr(tracker, name, ())
        output: set[int] = set()
        for track in tracks if tracks is not None else ():
            track_id = getattr(track, "track_id", None)
            if isinstance(track_id, (int, np.integer)):
                output.add(int(track_id))
        return sorted(output)

    return {
        "active_track_ids": ids("tracked_stracks"),
        "lost_track_ids": ids("lost_stracks"),
    }


class RecordingPublisher:
    """Latest-only publisher for clean, higher-detail recorder frames.

    The engine gives this worker a borrowed clean camera frame while the same
    frame is already pinned for the active inference batch. Unrequested frames
    are released before resizing or serializing metadata. The 960x540 resize,
    shared-memory copy, and metadata serialization all happen here, so recorder
    quality stays unchanged without extending the normal inference hot path.
    """

    def __init__(
        self,
        slot_ids: tuple[str, ...],
        *,
        ipc_dir: Path,
        max_width: int = 960,
        max_height: int = 540,
        timing_callback: Callable[[float], None] | None = None,
        prepare_timing_callback: Callable[[float], None] | None = None,
    ) -> None:
        self.slot_ids = slot_ids
        self.max_width = int(max_width)
        self.max_height = int(max_height)
        self._request_path = Path(ipc_dir) / REQUEST_FILENAME
        self._last_request_token = 0
        self._resize_buffers: dict[str, np.ndarray] = {}
        self.timing_callback = timing_callback
        self.prepare_timing_callback = prepare_timing_callback
        self.writers = {
            slot_id: RecordingStreamWriter(
                slot_id,
                ipc_dir=ipc_dir,
                max_width=max_width,
                max_height=max_height,
            )
            for slot_id in slot_ids
        }
        self.last_frame_indices = {slot_id: -1 for slot_id in slot_ids}
        self._latest: dict[str, RecordingPublishItem] = {}
        self._skipped_tracks: dict[str, deque[dict[str, Any]]] = {
            slot_id: deque(maxlen=2) for slot_id in slot_ids
        }
        self._condition = threading.Condition()
        self._stop = False
        self._error: str | None = None
        self._error_lock = threading.Lock()
        self._unavailable_frames: dict[tuple[int, int, str], np.ndarray] = {}
        self._thread = threading.Thread(
            target=self._run,
            name="recording-publisher",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    @property
    def error(self) -> str | None:
        with self._error_lock:
            return self._error

    def submit(self, item: RecordingPublishItem) -> None:
        self.submit_batch((item,))

    def submit_batch(self, items: tuple[RecordingPublishItem, ...] | list[RecordingPublishItem]) -> None:
        replaced: list[RecordingPublishItem] = []
        with self._condition:
            if self._stop:
                for item in items:
                    item.release()
                return
            for item in items:
                previous = self._latest.get(item.slot_id)
                if previous is not None:
                    replaced.append(previous)
                self._latest[item.slot_id] = item
            self._condition.notify()
        for item in replaced:
            item.release()

    def close(self) -> None:
        pending: list[RecordingPublishItem]
        with self._condition:
            self._stop = True
            pending = list(self._latest.values())
            self._latest = {}
            self._condition.notify_all()
        if self._thread.ident is not None:
            self._thread.join(timeout=2.0)
        for item in pending:
            item.release()
        for writer in self.writers.values():
            writer.close()

    def _unavailable_frame(
        self,
        source_frame_size: tuple[int, int],
        reason: str | None,
    ) -> np.ndarray:
        source_width, source_height = (int(value) for value in source_frame_size)
        if source_width <= 0 or source_height <= 0:
            raise ValueError("Recording source dimensions must be positive")
        scale = min(
            1.0,
            self.max_width / source_width,
            self.max_height / source_height,
        )
        width = max(1, round(source_width * scale))
        height = max(1, round(source_height * scale))
        reason_key = str(reason or "unavailable").strip().casefold()
        key = (width, height, reason_key)
        frame = self._unavailable_frames.get(key)
        if frame is None:
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            if reason_key == "low_light":
                lines = ("INSIDE CAMERA NOT RECORDED", "LOW LIGHT")
            else:
                lines = (
                    "CAMERA NOT RECORDED",
                    reason_key.replace("_", " ").upper(),
                )
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = max(0.35, min(1.0, width / 900.0))
            thickness = max(1, round(font_scale * 2.0))
            line_gap = max(10, round(height * 0.05))
            sizes = [
                cv2.getTextSize(line, font, font_scale, thickness)[0]
                for line in lines
            ]
            block_height = sum(text_height for _, text_height in sizes) + line_gap
            y = max(sizes[0][1], (height - block_height) // 2 + sizes[0][1])
            for line, (text_width, text_height) in zip(lines, sizes, strict=True):
                x = max(0, (width - text_width) // 2)
                cv2.putText(
                    frame,
                    line,
                    (x, y),
                    font,
                    font_scale,
                    (230, 230, 230),
                    thickness,
                    cv2.LINE_AA,
                )
                y += text_height + line_gap
            frame.setflags(write=False)
            self._unavailable_frames[key] = frame
        return frame

    def _run(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._stop or bool(self._latest),
                    timeout=0.25,
                )
                if self._stop:
                    return
                items = self._latest
                self._latest = {}
            request_token = 0
            try:
                request_token = self._request_path.stat().st_mtime_ns
            except FileNotFoundError:
                pass
            except OSError as exc:
                with self._error_lock:
                    self._error = f"{type(exc).__name__}: {exc}"
                for item in items.values():
                    item.release()
                continue
            if request_token == self._last_request_token:
                for item in items.values():
                    if item.recording_available:
                        buf = self._skipped_tracks.get(item.slot_id)
                        if buf is not None:
                            buf.append(item.compact_track_snapshot())
                    item.release()
                continue
            started = time.perf_counter()
            published_slots = set()
            for item in items.values():
                released_native_lease = False
                try:
                    prepare_started = time.perf_counter()
                    if item.recording_available:
                        if item.frame is None:
                            raise ValueError("Available recording item is missing its camera frame")
                        recording_frame = None
                        if (
                            is_yuyv_frame(item.frame)
                            and self.max_width == 960
                            and self.max_height == 540
                        ):
                            recording_frame = prepare_recording_frame_native(
                                item.frame,
                                dst=self._resize_buffers.get(item.slot_id),
                            )
                        if recording_frame is None:
                            source_frame = (
                                yuyv_to_bgr(item.frame)
                                if is_yuyv_frame(item.frame)
                                else item.frame
                            )
                            recording_frame, _scale = resize_preview(
                                source_frame,
                                max_width=self.max_width,
                                max_height=self.max_height,
                                dst=self._resize_buffers.get(item.slot_id),
                            )
                        if recording_frame is not item.frame:
                            self._resize_buffers[item.slot_id] = recording_frame
                    else:
                        recording_frame = self._unavailable_frame(
                            item.source_frame_size,
                            item.recording_unavailable_reason,
                        )
                    # Release the 1080p camera-ring lease as soon as the 960x540 copy is owned.
                    if item.frame is None or not np.shares_memory(recording_frame, item.frame):
                        item.release()
                        released_native_lease = True
                    if self.prepare_timing_callback is not None:
                        self.prepare_timing_callback(
                            (time.perf_counter() - prepare_started) * 1000.0
                        )
                    metadata = {
                        "source_frame_size": list(item.source_frame_size),
                        "tracks": (
                            item.track_payloads()
                            if item.recording_available
                            else []
                        ),
                        "request_token": request_token,
                        "recording_available": bool(item.recording_available),
                    }
                    if item.recording_unavailable_reason:
                        metadata["recording_unavailable_reason"] = (
                            item.recording_unavailable_reason
                        )
                    if item.detector_signal is not None:
                        metadata["detector_signal"] = dict(item.detector_signal)
                    if item.tracker_lifecycle is not None:
                        metadata["tracker_lifecycle"] = dict(item.tracker_lifecycle)
                    if item.exposure is not None:
                        metadata["exposure"] = dict(item.exposure)
                    if item.detection_rows is not None:
                        rows = item.detection_rows.copy()
                        if item.detection_frame_shape is not None:
                            source_width, source_height = item.source_frame_size
                            if len(rows) >= 6:
                                rows[:, :4] = detector_to_original_xyxy_batch(
                                    rows, item.detection_frame_shape,
                                    (source_height, source_width),
                                )
                            else:
                                for row in rows:
                                    row[:4] = detector_to_original_xyxy(
                                        row[:4], item.detection_frame_shape,
                                        (source_height, source_width),
                                    )
                        metadata["detections"] = rows.tolist()
                    if item.engine_run_id:
                        metadata["engine_run_id"] = item.engine_run_id
                        metadata["frame_key"] = (
                            f"{item.engine_run_id}:{item.slot_id}:{item.frame_index}"
                        )
                    if item.dispatch_id:
                        metadata["dispatch_id"] = item.dispatch_id
                    skipped = self._skipped_tracks.get(item.slot_id)
                    if skipped:
                        subframes = list(skipped)
                        skipped.clear()
                        if item.recording_available:
                            metadata["subframes"] = subframes
                    self.writers[item.slot_id].publish(
                        recording_frame,
                        frame_index=item.frame_index,
                        captured_at_ns=int(item.captured_at * 1_000_000_000),
                        metadata=metadata,
                    )
                except Exception as exc:
                    with self._error_lock:
                        self._error = f"{type(exc).__name__}: {exc}"
                    continue
                finally:
                    if not released_native_lease:
                        item.release()
                self.last_frame_indices[item.slot_id] = item.frame_index
                published_slots.add(item.slot_id)
            if published_slots == set(self.slot_ids):
                self._last_request_token = request_token
            if self.timing_callback is not None:
                self.timing_callback((time.perf_counter() - started) * 1000.0)
