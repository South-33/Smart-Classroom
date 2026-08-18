from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Callable, Iterable

import cv2
import numpy as np

from .recognition import RecognitionSnapshot
from ..body_pose import COCO_SKELETON
from ..frame_lease import FrameLease
from ..preview_ipc import PreviewStreamWriter


@dataclass(frozen=True, slots=True)
class PreviewItem:
    slot_id: str
    frame_index: int
    captured_at: float
    frame: np.ndarray
    snapshots: tuple[RecognitionSnapshot, ...]
    lease: FrameLease | None = None

    def release(self) -> None:
        if self.lease is not None:
            self.lease.release()


def resize_preview(
    frame: np.ndarray,
    *,
    max_width: int,
    max_height: int,
) -> tuple[np.ndarray, float]:
    height, width = frame.shape[:2]
    scale = min(1.0, max_width / max(1, width), max_height / max(1, height))
    if scale >= 1.0:
        return np.ascontiguousarray(frame), 1.0
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA), scale


def annotate_preview(
    frame: np.ndarray,
    snapshots: Iterable[RecognitionSnapshot],
    *,
    scale: float,
    copy: bool = True,
) -> np.ndarray:
    items = list(snapshots)
    if not items:
        return frame
    rendered = frame.copy() if copy else frame
    for snapshot in items:
        keypoints = snapshot.pose_keypoints
        if keypoints is not None:
            scaled_points = [
                (
                    int(round(point[0] * scale)),
                    int(round(point[1] * scale)),
                    float(point[2]),
                )
                for point in keypoints
            ]
            for first, second in COCO_SKELETON:
                if (
                    first >= len(scaled_points)
                    or second >= len(scaled_points)
                    or scaled_points[first][2] < 0.35
                    or scaled_points[second][2] < 0.35
                ):
                    continue
                cv2.line(
                    rendered,
                    scaled_points[first][:2],
                    scaled_points[second][:2],
                    (255, 170, 40),
                    1,
                    cv2.LINE_AA,
                )
            for x, y, confidence in scaled_points:
                if confidence >= 0.35:
                    cv2.circle(rendered, (x, y), 2, (255, 210, 80), -1, cv2.LINE_AA)
        x1, y1, x2, y2 = (
            int(round(value * scale))
            for value in snapshot.bbox
        )
        color = (70, 220, 120) if snapshot.is_known else (0, 190, 255)
        cv2.rectangle(rendered, (x1, y1), (x2, y2), color, 2)

        label_text = (
            f"{snapshot.label} #{snapshot.track_id}"
            if snapshot.pose_direction is None
            else f"{snapshot.label} #{snapshot.track_id} | {snapshot.pose_direction}"
        )
        font_scale = 0.54
        (text_w, text_h), baseline = cv2.getTextSize(
            label_text,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            1,
        )
        badge_x1 = max(0, x1)
        badge_y2 = max(text_h + 10, y1)
        badge_y1 = max(0, badge_y2 - text_h - 10)
        badge_x2 = min(rendered.shape[1], badge_x1 + text_w + 12)

        # High-contrast background badge with 2px border for outdoor/sun visibility
        cv2.rectangle(
            rendered,
            (badge_x1, badge_y1),
            (badge_x2, badge_y2),
            (10, 16, 24),
            -1,
        )
        cv2.rectangle(
            rendered,
            (badge_x1, badge_y1),
            (badge_x2, badge_y2),
            color,
            2,
        )
        cv2.putText(
            rendered,
            label_text,
            (badge_x1 + 6, badge_y2 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return rendered


class PreviewPublisher:
    """Rate-limited latest-only preview renderer outside the inference thread."""

    def __init__(
        self,
        slot_ids: tuple[str, ...],
        *,
        ipc_dir: Path,
        fps: float = 12.0,
        max_width: int = 960,
        max_height: int = 540,
        timing_callback: Callable[[float], None] | None = None,
    ) -> None:
        self.slot_ids = slot_ids
        self.interval = 1.0 / max(1.0, min(30.0, float(fps)))
        self.max_width = int(max_width)
        self.max_height = int(max_height)
        self.timing_callback = timing_callback
        self.writers = {
            slot_id: PreviewStreamWriter(
                slot_id,
                ipc_dir=ipc_dir,
                max_width=self.max_width,
                max_height=self.max_height,
            )
            for slot_id in slot_ids
        }
        self.last_frame_indices = {slot_id: -1 for slot_id in slot_ids}
        self._latest: dict[str, PreviewItem] = {}
        self._condition = threading.Condition()
        self._stop = False
        self._next_accept_at = {slot_id: 0.0 for slot_id in slot_ids}
        self._thread = threading.Thread(
            target=self._run,
            name="preview-publisher",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def submit(self, item: PreviewItem) -> None:
        now = time.monotonic()
        with self._condition:
            if self._stop:
                item.release()
                return
            if now < self._next_accept_at[item.slot_id]:
                # Preview is deliberately lossy and rate-limited. Do not hold
                # a borrowed camera slot while waiting for the next preview
                # deadline; the inference path must remain latest-frame only.
                item.release()
                return
            self._next_accept_at[item.slot_id] = now + self.interval

        # A preview owns a bounded copy, not a camera-ring lease. This keeps
        # the capture reader free while the preview worker waits for its
        # publish deadline and makes the preview rate the only copy rate.
        try:
            copied_frame = item.frame.copy(order="C")
        finally:
            item.release()

        queued = PreviewItem(
            slot_id=item.slot_id,
            frame_index=item.frame_index,
            captured_at=item.captured_at,
            frame=copied_frame,
            snapshots=item.snapshots,
        )
        replaced: PreviewItem | None = None
        with self._condition:
            if self._stop:
                queued.release()
                return
            replaced = self._latest.get(queued.slot_id)
            self._latest[queued.slot_id] = queued
            self._condition.notify()
        if replaced is not None:
            replaced.release()

    def close(self) -> None:
        pending: list[PreviewItem]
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

    def _run(self) -> None:
        next_publish = time.monotonic()
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._stop or bool(self._latest),
                    timeout=0.25,
                )
                if self._stop:
                    return
                now = time.monotonic()
                wait = next_publish - now
                if wait > 0.0:
                    self._condition.wait_for(lambda: self._stop, timeout=wait)
                    if self._stop:
                        return
                items = self._latest
                self._latest = {}
            started = time.perf_counter()
            try:
                for item in items.values():
                    try:
                        preview, scale = resize_preview(
                            item.frame,
                            max_width=self.max_width,
                            max_height=self.max_height,
                        )
                        preview = annotate_preview(
                            preview,
                            item.snapshots,
                            scale=scale,
                            copy=False,
                        )
                        self.writers[item.slot_id].publish(
                            preview,
                            frame_index=item.frame_index,
                            captured_at_ns=int(item.captured_at * 1_000_000_000),
                        )
                        self.last_frame_indices[item.slot_id] = item.frame_index
                    finally:
                        item.release()
            except Exception:
                for item in items.values():
                    item.release()
                raise
            if self.timing_callback is not None:
                self.timing_callback((time.perf_counter() - started) * 1000.0)
            next_publish = time.monotonic() + self.interval
