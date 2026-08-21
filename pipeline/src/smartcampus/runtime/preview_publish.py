from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Callable, Iterable

import cv2
import numpy as np

from .recognition import RecognitionSnapshot
from ..person.body_pose import COCO_SKELETON
from ..cameras.frame_lease import FrameLease
from .preview_ipc import PreviewStreamWriter


@dataclass(frozen=True, slots=True)
class PreviewItem:
    slot_id: str
    frame_index: int
    captured_at: float
    frame: np.ndarray
    snapshots: tuple[RecognitionSnapshot, ...]
    annotation_scale: float = 1.0
    lease: FrameLease | None = None
    copy_frame: bool = True

    def release(self) -> None:
        if self.lease is not None:
            self.lease.release()


def prepared_detector_content(
    detector_frame: np.ndarray,
    original_shape: tuple[int, ...],
) -> tuple[np.ndarray, float]:
    """Return the unpadded camera image inside a prepared detector frame.

    Capture already paid for the production letterbox resize. Reusing its
    unpadded content gives preview a small 16:9 source without another 1080p
    copy/resize on the engine thread.
    """
    if detector_frame.ndim < 2 or len(original_shape) < 2:
        return detector_frame, 1.0
    original_height, original_width = (int(original_shape[0]), int(original_shape[1]))
    detector_height, detector_width = (int(detector_frame.shape[0]), int(detector_frame.shape[1]))
    if min(original_height, original_width, detector_height, detector_width) <= 0:
        return detector_frame, 1.0
    gain = min(detector_width / original_width, detector_height / original_height)
    resized_width = max(1, int(round(original_width * gain)))
    resized_height = max(1, int(round(original_height * gain)))
    pad_width = max(0, detector_width - resized_width)
    pad_height = max(0, detector_height - resized_height)
    left = int(round(pad_width / 2.0 - 0.1))
    top = int(round(pad_height / 2.0 - 0.1))
    content = detector_frame[
        top : top + resized_height,
        left : left + resized_width,
    ]
    return content, gain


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


def _rects_overlap(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
    *,
    gap: int = 2,
) -> bool:
    return not (
        first[2] + gap <= second[0]
        or second[2] + gap <= first[0]
        or first[3] + gap <= second[1]
        or second[3] + gap <= first[1]
    )


def _place_preview_badge(
    *,
    anchor_x: int,
    anchor_y: int,
    width: int,
    height: int,
    frame_width: int,
    frame_height: int,
    occupied: list[tuple[int, int, int, int]],
) -> tuple[int, int, int, int]:
    """Place a badge near its track without covering another badge.

    Dense doorway scenes often put several box tops on almost the same row.
    Keep the label horizontally tied to its track, but promote colliding labels
    into progressively higher lanes. If the frame edge leaves no room above,
    fall back to lanes below the anchor.
    """
    badge_width = min(max(1, int(width)), max(1, int(frame_width)))
    badge_height = min(max(1, int(height)), max(1, int(frame_height)))
    x1 = min(max(0, int(anchor_x)), max(0, frame_width - badge_width))
    lane_step = badge_height + 2
    preferred_bottom = min(max(badge_height, int(anchor_y)), frame_height)

    max_lanes = max(1, frame_height // max(1, lane_step) + 2)
    for lane in range(max_lanes):
        bottom = preferred_bottom - lane * lane_step
        top = bottom - badge_height
        if top < 0:
            break
        candidate = (x1, top, x1 + badge_width, bottom)
        if not any(_rects_overlap(candidate, other) for other in occupied):
            return candidate

    preferred_top = min(max(0, int(anchor_y) + 2), max(0, frame_height - badge_height))
    for lane in range(max_lanes):
        top = preferred_top + lane * lane_step
        bottom = top + badge_height
        if bottom > frame_height:
            break
        candidate = (x1, top, x1 + badge_width, bottom)
        if not any(_rects_overlap(candidate, other) for other in occupied):
            return candidate

    # Extremely crowded fallback: preserve the track anchor and stay on-frame.
    return (
        x1,
        max(0, min(frame_height - badge_height, preferred_bottom - badge_height)),
        x1 + badge_width,
        max(badge_height, min(frame_height, preferred_bottom)),
    )


def _preview_label(snapshot: RecognitionSnapshot) -> str:
    """Return the compact identity text shown over a tracked person."""
    label = str(snapshot.label or "").strip()
    if snapshot.is_known and label:
        return label
    return "Unknown"


def _badge_connector(
    bbox: tuple[int, int, int, int],
    badge: tuple[int, int, int, int],
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Connect a displaced badge back to the top-left edge of its box."""
    x1, y1, _x2, _y2 = bbox
    badge_x1, badge_y1, _badge_x2, badge_y2 = badge
    if badge_y2 < y1 - 1:
        return (x1, y1), (badge_x1, badge_y2)
    if badge_y1 > y1 + 1:
        return (x1, y1), (badge_x1, badge_y1)
    return None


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
    prepared_badges: list[
        tuple[str, tuple[int, int, int, int], tuple[int, int, int], int, int, int]
    ] = []

    # Draw geometry first. Badges are laid out and rendered in a second pass so
    # another person's box cannot paint over a previously rendered label.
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
        cv2.rectangle(rendered, (x1, y1), (x2, y2), color, 1)

        # Keep preview labels about identity only. Track IDs and pose direction
        # belong in diagnostics; removing them makes crowded live views much
        # easier to scan while leaving room for a larger, clearer name.
        label_text = _preview_label(snapshot)
        font_scale = 0.62
        text_thickness = 2
        (text_w, text_h), _baseline = cv2.getTextSize(
            label_text,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_thickness,
        )
        prepared_badges.append(
            (label_text, (x1, y1, x2, y2), color, text_w, text_h, 6)
        )

    occupied: list[tuple[int, int, int, int]] = []
    # Stable spatial order makes the lane assignment deterministic frame to
    # frame, avoiding labels randomly swapping vertical positions in crowds.
    prepared_badges.sort(key=lambda item: (item[1][1], item[1][0], item[1][2]))
    for label_text, bbox, color, text_w, text_h, vertical_padding in prepared_badges:
        x1, y1, _x2, _y2 = bbox
        rect = _place_preview_badge(
            anchor_x=x1,
            anchor_y=y1,
            width=text_w + 10,
            height=text_h + vertical_padding,
            frame_width=rendered.shape[1],
            frame_height=rendered.shape[0],
            occupied=occupied,
        )
        occupied.append(rect)
        badge_x1, badge_y1, badge_x2, badge_y2 = rect

        connector = _badge_connector(bbox, rect)
        if connector is not None:
            cv2.line(rendered, connector[0], connector[1], color, 1, cv2.LINE_AA)

        # Compact dark badge: the name is the high-salience element, while the
        # box/border stay thin so they do not obscure people in dense scenes.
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
            1,
        )
        cv2.putText(
            rendered,
            label_text,
            (badge_x1 + 5, badge_y2 - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return rendered


class PreviewPublisher:
    """Latest-only preview renderer outside the inference thread."""

    def __init__(
        self,
        slot_ids: tuple[str, ...],
        *,
        ipc_dir: Path,
        max_width: int = 640,
        max_height: int = 360,
        timing_callback: Callable[[float], None] | None = None,
    ) -> None:
        self.slot_ids = slot_ids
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
        self._thread = threading.Thread(
            target=self._run,
            name="preview-publisher",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def submit(self, item: PreviewItem) -> None:
        with self._condition:
            if self._stop:
                item.release()
                return

        # Borrowed camera-ring pixels must be copied before releasing their
        # lease. Prepared detector frames, however, are already separately
        # allocated per capture and have finished model use before submission;
        # those can transfer directly to the preview worker without another
        # hot-path memory copy.
        if not item.copy_frame and item.lease is not None:
            raise ValueError("non-copying preview items cannot hold a frame lease")
        try:
            owned_frame = item.frame.copy(order="C") if item.copy_frame else item.frame
        finally:
            item.release()

        queued = PreviewItem(
            slot_id=item.slot_id,
            frame_index=item.frame_index,
            captured_at=item.captured_at,
            frame=owned_frame,
            snapshots=item.snapshots,
            annotation_scale=item.annotation_scale,
            copy_frame=False,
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
            started = time.perf_counter()
            try:
                for item in items.values():
                    try:
                        preview, resize_scale = resize_preview(
                            item.frame,
                            max_width=self.max_width,
                            max_height=self.max_height,
                        )
                        preview = annotate_preview(
                            preview,
                            item.snapshots,
                            scale=item.annotation_scale * resize_scale,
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
