from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Callable, Iterable

import cv2
import numpy as np

from pipeline.recognition.live import RecognitionSnapshot
from pipeline.pose.body_pose import COCO_SKELETON
from pipeline.cameras.frame_lease import FrameLease
from pipeline.cameras.native_yuyv import prepare_recording_frame_native
from pipeline.cameras.yuyv import is_yuyv_frame, yuyv_to_bgr
from pipeline.preview.ipc import PreviewStreamWriter
from pipeline.preview.native_area_resize import (
    resize_bgr_1080p_to_640x360_area,
    warm_native_area_resize,
)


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
    detector_boxes: tuple[tuple[float, ...], ...] = ()
    tracker_lost_ids: tuple[int, ...] = ()

    def release(self) -> None:
        if self.lease is not None:
            self.lease.release()


@dataclass(slots=True)
class _PreviewBoxState:
    bbox: tuple[float, float, float, float]
    frame_index: int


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


def preview_resize_geometry(
    frame_shape: tuple[int, ...],
    *,
    max_width: int,
    max_height: int,
) -> tuple[tuple[int, int], float]:
    """Return exact resize width/height and scale used by resize_preview."""
    height, width = (int(frame_shape[0]), int(frame_shape[1]))
    scale = min(1.0, max_width / max(1, width), max_height / max(1, height))
    if scale >= 1.0:
        return (width, height), 1.0
    return (
        (max(1, round(width * scale)), max(1, round(height * scale))),
        scale,
    )


def resize_preview(
    frame: np.ndarray,
    *,
    max_width: int,
    max_height: int,
    dst: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    size, scale = preview_resize_geometry(
        frame.shape,
        max_width=max_width,
        max_height=max_height,
    )
    if scale >= 1.0:
        return np.ascontiguousarray(frame), 1.0
    expected_shape = (size[1], size[0], frame.shape[2])
    if dst is None or dst.shape != expected_shape or dst.dtype != frame.dtype:
        dst = np.empty(expected_shape, dtype=frame.dtype)
    if (
        size == (640, 360)
        and tuple(frame.shape) == (1080, 1920, 3)
        and resize_bgr_1080p_to_640x360_area(frame, dst)
    ):
        return dst, scale
    cv2.resize(frame, size, dst=dst, interpolation=cv2.INTER_AREA)
    return dst, scale


def _rect_overlap_area(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> int:
    width = max(0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0, min(first[3], second[3]) - max(first[1], second[1]))
    return width * height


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
    """Keep a badge close to its track while only gently reducing overlap."""
    badge_width = min(max(1, int(width)), max(1, int(frame_width)))
    badge_height = min(max(1, int(height)), max(1, int(frame_height)))
    max_x = max(0, frame_width - badge_width)
    base_x = min(max(0, int(anchor_x)), max_x)
    base_bottom = min(max(badge_height, int(anchor_y)), frame_height)
    base_top = base_bottom - badge_height
    if base_top < 0:
        base_top = min(max(0, int(anchor_y) + 2), max(0, frame_height - badge_height))
        base_bottom = base_top + badge_height

    # Do not build a staircase. Search only a few nearby positions and accept
    # some overlap when that keeps the badge spatially attached to the person.
    shift_x = min(24, max(8, badge_width // 4))
    lift_y = min(8, max(3, badge_height // 3))
    offsets = (
        (0, 0),
        (-shift_x, 0),
        (shift_x, 0),
        (0, -lift_y),
        (-shift_x, -lift_y),
        (shift_x, -lift_y),
    )
    candidates: list[tuple[int, int, int, int]] = []
    for dx, dy in offsets:
        x1 = min(max(0, base_x + dx), max_x)
        y1 = min(max(0, base_top + dy), max(0, frame_height - badge_height))
        candidates.append((x1, y1, x1 + badge_width, y1 + badge_height))

    def score(candidate: tuple[int, int, int, int]) -> tuple[int, int]:
        overlap = sum(_rect_overlap_area(candidate, other) for other in occupied)
        movement = abs(candidate[0] - base_x) + 2 * abs(candidate[1] - base_top)
        return overlap, movement

    return min(candidates, key=score)

def _preview_color(snapshot: RecognitionSnapshot) -> tuple[int, int, int]:
    """Return BGR preview color, with confirmed presentation attacks dominant."""
    if str(getattr(snapshot, "pad_status", "untested")).casefold() == "spoof":
        return (40, 40, 235)
    if snapshot.is_known:
        return (70, 220, 120)
    return (0, 190, 255)


def _preview_label(snapshot: RecognitionSnapshot) -> str | None:
    """Return only a face-confirmed identity label."""
    label = str(snapshot.label or "").strip()
    return label if snapshot.is_known and label else None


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
    show_boxes: bool = True,
    show_pose: bool = True,
    show_labels: bool = True,
    show_diagnostics: bool = False,
    bbox_overrides: dict[int, tuple[int, int, int, int]] | None = None,
) -> np.ndarray:
    items = list(snapshots)
    if not items:
        return frame
    rendered = frame.copy() if copy else frame
    prepared_badges: list[
        tuple[str, tuple[int, int, int, int], tuple[int, int, int], int, int, int, tuple[str, ...]]
    ] = []
    pending_box_color: tuple[int, int, int] | None = None
    pending_box_contours: list[np.ndarray] = []

    def flush_box_run() -> None:
        nonlocal pending_box_color, pending_box_contours
        if pending_box_color is None or not pending_box_contours:
            return
        # With pose disabled there is no geometry draw between person boxes.
        # One native OpenCV call for a same-color run is pixel-identical to
        # repeated thickness-1 cv2.rectangle calls, while removing dozens of
        # Python -> OpenCV transitions in dense scenes. Flush on color changes
        # so overlapping known/unknown/spoof boxes retain the original order.
        cv2.polylines(
            rendered,
            pending_box_contours,
            True,
            pending_box_color,
            1,
        )
        pending_box_color = None
        pending_box_contours = []

    # Draw geometry first. Badges are laid out and rendered in a second pass so
    # another person's box cannot paint over a previously rendered label.
    for snapshot in items:
        keypoints = snapshot.pose_keypoints
        if show_pose and keypoints is not None:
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
        track_id = getattr(snapshot, "track_id", None)
        display_bbox = snapshot.bbox
        if bbox_overrides is not None and track_id is not None:
            display_bbox = bbox_overrides.get(int(track_id), display_bbox)
        x1, y1, x2, y2 = (
            int(round(value * scale))
            for value in display_bbox
        )
        color = _preview_color(snapshot)
        if show_boxes:
            box_color = (255, 255, 255) if show_diagnostics else color
            if show_pose:
                # Pose strokes are intentionally interleaved with each
                # snapshot's box. Preserve that debug-view draw order exactly.
                cv2.rectangle(rendered, (x1, y1), (x2, y2), box_color, 1)
            else:
                if pending_box_color is not None and box_color != pending_box_color:
                    flush_box_run()
                pending_box_color = box_color
                pending_box_contours.append(
                    np.asarray(
                        ((x1, y1), (x2, y1), (x2, y2), (x1, y2)),
                        dtype=np.int32,
                    )
                )

        # Normal previews only label identities. Diagnostics labels every ID
        # and keeps the detector, recognition and association evidence separate.
        label_text = _preview_label(snapshot) if show_labels else None
        details: tuple[str, ...] = ()
        if show_diagnostics:
            identity = label_text or ("Confirmed" if snapshot.is_known else "Unknown")
            label_text = f"ID {snapshot.track_id} | {identity}"
            score = getattr(snapshot, "candidate_score", None)
            face = "no sample" if score is None else f"score {score:.2f}"
            face_gap = getattr(snapshot, "candidate_margin", None)
            if score is not None and face_gap is not None:
                face += f" gap {face_gap:.2f}"
            match_frame = getattr(snapshot, "match_frame_index", None)
            if score is not None and match_frame is not None:
                face += f" @F{match_frame}"
            pad = str(getattr(snapshot, "pad_status", "untested"))
            pad_score = getattr(snapshot, "pad_spoof_score" if pad == "spoof" else "pad_live_score", None)
            if pad_score is not None:
                pad += f" score {pad_score:.2f}"
                pad_frame = getattr(snapshot, "pad_frame_index", None)
                if pad_frame is not None:
                    pad += f" @F{pad_frame}"
            work_status = getattr(snapshot, "face_work_status", "needs_crop")
            progress = {
                "waiting_pad": "waiting PAD",
                "waiting_id": "waiting Face ID",
                "needs_crop": "needs crop",
                "confirmed": "confirmed",
            }[work_status]
            cost = getattr(snapshot, "association_cost", None)
            margin = getattr(snapshot, "association_margin", None)
            association = "match not recorded" if cost is None else f"cost {cost:.3f}"
            if cost is not None:
                association += " | no competitor" if margin is None else f" | gap {margin:.3f}"
            details = (
                f"YOLO {snapshot.confidence:.0%} | Last face {face}",
                f"PAD {pad} | {progress}",
                f"Tracker {association}",
            )
            if work_status == "needs_crop" and snapshot.face_rejection_reason:
                details += (snapshot.face_rejection_reason,)
        if label_text is None:
            continue
        font_scale = 0.62
        text_thickness = 2
        (text_w, text_h), _baseline = cv2.getTextSize(
            label_text,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_thickness,
        )
        if details:
            text_w = max(text_w, *(cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, .42, 1)[0][0] for line in details))
        prepared_badges.append(
            (label_text, (x1, y1, x2, y2), color, text_w, text_h, 6, details)
        )

    flush_box_run()
    occupied: list[tuple[int, int, int, int]] = []
    # Stable spatial order keeps the small overlap adjustments deterministic
    # frame to frame without sending labels into distant collision-free lanes.
    prepared_badges.sort(key=lambda item: (item[1][1], item[1][0], item[1][2]))
    for label_text, bbox, color, text_w, text_h, vertical_padding, details in prepared_badges:
        x1, y1, _x2, _y2 = bbox
        badge_height = text_h + vertical_padding + 15 * len(details)
        rect = _place_preview_badge(
            anchor_x=x1,
            anchor_y=max(y1, 54 + badge_height) if show_diagnostics else y1,
            width=text_w + 10,
            height=badge_height,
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
            (badge_x1 + 5, badge_y1 + text_h + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        for index, line in enumerate(details, start=1):
            cv2.putText(rendered, line, (badge_x1 + 5, badge_y1 + text_h + 3 + 15 * index),
                        cv2.FONT_HERSHEY_SIMPLEX, .42, (230, 230, 230), 1, cv2.LINE_AA)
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
        bbox_smoothing_beta: float = 1.0,
        timing_callback: Callable[[float], None] | None = None,
    ) -> None:
        self.slot_ids = slot_ids
        self.max_width = int(max_width)
        self.max_height = int(max_height)
        self.bbox_smoothing_beta = float(bbox_smoothing_beta)
        if not 0.0 < self.bbox_smoothing_beta <= 1.0:
            raise ValueError("bbox_smoothing_beta must be in (0, 1]")
        self._box_states: dict[tuple[str, int], _PreviewBoxState] = {}
        self._resize_buffers: dict[str, np.ndarray] = {}
        self._diagnostic_membership: dict[str, tuple[set[int], set[int]]] = {}
        self._diagnostic_history: dict[str, deque[tuple[float, str]]] = {}
        self.timing_callback = timing_callback
        self._overlay_lock = threading.Lock()
        # Operator preview defaults to identity/track information without the
        # dense skeleton overlay. Pose inference still runs normally and the
        # overlay can be enabled interactively when debugging geometry.
        self._overlay_options = {"boxes": True, "pose": False, "labels": True, "diagnostics": False}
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
        self._error: str | None = None
        self._error_lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._run,
            name="preview-publisher",
            daemon=True,
        )

    def start(self) -> None:
        if self.max_width == 640 and self.max_height == 360:
            warm_native_area_resize()
        self._thread.start()

    @property
    def error(self) -> str | None:
        with self._error_lock:
            return self._error

    def _record_error(self, exc: Exception) -> None:
        with self._error_lock:
            self._error = f"{type(exc).__name__}: {exc}"

    def _diagnostic_lines(self, item: PreviewItem) -> list[str]:
        """Describe observed ID transitions, never infer same-person ownership."""
        active = {snapshot.track_id for snapshot in item.snapshots}
        lost = set(item.tracker_lost_ids)
        previous = self._diagnostic_membership.get(item.slot_id)
        history = self._diagnostic_history.setdefault(item.slot_id, deque(maxlen=2))
        if previous is not None:
            old_active, old_lost = previous
            changes = [
                (old_active - active, "DISAPPEARED"),
                (active & old_lost, "RECOVERED same"),
                (active - old_active - old_lost, "NEW visible"),
            ]
            for ids, action in changes:
                for track_id in sorted(ids):
                    line = f"F{item.frame_index}: {action} ID {track_id}"
                    if action == "DISAPPEARED":
                        line += f" | YOLO {len(item.detector_boxes)}"
                    history.append((item.captured_at, line))
        self._diagnostic_membership[item.slot_id] = (active, lost)
        while history and item.captured_at - history[0][0] > 12:
            history.popleft()

        def id_list(ids: set[int]) -> str:
            ordered = sorted(ids)
            return ",".join(map(str, ordered[:8])) + ("..." if len(ordered) > 8 else "") if ids else "none"

        return [f"F{item.frame_index} | YOLO candidates {len(item.detector_boxes)} | IDs {id_list(active)} | Lost IDs {id_list(lost)}",
                *(line for _timestamp, line in history)]

    def overlay_options(self) -> dict[str, bool]:
        with self._overlay_lock:
            return dict(self._overlay_options)

    def set_overlay_enabled(self, name: str, enabled: bool) -> dict[str, bool]:
        if name not in self._overlay_options:
            raise ValueError("overlay must be boxes, pose, labels, or diagnostics")
        with self._overlay_lock:
            self._overlay_options[name] = bool(enabled)
            return dict(self._overlay_options)

    def _presentation_boxes(
        self,
        slot_id: str,
        frame_index: int,
        snapshots: Iterable[RecognitionSnapshot],
        *,
        smooth: bool,
    ) -> dict[int, tuple[int, int, int, int]]:
        """Smooth preview rectangles without changing inference geometry."""
        result: dict[int, tuple[int, int, int, int]] = {}
        beta = self.bbox_smoothing_beta
        for snapshot in snapshots:
            track_id = int(snapshot.track_id)
            raw = tuple(float(value) for value in snapshot.bbox)
            key = (slot_id, track_id)
            previous = self._box_states.get(key)
            gap = None if previous is None else int(frame_index) - previous.frame_index
            stable_motion = False
            if previous is not None:
                old_width = max(1.0, previous.bbox[2] - previous.bbox[0])
                old_height = max(1.0, previous.bbox[3] - previous.bbox[1])
                new_width = max(1.0, raw[2] - raw[0])
                new_height = max(1.0, raw[3] - raw[1])
                old_center = (
                    (previous.bbox[0] + previous.bbox[2]) * 0.5,
                    (previous.bbox[1] + previous.bbox[3]) * 0.5,
                )
                new_center = (
                    (raw[0] + raw[2]) * 0.5,
                    (raw[1] + raw[3]) * 0.5,
                )
                center_shift = (
                    (new_center[0] - old_center[0]) ** 2
                    + (new_center[1] - old_center[1]) ** 2
                ) ** 0.5
                old_diagonal = (old_width**2 + old_height**2) ** 0.5
                scale_change = max(
                    new_width / old_width,
                    old_width / new_width,
                    new_height / old_height,
                    old_height / new_height,
                )
                stable_motion = center_shift <= old_diagonal * 0.35 and scale_change <= 1.6
            if (
                smooth
                and beta < 1.0
                and previous is not None
                and gap is not None
                and 0 < gap <= 15
                and stable_motion
            ):
                # The publisher is latest-only, so it can legitimately skip
                # source frames. Compound beta across that gap to keep roughly
                # the same temporal response instead of making a delayed
                # preview rectangle crawl toward a much newer observation.
                effective_beta = 1.0 - (1.0 - beta) ** gap
                current = tuple(
                    (1.0 - effective_beta) * old + effective_beta * new
                    for old, new in zip(previous.bbox, raw, strict=True)
                )
            else:
                current = raw
            self._box_states[key] = _PreviewBoxState(current, int(frame_index))
            result[track_id] = tuple(int(round(value)) for value in current)

        # A retired ID should not leave presentation state around forever. A
        # short gap is allowed because the preview itself is latest-only and may
        # legitimately skip frames under load.
        stale = [
            key
            for key, state in self._box_states.items()
            if key[0] == slot_id and int(frame_index) - state.frame_index > 15
        ]
        for key in stale:
            self._box_states.pop(key, None)
        return result

    def submit(self, item: PreviewItem) -> None:
        with self._condition:
            if self._stop:
                item.release()
                return

        # Only native YUYV may carry a camera-ring lease into this worker.
        # Other borrowed sources are copied and released at submission, even
        # when the caller requested a direct transfer.
        copy_frame = item.copy_frame or (item.lease is not None and not is_yuyv_frame(item.frame))
        borrowed = not copy_frame and item.lease is not None
        try:
            owned_frame = item.frame.copy(order="C") if copy_frame else item.frame
        finally:
            if not borrowed:
                item.release()

        queued = PreviewItem(
            slot_id=item.slot_id,
            frame_index=item.frame_index,
            captured_at=item.captured_at,
            frame=owned_frame,
            snapshots=item.snapshots,
            annotation_scale=item.annotation_scale,
            lease=item.lease if borrowed else None,
            copy_frame=False,
            detector_boxes=item.detector_boxes,
            tracker_lost_ids=item.tracker_lost_ids,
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
        self._box_states.clear()
        self._resize_buffers.clear()
        self._diagnostic_membership.clear()
        self._diagnostic_history.clear()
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
                overlays = self.overlay_options()
                if not overlays["diagnostics"]:
                    self._diagnostic_membership.clear()
                    self._diagnostic_history.clear()
            except Exception as exc:
                self._record_error(exc)
                for item in items.values():
                    item.release()
                continue
            for item in items.values():
                try:
                    source_frame = item.frame
                    annotation_scale = item.annotation_scale
                    if is_yuyv_frame(source_frame):
                        preview = (
                            prepare_recording_frame_native(
                                source_frame,
                                dst=self._resize_buffers.get(item.slot_id),
                            )
                            if tuple(source_frame.shape) == (1080, 1920, 2)
                            and self.max_width == 960 and self.max_height == 540
                            else None
                        )
                        if preview is not None:
                            resize_scale = 0.5
                        else:
                            preview, resize_scale = resize_preview(
                                yuyv_to_bgr(source_frame),
                                max_width=self.max_width,
                                max_height=self.max_height,
                                dst=self._resize_buffers.get(item.slot_id),
                            )
                    else:
                        preview, resize_scale = resize_preview(
                            source_frame,
                            max_width=self.max_width,
                            max_height=self.max_height,
                            dst=self._resize_buffers.get(item.slot_id),
                        )
                    if preview is not source_frame:
                        self._resize_buffers[item.slot_id] = preview
                    presentation_boxes = self._presentation_boxes(
                        item.slot_id,
                        item.frame_index,
                        item.snapshots,
                        # Pose overlay is a geometry/debug view. Keep its box
                        # aligned to the exact tracker output instead of hiding
                        # motion behind presentation smoothing.
                        smooth=not (overlays["pose"] or overlays["diagnostics"]),
                    )
                    scale = annotation_scale * resize_scale
                    if overlays["diagnostics"]:
                        for row in item.detector_boxes:
                            x1, y1, x2, y2 = (int(round(v * scale)) for v in row[:4])
                            length = max(2, min(10, (x2 - x1) // 3, (y2 - y1) // 3))
                            for x, y, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1),
                                                  (x1, y2, 1, -1), (x2, y2, -1, -1)):
                                cv2.line(preview, (x, y), (x + dx * length, y), (255, 255, 0), 2)
                                cv2.line(preview, (x, y), (x, y + dy * length), (255, 255, 0), 2)
                            text = f"YOLO {row[4]:.0%}"
                            text_width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .42, 1)[0][0]
                            origin = (max(0, min(x1 + 3, preview.shape[1] - text_width)),
                                      max(12, min(y2 - 3, preview.shape[0] - 3)))
                            cv2.putText(preview, text, origin, cv2.FONT_HERSHEY_SIMPLEX,
                                        .42, (0, 0, 0), 3, cv2.LINE_AA)
                            cv2.putText(preview, text, origin, cv2.FONT_HERSHEY_SIMPLEX,
                                        .42, (255, 255, 0), 1, cv2.LINE_AA)
                    preview = annotate_preview(
                        preview,
                        item.snapshots,
                        scale=annotation_scale * resize_scale,
                        copy=False,
                        show_boxes=overlays["boxes"],
                        show_pose=overlays["pose"],
                        show_labels=overlays["labels"],
                        show_diagnostics=overlays["diagnostics"],
                        bbox_overrides=presentation_boxes,
                    )
                    if overlays["diagnostics"]:
                        for index, text in enumerate(self._diagnostic_lines(item)):
                            y = 18 * index
                            width = min(preview.shape[1], cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .45, 1)[0][0] + 8)
                            cv2.rectangle(preview, (0, y), (width, y + 18), (0, 0, 0), -1)
                            cv2.putText(preview, text, (4, y + 13), cv2.FONT_HERSHEY_SIMPLEX,
                                        .45, (255, 255, 255), 1, cv2.LINE_AA)
                    self.writers[item.slot_id].publish(
                        preview,
                        frame_index=item.frame_index,
                        captured_at_ns=int(item.captured_at * 1_000_000_000),
                    )
                    self.last_frame_indices[item.slot_id] = item.frame_index
                except Exception as exc:
                    self._record_error(exc)
                finally:
                    item.release()
            if self.timing_callback is not None:
                self.timing_callback((time.perf_counter() - started) * 1000.0)
