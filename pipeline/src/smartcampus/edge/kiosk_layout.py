"""Shared, low-cost renderer for the physical kiosk and its operator mirror.

The engine never imports this module. Both display clients consume the same
raw preview frames and status snapshot, so the operator mirror cannot affect
capture or inference.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np

KIOSK_WIDTH = 600
KIOSK_HEIGHT = 1024
# The physical LCD is a portrait display. Camera B is the outside Arducam;
# keep it in the top pane so the doorway view is immediately visible.
PORTRAIT_CAMERA_ORDER = ("B", "A")


def attendance_panel_height(height: int) -> int:
    """Reserve a fixed, readable bottom roster without starving either pane."""
    if height <= 0:
        return 0
    return min(height, 312)


def portrait_pane_height(height: int) -> int:
    video_height = max(2, height - attendance_panel_height(height))
    return max(1, video_height // 2)


def portrait_attendance_height(height: int) -> int:
    return max(0, height - 2 * portrait_pane_height(height))


def fit_on_canvas(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Fit a BGR frame without cropping, using the cheapest resize path."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    source_height, source_width = frame.shape[:2]
    scale = min(width / max(1, source_width), height / max(1, source_height))
    target_width = max(1, round(source_width * scale))
    target_height = max(1, round(source_height * scale))
    resized = cv2.resize(
        frame,
        (target_width, target_height),
        interpolation=cv2.INTER_NEAREST,
    )
    x = (width - target_width) // 2
    y = (height - target_height) // 2
    canvas[y : y + target_height, x : x + target_width] = resized
    return canvas


def _fit_into_canvas(
    canvas: np.ndarray,
    frame: np.ndarray,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
) -> None:
    """Fit a frame directly into a destination region without pane allocations."""
    source_height, source_width = frame.shape[:2]
    scale = min(width / max(1, source_width), height / max(1, source_height))
    target_width = max(1, round(source_width * scale))
    target_height = max(1, round(source_height * scale))
    resized = cv2.resize(
        frame,
        (target_width, target_height),
        interpolation=cv2.INTER_NEAREST,
    )
    left = x + (width - target_width) // 2
    top = y + (height - target_height) // 2
    canvas[top : top + target_height, left : left + target_width] = resized


def status_canvas(width: int, height: int, message: str) -> np.ndarray:
    """Render the same simple status screen used before camera frames arrive."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    font_scale = max(0.45, min(width, height) / 900.0)
    size, _baseline = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
    origin = (
        max(12, (width - size[0]) // 2),
        max(size[1] + 12, (height + size[1]) // 2),
    )
    cv2.putText(
        canvas,
        message,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (0, 175, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def rotate_canvas(canvas: np.ndarray, degrees: int) -> np.ndarray:
    if degrees == 90:
        return cv2.rotate(canvas, cv2.ROTATE_90_CLOCKWISE)
    if degrees == 180:
        return cv2.rotate(canvas, cv2.ROTATE_180)
    if degrees == 270:
        return cv2.rotate(canvas, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return canvas


def _attendance_details(status: dict[str, Any] | None) -> list[dict[str, Any]]:
    passage = (status or {}).get("passage") or {}
    occupancy = passage.get("occupancy") or {}
    raw_details = occupancy.get("named_details") or ()
    details = [
        item
        for item in raw_details
        if isinstance(item, dict) and str(item.get("label") or "").strip()
    ]
    if details:
        return details
    return [
        {"label": str(label), "confidence": None}
        for label in occupancy.get("named", ())
        if str(label).strip()
    ]


def attendance_labels(status: dict[str, Any] | None) -> tuple[str, ...]:
    """Return the ordered, de-duplicated labels shown by the roster."""
    labels: list[str] = []
    for detail in _attendance_details(status):
        label = str(detail.get("label") or "").strip()
        if label and label not in labels:
            labels.append(label)
    return tuple(labels)


def attendance_signature(status: dict[str, Any] | None) -> tuple[Any, ...]:
    """Return only fields that can change the visible kiosk attendance panel."""
    passage = (status or {}).get("passage") or {}
    occupancy = passage.get("occupancy") or {}
    return (
        int(occupancy.get("total") or 0),
        attendance_labels(status),
        int(occupancy.get("anonymous") or 0),
    )


def _short_label(label: str, limit: int = 22) -> str:
    return label if len(label) <= limit else f"{label[: max(1, limit - 3)]}..."


def _initials(label: str) -> str:
    words = [word for word in label.replace("_", " ").split() if word]
    if not words:
        return "?"
    if len(words) == 1:
        return words[0][:2].upper()
    return f"{words[0][0]}{words[-1][0]}".upper()


def _avatar_color(label: str) -> tuple[int, int, int]:
    palette = (
        (154, 108, 70),
        (86, 126, 151),
        (116, 92, 151),
        (84, 143, 112),
        (145, 121, 70),
    )
    return palette[sum(label.encode("utf-8")) % len(palette)]


def _draw_avatar(
    canvas: np.ndarray,
    label: str,
    image: np.ndarray | None,
    *,
    x: int,
    y: int,
    size: int,
    thickness: int,
) -> None:
    """Draw one bounded portrait or a deterministic initials fallback."""
    size = max(1, size)
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        center = (x + size // 2, y + size // 2)
        cv2.circle(canvas, center, max(1, size // 2 - thickness), _avatar_color(label), -1)
        text = _initials(label)
        text_scale = max(0.35, size / 92.0)
        text_size, baseline = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            text_scale,
            thickness,
        )
        cv2.putText(
            canvas,
            text,
            (center[0] - text_size[0] // 2, center[1] + (text_size[1] - baseline) // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            text_scale,
            (245, 250, 250),
            thickness,
            cv2.LINE_AA,
        )
    else:
        source_height, source_width = image.shape[:2]
        scale = min(size / max(1, source_width), size / max(1, source_height))
        target_width = max(1, round(source_width * scale))
        target_height = max(1, round(source_height * scale))
        resized = cv2.resize(
            image,
            (target_width, target_height),
            interpolation=cv2.INTER_AREA,
        )
        canvas[y : y + size, x : x + size] = (26, 40, 47)
        left = x + (size - target_width) // 2
        top = y + (size - target_height) // 2
        canvas[top : top + target_height, left : left + target_width] = resized
    cv2.rectangle(canvas, (x, y), (x + size - 1, y + size - 1), (91, 133, 141), thickness)


def attendance_canvas(
    width: int,
    height: int,
    status: dict[str, Any] | None,
    *,
    profile_images: Mapping[str, np.ndarray | None] | None = None,
) -> np.ndarray:
    """Render a low-rate, read-only attendance panel for the kiosk."""
    canvas = np.full((height, width, 3), (10, 19, 25), dtype=np.uint8)
    border = max(1, round(min(width, height) / 260.0))
    cv2.rectangle(canvas, (0, 0), (width - 1, height - 1), (45, 86, 98), border)
    passage = (status or {}).get("passage") or {}
    occupancy = passage.get("occupancy") or {}
    total = int(occupancy.get("total") or 0)
    anonymous = int(occupancy.get("anonymous") or 0)
    labels = attendance_labels(status)
    scale = max(0.72, min(1.0, width / 600.0, height / 312.0))
    thickness = max(1, round(2.0 * scale))
    padding = max(14, round(20 * scale))

    def put(
        text: str,
        x: int,
        y: int,
        color: tuple[int, int, int],
        size: float,
    ) -> None:
        cv2.putText(
            canvas,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            size,
            color,
            thickness,
            cv2.LINE_AA,
        )

    count_y = max(34, round(50 * scale))
    divider_y = min(height - 1, round(62 * scale))
    put(f"{total} INSIDE", padding, count_y, (245, 250, 250), 1.10 * scale)
    cv2.line(canvas, (padding, divider_y), (width - padding, divider_y), (34, 64, 74), 1)

    row_top = divider_y + max(8, round(8 * scale))
    footer_y = height - max(12, round(16 * scale))
    row_height = max(48, round(64 * scale))
    avatar_size = max(38, round(48 * scale))
    visible = max(1, (footer_y - row_top - 4) // row_height)
    secondary = ""
    if labels:
        for index, label in enumerate(labels[:visible]):
            row_y = row_top + index * row_height
            avatar_y = row_y + max(0, (row_height - avatar_size) // 2)
            _draw_avatar(
                canvas,
                label,
                None if profile_images is None else profile_images.get(label),
                x=padding,
                y=avatar_y,
                size=avatar_size,
                thickness=thickness,
            )
            text = _short_label(label)
            text_size, baseline = cv2.getTextSize(
                text,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.80 * scale,
                thickness,
            )
            put(
                text,
                padding + avatar_size + max(12, round(14 * scale)),
                row_y + (row_height + text_size[1] - baseline) // 2,
                (235, 246, 246),
                0.80 * scale,
            )
        extra = len(labels) - visible
        if extra > 0:
            secondary = f"+ {extra} more"
    elif total == 0:
        put("Room is empty", padding, row_top + round(28 * scale), (171, 194, 199), 0.80 * scale)
    else:
        put("No identified names", padding, row_top + round(28 * scale), (171, 194, 199), 0.80 * scale)

    if anonymous:
        secondary = f"+ {anonymous} unconfirmed"
    if secondary:
        put(secondary, padding, footer_y, (90, 196, 255), 0.56 * scale)

    return canvas


def portrait_canvas(
    latest_frames: dict[str, np.ndarray | None],
    width: int,
    height: int,
    status: dict[str, Any] | None,
    *,
    attendance_frame: np.ndarray | None = None,
    profile_images: Mapping[str, np.ndarray | None] | None = None,
) -> np.ndarray:
    """Stack complete camera panes above the attendance panel.

    ``attendance_frame`` lets display clients reuse an unchanged attendance
    panel while new camera previews continue arriving.
    """
    first_height = portrait_pane_height(height)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    for index, slot_id in enumerate(PORTRAIT_CAMERA_ORDER):
        top = index * first_height
        frame = latest_frames[slot_id]
        if frame is None:
            canvas[top : top + first_height] = status_canvas(
                width,
                first_height,
                f"CAMERA {slot_id} WAITING",
            )
        else:
            _fit_into_canvas(
                canvas,
                frame,
                x=0,
                y=top,
                width=width,
                height=first_height,
            )
    expected_attendance_shape = (portrait_attendance_height(height), width, 3)
    if attendance_frame is None:
        attendance_frame = attendance_canvas(
            width,
            expected_attendance_shape[0],
            status,
            profile_images=profile_images,
        )
    elif attendance_frame.shape != expected_attendance_shape:
        raise ValueError(
            "Cached attendance frame does not match the portrait canvas dimensions"
        )
    canvas[2 * first_height :] = attendance_frame
    return canvas


__all__ = [
    "attendance_canvas",
    "attendance_labels",
    "attendance_panel_height",
    "attendance_signature",
    "fit_on_canvas",
    "KIOSK_HEIGHT",
    "KIOSK_WIDTH",
    "portrait_attendance_height",
    "PORTRAIT_CAMERA_ORDER",
    "portrait_canvas",
    "portrait_pane_height",
    "rotate_canvas",
    "status_canvas",
]
