"""Shared, low-cost renderer for the physical kiosk and its operator mirror.

The engine never imports this module.  Both display clients consume the same
raw preview frames and status snapshot, so the operator mirror cannot affect
capture or inference.
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

KIOSK_WIDTH = 600
KIOSK_HEIGHT = 1024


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


def attendance_signature(status: dict[str, Any] | None) -> tuple[Any, ...]:
    """Return only fields that can change the kiosk attendance panel."""
    passage = (status or {}).get("passage") or {}
    occupancy = passage.get("occupancy") or {}
    details = occupancy.get("named_details") or ()
    named_details = tuple(
        (
            str(item.get("label") or ""),
            round(float(item.get("confidence") or 0.0), 3),
        )
        for item in details
        if isinstance(item, dict) and item.get("label")
    )
    if not named_details:
        named_details = tuple(str(label) for label in (occupancy.get("named") or ()))
    last_event = passage.get("last_event") or {}
    return (
        int(occupancy.get("total") or 0),
        named_details,
        int(occupancy.get("anonymous") or 0),
        tuple(
            str(last_event.get(name) or "")
            for name in ("direction", "identity_label", "status")
        ),
    )


def attendance_canvas(
    width: int,
    height: int,
    status: dict[str, Any] | None,
) -> np.ndarray:
    """Render a low-rate, read-only attendance panel for the kiosk."""
    canvas = np.full((height, width, 3), (12, 22, 28), dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (width - 1, height - 1), (40, 76, 88), 2)
    passage = (status or {}).get("passage") or {}
    occupancy = passage.get("occupancy") or {}
    total = int(occupancy.get("total") or 0)
    anonymous = int(occupancy.get("anonymous") or 0)
    raw_details = occupancy.get("named_details") or ()
    details = [
        item
        for item in raw_details
        if isinstance(item, dict) and str(item.get("label") or "").strip()
    ]
    if not details:
        details = [
            {"label": str(label), "confidence": None}
            for label in occupancy.get("named", ())
        ]

    scale = max(0.42, min(width, height) / 700.0)
    thickness = 1 if width < 500 else 2

    def put(
        text: str,
        x: int,
        y: int,
        color: tuple[int, int, int],
        size: float = scale,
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

    put("INSIDE CLASSROOM", 18, max(30, round(34 * scale / 0.5)), (100, 220, 190), scale)
    put(
        f"{total} INSIDE",
        18,
        max(66, round(72 * scale / 0.5)),
        (238, 245, 245),
        scale * 1.15,
    )
    y = max(104, round(112 * scale / 0.5))
    line_height = max(28, round(32 * scale / 0.5))
    if details:
        visible = max(1, (height - y - 36) // line_height)
        for detail in details[:visible]:
            label = str(detail.get("label") or "Unknown")[:24]
            confidence = detail.get("confidence")
            suffix = (
                ""
                if confidence is None
                else f"  {min(1.0, max(0.0, float(confidence))) * 100:.0f}%"
            )
            put(f"• {label}{suffix}", 22, y, (215, 235, 235), scale * 0.9)
            y += line_height
        if len(details) > visible:
            put(f"+ {len(details) - visible} more", 22, y, (160, 185, 190), scale * 0.82)
            y += line_height
    elif total == 0:
        put("No identified occupants", 22, y, (155, 175, 180), scale * 0.88)
        y += line_height
    if anonymous:
        put(f"+ {anonymous} unconfirmed", 22, y, (255, 190, 90), scale * 0.82)

    last_event = passage.get("last_event") or {}
    direction = str(last_event.get("direction") or "").upper()
    identity = str(last_event.get("identity_label") or "").strip()
    if direction:
        event_text = f"LATEST: {direction}"
        if identity:
            event_text += f" · {identity[:18]}"
        put(event_text, 18, height - 16, (130, 190, 255), scale * 0.76)
    return canvas


def portrait_canvas(
    latest_frames: dict[str, np.ndarray | None],
    width: int,
    height: int,
    status: dict[str, Any] | None,
    *,
    attendance_frame: np.ndarray | None = None,
) -> np.ndarray:
    """Stack complete camera panes above the attendance panel.

    ``attendance_frame`` lets display clients reuse an unchanged attendance
    panel while new camera previews continue arriving.
    """
    attendance_height = max(190, min(300, round(height * 0.27)))
    video_height = max(2, height - attendance_height)
    first_height = video_height // 2
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    for index, slot_id in enumerate(("A", "B")):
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
    expected_attendance_shape = (height - 2 * first_height, width, 3)
    if attendance_frame is None:
        attendance_frame = attendance_canvas(width, height - 2 * first_height, status)
    elif attendance_frame.shape != expected_attendance_shape:
        raise ValueError(
            "Cached attendance frame does not match the portrait canvas dimensions"
        )
    canvas[2 * first_height :] = attendance_frame
    return canvas


__all__ = [
    "attendance_canvas",
    "attendance_signature",
    "fit_on_canvas",
    "KIOSK_HEIGHT",
    "KIOSK_WIDTH",
    "portrait_canvas",
    "rotate_canvas",
    "status_canvas",
]
