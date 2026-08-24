"""Shared, low-cost renderer for the physical terminal and its desktop mirror.

The engine never imports this module. Both display clients consume the same
already-annotated shared preview frames and status snapshot, so the desktop UI
mirror cannot affect capture or inference.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np

TERMINAL_WIDTH = 600
TERMINAL_HEIGHT = 1024
# The physical LCD is a portrait display. Camera B is the outside Arducam;
# keep it in the top pane so the doorway view is immediately visible.
PORTRAIT_CAMERA_ORDER = ("B", "A")



def portrait_pane_height(height: int, width: int = TERMINAL_WIDTH) -> int:
    """Use one uncropped 16:9 camera pane within the portrait terminal."""
    if min(width, height) <= 0:
        return 0
    ideal_height = max(1, round(width * 9.0 / 16.0))
    return min(ideal_height, max(1, height // 2))


def portrait_attendance_height(height: int, width: int = TERMINAL_WIDTH) -> int:
    return max(0, height - 2 * portrait_pane_height(height, width))




def _inside_tracks(status: dict[str, Any] | None) -> list[dict[str, Any]] | None:
    """Return current inside-camera tracks, or None when that stream is absent."""
    for stream in ((status or {}).get("streams") or {}).values():
        if not isinstance(stream, Mapping):
            continue
        camera = stream.get("camera") or {}
        if not isinstance(camera, Mapping):
            continue
        role = str(camera.get("role") or "").casefold()
        profile_id = str(camera.get("profile_id") or "").casefold()
        if "inside" not in role and "inside" not in profile_id:
            continue
        tracks = stream.get("tracks")
        if isinstance(tracks, (list, tuple)):
            return [track for track in tracks if isinstance(track, dict)]
        return []
    return None


def _attendance_details(status: dict[str, Any] | None) -> list[dict[str, Any]]:
    passage = (status or {}).get("passage") or {}
    occupancy = passage.get("occupancy") or {}
    raw_details = occupancy.get("named_details") or ()
    details_by_label = {
        str(item.get("label") or "").strip(): dict(item)
        for item in raw_details
        if isinstance(item, dict) and str(item.get("label") or "").strip()
    }
    for label in occupancy.get("named", ()):
        normalized = str(label).strip()
        if normalized:
            details_by_label.setdefault(
                normalized,
                {"label": normalized, "confidence": None},
            )
    for track in _inside_tracks(status) or ():
        label = str(track.get("label") or "").strip()
        if track.get("is_known") and label:
            details_by_label[label] = {
                "label": label,
                "confidence": track.get("decision_score"),
            }
    return [details_by_label[label] for label in sorted(details_by_label, key=str.casefold)]


def attendance_labels(status: dict[str, Any] | None) -> tuple[str, ...]:
    """Return the ordered, de-duplicated labels shown by the roster."""
    labels: list[str] = []
    for detail in _attendance_details(status):
        label = str(detail.get("label") or "").strip()
        if label and label not in labels:
            labels.append(label)
    return tuple(labels)


def inside_count(status: dict[str, Any] | None) -> int:
    """Return the best current room count for the terminal headline.

    Current tracks cover a missed crossing while the person is visible. The
    passage ledger preserves confirmed occupants after track loss. They refer
    to overlapping people, so take the largest credible count rather than
    adding them and double-counting the room.
    """
    payload = status or {}
    live_total = len(_inside_tracks(payload) or ())
    passage = payload.get("passage") or {}
    occupancy = passage.get("occupancy") or {}
    ledger_total = max(0, int(occupancy.get("total") or 0))
    return max(live_total, ledger_total, len(_attendance_details(payload)))


def attendance_signature(status: dict[str, Any] | None) -> tuple[Any, ...]:
    """Return only fields that can change the visible terminal attendance panel."""
    total = inside_count(status)
    labels = attendance_labels(status)
    anonymous = max(0, total - len(labels))
    return (total, labels, anonymous)


def _short_label(label: str, limit: int = 22) -> str:
    return label if len(label) <= limit else f"{label[: max(1, limit - 3)]}..."


def attendance_canvas(
    width: int,
    height: int,
    status: dict[str, Any] | None,
) -> np.ndarray:
    """Render a high-contrast, sun-readable attendance panel for the physical LCD."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    border = max(2, round(min(width, height) / 220.0))
    cv2.rectangle(canvas, (0, 0), (width - 1, height - 1), (32, 32, 32), border)
    cv2.line(canvas, (0, 0), (width - 1, 0), (80, 80, 80), border + 1)

    passage = (status or {}).get("passage") or {}
    occupancy = passage.get("occupancy") or {}
    total = inside_count(status)
    anonymous = attendance_signature(status)[2]
    labels = attendance_labels(status)
    scale = max(0.85, min(2.0, width / 600.0, height / 348.0))
    padding = max(16, round(22 * scale))

    def put(
        text: str,
        x: int,
        y: int,
        color: tuple[int, int, int],
        size: float,
        thick: int = 2,
    ) -> None:
        cv2.putText(
            canvas,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            size,
            color,
            thick,
            cv2.LINE_AA,
        )

    count_y = max(38, round(52 * scale))
    divider_y = min(height - 1, round(66 * scale))
    # Big, bold, bright pure white occupancy count
    put(f"{total} INSIDE", padding, count_y, (255, 255, 255), 1.15 * scale, thick=2)
    cv2.line(canvas, (padding, divider_y), (width - padding, divider_y), (64, 64, 64), 2)

    row_top = divider_y + max(10, round(10 * scale))
    footer_y = height - max(12, round(16 * scale))
    row_height = max(60, round(78 * scale))
    visible = max(1, (footer_y - row_top - 4) // row_height)
    secondary = ""
    if labels:
        for index, label in enumerate(labels[:visible]):
            row_y = row_top + index * row_height
            text = _short_label(label)
            text_size, baseline = cv2.getTextSize(
                text,
                cv2.FONT_HERSHEY_SIMPLEX,
                1.05 * scale,
                3,
            )
            put(
                text,
                padding,
                row_y + (row_height + text_size[1] - baseline) // 2,
                (255, 255, 255),
                1.05 * scale,
                thick=3,
            )
        extra = len(labels) - visible
        if extra > 0:
            secondary = f"+ {extra} more"
    elif total == 0:
        put("Room is empty", padding, row_top + round(32 * scale), (220, 220, 220), 0.85 * scale, thick=2)
    else:
        put("No identified names", padding, row_top + round(32 * scale), (220, 220, 220), 0.85 * scale, thick=2)

    if anonymous:
        secondary = f"+ {anonymous} unconfirmed"
    if secondary:
        put(secondary, padding, footer_y, (180, 180, 180), 0.65 * scale, thick=2)

    return canvas


__all__ = [
    "attendance_canvas",
    "attendance_labels",
    "attendance_signature",
    "inside_count",
    "TERMINAL_HEIGHT",
    "TERMINAL_WIDTH",
    "portrait_attendance_height",
    "PORTRAIT_CAMERA_ORDER",
    "portrait_pane_height",
]
