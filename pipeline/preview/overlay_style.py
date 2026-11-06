"""Shared person-overlay style for live and retained viewing."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cv2

from pipeline.pose.body_pose import COCO_SKELETON


UNKNOWN_BOX_COLOR = (0, 190, 255)
KNOWN_BOX_COLOR = (70, 220, 120)
SPOOF_BOX_COLOR = (40, 40, 235)
PROVISIONAL_BOX_COLOR = (0, 255, 255)
PERSON_BOX_THICKNESS = 2
POSE_LINK_COLOR = (255, 170, 40)
POSE_POINT_COLOR = (255, 210, 80)
POSE_CONFIDENCE = 0.35


def person_box_color(
    *,
    is_known: bool,
    is_spoof: bool,
    is_provisional: bool = False,
) -> tuple[int, int, int]:
    """Return the canonical BGR color for one person box."""
    if is_spoof:
        return SPOOF_BOX_COLOR
    if is_known:
        return KNOWN_BOX_COLOR
    if is_provisional:
        return PROVISIONAL_BOX_COLOR
    return UNKNOWN_BOX_COLOR


def draw_person_box(
    frame: Any,
    bbox: tuple[int, int, int, int],
    color: tuple[int, int, int],
) -> None:
    """Draw one chroma-safe person box without anti-aliased gray fringe."""
    x1, y1, x2, y2 = bbox
    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        PERSON_BOX_THICKNESS,
        cv2.LINE_8,
    )


def draw_pose(
    frame: Any,
    points: Sequence[tuple[int, int, float]],
) -> None:
    """Draw the shared live/review pose style for already-scaled points."""
    for first, second in COCO_SKELETON:
        if (
            first >= len(points)
            or second >= len(points)
            or points[first][2] < POSE_CONFIDENCE
            or points[second][2] < POSE_CONFIDENCE
        ):
            continue
        cv2.line(
            frame,
            points[first][:2],
            points[second][:2],
            POSE_LINK_COLOR,
            1,
            cv2.LINE_AA,
        )
    for x, y, confidence in points:
        if confidence >= POSE_CONFIDENCE:
            cv2.circle(frame, (x, y), 2, POSE_POINT_COLOR, -1, cv2.LINE_AA)
