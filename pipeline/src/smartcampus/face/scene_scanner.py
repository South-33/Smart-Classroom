from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .detection import FaceDetection, FaceDetector
from ..utils import clamp_box


@dataclass(frozen=True, slots=True)
class FaceSceneTrack:
    track_id: int
    bbox: tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class FaceSceneRequest:
    crop: np.ndarray
    offset: tuple[int, int]
    source_shape: tuple[int, int, int]
    frame_index: int
    timestamp_ms: float
    tracks: tuple[FaceSceneTrack, ...]
    auxiliary_detections: tuple[object, ...] = ()


def dynamic_face_scene_crop_bbox(
    frame_shape: Sequence[int],
    person_boxes: Sequence[Sequence[int]],
    *,
    upper_body_ratio: float = 0.72,
    padding_ratio: float = 0.12,
) -> tuple[int, int, int, int] | None:
    """One camera-scaled crop around the useful upper parts of current people.

    The crop is derived entirely from current YOLO/tracker geometry. It adds no
    second doorway calibration and allows one face scan to cover several nearby
    people when their boxes overlap or cluster.
    """

    frame_height, frame_width = int(frame_shape[0]), int(frame_shape[1])
    if min(frame_height, frame_width) <= 0:
        raise ValueError("frame dimensions must be positive")
    if not 0.25 <= float(upper_body_ratio) <= 1.0:
        raise ValueError("upper_body_ratio must be between 0.25 and 1.0")
    if not 0.0 <= float(padding_ratio) <= 1.0:
        raise ValueError("padding_ratio must be between 0 and 1")
    boxes = [
        clamp_box(tuple(int(value) for value in box), frame_width, frame_height)
        for box in person_boxes
    ]
    boxes = [box for box in boxes if box[2] > box[0] and box[3] > box[1]]
    if not boxes:
        return None

    left = min(box[0] for box in boxes)
    right = max(box[2] for box in boxes)
    top = min(box[1] for box in boxes)
    bottom = max(
        box[1] + int(round((box[3] - box[1]) * float(upper_body_ratio)))
        for box in boxes
    )
    width = max(1, right - left)
    height = max(1, bottom - top)
    x_padding = int(round(width * float(padding_ratio)))
    y_padding = int(round(height * float(padding_ratio)))
    return clamp_box(
        (left - x_padding, top - y_padding, right + x_padding, bottom + y_padding),
        frame_width,
        frame_height,
    )


def _full_face_bbox(
    detection: FaceDetection,
    offset: tuple[int, int],
) -> tuple[int, int, int, int]:
    ox, oy = offset
    x1, y1, x2, y2 = detection.bbox
    return ox + x1, oy + y1, ox + x2, oy + y2


def associate_faces_to_tracks(
    request: FaceSceneRequest,
    detections: Sequence[FaceDetection],
) -> dict[int, FaceDetection]:
    """Conservatively attach at most one detected face to each track.

    A face is usable only when its center belongs to exactly one person box.
    Overlap ambiguity intentionally produces no association. This keeps face
    acquisition from reintroducing the wrong-person transfer failure.
    """

    assigned: dict[int, FaceDetection] = {}
    for detection in sorted(detections, key=lambda item: item.score, reverse=True):
        x1, y1, x2, y2 = _full_face_bbox(detection, request.offset)
        center_x = (x1 + x2) * 0.5
        center_y = (y1 + y2) * 0.5
        owners = [
            track
            for track in request.tracks
            if track.bbox[0] <= center_x <= track.bbox[2]
            and track.bbox[1] <= center_y <= track.bbox[3]
        ]
        if len(owners) != 1:
            continue
        track_id = owners[0].track_id
        assigned.setdefault(track_id, detection)
    return assigned


class LatestFaceSceneScanner:
    """One latest-only face-scene request per camera, with no FIFO backlog."""

    def __init__(self, detector: FaceDetector, *, scan_hz: float) -> None:
        if scan_hz <= 0.0:
            raise ValueError("scan_hz must be positive")
        self.detector = detector
        self.interval_ms = 1000.0 / float(scan_hz)
        self._last_scanned_timestamp_ms: float | None = None
        self._pending: FaceSceneRequest | None = None
        self.replaced_requests = 0

    @property
    def pending_count(self) -> int:
        return int(self._pending is not None)

    def publish(
        self,
        frame: np.ndarray,
        tracks: Sequence[FaceSceneTrack],
        *,
        frame_index: int,
        timestamp_ms: float,
        auxiliary_detections: Sequence[object] = (),
    ) -> bool:
        if not tracks:
            return False
        if (
            self._last_scanned_timestamp_ms is not None
            and float(timestamp_ms) - self._last_scanned_timestamp_ms < self.interval_ms
        ):
            return False
        crop_bbox = dynamic_face_scene_crop_bbox(
            frame.shape,
            [track.bbox for track in tracks],
        )
        if crop_bbox is None:
            return False
        x1, y1, x2, y2 = crop_bbox
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return False
        if self._pending is not None:
            self.replaced_requests += 1
        self._pending = FaceSceneRequest(
            crop=crop.copy(),
            offset=(x1, y1),
            source_shape=tuple(int(value) for value in frame.shape),
            frame_index=int(frame_index),
            timestamp_ms=float(timestamp_ms),
            tracks=tuple(tracks),
            auxiliary_detections=tuple(auxiliary_detections),
        )
        return True

    def scan_latest(self) -> tuple[FaceSceneRequest, list[FaceDetection]] | None:
        request = self._pending
        if request is None:
            return None
        self._pending = None
        detections = self.detector.detect(request.crop)
        self._last_scanned_timestamp_ms = request.timestamp_ms
        return request, detections
