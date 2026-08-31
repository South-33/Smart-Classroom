from __future__ import annotations

from typing import Any

import numpy as np

from .vendor.sfsort import SFSORT


class SFSORTTracker:
    """Adapter for the upstream MIT SFSORT implementation.

    SmartCampus keeps this adapter separate from the vendored tracker source so
    the production backend sees the same tracker/result contract as the other
    motion trackers. The upstream implementation is MIT licensed and vendored
    from ``gitmehrdad/SFSORT`` commit ``b1abdeca5ee361c59a20a7fa3937e830846eea82``
    under ``person/vendor`` so production does not depend on a temporary
    benchmark checkout or network-installed package. The vendored update loop
    carries documented SmartCampus safety fixes for intermediate-only recovery,
    recovery-before-new-ID ordering, and duplicate/nested person spawn suppression.
    """

    def __init__(self, *, args: Any, frame_rate: int = 30) -> None:
        del frame_rate
        self._settings = {
            "high_th": float(getattr(args, "track_high_thresh", 0.30)),
            "new_track_th": float(getattr(args, "new_track_thresh", 0.30)),
            "low_th": float(getattr(args, "track_low_thresh", 0.05)),
            "match_th_first": float(getattr(args, "match_th_first", 0.67)),
            "match_th_second": float(getattr(args, "match_th_second", 0.30)),
            "track_first_margin": float(getattr(args, "track_first_margin", 0.0)),
            "dynamic_tuning": bool(getattr(args, "dynamic_tuning", False)),
            "marginal_timeout": int(getattr(args, "marginal_timeout", 45)),
            "central_timeout": int(getattr(args, "central_timeout", 45)),
            "frame_width": int(getattr(args, "frame_width", 1920)),
            "frame_height": int(getattr(args, "frame_height", 1080)),
            "horizontal_margin": getattr(args, "horizontal_margin", None),
            "vertical_margin": getattr(args, "vertical_margin", None),
        }
        self._tracker = SFSORT(dict(self._settings))

    @property
    def frame_id(self) -> int:
        return int(self._tracker.frame_no)

    @frame_id.setter
    def frame_id(self, value: int) -> None:
        self._tracker.frame_no = int(value)

    @property
    def tracked_stracks(self) -> list[Any]:
        return self._tracker.active_tracks

    @property
    def lost_stracks(self) -> list[Any]:
        return self._tracker.lost_tracks

    def reset(self) -> None:
        self._tracker = SFSORT(dict(self._settings))

    @staticmethod
    def _sync_track_contract(track: Any, *, score: float | None = None) -> None:
        """Expose the small Ultralytics track-state contract used downstream."""
        track.xyxy = np.asarray(track.bbox, dtype=np.float32).reshape(4)
        last_frame = int(getattr(track, "last_frame", 0))
        track.frame_id = last_frame
        track.end_frame = last_frame
        track.is_activated = True
        if score is not None:
            track.score = float(score)
        elif not hasattr(track, "score"):
            track.score = 0.0

    @staticmethod
    def _rows(boxes: object) -> np.ndarray:
        raw = getattr(boxes, "data", boxes)
        values = np.asarray(raw, dtype=np.float32)
        if values.size == 0:
            return np.empty((0, 6), dtype=np.float32)
        return values.reshape(-1, values.shape[-1])[:, :6]

    @staticmethod
    def _detection_indices(track_boxes: np.ndarray, detections: np.ndarray) -> np.ndarray:
        # SFSORT writes the matched detector box directly into each active
        # track. Squared coordinate distance is therefore an exact/near-exact
        # lookup. Resolve all active tracks in one vectorized pass instead of
        # repeating a Python/Numpy search for score sync and output building.
        if len(track_boxes) == 0:
            return np.empty((0,), dtype=np.intp)
        if len(detections) == 0:
            raise RuntimeError("SFSORT returned active tracks without current detections")
        deltas = track_boxes[:, None, :] - detections[None, :, :4]
        squared_distance = np.einsum("tni,tni->tn", deltas, deltas)
        return np.argmin(squared_distance, axis=1)

    def update(self, boxes: object, img: object | None = None) -> np.ndarray:
        del img
        rows = self._rows(boxes)
        tracked = self._tracker.update(rows[:, :4], rows[:, 4])
        if len(tracked) == 0:
            for track in self._tracker.lost_tracks:
                self._sync_track_contract(track)
            return np.empty((0, 8), dtype=np.float32)

        track_boxes = np.stack(
            [np.asarray(item[0], dtype=np.float32).reshape(4) for item in tracked]
        )
        track_ids = np.asarray([int(item[1]) for item in tracked], dtype=np.int64)
        detection_indices = self._detection_indices(track_boxes, rows)
        matched_detections = rows[detection_indices]
        active_scores = {
            int(track_id): float(detection[4])
            for track_id, detection in zip(track_ids, matched_detections, strict=True)
        }
        for track in self._tracker.active_tracks:
            self._sync_track_contract(
                track,
                score=active_scores.get(int(track.track_id)),
            )
        for track in self._tracker.lost_tracks:
            self._sync_track_contract(track)

        output = np.empty((len(tracked), 8), dtype=np.float32)
        output[:, :4] = track_boxes
        output[:, 4] = track_ids
        output[:, 5:7] = matched_detections[:, 4:6]
        output[:, 7] = detection_indices
        return output
