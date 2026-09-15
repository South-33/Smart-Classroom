"""Bounded latest-only scheduling for shared body ReID.

The camera/tracker path owns observations.  This module only decides when a
small RGB crop should be queued for the shared body embedding model.  It never
assigns an enrolled identity and it never keeps a full camera frame alive.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np

from ..continuity import ContinuityTrack, ContinuityUpdate


@dataclass(frozen=True, slots=True)
class BodyReidRequest:
    continuity_id: str
    slot_id: str
    raw_track_id: int
    frame_index: int
    timestamp_ms: float
    crop: np.ndarray


class BodyReidQueue:
    """Periodic learned-ReID reference/fallback queue.

    This queue refreshes visible continuity tokens on a cadence. It is preserved
    for frozen V32/reference work and learned-ReID experiments, but it is not an
    ambiguity-triggered recovery policy. Root production keeps it disabled.
    """

    def __init__(
        self,
        *,
        refresh_ms: float = 500.0,
        max_request_age_ms: float = 250.0,
        max_pending: int = 16,
    ) -> None:
        if refresh_ms <= 0.0:
            raise ValueError("body ReID refresh_ms must be positive")
        if max_request_age_ms <= 0.0:
            raise ValueError("body ReID max_request_age_ms must be positive")
        if max_pending <= 0:
            raise ValueError("body ReID max_pending must be positive")
        self.refresh_ms = float(refresh_ms)
        self.max_request_age_ms = float(max_request_age_ms)
        self.max_pending = int(max_pending)
        self._pending: dict[str, BodyReidRequest] = {}
        self._last_completed_ms: dict[str, float] = {}
        self._slot_by_continuity: dict[str, str] = {}
        self.dropped_stale = 0
        self.dropped_capacity = 0
        self.replaced_stale = 0

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def snapshot(self) -> dict[str, int | float]:
        """Return cheap scheduler telemetry for status and soak qualification."""

        return {
            "pending": len(self._pending),
            "refresh_ms": self.refresh_ms,
            "max_request_age_ms": self.max_request_age_ms,
            "max_pending": self.max_pending,
            "sampled_lineages": len(self._last_completed_ms),
            "dropped_stale": self.dropped_stale,
            "dropped_capacity": self.dropped_capacity,
            "replaced_stale": self.replaced_stale,
        }

    def observe(
        self,
        update: ContinuityUpdate,
        *,
        frames_by_slot: Mapping[str, np.ndarray],
        cropper: Callable[[np.ndarray, Sequence[int]], np.ndarray],
        max_new_requests: int,
    ) -> int:
        """Queue due visible tracks without retaining source frames.

        A pending request is not recopied every camera tick.  If it becomes too
        old while higher-priority work occupies the GPU, one fresh small crop
        replaces it.  This keeps the queue latest-ish without turning crop
        preparation itself into per-frame crowd work.
        """

        if max_new_requests <= 0:
            raise ValueError("body ReID max_new_requests must be positive")

        observed_slots = set(update.observed_slots)
        live_ids = {track.continuity_id for track in update.tracks}
        for track in update.tracks:
            self._slot_by_continuity[track.continuity_id] = track.slot_id
        for continuity_id in tuple(self._last_completed_ms):
            if (
                self._slot_by_continuity.get(continuity_id) in observed_slots
                and continuity_id not in live_ids
            ):
                self._last_completed_ms.pop(continuity_id, None)
                self._slot_by_continuity.pop(continuity_id, None)

        visible = [
            track
            for track in update.tracks
            if track.visible and track.slot_id in frames_by_slot
        ]
        visible.sort(key=self._priority)
        added = 0
        for track in visible:
            if added >= int(max_new_requests):
                break
            completed_at = self._last_completed_ms.get(track.continuity_id)
            if (
                completed_at is not None
                and track.last_observed_at_ms - completed_at < self.refresh_ms
            ):
                continue

            pending = self._pending.get(track.continuity_id)
            if pending is not None:
                if track.last_observed_at_ms - pending.timestamp_ms <= self.max_request_age_ms:
                    continue
                self._pending.pop(track.continuity_id, None)
                self.replaced_stale += 1

            if len(self._pending) >= self.max_pending:
                self.dropped_capacity += 1
                continue

            crop = cropper(frames_by_slot[track.slot_id], track.bbox)
            # The shared TensorRT owner validates the exact input contract too,
            # but failing here prevents malformed crops from living in a queue.
            if crop.shape != (256, 128, 3) or crop.dtype != np.uint8:
                raise ValueError("body ReID cropper must return uint8 RGB 256x128x3")
            self._pending[track.continuity_id] = BodyReidRequest(
                continuity_id=track.continuity_id,
                slot_id=track.slot_id,
                raw_track_id=track.raw_track_id,
                frame_index=track.frame_index,
                timestamp_ms=track.last_observed_at_ms,
                crop=crop,
            )
            added += 1
        return added

    def pop_batch(
        self,
        *,
        now_ms: float,
        max_batch_size: int,
    ) -> tuple[BodyReidRequest, ...]:
        if max_batch_size <= 0:
            raise ValueError("body ReID max_batch_size must be positive")
        self._drop_stale(float(now_ms))
        ranked = sorted(
            self._pending.values(),
            key=lambda request: (
                self._last_completed_ms.get(request.continuity_id, float("-inf")),
                request.timestamp_ms,
                request.slot_id,
                request.raw_track_id,
            ),
        )
        selected = tuple(ranked[: int(max_batch_size)])
        for request in selected:
            self._pending.pop(request.continuity_id, None)
        return selected

    def mark_completed(self, request: BodyReidRequest) -> None:
        previous = self._last_completed_ms.get(request.continuity_id)
        if previous is None or request.timestamp_ms > previous:
            self._last_completed_ms[request.continuity_id] = request.timestamp_ms

    def clear(self) -> None:
        self._pending.clear()
        self._last_completed_ms.clear()
        self._slot_by_continuity.clear()

    def _drop_stale(self, now_ms: float) -> None:
        for continuity_id, request in tuple(self._pending.items()):
            if now_ms - request.timestamp_ms > self.max_request_age_ms:
                self._pending.pop(continuity_id, None)
                self.dropped_stale += 1

    def _priority(self, track: ContinuityTrack) -> tuple[bool, float, str, int]:
        completed_at = self._last_completed_ms.get(track.continuity_id)
        return (
            completed_at is not None,
            float("-inf") if completed_at is None else completed_at,
            track.slot_id,
            track.raw_track_id,
        )
