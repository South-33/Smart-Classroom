"""Replay production-shaped synthetic tapes through a live Passage runtime.

The synthetic generator already runs the production tracker and pose association
before producing :class:`RuntimeTape`.  This adapter preserves the engine's
per-camera observe -> batch advance ordering so development can score the actual
runtime state machine instead of reimplementing it in a research harness.
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Callable, Mapping, Protocol, Sequence

from pipeline.passage.event_history import events_since
from pipeline.runtime.types import PersonTrack

from pipeline.passage.training.geometry import recording_constrained_cameras
from pipeline.passage.training.runtime_tape import CameraSample, RuntimeTape, SettledEvent


class PassageRuntime(Protocol):
    settle_ms: float

    def observe_stream(
        self,
        *,
        slot_id: str,
        camera_role: str,
        timestamp_ms: float,
        frame_index: int,
        frame_size: tuple[int, int],
        person_tracks: Sequence[PersonTrack],
        tracker_lifecycle: Mapping[str, Any],
    ) -> None: ...

    def advance(self, timestamp_ms: float) -> None: ...

    def snapshot(self) -> dict[str, Any]: ...


def extend_bounded_snapshot_history(
    output: list[dict[str, Any]],
    previous: Sequence[Mapping[str, Any]],
    current: Sequence[Mapping[str, Any]],
) -> None:
    """Append only rows newly exposed by a bounded runtime history snapshot."""
    overlap = min(len(previous), len(current))
    while overlap and list(previous[-overlap:]) != list(current[:overlap]):
        overlap -= 1
    output.extend(dict(row) for row in current[overlap:])


def _person_track(row: Mapping[str, Any]) -> PersonTrack:
    association = row.get("association") or {}
    pose = row.get("pose_keypoints")
    return PersonTrack(
        track_id=int(row["local_track_id"]),
        bbox=tuple(int(value) for value in row["bbox"]),  # type: ignore[arg-type]
        confidence=float(row["detection_confidence"]),
        pose_keypoints=(
            None
            if pose is None
            else tuple(tuple(float(value) for value in point) for point in pose)
        ),
        association_stage=association.get("stage"),
        association_cost=association.get("cost"),
        association_margin=association.get("margin"),
        association_reciprocal=association.get("reciprocal"),
    )


def replay_runtime_tape(
    runtime: PassageRuntime,
    tape: RuntimeTape,
    *,
    flush_ms: float | None = None,
    on_advance: Callable[[float, Mapping[str, Any]], None] | None = None,
    advance_period_ms: float | None = None,
) -> dict[str, Any]:
    """Replay one isolated synthetic world with production engine call ordering.

    ``RuntimeTape`` stores active tracker observations and terminal boundaries,
    while production Passage receives active plus lost tracker IDs.  Reconstruct
    the lost set causally from observations and retirements; do not invent a
    retirement for censored recordings. A tape spanning engine restarts must
    be split so model histories cannot cross from one engine run to another.
    """

    if tape.crosses_engine_restart:
        raise ValueError("Recording contains more than one engine run; split the tape at the engine restart")
    if advance_period_ms is not None and (
        not math.isfinite(float(advance_period_ms)) or advance_period_ms <= 0.0
    ):
        raise ValueError("advance_period_ms must be finite and positive")

    if flush_ms is not None and (not math.isfinite(flush_ms) or flush_ms < 0.0):
        raise ValueError("runtime tape flush duration must be finite and non-negative")
    observations: dict[tuple[str, int], list[Mapping[str, Any]]] = defaultdict(list)
    boundaries: dict[tuple[str, int], list[Any]] = defaultdict(list)
    observed_sizes: dict[str, tuple[int, int]] = {}
    for row in tape.observations:
        slot_id = str(row["slot_id"])
        key = (slot_id, int(row["frame_index"]))
        observations[key].append(row)
        observed_sizes[slot_id] = tuple(int(value) for value in row["frame_size"])  # type: ignore[assignment]
    for boundary in tape.boundaries:
        boundaries[(str(boundary.slot_id), int(boundary.frame_index))].append(boundary)

    batches: dict[int, list[CameraSample]] = defaultdict(list)
    seen_frames: set[tuple[str, int]] = set()
    for sample in tape.camera_samples:
        key = (str(sample.slot_id), int(sample.frame_index))
        if key in seen_frames:
            # Rows and retirements lack a separate run key. Replaying reused
            # frame indices together would feed post-restart evidence to the old run.
            raise ValueError(f"Camera frame {key!r} was reused; split the tape at the engine restart")
        if not math.isfinite(sample.timestamp_ms):
            raise ValueError("Camera sample time must be finite")
        if advance_period_ms is not None and sample.timestamp_ms + advance_period_ms <= sample.timestamp_ms:
            raise ValueError("advance_period_ms is too small for the camera time")
        seen_frames.add(key)
        batch_index = sample.frame_index if sample.batch_index is None else sample.batch_index
        batches[batch_index].append(sample)

    default_size_by_role = {
        str(role): (int(camera.width), int(camera.height))
        for role, camera in recording_constrained_cameras().items()
    }
    known_ids: dict[str, set[int]] = defaultdict(set)
    last_timestamp_ms = 0.0
    next_advance_ms: float | None = None

    all_events: list[dict[str, Any]] = []
    seen_events = 0

    def capture_events(timestamp_ms: float) -> None:
        nonlocal seen_events
        snapshot = runtime.snapshot()
        history = snapshot.get("events") or ()
        total = int(snapshot.get("event_history_total", len(history)))
        all_events.extend(dict(event) for event in events_since(history, total, seen_events))
        seen_events = total
        if on_advance is not None:
            on_advance(float(timestamp_ms), snapshot)

    def advance_once(timestamp_ms: float) -> None:
        runtime.advance(float(timestamp_ms))
        capture_events(timestamp_ms)

    # Capture-time skew can interleave samples from adjacent batches on tape.
    for batch_index in sorted(batches):
        batch = batches[batch_index]
        # Skew can put a one-sided subframe behind the preceding pair. Only
        # the shared clock is monotone; each camera keeps its own capture time.
        last_timestamp_ms = max(last_timestamp_ms, max(sample.timestamp_ms for sample in batch))
        if advance_period_ms is not None and next_advance_ms is not None:
            while next_advance_ms < last_timestamp_ms - 1e-9:
                advance_once(next_advance_ms)
                next_advance_ms += float(advance_period_ms)
        for sample in batch:
            slot_id = str(sample.slot_id)
            if sample.reset_membership:
                known_ids[slot_id].clear()
            frame_index = int(sample.frame_index)
            key = (slot_id, frame_index)
            retired_ids = {
                int(boundary.local_track_id)
                for boundary in boundaries.get(key, ())
                if boundary.kind == "retired"
            }
            known_ids[slot_id].difference_update(retired_ids)

            rows = observations.get(key, ())
            active_ids = {int(row["local_track_id"]) for row in rows}
            known_ids[slot_id].update(active_ids)
            lost_ids = known_ids[slot_id] - active_ids
            frame_size = observed_sizes.get(
                slot_id,
                default_size_by_role.get(str(sample.camera_role), (1920, 1080)),
            )
            runtime.observe_stream(
                slot_id=slot_id,
                camera_role=str(sample.camera_role),
                timestamp_ms=float(sample.timestamp_ms),
                frame_index=frame_index,
                frame_size=frame_size,
                person_tracks=tuple(_person_track(row) for row in rows),
                tracker_lifecycle={
                    "active_track_ids": sorted(active_ids),
                    "lost_track_ids": sorted(lost_ids),
                },
            )
        if advance_period_ms is None:
            advance_once(last_timestamp_ms)
        elif next_advance_ms is None:
            advance_once(last_timestamp_ms)
            next_advance_ms = last_timestamp_ms + float(advance_period_ms)
        elif next_advance_ms <= last_timestamp_ms + 1e-9:
            advance_once(next_advance_ms)
            next_advance_ms += float(advance_period_ms)

    if batches:
        resolved_flush_ms = (
            max(100.0, 2.0 * float(runtime.settle_ms) + 100.0)
            if flush_ms is None
            else float(flush_ms)
        )
        flush_timestamp_ms = last_timestamp_ms + resolved_flush_ms
        if not math.isfinite(flush_timestamp_ms):
            raise ValueError("runtime tape flush time must be finite")
        flush = getattr(runtime, "flush", None)
        if callable(flush):
            flush(flush_timestamp_ms)
        else:
            runtime.advance(flush_timestamp_ms)
        capture_events(flush_timestamp_ms)
    snapshot = runtime.snapshot()
    snapshot["events"] = all_events
    return snapshot


def settled_events_from_snapshot(
    snapshot: Mapping[str, Any],
    *,
    stream_id: str,
) -> tuple[SettledEvent, ...]:
    """Convert public runtime event payloads back to the shared scoring type."""

    output: list[SettledEvent] = []
    for event in snapshot.get("events") or ():
        timestamps = (float(event["timestamp_ms"]),)
        output.append(
            SettledEvent(
                stream_id=str(stream_id),
                direction=str(event["direction"]),  # type: ignore[arg-type]
                emitted_at_ms=float(event["emitted_at_ms"]),
                evidence_ids=tuple(str(value) for value in event.get("evidence_ids") or ()),
                evidence_timestamps_ms=timestamps,
                settlement=str(event["settlement"]),  # type: ignore[arg-type]
            )
        )
    return tuple(output)
