"""Frozen V32 passage-cycle execution over shared perception resources.

This module owns the bounded per-camera-cycle mechanics that sit between raw
recognition snapshots and :class:`V30PassageRuntime`. V32 still owns the sparse
PersonViT scheduling policy during migration, but the model implementation is
shared and every produced embedding can also be published into the anonymous
continuity cache for successor consumers. No second body-ReID call is made.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Sequence

from ..continuity import ContinuityOwner
from .v30_runtime import V30PassageRuntime, V30Track


@dataclass(frozen=True, slots=True)
class PassageCycleStream:
    slot_id: str
    camera_role: str
    frame: Any
    snapshots: Sequence[Any]
    captured_at: float


@dataclass(frozen=True, slots=True)
class PassageCycleResult:
    elapsed_ms: float
    personvit_ms: float
    personvit_batch_size: int
    personvit_eligible_count: int
    timestamp_ms: float
    emitted: tuple[Any, ...]
    snapshots_by_track: dict[tuple[str, int], Any]
    observed_slots: frozenset[str]
    shared_body_embeddings_published: int


def service_passage_cycle(
    runtime: V30PassageRuntime,
    personvit: Any,
    streams: Sequence[PassageCycleStream],
    *,
    continuity: ContinuityOwner | None = None,
) -> PassageCycleResult:
    """Execute one bounded production V32 cycle over the frozen V30 base runtime."""

    started = time.perf_counter()
    observed_slots = frozenset(stream.slot_id for stream in streams)
    stream_by_slot = {stream.slot_id: stream for stream in streams}
    candidates: list[tuple[tuple[float, float, str, int], str, Any, Any]] = []
    for stream in streams:
        frame_size = (stream.frame.shape[1], stream.frame.shape[0])
        for snapshot in stream.snapshots:
            decision = runtime.embedding_schedule_decision(
                stream.slot_id,
                snapshot.track_id,
                snapshot.timestamp_ms,
                camera_role=stream.camera_role,
                bbox=snapshot.bbox,
                frame_size=frame_size,
            )
            if decision is None:
                continue
            candidates.append(
                (
                    (*decision.priority, stream.slot_id, int(snapshot.track_id)),
                    stream.slot_id,
                    snapshot,
                    decision,
                )
            )
    candidates.sort(key=lambda item: item[0])
    selected = candidates[: runtime.max_embed_batch]
    runtime.record_embedding_batch(
        [decision for _priority, _slot_id, _snapshot, decision in selected],
        eligible_count=len(candidates),
    )

    embeddings: dict[tuple[str, int], Any] = {}
    shared_body_embeddings_published = 0
    personvit_ms = 0.0
    if selected:
        crops = [
            personvit.crop(stream_by_slot[slot_id].frame, snapshot.bbox)
            for _priority, slot_id, snapshot, _decision in selected
        ]
        vectors = personvit.embed_crops(crops)
        for (_priority, slot_id, snapshot, _decision), vector in zip(
            selected, vectors, strict=True
        ):
            embeddings[(slot_id, int(snapshot.track_id))] = vector
            if continuity is not None:
                continuity_id = continuity.continuity_id_for_raw(
                    slot_id,
                    int(snapshot.track_id),
                )
                if continuity_id is not None and continuity.record_body_embedding(
                    continuity_id,
                    timestamp_ms=float(snapshot.timestamp_ms),
                    embedding=vector,
                ):
                    shared_body_embeddings_published += 1
        personvit_ms = float(personvit.last_inference_ms)

    tracks: list[V30Track] = []
    snapshots_by_track: dict[tuple[str, int], Any] = {}
    for stream in streams:
        frame_size = (stream.frame.shape[1], stream.frame.shape[0])
        for snapshot in stream.snapshots:
            identity_label = (
                snapshot.decision_label
                if snapshot.is_known and snapshot.decision_status == "accepted"
                else None
            )
            track_id = int(snapshot.track_id)
            tracks.append(
                V30Track(
                    slot_id=stream.slot_id,
                    camera_role=stream.camera_role,
                    raw_track_id=track_id,
                    timestamp_ms=float(snapshot.timestamp_ms),
                    frame_index=int(snapshot.frame_index),
                    bbox=snapshot.bbox,
                    frame_size=frame_size,
                    embedding=embeddings.get((stream.slot_id, track_id)),
                    identity_label=identity_label,
                    identity_confident=identity_label is not None,
                )
            )
            snapshots_by_track[(stream.slot_id, track_id)] = snapshot

    timestamp_ms = max(
        (stream.captured_at for stream in streams),
        default=time.monotonic(),
    ) * 1_000.0
    emitted = tuple(
        runtime.observe_cycle(
            tracks,
            timestamp_ms=timestamp_ms,
            observed_slots=set(observed_slots),
        )
    )
    runtime.retain_identity_links(
        set(snapshots_by_track),
        timestamp_ms=timestamp_ms,
        observed_slots=set(observed_slots),
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return PassageCycleResult(
        elapsed_ms=elapsed_ms,
        personvit_ms=personvit_ms,
        personvit_batch_size=len(selected),
        personvit_eligible_count=len(candidates),
        timestamp_ms=timestamp_ms,
        emitted=emitted,
        snapshots_by_track=snapshots_by_track,
        observed_slots=observed_slots,
        shared_body_embeddings_published=shared_body_embeddings_published,
    )
