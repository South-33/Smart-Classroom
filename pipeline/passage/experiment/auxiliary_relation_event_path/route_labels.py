"""Scorer-only synthetic actor labels aligned to anonymous Passage person tokens.

Numeric tracker/route IDs are routing keys only. They never enter learned
runtime tensors. Synthetic actor identity is attached after the production
feature frames exist and is used only to construct auxiliary training labels.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.curriculum import build_curriculum
from pipeline.passage.training.resource_policy import initialize_cpu_worker
from pipeline.passage.training.runtime_replay import replay_runtime_tape


@dataclass(slots=True)
class RoutedExample:
    example: training.SceneCrossingExample
    route_ids: torch.Tensor
    route_actor_labels: torch.Tensor
    route_actor_ids: dict[int, frozenset[str]]


class RoutedCollector:
    """Production feature stream plus a non-feature camera-local route sidecar."""

    settle_ms = 0.0

    def __init__(self) -> None:
        self.features = live.SceneCrossingFeatureStream(capture_endpoint_lifecycle=True)
        self.frames: list[live.SceneCrossingFrame] = []
        self.routes: list[torch.Tensor] = []
        self.endpoint_edges: list[tuple[Any, ...]] = []
        self._pending_edges: list[Any] = []
        self._latest_routes: dict[str, tuple[float, torch.Tensor]] = {}
        self.route_labels: dict[tuple[str, str, int], int] = {}
        self._next_route = 0

    def _label(self, role: str, slot_id: str, track_id: int) -> int:
        key = (str(role), str(slot_id), int(track_id))
        value = self.route_labels.get(key)
        if value is None:
            value = self._next_route
            self._next_route += 1
            self.route_labels[key] = value
        return value

    def _route_row(
        self,
        *,
        slot_id,
        camera_role,
        timestamp_ms,
        person_tracks,
        tracker_lifecycle,
    ) -> torch.Tensor:
        ranked = sorted(
            person_tracks,
            key=lambda track: (
                -float(track.confidence),
                -float(
                    max(0, track.bbox[2] - track.bbox[0])
                    * max(0, track.bbox[3] - track.bbox[1])
                ),
            ),
        )[: live.MAX_PEOPLE]
        keys = [(str(slot_id), int(track.track_id)) for track in ranked]
        if self.features.retain_lost_tracklets and len(keys) < live.MAX_PEOPLE:
            lost = []
            for track_id in tracker_lifecycle.get("lost_track_ids") or ():
                key = (str(slot_id), int(track_id))
                history = self.features._track_motion.get(key)
                if not history or key not in self.features._track_last_token:
                    continue
                age = max(0.0, float(timestamp_ms) - history[-1].timestamp_ms)
                if age <= self.features.lost_tracklet_max_age_ms + 1e-9:
                    lost.append((age, key))
            lost.sort(key=lambda row: (row[0], row[1][1]))
            keys.extend(key for _age, key in lost[: live.MAX_PEOPLE - len(keys)])
        route = torch.full((live.MAX_PEOPLE,), -1, dtype=torch.long)
        for index, (slot, track_id) in enumerate(keys):
            route[index] = self._label(camera_role, slot, track_id)
        return route

    def observe_stream(
        self,
        *,
        slot_id,
        camera_role,
        timestamp_ms,
        frame_index,
        frame_size,
        person_tracks,
        tracker_lifecycle,
    ) -> None:
        del frame_index
        self._pending_edges.extend(
            self.features.observe_stream(
                slot_id=slot_id,
                camera_role=camera_role,
                timestamp_ms=timestamp_ms,
                frame_size=frame_size,
                person_tracks=person_tracks,
                tracker_lifecycle=tracker_lifecycle,
            )
        )
        self._latest_routes[str(camera_role)] = (
            float(timestamp_ms),
            self._route_row(
                slot_id=slot_id,
                camera_role=camera_role,
                timestamp_ms=timestamp_ms,
                person_tracks=person_tracks,
                tracker_lifecycle=tracker_lifecycle,
            ),
        )

    def advance(self, timestamp_ms: float) -> None:
        frame = self.features.advance(timestamp_ms)
        if frame is None:
            return
        routes = torch.full(
            (len(live.CAMERA_ROLES), live.MAX_PEOPLE), -1, dtype=torch.long
        )
        for role_index, role in enumerate(live.CAMERA_ROLES):
            latest = self.features._latest.get(role)
            routed = self._latest_routes.get(role)
            if latest is None or routed is None:
                continue
            age = max(0.0, float(timestamp_ms) - float(latest.timestamp_ms))
            if age > live.MAX_CAMERA_AGE_MS + 1e-9:
                continue
            if abs(float(routed[0]) - float(latest.timestamp_ms)) > 1e-6:
                raise AssertionError("routing sidecar timestamp mismatch")
            routes[role_index] = routed[1]
            if int((routes[role_index] >= 0).sum()) != int(
                frame.people_mask[role_index].sum()
            ):
                raise AssertionError("route/token count mismatch")
        self.frames.append(frame)
        self.routes.append(routes)
        self.endpoint_edges.append(tuple(self._pending_edges))
        self._pending_edges.clear()

    def snapshot(self) -> dict[str, Any]:
        return {"events": []}


def routed_example_for_item(item, prove_feature_parity: bool = False) -> RoutedExample:
    build = training.samples_for_world(item, start_observe_seconds=1.0)
    if build.tape is None:
        raise RuntimeError("auxiliary relation world missing runtime tape")
    collector = RoutedCollector()
    replay_runtime_tape(collector, build.tape, flush_ms=0.0)
    if not collector.frames:
        raise RuntimeError("auxiliary relation world emitted no feature frames")
    if prove_feature_parity:
        reference = training._FeatureCollector()
        replay_runtime_tape(reference, build.tape, flush_ms=0.0)
        if len(reference.frames) != len(collector.frames):
            raise AssertionError("routing sidecar changed frame count")
        for left, right in zip(reference.frames, collector.frames, strict=True):
            if (
                not torch.equal(left.people, right.people)
                or not torch.equal(left.people_mask, right.people_mask)
                or not torch.equal(left.camera_meta, right.camera_meta)
            ):
                raise AssertionError("routing sidecar changed production tensors")

    timestamps = torch.tensor(
        [float(frame.timestamp_ms) for frame in collector.frames], dtype=torch.float64
    )
    people = torch.stack([frame.people for frame in collector.frames])
    people_mask = torch.stack([frame.people_mask for frame in collector.frames])
    camera_meta = torch.stack([frame.camera_meta for frame in collector.frames])
    lifecycle = torch.stack(
        [
            frame.lifecycle_events
            if frame.lifecycle_events is not None
            else torch.zeros(live.LIFECYCLE_EVENT_DIM)
            for frame in collector.frames
        ]
    )
    truth = training._truth_events(item)
    labels, supervision = training._supervision_for(
        timestamps,
        camera_meta,
        truth,
        policy=training.DEFAULT_SUPERVISION_POLICY,
    )
    example = training.SceneCrossingExample(
        world_id=str(item.world.world_id),
        family=str(item.family),
        timestamps_ms=timestamps,
        people=people,
        people_mask=people_mask,
        camera_meta=camera_meta,
        lifecycle_events=lifecycle,
        endpoint_edges=tuple(collector.endpoint_edges),
        event_labels=labels,
        event_supervision_mask=supervision,
        truth_events=truth,
        observable_event_keys=frozenset(build.observable_event_keys),
    )
    route_ids = torch.stack(collector.routes)
    route_actors: dict[int, set[str]] = defaultdict(set)
    for sample in build.samples:
        matches = [
            route
            for (role, _slot, track_id), route in collector.route_labels.items()
            if role == str(sample.camera_role)
            and int(track_id) == int(sample.local_track_id)
        ]
        if len(matches) == 1:
            route_actors[int(matches[0])].add(str(sample.actor_id))

    actors = sorted(
        {
            next(iter(values))
            for values in route_actors.values()
            if len(values) == 1
        }
    )
    actor_class = {actor: index for index, actor in enumerate(actors)}
    route_actor_labels = torch.full(route_ids.shape, -1, dtype=torch.int32)
    for route, values in route_actors.items():
        if len(values) != 1:
            continue
        route_actor_labels[route_ids == int(route)] = int(
            actor_class[next(iter(values))]
        )
    return RoutedExample(
        example=example,
        route_ids=route_ids,
        route_actor_labels=route_actor_labels,
        route_actor_ids={
            route: frozenset(values) for route, values in route_actors.items()
        },
    )


def build_items(
    split: str,
    *,
    seed: int,
    scale: float,
    counts: Mapping[str, int],
    source_fps: Sequence[float],
):
    resolved = training.DEFAULT_COUNTS.scaled(float(scale))
    resolved = replace(resolved, **{key: int(value) for key, value in counts.items()})
    items = build_curriculum(split=split, counts=resolved, base_seed=int(seed))
    return [
        training._apply_source_fps_domain_randomization(item, source_fps)
        for item in items
    ]


def build_routed_examples(
    split: str,
    *,
    seed: int,
    scale: float,
    counts: Mapping[str, int],
    source_fps: Sequence[float],
    workers: int,
) -> list[RoutedExample]:
    items = build_items(
        split,
        seed=seed,
        scale=scale,
        counts=counts,
        source_fps=source_fps,
    )
    if workers <= 1:
        return [routed_example_for_item(item) for item in items]
    with ProcessPoolExecutor(
        max_workers=workers, initializer=initialize_cpu_worker
    ) as pool:
        return list(pool.map(routed_example_for_item, items, chunksize=1))
