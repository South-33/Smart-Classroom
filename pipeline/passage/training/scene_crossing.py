"""Synthetic-only training for the continuous joint scene crossing model."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from functools import partial
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Callable, Mapping, Sequence

import torch
from torch.utils.data import DataLoader, Dataset

from pipeline.passage.training.resource_policy import (
    initialize_cpu_worker,
    recommended_dataset_workers,
)

from pipeline.passage.scene_crossing import (
    BASE_PERSON_DIM,
    CAMERA_META_DIM,
    CAMERA_ROLES,
    CHECKPOINT_VERSION,
    DECODER_POLICY,
    DECISION_DELAY_MS,
    DIRECTIONS,
    EVENT_LANES,
    EVENT_SUPPORT_LOOKBACK_MS,
    EVENT_SUPPORT_MAX_DELAY_MS,
    EVENT_SUPPORT_POLICY,
    EVENT_SUPPORT_ROLE_SLACK_MS,
    MAX_CAMERA_AGE_MS,
    MAX_PEOPLE,
    MAX_TRACK_STATES_PER_SLOT,
    LOST_TRACKLET_MAX_AGE_MS,
    LOST_TRACKLET_POLICY,
    LIFECYCLE_EVENT_DIM,
    MOTION_DIM,
    MOTION_HORIZONS_MS,
    MOTION_HISTORY_MAX_STATES,
    MOTION_MAX_GAP_MS,
    EVENT_LANE_REUSE_MS,
    OUTPUT_CONTRACT,
    PEAK_REFRACTORY_MS,
    PERSON_EMBED_DIM,
    PERSON_DIM,
    PERSON_POOLING,
    PERSON_SET_SLOTS,
    SAMPLE_HZ,
    SAMPLE_POLICY,
    TEMPORAL_NORMALIZATION,
    SceneCrossingFrame,
    SceneCrossingSettlement,
    _EndpointLifecycleEdge,
    _EndpointTrackSnapshot,
    SceneCrossingFeatureStream,
    SceneCrossingModel,
    SceneCrossingDirectionalModel,
    _model_for_checkpoint,
)
from pipeline.passage.settlement import SettledEvent
from pipeline.runtime.jetson_performance import is_jetson

from pipeline.passage.training.curriculum import DEFAULT_COUNTS, CurriculumCounts, build_curriculum
from pipeline.passage.training.failure_reconstruction import load_family_specs
from pipeline.passage.training.runtime_replay import (
    replay_runtime_tape,
    settled_events_from_snapshot,
)
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import (
    _truth_events,
    DEFAULT_EVENT_ASSOCIATION_MS,
    TruthEvent,
    _score_settled_events,
    samples_for_world,
)

EVENT_FOCAL_GAMMA = 2.0
EVENT_HEATMAP_NEGATIVE_BETA = 4.0
EVENT_HEATMAP_SIGMA_MS = 75.0
EVENT_HEATMAP_RADIUS_MS = 225.0
HARD_NEGATIVE_SEQUENCE_WEIGHT = 2.0
SUPERVISION_PHYSICAL_TRUTH = "physical_truth_fixed_delay"
SUPERVISION_CAUSAL_SUPPORT = "causal_cross_camera_support_adaptive"
SUPERVISION_POLICIES = (
    SUPERVISION_PHYSICAL_TRUTH,
    SUPERVISION_CAUSAL_SUPPORT,
)
DEFAULT_SUPERVISION_POLICY = SUPERVISION_PHYSICAL_TRUTH
EXAMPLE_CACHE_SCHEMA_VERSION = 8
_REPO_ROOT = Path(__file__).resolve().parents[3]
_TRAINING_OUTPUT_ROOT = Path(__file__).resolve().parent / "output"
_TRAIN_SOURCE_PATH = "pipeline/passage/training/train.py"
_EXAMPLE_CACHE_SOURCE_PATHS = (
    "pipeline/passage/training/scenes/classroom/scene.json",
    "pipeline/passage/training/crowd_motion.py",
    "pipeline/passage/training/crowded_worlds.py",
    "pipeline/passage/training/curriculum.py",
    "pipeline/passage/training/geometry.py",
    "pipeline/passage/training/motion.py",
    "pipeline/passage/training/physical_worlds.py",
    "pipeline/passage/training/runtime_replay.py",
    "pipeline/passage/training/runtime_tape.py",
    "pipeline/passage/training/synthetic.py",
    "pipeline/passage/training/timing.py",
    "pipeline/passage/training/worlds.py",
    "pipeline/passage/features.py",
    "pipeline/tracking/tracktrack.yaml",
    "pyproject.toml",
)


@dataclass(frozen=True, slots=True)
class SceneCrossingExample:
    world_id: str
    family: str
    timestamps_ms: torch.Tensor
    people: torch.Tensor
    people_mask: torch.Tensor
    camera_meta: torch.Tensor
    event_labels: torch.Tensor
    event_supervision_mask: torch.Tensor
    truth_events: tuple[TruthEvent, ...]
    observable_event_keys: frozenset[tuple[str, str, str, float]]
    lifecycle_events: torch.Tensor | None = None
    endpoint_edges: tuple[tuple[_EndpointLifecycleEdge, ...], ...] = ()
    # Optional synthetic-training policy. This is deliberately not part of the
    # generation cache: experiments may derive it from a frozen source model
    # after loading the same observation tensors.
    source_preservation_mode: torch.Tensor | None = None


def _train_generation_contract_sha256() -> str:
    """Hash only the train.py source that can affect scene feature generation.

    Scene-crossing examples call ``samples_for_world`` directly. Event scoring,
    reporting and event scoring below ``_quantile`` cannot change
    the cached observation tensors, so those edits should not invalidate
    multi-gigabyte feature caches.
    """

    source = (_REPO_ROOT / _TRAIN_SOURCE_PATH).read_text(encoding="utf-8")
    marker = "\ndef _quantile("
    prefix, separator, _rest = source.partition(marker)
    if not separator:
        raise RuntimeError("could not locate train.py scene-generation cache boundary")
    return hashlib.sha256(prefix.encode()).hexdigest()


def _example_cache_binding(
    *,
    split: str,
    counts: CurriculumCounts,
    seed: int,
    retain_retired_tracklets: bool = False,
    source_fps_values: Sequence[float] = (),
    family_specs: Sequence[Mapping[str, Any]] = (),
    family_count: int = 100,
) -> dict[str, Any]:
    local_contract = inspect.getsource(SceneCrossingFeatureStream)
    binding: dict[str, Any] = {
        "schema_version": EXAMPLE_CACHE_SCHEMA_VERSION,
        "split": str(split),
        "counts": asdict(counts),
        "seed": int(seed),
        "data_policy": "synthetic_only",
        "sample_hz": SAMPLE_HZ,
        "sample_policy": SAMPLE_POLICY,
        "person_dim": PERSON_DIM,
        "local_contract_sha256": hashlib.sha256(local_contract.encode()).hexdigest(),
        "train_generation_contract_sha256": _train_generation_contract_sha256(),
        "source_sha256": {
            relative: sha256_file(_REPO_ROOT / relative)
            for relative in _EXAMPLE_CACHE_SOURCE_PATHS
        },
    }
    if retain_retired_tracklets:
        binding["feature_stream"] = {"retain_retired_tracklets": True}
    if source_fps_values:
        binding["source_fps_domain_randomization"] = [
            float(value) for value in source_fps_values
        ]
    if family_specs:
        canonical_specs = json.dumps(list(family_specs), sort_keys=True, separators=(",", ":"))
        binding["reconstruction"] = {
            "family_count": int(family_count),
            "case_ids": [str(spec["case_id"]) for spec in family_specs],
            "specs_sha256": hashlib.sha256(canonical_specs.encode()).hexdigest(),
            "generator_sha256": sha256_file(
                _REPO_ROOT
                / "pipeline/passage/training/failure_reconstruction.py"
            ),
        }
    return binding


def _apply_source_fps_domain_randomization(
    item,
    source_fps_values: Sequence[float],
):
    """Assign one deterministic synthetic source FPS unless a family set one.

    The choice depends only on world identity and the ordered FPS support.  This
    keeps train/dev generation reproducible while making camera cadence a
    nuisance variable instead of a fixed 30 FPS simulator assumption.
    """

    values = tuple(float(value) for value in source_fps_values)
    if not values:
        return item
    if any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError("source FPS values must be finite and positive")
    # Authored observation options often define a mechanism-specific synthetic
    # probe (forced blackout, detector stress, camera geometry, reconstructed
    # failure, etc.).  Changing source cadence can destroy the mechanism itself,
    # as the handoff-fragmentation family demonstrates.  Domain-randomize only
    # unconstrained base worlds; authored stress families keep their contract.
    if item.observation_options:
        return item
    options: dict[str, Any] = {}
    digest = hashlib.sha256(
        f"{item.world.world_id}|scene-crossing-source-fps-v1".encode()
    ).digest()
    choice = int.from_bytes(digest[:8], "big") % len(values)
    options["fps"] = values[choice]
    return replace(item, observation_options=options)


def _example_cache_path(binding: Mapping[str, Any]) -> Path:
    key = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
    return _TRAINING_OUTPUT_ROOT / "scene-crossing-datasets" / f"{key}.pt"


def _example_to_cache(example: SceneCrossingExample) -> dict[str, Any]:
    return {
        "world_id": example.world_id,
        "family": example.family,
        "timestamps_ms": example.timestamps_ms,
        "people": example.people,
        "people_mask": example.people_mask,
        "camera_meta": example.camera_meta,
        "lifecycle_events": example.lifecycle_events,
        "endpoint_edges": [[asdict(edge) for edge in edges] for edges in example.endpoint_edges],
        "truth_events": [
            (
                event.world_id,
                event.family,
                event.actor_id,
                event.direction,
                float(event.timestamp_ms),
            )
            for event in example.truth_events
        ],
        "observable_event_keys": [tuple(key) for key in example.observable_event_keys],
    }


def _example_from_cache(
    row: Mapping[str, Any],
    *,
    supervision_policy: str = DEFAULT_SUPERVISION_POLICY,
) -> SceneCrossingExample:
    truth_events = tuple(TruthEvent(*values) for values in row["truth_events"])
    observable_event_keys = frozenset(
        tuple(key) for key in row["observable_event_keys"]
    )
    event_labels, event_supervision_mask = _supervision_for(
        row["timestamps_ms"],
        row["camera_meta"],
        truth_events,
        policy=supervision_policy,
    )
    return SceneCrossingExample(
        world_id=str(row["world_id"]),
        family=str(row["family"]),
        timestamps_ms=row["timestamps_ms"],
        people=row["people"],
        people_mask=row["people_mask"],
        camera_meta=row["camera_meta"],
        lifecycle_events=row["lifecycle_events"],
        endpoint_edges=tuple(tuple(_EndpointLifecycleEdge(**{
            **edge, "snapshot": _EndpointTrackSnapshot(**edge["snapshot"]) if edge["snapshot"] is not None else None,
        }) for edge in edges) for edges in row["endpoint_edges"]),
        event_labels=event_labels,
        event_supervision_mask=event_supervision_mask,
        truth_events=truth_events,
        observable_event_keys=observable_event_keys,
    )


class _FeatureCollector:
    """Replay target that exposes the exact production joint feature clock."""

    settle_ms = 0.0

    def __init__(self, *, retain_retired_tracklets: bool = False) -> None:
        self.features = SceneCrossingFeatureStream(
            retain_retired_tracklets=retain_retired_tracklets,
            capture_endpoint_lifecycle=True,
        )
        self.frames = []
        self.endpoint_edges = []
        self._pending_edges = []

    def observe_stream(
        self,
        *,
        slot_id: str,
        camera_role: str,
        timestamp_ms: float,
        frame_index: int,
        frame_size: tuple[int, int],
        person_tracks,
        tracker_lifecycle: Mapping[str, Any],
    ) -> None:
        del frame_index
        self._pending_edges.extend(self.features.observe_stream(
            slot_id=slot_id,
            camera_role=camera_role,
            timestamp_ms=timestamp_ms,
            frame_size=frame_size,
            person_tracks=person_tracks,
            tracker_lifecycle=tracker_lifecycle,
        ))

    def advance(self, timestamp_ms: float) -> None:
        frame = self.features.advance(timestamp_ms)
        if frame is not None:
            self.frames.append(frame)
            self.endpoint_edges.append(tuple(self._pending_edges))
            self._pending_edges.clear()

    def snapshot(self) -> dict[str, Any]:
        return {"events": []}


def _event_targets_for(
    timestamps_ms: torch.Tensor,
    truth_events: Sequence[TruthEvent],
    *,
    target_ms_by_key: Mapping[tuple[str, str, str, float], float] | None = None,
) -> torch.Tensor:
    """Render event centers as narrow temporal heatmaps on reusable lanes."""

    labels = torch.zeros(
        (len(timestamps_ms), len(DIRECTIONS), len(EVENT_LANES)),
        dtype=torch.float32,
    )
    timestamps = [float(value) for value in timestamps_ms.tolist()]
    for direction_index, direction in enumerate(DIRECTIONS):
        direction_truth = sorted(
            (truth for truth in truth_events if str(truth.direction) == direction),
            key=lambda truth: float(truth.timestamp_ms),
        )
        last_target_ms = [-float("inf")] * len(EVENT_LANES)
        for truth in direction_truth:
            truth_ms = float(truth.timestamp_ms)
            target_ms = (
                truth_ms + DECISION_DELAY_MS
                if target_ms_by_key is None
                else float(target_ms_by_key[truth.key])
            )
            index = next(
                (
                    i
                    for i, timestamp in enumerate(timestamps)
                    if timestamp >= target_ms - 1e-9
                ),
                None,
            )
            if index is None:
                continue
            reusable = [
                lane_index
                for lane_index, last_ms in enumerate(last_target_ms)
                if target_ms - last_ms >= EVENT_LANE_REUSE_MS - 1e-9
            ]
            if reusable:
                lane_index = reusable[0]
            else:
                lane_index = min(
                    range(len(EVENT_LANES)),
                    key=lambda candidate: last_target_ms[candidate],
                )
            center_ms = timestamps[index]
            for heatmap_index, timestamp in enumerate(timestamps):
                distance_ms = abs(timestamp - center_ms)
                if distance_ms > EVENT_HEATMAP_RADIUS_MS + 1e-9:
                    continue
                value = math.exp(-0.5 * (distance_ms / EVENT_HEATMAP_SIGMA_MS) ** 2)
                labels[heatmap_index, direction_index, lane_index] = max(
                    float(labels[heatmap_index, direction_index, lane_index].item()),
                    float(value),
                )
            labels[index, direction_index, lane_index] = 1.0
            last_target_ms[lane_index] = target_ms
    return labels


def _supervision_for(
    timestamps_ms: torch.Tensor,
    camera_meta: torch.Tensor,
    truth_events: Sequence[TruthEvent],
    *,
    policy: str = DEFAULT_SUPERVISION_POLICY,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Supervise only crossings supported by anonymous cross-camera evidence.

    Physical truth remains in evaluation even when detector/tracker stress removes
    usable evidence from one side. Training those events as positives teaches the
    model to hallucinate crossings from ambiguous one-camera disappearances. The
    support test uses the same anonymous live-person camera metadata the model sees,
    not synthetic actor identity or the older lifecycle model's window contract.
    """

    if policy not in SUPERVISION_POLICIES:
        raise ValueError(f"unsupported scene crossing supervision policy: {policy!r}")
    if policy == SUPERVISION_PHYSICAL_TRUTH:
        labels = _event_targets_for(timestamps_ms, truth_events)
        return labels, torch.ones_like(labels)

    if camera_meta.shape[:2] != (len(timestamps_ms), len(CAMERA_ROLES)):
        raise ValueError("scene crossing supervision camera metadata shape changed")
    timestamps = [float(value) for value in timestamps_ms.tolist()]
    role_indices = {role: index for index, role in enumerate(CAMERA_ROLES)}

    def support_roles(direction: str) -> tuple[int, int]:
        if direction == "entry":
            return role_indices["outside"], role_indices["inside"]
        if direction == "exit":
            return role_indices["inside"], role_indices["outside"]
        raise ValueError(f"unsupported crossing direction: {direction!r}")

    def supported_target_ms(truth: TruthEvent) -> float | None:
        truth_ms = float(truth.timestamp_ms)
        earliest_target_ms = truth_ms + DECISION_DELAY_MS
        latest_target_ms = truth_ms + EVENT_SUPPORT_MAX_DELAY_MS
        source_role, destination_role = support_roles(str(truth.direction))
        source_live_ms = [
            timestamp
            for index, timestamp in enumerate(timestamps)
            if float(camera_meta[index, source_role, 3].item()) > 0.0
        ]
        destination_live_ms = [
            timestamp
            for index, timestamp in enumerate(timestamps)
            if float(camera_meta[index, destination_role, 3].item()) > 0.0
        ]
        for target_ms in timestamps:
            if target_ms < earliest_target_ms - 1e-9:
                continue
            if target_ms > latest_target_ms + 1e-9:
                break
            source_start_ms = target_ms - EVENT_SUPPORT_LOOKBACK_MS
            destination_start_ms = target_ms - EVENT_SUPPORT_ROLE_SLACK_MS
            source_candidates = [
                timestamp
                for timestamp in source_live_ms
                if source_start_ms - 1e-9 <= timestamp <= target_ms + 1e-9
            ]
            destination_candidates = [
                timestamp
                for timestamp in destination_live_ms
                if destination_start_ms - 1e-9 <= timestamp <= target_ms + 1e-9
            ]
            if any(
                source_ms <= destination_ms + 1e-9
                for destination_ms in destination_candidates
                for source_ms in source_candidates
            ):
                return float(target_ms)
        return None

    target_ms_by_key = {
        truth.key: target_ms
        for truth in truth_events
        if (target_ms := supported_target_ms(truth)) is not None
    }
    supervised_truth = tuple(
        truth for truth in truth_events if truth.key in target_ms_by_key
    )
    labels = _event_targets_for(
        timestamps_ms,
        supervised_truth,
        target_ms_by_key=target_ms_by_key,
    )
    mask = torch.ones_like(labels)
    direction_indices = {
        direction: index for index, direction in enumerate(DIRECTIONS)
    }
    for truth in truth_events:
        if truth.key in target_ms_by_key:
            continue
        mask_start_ms = float(truth.timestamp_ms) + DECISION_DELAY_MS - EVENT_HEATMAP_RADIUS_MS
        mask_end_ms = float(truth.timestamp_ms) + EVENT_SUPPORT_MAX_DELAY_MS + EVENT_HEATMAP_RADIUS_MS
        direction_index = direction_indices[str(truth.direction)]
        for index, timestamp in enumerate(timestamps):
            if mask_start_ms - 1e-9 <= timestamp <= mask_end_ms + 1e-9:
                mask[index, direction_index, :] = 0.0

    # Nearby unsupported truth must never erase a valid observable heatmap.
    mask = torch.where(labels > 0.0, torch.ones_like(mask), mask)
    return labels, mask


def _example_for_item(
    item,
    *,
    supervision_policy: str = DEFAULT_SUPERVISION_POLICY,
    retain_retired_tracklets: bool = False,
) -> SceneCrossingExample:
    build = samples_for_world(item, start_observe_seconds=1.0)
    if build.tape is None:
        raise RuntimeError("scene crossing training world did not retain runtime tape")
    if getattr(item.world, "pattern", None) == "inside_fragmentation_negative":
        if (
            build.fragmented_actor_role_pairs < 1
            or build.max_track_ids_per_actor_role < 2
        ):
            raise RuntimeError(
                "inside_fragmentation_negative did not produce one actor across "
                "at least two production TrackTrack local track IDs"
            )
    if getattr(item.world, "pattern", None) == "inside_reacquisition_negative":
        if (
            build.reacquired_actor_role_pairs < 1
            or build.max_same_track_gap_ms < 500.0
            or build.fragmented_actor_role_pairs < 1
        ):
            raise RuntimeError(
                "inside_reacquisition_negative did not produce both same-ID "
                "TrackTrack reacquisition and local-ID fragmentation: "
                f"world={item.world.world_id} seed={item.world.seed} "
                f"reacquired_pairs={build.reacquired_actor_role_pairs} "
                f"max_same_track_gap_ms={build.max_same_track_gap_ms:.1f} "
                f"fragmented_pairs={build.fragmented_actor_role_pairs} "
                f"max_track_ids={build.max_track_ids_per_actor_role}"
            )
    if getattr(item.world, "pattern", None) in {
        "inside_fragmented_retreat_negative",
        "fragmented_exit_handoff",
    }:
        if len(item.world.actors) != 1:
            raise RuntimeError("subject-fragmentation world must contain one actor")
        actor_id = str(item.world.actors[0].actor_id)
        if ("inside", actor_id) not in build.fragmented_actor_camera_roles:
            raise RuntimeError(
                "subject-fragmentation world did not split the subject across "
                "multiple production TrackTrack inside-camera IDs: "
                f"world={item.world.world_id} seed={item.world.seed} actor={actor_id}"
            )
    collector = _FeatureCollector(
        retain_retired_tracklets=retain_retired_tracklets,
    )
    replay_runtime_tape(collector, build.tape, flush_ms=0.0)
    if not collector.frames:
        raise RuntimeError("scene crossing feature clock emitted no frames")
    timestamps = torch.tensor(
        [float(frame.timestamp_ms) for frame in collector.frames], dtype=torch.float64
    )
    people = torch.stack([frame.people for frame in collector.frames])
    people_mask = torch.stack([frame.people_mask for frame in collector.frames])
    camera_meta = torch.stack([frame.camera_meta for frame in collector.frames])
    lifecycle_events = torch.stack(
        [
            frame.lifecycle_events
            if frame.lifecycle_events is not None
            else torch.zeros(LIFECYCLE_EVENT_DIM, dtype=torch.float32)
            for frame in collector.frames
        ]
    )
    truth = _truth_events(item)
    observable_event_keys = frozenset(build.observable_event_keys)
    event_labels, event_supervision_mask = _supervision_for(
        timestamps,
        camera_meta,
        truth,
        policy=supervision_policy,
    )
    return SceneCrossingExample(
        world_id=str(item.world.world_id),
        family=str(item.family),
        timestamps_ms=timestamps,
        people=people,
        people_mask=people_mask,
        camera_meta=camera_meta,
        lifecycle_events=lifecycle_events,
        endpoint_edges=tuple(collector.endpoint_edges),
        event_labels=event_labels,
        event_supervision_mask=event_supervision_mask,
        truth_events=truth,
        observable_event_keys=observable_event_keys,
    )


def _atomic_torch_save(payload: Any, path: Path) -> None:
    """Publish a derived Torch cache only after the complete payload is written."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp"
    )
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def build_examples(
    *,
    split: str,
    scale: float,
    seed: int,
    multi_crossing: int,
    continuous_stream: int,
    local_multiplicity: int,
    handoff_robustness: int,
    dataset_workers: int,
    retain_retired_tracklets: bool = False,
    dense_crowd: int = 0,
    tangential_edge_transfer: int = 0,
    source_fps_values: Sequence[float] = (),
    supervision_policy: str = DEFAULT_SUPERVISION_POLICY,
    family_specs: Sequence[Mapping[str, Any]] = (),
    family_count: int = 100,
) -> list[SceneCrossingExample]:
    if supervision_policy not in SUPERVISION_POLICIES:
        raise ValueError(
            f"unsupported scene crossing supervision policy: {supervision_policy!r}"
        )
    counts: CurriculumCounts = DEFAULT_COUNTS.scaled(scale)
    if multi_crossing:
        counts = replace(counts, multi_crossing=int(multi_crossing))
    if continuous_stream:
        counts = replace(counts, continuous_stream=int(continuous_stream))
    if local_multiplicity:
        counts = replace(counts, local_multiplicity=int(local_multiplicity))
    if handoff_robustness:
        counts = replace(counts, handoff_robustness=int(handoff_robustness))
    if dense_crowd:
        counts = replace(counts, dense_crowd=int(dense_crowd))
    if tangential_edge_transfer:
        counts = replace(
            counts,
            tangential_edge_transfer=int(tangential_edge_transfer),
        )
    if dataset_workers < 1:
        raise ValueError("dataset_workers must be positive")
    if family_specs and family_count < 1:
        raise ValueError("family_count must be positive when reconstruction families are used")
    resolved_source_fps_values = tuple(float(value) for value in source_fps_values)
    if any(
        not math.isfinite(value) or value <= 0.0
        for value in resolved_source_fps_values
    ):
        raise ValueError("source FPS values must be finite and positive")
    started = time.perf_counter()
    binding = _example_cache_binding(
        split=split,
        counts=counts,
        seed=seed,
        retain_retired_tracklets=retain_retired_tracklets,
        source_fps_values=resolved_source_fps_values,
        family_specs=family_specs,
        family_count=family_count,
    )
    cache_path = _example_cache_path(binding)
    if cache_path.exists():
        try:
            payload = torch.load(
                cache_path,
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )
        except Exception as exc:
            print(
                json.dumps(
                    {
                        "phase": "build_cache_invalid",
                        "split": split,
                        "cache": str(cache_path),
                        "error": type(exc).__name__,
                    }
                ),
                flush=True,
            )
        else:
            if isinstance(payload, Mapping) and payload.get("binding") == binding:
                rows = payload.get("examples")
                if isinstance(rows, Sequence):
                    examples = [
                        _example_from_cache(row, supervision_policy=supervision_policy)
                        for row in rows
                    ]
                    print(
                        json.dumps(
                            {
                                "phase": "build_cache_hit",
                                "split": split,
                                "worlds": len(examples),
                                "seconds": round(time.perf_counter() - started, 3),
                                "cache": str(cache_path),
                            }
                        ),
                        flush=True,
                    )
                    return examples
    build_example = partial(
        _example_for_item,
        supervision_policy=supervision_policy,
        retain_retired_tracklets=retain_retired_tracklets,
    )

    def build_items(items: Sequence[Any]) -> list[SceneCrossingExample]:
        items = tuple(
            _apply_source_fps_domain_randomization(item, resolved_source_fps_values)
            for item in items
        )
        shard_started = time.perf_counter()

        def collect(results) -> list[SceneCrossingExample]:
            examples = []
            for example in results:
                examples.append(example)
                if len(examples) % 32 == 0 or len(examples) == len(items):
                    print(json.dumps({"phase": "build_progress", "split": split,
                        "completed": len(examples), "total": len(items),
                        "seconds": round(time.perf_counter() - shard_started, 3)}), flush=True)
            return examples

        if dataset_workers > 1 and len(items) > 1:
            with ProcessPoolExecutor(
                max_workers=dataset_workers,
                initializer=initialize_cpu_worker,
            ) as executor:
                return collect(executor.map(build_example, items, chunksize=1))
        return collect(map(build_example, items))

    if family_specs:
        # Reconstruction training is intentionally additive. Reuse the exact
        # base-population cache and build only the real-failure-derived synthetic
        # shard, rather than invalidating expensive base features whenever a new
        # family is appended.
        base_examples = build_examples(
            split=split,
            scale=scale,
            seed=seed,
            multi_crossing=multi_crossing,
            continuous_stream=continuous_stream,
            local_multiplicity=local_multiplicity,
            handoff_robustness=handoff_robustness,
            dataset_workers=dataset_workers,
            retain_retired_tracklets=retain_retired_tracklets,
            dense_crowd=dense_crowd,
            tangential_edge_transfer=tangential_edge_transfer,
            source_fps_values=resolved_source_fps_values,
            supervision_policy=supervision_policy,
        )
        zero_counts = replace(counts, **{name: 0 for name in asdict(counts)})
        reconstruction_items = build_curriculum(
            split=split,
            counts=zero_counts,
            base_seed=seed,
            family_specs=family_specs,
            family_count=family_count,
        )
        examples = [*base_examples, *build_items(reconstruction_items)]
    else:
        items = build_curriculum(split=split, counts=counts, base_seed=seed)
        examples = build_items(items)
    final_binding = _example_cache_binding(
        split=split,
        counts=counts,
        seed=seed,
        retain_retired_tracklets=retain_retired_tracklets,
        source_fps_values=resolved_source_fps_values,
        family_specs=family_specs,
        family_count=family_count,
    )
    if final_binding != binding:
        raise RuntimeError(
            "scene-crossing dataset source changed while examples were being built; "
            "discarding the mixed-source result and requiring a clean rerun"
        )
    _atomic_torch_save(
        {
            "binding": binding,
            "examples": [_example_to_cache(example) for example in examples],
        },
        cache_path,
    )
    print(
        json.dumps(
            {
                "phase": "build",
                "split": split,
                "worlds": len(examples),
                "seconds": round(time.perf_counter() - started, 3),
                "cache": str(cache_path),
            }
        ),
        flush=True,
    )
    return examples


class _SequenceDataset(Dataset):
    def __init__(self, examples: Sequence[SceneCrossingExample]) -> None:
        # Keep the sequence lazy. Large Passage experiments persist one compact
        # example per scene and load it on demand; materializing the sequence
        # here defeats that cache and can exhaust laptop RAM before training.
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> SceneCrossingExample:
        return self.examples[index]


class _TeacherLogitDataset(Dataset):
    """Pair immutable examples with frozen-source logits computed once per run."""

    def __init__(
        self,
        examples: Sequence[SceneCrossingExample],
        teacher_logits_rows: Sequence[torch.Tensor],
    ) -> None:
        if len(examples) != len(teacher_logits_rows):
            raise ValueError("scene crossing example/teacher-logit counts differ")
        self.examples = examples
        self.teacher_logits_rows = list(teacher_logits_rows)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[SceneCrossingExample, torch.Tensor]:
        return self.examples[index], self.teacher_logits_rows[index]


SOURCE_PRESERVATION_NONE = 0
SOURCE_PRESERVATION_FULL = 1
SOURCE_PRESERVATION_NOINCREASE = 2


def _collate(batch: Sequence[SceneCrossingExample]):
    max_steps = max(len(example.timestamps_ms) for example in batch)
    batch_size = len(batch)
    lifecycle_widths = {
        int(example.lifecycle_events.shape[-1])
        for example in batch
        if example.lifecycle_events is not None
    }
    if len(lifecycle_widths) > 1:
        raise ValueError(
            f"scene crossing batch mixes lifecycle widths: {sorted(lifecycle_widths)}"
        )
    lifecycle_dim = next(iter(lifecycle_widths), LIFECYCLE_EVENT_DIM)
    people = torch.zeros(
        (batch_size, max_steps, len(CAMERA_ROLES), MAX_PEOPLE, PERSON_DIM),
        dtype=torch.float32,
    )
    people_mask = torch.zeros(
        (batch_size, max_steps, len(CAMERA_ROLES), MAX_PEOPLE), dtype=torch.bool
    )
    camera_meta = torch.zeros(
        (batch_size, max_steps, len(CAMERA_ROLES), CAMERA_META_DIM), dtype=torch.float32
    )
    lifecycle_events = torch.zeros(
        (batch_size, max_steps, lifecycle_dim), dtype=torch.float32
    )
    event_labels = torch.zeros(
        (batch_size, max_steps, len(DIRECTIONS), len(EVENT_LANES)),
        dtype=torch.float32,
    )
    event_supervision_mask = torch.zeros_like(event_labels)
    valid = torch.zeros((batch_size, max_steps), dtype=torch.bool)
    train_weights = torch.ones((batch_size, max_steps), dtype=torch.float32)
    source_preservation_mode = torch.zeros((batch_size, max_steps), dtype=torch.uint8)
    for batch_index, example in enumerate(batch):
        length = len(example.timestamps_ms)
        people[batch_index, :length] = example.people
        people_mask[batch_index, :length] = example.people_mask
        camera_meta[batch_index, :length] = example.camera_meta
        if example.lifecycle_events is not None:
            lifecycle_events[batch_index, :length] = example.lifecycle_events
        event_labels[batch_index, :length] = example.event_labels
        event_supervision_mask[batch_index, :length] = example.event_supervision_mask
        valid[batch_index, :length] = True
        if not example.truth_events:
            train_weights[batch_index, :length] = HARD_NEGATIVE_SEQUENCE_WEIGHT
        if example.source_preservation_mode is not None:
            override = example.source_preservation_mode.to(dtype=torch.uint8, device="cpu")
            if tuple(override.shape) != (length,):
                raise ValueError(
                    "source preservation override must have one mode per timestep"
                )
            valid_override = (
                (override == SOURCE_PRESERVATION_NONE)
                | (override == SOURCE_PRESERVATION_FULL)
                | (override == SOURCE_PRESERVATION_NOINCREASE)
            )
            if not bool(valid_override.all().item()):
                raise ValueError("source preservation override contains unsupported mode")
            source_preservation_mode[batch_index, :length] = override
        elif not example.family.startswith("reconstruction:"):
            source_preservation_mode[batch_index, :length] = SOURCE_PRESERVATION_FULL
        elif not example.truth_events:
            source_preservation_mode[batch_index, :length] = SOURCE_PRESERVATION_NOINCREASE
    return (
        people,
        people_mask,
        camera_meta,
        lifecycle_events,
        event_labels,
        event_supervision_mask,
        valid,
        train_weights,
        source_preservation_mode,
    )


def _collate_with_teacher(
    batch: Sequence[tuple[SceneCrossingExample, torch.Tensor]],
):
    examples = [example for example, _teacher_logits in batch]
    collated = _collate(examples)
    max_steps = int(collated[0].shape[1])
    teacher_logits = torch.zeros(
        (
            len(batch),
            max_steps,
            len(DIRECTIONS),
            len(EVENT_LANES),
        ),
        dtype=torch.float32,
    )
    for batch_index, (example, logits) in enumerate(batch):
        length = len(example.timestamps_ms)
        expected = (length, len(DIRECTIONS), len(EVENT_LANES))
        if tuple(logits.shape) != expected:
            raise ValueError(
                "cached teacher logits must match scene crossing sequence shape"
            )
        teacher_logits[batch_index, :length] = logits.to(
            dtype=torch.float32, device="cpu"
        )
    return (*collated, teacher_logits)


def _event_positive_weights(
    examples: Sequence[SceneCrossingExample],
) -> torch.Tensor:
    positives = torch.ones(
        (len(DIRECTIONS), len(EVENT_LANES)), dtype=torch.float64
    )
    supervised_values = torch.full_like(positives, 2.0)
    for example in examples:
        positives += (example.event_labels * example.event_supervision_mask).sum(
            dim=0, dtype=torch.float64
        )
        supervised_values += example.event_supervision_mask.sum(dim=0, dtype=torch.float64)
    negatives = supervised_values - positives
    return torch.sqrt(negatives / positives).clamp(min=1.0, max=18.0).to(torch.float32)


def _event_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    positive_weights: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
    supervision_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """CenterNet-style temporal heatmap focal loss for event centers."""

    probabilities = torch.sigmoid(logits)
    positive = targets >= 1.0 - 1e-6
    negative = ~positive
    positive_loss = -(
        torch.nn.functional.logsigmoid(logits)
        * (1.0 - probabilities).pow(EVENT_FOCAL_GAMMA)
        * positive.to(logits.dtype)
        * positive_weights
    )
    negative_loss = -(
        torch.nn.functional.logsigmoid(-logits)
        * probabilities.pow(EVENT_FOCAL_GAMMA)
        * (1.0 - targets).pow(EVENT_HEATMAP_NEGATIVE_BETA)
        * negative.to(logits.dtype)
    )
    loss = positive_loss + negative_loss
    if sample_weights is not None:
        loss = loss * sample_weights
    if supervision_mask is None:
        return loss.mean()
    loss = loss * supervision_mask
    return loss.sum() / supervision_mask.sum().clamp(min=1.0)


def _source_preservation_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    preservation_mode: torch.Tensor,
) -> torch.Tensor:
    """Preserve a frozen source model with full or one-sided Bernoulli KL.

    Existing source families use full KL. Positive reconstruction families are
    intentionally unconstrained so a reproduced source-model miss can move.
    No-crossing reconstruction controls use one-sided preservation: the student
    may lower source-model event evidence but is penalized for increasing it.
    The loss is exactly zero when student and teacher logits match, which keeps
    the initialization checkpoint a meaningful stability baseline.
    """

    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student/teacher scene-crossing logits must have the same shape")
    if preservation_mode.shape != student_logits.shape[:2]:
        raise ValueError("source preservation mode must match batch/time logits dimensions")
    valid_modes = (
        (preservation_mode == SOURCE_PRESERVATION_NONE)
        | (preservation_mode == SOURCE_PRESERVATION_FULL)
        | (preservation_mode == SOURCE_PRESERVATION_NOINCREASE)
    )
    if not bool(valid_modes.all().item()):
        raise ValueError("source preservation mode contains an unsupported value")
    if not bool((preservation_mode != SOURCE_PRESERVATION_NONE).any().item()):
        return student_logits.sum() * 0.0
    teacher_probabilities = torch.sigmoid(teacher_logits.detach()).clamp(1e-6, 1.0 - 1e-6)
    kl = (
        teacher_probabilities
        * (teacher_probabilities.log() - torch.nn.functional.logsigmoid(student_logits))
        + (1.0 - teacher_probabilities)
        * (
            torch.log1p(-teacher_probabilities)
            - torch.nn.functional.logsigmoid(-student_logits)
        )
    )
    full_mask = preservation_mode == SOURCE_PRESERVATION_FULL
    nonincrease_mask = preservation_mode == SOURCE_PRESERVATION_NOINCREASE
    expanded_full = full_mask[..., None, None]
    expanded_nonincrease = nonincrease_mask[..., None, None]
    # Negative reconstruction controls should be allowed to correct an existing
    # source-model false positive, but never invent stronger event evidence.  A
    # one-sided KL keeps the same probability-space scale as full preservation
    # while zeroing gradients whenever the student is already no higher than
    # the frozen source model.
    nonincrease_violation = expanded_nonincrease & (student_logits > teacher_logits.detach())
    constrained = expanded_full | nonincrease_violation
    numerator = (kl * constrained.to(kl.dtype)).sum()
    constrained_steps = (full_mask | nonincrease_mask).sum()
    denominator = constrained_steps * student_logits.shape[-2] * student_logits.shape[-1]
    return numerator / denominator.clamp(min=1.0)


@torch.inference_mode()
def _dataset_focal_loss(
    model: SceneCrossingModel,
    examples: Sequence[SceneCrossingExample],
    *,
    positive_weights: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> float:
    model.eval()
    loader = DataLoader(
        _SequenceDataset(examples),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_collate,
        pin_memory=device.type == "cuda",
    )
    non_blocking = device.type == "cuda"
    loss_sum = 0.0
    valid_sum = 0
    for (
        people,
        people_mask,
        camera_meta,
        lifecycle_events,
        event_labels,
        event_supervision_mask,
        valid,
        _train_weights,
        _source_preservation_mode,
    ) in loader:
        event_logits = model(
            people.to(device, non_blocking=non_blocking),
            people_mask.to(device, non_blocking=non_blocking),
            camera_meta.to(device, non_blocking=non_blocking),
            lifecycle_events.to(device, non_blocking=non_blocking),
        )
        event_labels = event_labels.to(device, non_blocking=non_blocking)
        event_supervision_mask = event_supervision_mask.to(
            device, non_blocking=non_blocking
        )
        valid = valid.to(device, non_blocking=non_blocking)
        focal_loss = _event_focal_loss(
            event_logits[valid],
            event_labels[valid],
            positive_weights=positive_weights,
            supervision_mask=event_supervision_mask[valid],
        )
        count = int(event_supervision_mask[valid].sum().item())
        loss_sum += float(focal_loss.item()) * count
        valid_sum += count
    return loss_sum / max(1, valid_sum)


@torch.inference_mode()
def _dataset_source_preservation_kl(
    model: SceneCrossingModel,
    teacher: SceneCrossingModel,
    examples: Sequence[SceneCrossingExample],
    *,
    batch_size: int,
    device: torch.device,
    teacher_logits_rows: Sequence[torch.Tensor] | None = None,
) -> float:
    model.eval()
    teacher.eval()
    dataset: Dataset
    collate_fn: Callable[..., Any]
    if teacher_logits_rows is None:
        dataset = _SequenceDataset(examples)
        collate_fn = _collate
    else:
        dataset = _TeacherLogitDataset(examples, teacher_logits_rows)
        collate_fn = _collate_with_teacher
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
    )
    non_blocking = device.type == "cuda"
    loss_sum = 0.0
    preserved_steps = 0
    for batch in loader:
        (
            people,
            people_mask,
            camera_meta,
            lifecycle_events,
            _event_labels,
            _event_supervision_mask,
            _valid,
            _train_weights,
            source_preservation_mode,
            *cached_teacher,
        ) = batch
        people = people.to(device, non_blocking=non_blocking)
        people_mask = people_mask.to(device, non_blocking=non_blocking)
        camera_meta = camera_meta.to(device, non_blocking=non_blocking)
        lifecycle_events = lifecycle_events.to(device, non_blocking=non_blocking)
        source_preservation_mode = source_preservation_mode.to(
            device, non_blocking=non_blocking
        )
        student_logits = model(people, people_mask, camera_meta, lifecycle_events)
        if cached_teacher:
            teacher_logits = cached_teacher[0].to(device, non_blocking=non_blocking)
        else:
            teacher_logits = teacher(people, people_mask, camera_meta, lifecycle_events)
        loss = _source_preservation_kl(
            student_logits,
            teacher_logits,
            preservation_mode=source_preservation_mode,
        )
        count = int((source_preservation_mode != SOURCE_PRESERVATION_NONE).sum().item())
        loss_sum += float(loss.item()) * count
        preserved_steps += count
    return loss_sum / max(1, preserved_steps)


@torch.inference_mode()
def _batched_logits_for_examples(
    model: SceneCrossingModel,
    examples: Sequence[SceneCrossingExample],
    *,
    batch_size: int,
    device: torch.device,
) -> list[torch.Tensor]:
    """Compute immutable logits efficiently while preserving each valid prefix."""

    model.eval()
    loader = DataLoader(
        _SequenceDataset(examples),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_collate,
        pin_memory=device.type == "cuda",
    )
    non_blocking = device.type == "cuda"
    output: list[torch.Tensor] = []
    for (
        people,
        people_mask,
        camera_meta,
        lifecycle_events,
        _event_labels,
        _event_supervision_mask,
        valid,
        _train_weights,
        _source_preservation_mode,
    ) in loader:
        logits = model(
            people.to(device, non_blocking=non_blocking),
            people_mask.to(device, non_blocking=non_blocking),
            camera_meta.to(device, non_blocking=non_blocking),
            lifecycle_events.to(device, non_blocking=non_blocking),
        ).cpu()
        for row, row_valid in zip(logits, valid, strict=True):
            length = int(row_valid.sum().item())
            output.append(row[:length].clone())
    if len(output) != len(examples):
        raise RuntimeError("batched scene crossing logits lost examples")
    return output


def train_model(
    examples: Sequence[SceneCrossingExample],
    dev_examples: Sequence[SceneCrossingExample],
    *,
    model_seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
    initial_model: SceneCrossingModel | None = None,
    source_preservation_weight: float = 0.0,
    selection_key_fn: Callable[[SceneCrossingModel], Sequence[float | int]] | None = None,
) -> tuple[SceneCrossingModel, int, float, list[dict[str, Any]]]:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(model_seed)
    random.seed(model_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(model_seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    if not math.isfinite(float(source_preservation_weight)) or source_preservation_weight < 0.0:
        raise ValueError("source_preservation_weight must be finite and non-negative")
    if source_preservation_weight > 0.0 and initial_model is None:
        raise ValueError("source function preservation requires an initial model")
    model = SceneCrossingModel() if initial_model is None else initial_model
    model = model.to(device)
    source_teacher = None
    train_teacher_logits: list[torch.Tensor] | None = None
    dev_teacher_logits: list[torch.Tensor] | None = None
    teacher_cache_batch_size = batch_size
    if source_preservation_weight > 0.0:
        source_teacher = deepcopy(initial_model if initial_model is not None else model).to(device).eval()
        source_teacher.requires_grad_(False)
        teacher_cache_batch_size = (
            max(batch_size, 32) if device.type == "cuda" else batch_size
        )
        train_teacher_logits = _batched_logits_for_examples(
            source_teacher,
            examples,
            batch_size=teacher_cache_batch_size,
            device=device,
        )
        dev_teacher_logits = _batched_logits_for_examples(
            source_teacher,
            dev_examples,
            batch_size=teacher_cache_batch_size,
            device=device,
        )
    positive_weights = _event_positive_weights(examples).to(device)
    train_dataset: Dataset
    train_collate_fn: Callable[..., Any]
    if train_teacher_logits is None:
        train_dataset = _SequenceDataset(examples)
        train_collate_fn = _collate
    else:
        train_dataset = _TeacherLogitDataset(examples, train_teacher_logits)
        train_collate_fn = _collate_with_teacher
    loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=train_collate_fn,
        generator=torch.Generator().manual_seed(model_seed),
        pin_memory=device.type == "cuda",
    )
    non_blocking = device.type == "cuda"
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable_parameters:
        raise ValueError("scene crossing training has no trainable parameters")
    optimizer = torch.optim.AdamW(trainable_parameters, lr=learning_rate, weight_decay=1e-4)
    print(
        json.dumps(
            {
                "phase": "train_setup",
                "examples": len(examples),
                "parameters": sum(parameter.numel() for parameter in model.parameters()),
                "trainable_parameters": sum(parameter.numel() for parameter in trainable_parameters),
                "positive_weights": positive_weights.cpu().tolist(),
                "model_seed": model_seed,
                "source_preservation_weight": source_preservation_weight,
                "source_teacher_logits_cached": train_teacher_logits is not None,
                "teacher_cache_batch_size": (
                    teacher_cache_batch_size
                    if train_teacher_logits is not None
                    else None
                ),
            }
        ),
        flush=True,
    )
    best_epoch = 0
    best_dev_loss = float("inf")
    best_selection_key: tuple[float, ...] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    epoch_metrics: list[dict[str, Any]] = []

    def selection_key(dev_loss: float) -> tuple[float, ...]:
        if selection_key_fn is None:
            return (float(dev_loss),)
        values = tuple(float(value) for value in selection_key_fn(model))
        if not values or any(not math.isfinite(value) for value in values):
            raise ValueError("scene crossing selection key must be finite and non-empty")
        return values

    if initial_model is not None:
        initial_dev_focal_loss = _dataset_focal_loss(
            model,
            dev_examples,
            positive_weights=positive_weights,
            batch_size=batch_size,
            device=device,
        )
        initial_dev_preservation_kl = (
            0.0
            if source_teacher is None
            else _dataset_source_preservation_kl(
                model,
                source_teacher,
                dev_examples,
                batch_size=batch_size,
                device=device,
                teacher_logits_rows=dev_teacher_logits,
            )
        )
        initial_dev_loss = (
            initial_dev_focal_loss
            + source_preservation_weight * initial_dev_preservation_kl
        )
        initial_selection_key = selection_key(initial_dev_loss)
        best_dev_loss = initial_dev_loss
        best_selection_key = initial_selection_key
        best_state = {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        }
        print(
            json.dumps(
                {
                    "phase": "train_initial",
                    "epoch": 0,
                    "dev_loss": initial_dev_loss,
                    "dev_focal_loss": initial_dev_focal_loss,
                    "dev_source_preservation_kl": initial_dev_preservation_kl,
                    "selection_key": list(initial_selection_key),
                    "best_epoch": 0,
                    "best_dev_loss": initial_dev_loss,
                    "best_selection_key": list(initial_selection_key),
                }
            ),
            flush=True,
        )
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        valid_sum = 0
        for batch in loader:
            (
                people,
                people_mask,
                camera_meta,
                lifecycle_events,
                event_labels,
                event_supervision_mask,
                valid,
                train_weights,
                source_preservation_mode,
                *cached_teacher,
            ) = batch
            people = people.to(device, non_blocking=non_blocking)
            people_mask = people_mask.to(device, non_blocking=non_blocking)
            camera_meta = camera_meta.to(device, non_blocking=non_blocking)
            lifecycle_events = lifecycle_events.to(device, non_blocking=non_blocking)
            event_logits = model(people, people_mask, camera_meta, lifecycle_events)
            event_labels = event_labels.to(device, non_blocking=non_blocking)
            event_supervision_mask = event_supervision_mask.to(
                device, non_blocking=non_blocking
            )
            valid = valid.to(device, non_blocking=non_blocking)
            train_weights = train_weights.to(device, non_blocking=non_blocking)
            source_preservation_mode = source_preservation_mode.to(
                device, non_blocking=non_blocking
            )
            focal_loss = _event_focal_loss(
                event_logits[valid],
                event_labels[valid],
                positive_weights=positive_weights,
                sample_weights=train_weights[valid, None, None],
                supervision_mask=event_supervision_mask[valid],
            )
            preservation_kl = event_logits.sum() * 0.0
            if source_teacher is not None:
                if cached_teacher:
                    teacher_logits = cached_teacher[0].to(
                        device, non_blocking=non_blocking
                    )
                else:
                    with torch.inference_mode():
                        teacher_logits = source_teacher(
                            people, people_mask, camera_meta, lifecycle_events
                        )
                preservation_kl = _source_preservation_kl(
                    event_logits,
                    teacher_logits,
                    preservation_mode=source_preservation_mode,
                )
            loss = focal_loss + source_preservation_weight * preservation_kl
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_parameters, 2.0)
            optimizer.step()
            count = int(event_supervision_mask[valid].sum().item())
            loss_sum += float(loss.item()) * count
            valid_sum += count
        train_loss = loss_sum / max(1, valid_sum)
        dev_focal_loss = _dataset_focal_loss(
            model,
            dev_examples,
            positive_weights=positive_weights,
            batch_size=batch_size,
            device=device,
        )
        dev_preservation_kl = (
            0.0
            if source_teacher is None
            else _dataset_source_preservation_kl(
                model,
                source_teacher,
                dev_examples,
                batch_size=batch_size,
                device=device,
                teacher_logits_rows=dev_teacher_logits,
            )
        )
        dev_loss = dev_focal_loss + source_preservation_weight * dev_preservation_kl
        current_selection_key = selection_key(dev_loss)
        epoch_row: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": train_loss,
            "dev_loss": dev_loss,
            "dev_focal_loss": dev_focal_loss,
            "dev_source_preservation_kl": dev_preservation_kl,
            "selection_key": list(current_selection_key),
        }
        epoch_metrics.append(epoch_row)
        if selection_key_fn is None:
            improved = best_state is None or dev_loss < best_dev_loss - 1e-12
        else:
            improved = best_selection_key is None or current_selection_key < best_selection_key
        if improved:
            best_epoch = epoch
            best_dev_loss = dev_loss
            best_selection_key = current_selection_key
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
        print(
            json.dumps(
                {
                    "phase": "train",
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "dev_loss": dev_loss,
                    "dev_focal_loss": dev_focal_loss,
                    "dev_source_preservation_kl": dev_preservation_kl,
                    "selection_key": list(current_selection_key),
                    "best_epoch": best_epoch,
                    "best_dev_loss": best_dev_loss,
                    "best_selection_key": list(best_selection_key),
                }
            ),
            flush=True,
        )
    if best_state is None:
        raise RuntimeError("scene crossing training did not select an epoch")
    model.load_state_dict(best_state)
    return model.eval(), best_epoch, best_dev_loss, epoch_metrics


@torch.inference_mode()
def _logits_for_examples(
    model: SceneCrossingModel,
    examples: Sequence[SceneCrossingExample],
    *,
    device: torch.device,
) -> list[torch.Tensor]:
    model.eval()
    output: list[torch.Tensor] = []
    for example in examples:
        event_logits = model(
            example.people.unsqueeze(0).to(device),
            example.people_mask.unsqueeze(0).to(device),
            example.camera_meta.unsqueeze(0).to(device),
            None if example.lifecycle_events is None else example.lifecycle_events.unsqueeze(0).to(device),
        )
        output.append(event_logits[0].cpu())
    return output


def _calibration_frames(example: SceneCrossingExample) -> tuple[SceneCrossingFrame, ...]:
    return tuple(SceneCrossingFrame(timestamp_ms=timestamp, people=people,
        people_mask=mask, camera_meta=meta)
        for timestamp, people, mask, meta in zip(example.timestamps_ms.tolist(),
            example.people.unbind(), example.people_mask.unbind(), example.camera_meta.unbind(), strict=True))


class _CalibrationSupportCapture(SceneCrossingSettlement):
    """Prepare score-independent count transitions through their live owner."""

    def __init__(self, *, run_id: str) -> None:
        super().__init__(run_id=run_id, thresholds=((0.5, 0.5), (0.5, 0.5)),
                         peak_prominence=0.0)
        self.transitions: list[dict[str, Any]] = []

    def _append_support_edge(self, **kwargs: Any) -> None:
        self.transitions.append(dict(kwargs))
        super()._append_support_edge(**kwargs)


def _calibration_support_steps(
    example: SceneCrossingExample,
    frames: Sequence[SceneCrossingFrame],
) -> tuple[tuple[float, tuple[dict[str, Any], ...]], ...]:
    if example.endpoint_edges and len(example.endpoint_edges) != len(frames):
        raise ValueError("calibration frames and lifecycle edges must align")
    capture = _CalibrationSupportCapture(run_id=example.world_id)
    steps = []
    for index, frame in enumerate(frames):
        if example.endpoint_edges:
            capture._record_support_endpoint_lifecycle(example.endpoint_edges[index])
        capture.transitions.clear()
        capture._record_support(frame)
        steps.append((float(frame.timestamp_ms), tuple(capture.transitions)))
    return tuple(steps)


class _PreparedCalibrationSettlement(SceneCrossingSettlement):
    """Reuse prepared transitions; pairing, capacity and settlement stay live."""

    def __init__(self, *, support_steps, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._support_steps = iter(support_steps)

    def _record_support(self, frame: SceneCrossingFrame) -> None:
        timestamp_ms, transitions = next(self._support_steps)
        if timestamp_ms != float(frame.timestamp_ms):
            raise ValueError("prepared calibration support clock differs from frames")
        for transition in transitions:
            self._append_support_edge(**transition)


def _events_for_logits(
    example: SceneCrossingExample,
    event_logits: torch.Tensor,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
    frames: Sequence[SceneCrossingFrame] | None = None,
    probabilities=None,
    support_steps=None,
) -> tuple[SettledEvent, ...]:
    """Replay cached neural scores through production counting and settlement."""
    frames = _calibration_frames(example) if frames is None else frames
    probabilities = torch.sigmoid(event_logits.detach().cpu()).tolist() if probabilities is None else probabilities
    if len(frames) != len(probabilities) or (example.endpoint_edges and len(example.endpoint_edges) != len(frames)):
        raise ValueError("calibration frames, scores and lifecycle edges must align")
    if support_steps is None:
        settlement = SceneCrossingSettlement(run_id=example.world_id, thresholds=thresholds,
                                            peak_prominence=peak_prominence)
    else:
        if len(support_steps) != len(frames):
            raise ValueError("prepared calibration support must match frames")
        settlement = _PreparedCalibrationSettlement(support_steps=support_steps,
            run_id=example.world_id, thresholds=thresholds, peak_prominence=peak_prominence)
    for index, (frame, scores) in enumerate(zip(frames, probabilities, strict=True)):
        if example.endpoint_edges and support_steps is None:
            settlement._record_support_endpoint_lifecycle(example.endpoint_edges[index])
        settlement.settle_frame(frame, scores)
    if frames:
        settlement.flush(frames[-1].timestamp_ms + settlement.settle_ms)
    return tuple(settled_events_from_snapshot({"events": list(settlement._events)}, stream_id=example.world_id))


def _evaluate_logits(
    examples: Sequence[SceneCrossingExample],
    logits_rows: Sequence[torch.Tensor],
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
    frames_rows=None,
    probability_rows=None,
    support_steps_rows=None,
) -> dict[str, Any]:
    if len(examples) != len(logits_rows):
        raise ValueError("scene crossing example/logit counts differ")
    events = []
    truth = []
    observable = set()
    family_by_stream: dict[str, str] = {}
    for index, (example, event_logits) in enumerate(zip(examples, logits_rows, strict=True)):
        events.extend(
            _events_for_logits(
                example,
                event_logits,
                thresholds=thresholds,
                peak_prominence=peak_prominence,
                frames=None if frames_rows is None else frames_rows[index],
                probabilities=None if probability_rows is None else probability_rows[index],
                support_steps=None if support_steps_rows is None else support_steps_rows[index],
            )
        )
        truth.extend(example.truth_events)
        observable.update(example.observable_event_keys)
        family_by_stream[example.world_id] = example.family
    return _score_settled_events(
        events,
        truth_events=truth,
        observable_event_keys=observable,
        family_by_stream=family_by_stream,
        event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
    )


@torch.inference_mode()
def evaluate(
    model: SceneCrossingModel,
    examples: Sequence[SceneCrossingExample],
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
    device: torch.device,
) -> dict[str, Any]:
    logits_rows = _logits_for_examples(model, examples, device=device)
    return _evaluate_logits(
        examples,
        logits_rows,
        thresholds=thresholds,
        peak_prominence=peak_prominence,
    )


def select_decoder(
    model: SceneCrossingModel,
    examples: Sequence[SceneCrossingExample],
    *,
    device: torch.device,
) -> tuple[tuple[tuple[float, float], ...], float, list[dict[str, Any]]]:
    logits_rows = _logits_for_examples(model, examples, device=device)
    rows: list[dict[str, Any]] = []
    frames_rows = [_calibration_frames(example) for example in examples]
    probability_rows = [torch.sigmoid(logits).tolist() for logits in logits_rows]
    support_steps_rows = [_calibration_support_steps(example, frames)
        for example, frames in zip(examples, frames_rows, strict=True)]
    primary_options = (0.25, 0.35, 0.45, 0.55, 0.65, 0.75)
    overflow_options = (0.35, 0.45, 0.55, 0.65, 0.75)
    prominence_options = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)

    for primary_threshold in primary_options:
        print(json.dumps({"phase": "full_runtime_decoder_grid", "primary_threshold": primary_threshold}), flush=True)
        for overflow_threshold in overflow_options:
            thresholds = (
                (primary_threshold, primary_threshold),
                (overflow_threshold, overflow_threshold),
            )
            for peak_prominence in prominence_options:
                metrics = _evaluate_logits(
                    examples,
                    logits_rows,
                    thresholds=thresholds,
                    peak_prominence=peak_prominence,
                    frames_rows=frames_rows,
                    probability_rows=probability_rows,
                    support_steps_rows=support_steps_rows,
                )
                confusion = metrics["confusion"]
                rows.append(
                    {
                        "primary_threshold": primary_threshold,
                        "overflow_threshold": overflow_threshold,
                        "peak_prominence": peak_prominence,
                        "tp": int(confusion["tp"]),
                        "fp": int(confusion["fp"]),
                        "fn": int(confusion["fn"]),
                        "duplicates": int(metrics["duplicates"]),
                        "wrong_direction": int(metrics["wrong_direction"]),
                        "precision": float(metrics["precision"]),
                        "recall": float(metrics["recall"]),
                        "f1": float(metrics["f1"]),
                        "latency_ms": dict(metrics.get("latency_ms") or {}),
                        "early_predictions": int(
                            (metrics.get("latency_ms") or {}).get(
                                "early_predictions", 0
                            )
                        ),
                        "by_family": metrics["by_family"],
                    }
                )

    def selection_key(row: Mapping[str, Any]) -> tuple[int, int, int, int, float]:
        return (
            int(row["fp"]) + int(row["fn"]),
            int(row["early_predictions"]),
            int(row["wrong_direction"]),
            int(row["duplicates"]),
            -float(row["f1"]),
        )

    best = min(rows, key=selection_key)
    thresholds = (
        (float(best["primary_threshold"]), float(best["primary_threshold"])),
        (float(best["overflow_threshold"]), float(best["overflow_threshold"])),
    )
    print(json.dumps({"phase": "dev_decoder_selected", **best}), flush=True)
    return thresholds, float(best["peak_prominence"]), rows


def _summary(examples: Sequence[SceneCrossingExample]) -> dict[str, Any]:
    family_counts = Counter(example.family for example in examples)
    input_coverage = {}
    for camera_index, role in enumerate(CAMERA_ROLES):
        counts = Counter()
        near_sums = Counter()
        for example in examples:
            people = example.people[:, camera_index]
            admitted = example.people_mask[:, camera_index]
            live = admitted & (people[..., BASE_PERSON_DIM] >= 0.0)
            near = live & (people[..., 3] >= 0.5) & (
                people[..., 1] + 0.5 * people[..., 3] >= 0.9
            )
            hip_confidence = people[..., 7:58].reshape(*people.shape[:-1], 17, 3)[..., 11:13, 2].mean(-1)
            joint = near & (people[..., 2] >= 0.5) & (people[..., 3] >= 0.75) & (
                people[..., 6] >= 0.75
            ) & (hip_confidence <= 0.05)
            counts.update(
                live_rows=int(live.sum()), lost_rows=int((admitted & ~live).sum()),
                near_rows=int(near.sum()), joint_rows=int(joint.sum()),
                worlds_with_at_least_5_joint_rows=int(joint.sum() >= 5),
            )
            for name, values in (
                ("width", people[..., 2]), ("height", people[..., 3]),
                ("detector_confidence", people[..., 6]), ("hip_confidence", hip_confidence),
                ("usable_750ms_history", people[..., BASE_PERSON_DIM + 13]),
            ):
                near_sums[name] += float(values[near].sum())
        input_coverage[role] = {
            **counts,
            "near_means": {
                name: value / counts["near_rows"] if counts["near_rows"] else None
                for name, value in near_sums.items()
            },
        }
    peak_targets = {
        lane: {direction: 0 for direction in DIRECTIONS} for lane in EVENT_LANES
    }
    for example in examples:
        for lane_index, lane in enumerate(EVENT_LANES):
            for direction_index, direction in enumerate(DIRECTIONS):
                peak_targets[lane][direction] += int(
                    (
                        example.event_labels[:, direction_index, lane_index]
                        >= 1.0 - 1e-6
                    )
                    .sum()
                    .item()
                )
    observable_truth_events = sum(
        sum(truth.key in example.observable_event_keys for truth in example.truth_events)
        for example in examples
    )
    truth_events = sum(len(example.truth_events) for example in examples)
    supervised_truth_events = sum(
        int((example.event_labels >= 1.0 - 1e-6).sum().item())
        for example in examples
    )
    unobservable_by_family = Counter()
    for example in examples:
        for truth in example.truth_events:
            if truth.key not in example.observable_event_keys:
                unobservable_by_family[example.family] += 1
    return {
        "worlds": len(examples),
        "ticks": sum(len(example.timestamps_ms) for example in examples),
        "truth_events": truth_events,
        "supervised_truth_events": supervised_truth_events,
        "unsupervised_truth_events": truth_events - supervised_truth_events,
        "observable_truth_events": observable_truth_events,
        "unobservable_truth_events": truth_events - observable_truth_events,
        "unobservable_truth_by_family": dict(sorted(unobservable_by_family.items())),
        "ignored_supervision_values": sum(
            int((example.event_supervision_mask <= 0.0).sum().item())
            for example in examples
        ),
        "families": dict(sorted(family_counts.items())),
        "peak_targets": peak_targets,
        "input_coverage": {
            "sample_hz": SAMPLE_HZ,
            "population": "Admitted live people, including non-crossing controls. Rows are model-clock person samples; five joint rows need not be consecutive or belong to one person.",
            "joint_condition": "Near height>=0.5 and bottom>=0.9; width>=0.5, height>=0.75, detector confidence>=0.75, mean hip confidence<=0.05.",
            "cameras": input_coverage,
        },
    }


def _load_weights_for_decoder_recalibration(
    path: Path,
) -> tuple[SceneCrossingModel, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("scene crossing recalibration source must be a mapping")
    training = payload.get("training")
    if not isinstance(training, Mapping) or training.get("data_policy") != "synthetic_only":
        raise ValueError("scene crossing recalibration requires synthetic-only source weights")
    architecture = payload.get("architecture")
    if not isinstance(architecture, Mapping):
        raise ValueError("scene crossing recalibration source is missing architecture metadata")
    expected = {
        "camera_roles": list(CAMERA_ROLES),
        "base_person_dim": BASE_PERSON_DIM,
        "motion_dim": MOTION_DIM,
        "motion_horizons_ms": list(MOTION_HORIZONS_MS),
        "motion_history_max_states": MOTION_HISTORY_MAX_STATES,
        "person_dim": PERSON_DIM,
        "person_embed_dim": PERSON_EMBED_DIM,
        "person_set_slots": PERSON_SET_SLOTS,
        "person_pooling": PERSON_POOLING,
        "event_lanes": list(EVENT_LANES),
        "event_lane_reuse_ms": EVENT_LANE_REUSE_MS,
        "max_people": MAX_PEOPLE,
        "camera_meta_dim": CAMERA_META_DIM,
        "sample_hz": SAMPLE_HZ,
        "sample_policy": SAMPLE_POLICY,
        "max_camera_age_ms": MAX_CAMERA_AGE_MS,
        "decision_delay_ms": DECISION_DELAY_MS,
        "output_contract": OUTPUT_CONTRACT,
        "temporal_normalization": TEMPORAL_NORMALIZATION,
        "motion_max_gap_ms": MOTION_MAX_GAP_MS,
        "max_track_states_per_slot": MAX_TRACK_STATES_PER_SLOT,
        "dilations": list(SceneCrossingModel.DILATIONS),
    }
    mismatches = {
        key: {"expected": value, "actual": architecture.get(key)}
        for key, value in expected.items()
        if architecture.get(key) != value
    }
    if mismatches:
        raise ValueError(f"scene crossing recalibration architecture mismatch: {mismatches}")
    state_dict = payload.get("state_dict")
    if not isinstance(state_dict, Mapping):
        raise ValueError("scene crossing recalibration source is missing state_dict")
    model = _model_for_checkpoint(architecture, payload["checkpoint_version"])
    model.load_state_dict(state_dict)
    model.eval()
    return model, dict(payload)


def _decoder_settings_from_checkpoint(
    path: Path,
) -> tuple[tuple[tuple[float, float], ...], float]:
    """Reuse a known decoder for fast weight-quality experiments.

    Full decoder search is intentionally expensive. Early model iterations can
    borrow a compatible synthetic-only checkpoint's decoder, run the meaningful
    synthetic/installed gates, then pay for recalibration only if the weights
    survive those gates.
    """

    _model, payload = _load_weights_for_decoder_recalibration(path)
    raw_thresholds = payload.get("thresholds")
    if not isinstance(raw_thresholds, Sequence) or len(raw_thresholds) != len(EVENT_LANES):
        raise ValueError("scene crossing decoder source has invalid threshold lanes")
    thresholds = tuple(
        tuple(float(value) for value in lane)
        for lane in raw_thresholds
    )
    if any(len(lane) != len(DIRECTIONS) for lane in thresholds):
        raise ValueError("scene crossing decoder source has invalid direction thresholds")
    architecture = payload.get("architecture")
    if not isinstance(architecture, Mapping):
        raise ValueError("scene crossing decoder source is missing architecture metadata")
    peak_prominence = float(architecture.get("peak_prominence", 0.0))
    return thresholds, peak_prominence


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="dev.ps1 validate passage train",
        description=(
            "Train a continuous anonymous two-camera crossing detector on production-shaped "
            "synthetic TrackTrack/pose observations only."
        ),
    )
    parser.add_argument("--train-scale", type=float, default=0.08)
    parser.add_argument("--dev-scale", type=float, default=0.03)
    parser.add_argument("--train-seed", type=int, default=20261201)
    parser.add_argument("--dev-seed", type=int, default=20261202)
    parser.add_argument("--train-multi-crossing", type=int, default=96)
    parser.add_argument("--dev-multi-crossing", type=int, default=36)
    parser.add_argument("--train-continuous-stream", type=int, default=0)
    parser.add_argument("--dev-continuous-stream", type=int, default=0)
    parser.add_argument("--train-local-multiplicity", type=int, default=0)
    parser.add_argument("--dev-local-multiplicity", type=int, default=0)
    parser.add_argument("--train-handoff-robustness", type=int, default=0)
    parser.add_argument("--dev-handoff-robustness", type=int, default=0)
    parser.add_argument("--train-dense-crowd", type=int, default=0)
    parser.add_argument("--dev-dense-crowd", type=int, default=0)
    parser.add_argument("--train-tangential-edge-transfer", type=int, default=0)
    parser.add_argument("--dev-tangential-edge-transfer", type=int, default=0)
    parser.add_argument(
        "--source-fps",
        type=float,
        nargs="+",
        default=[],
        help=(
            "synthetic source-camera FPS support; when provided, base curriculum worlds "
            "are deterministically assigned one value unless a reconstruction family "
            "already specifies its own FPS"
        ),
    )
    parser.add_argument(
        "--family-spec",
        type=Path,
        action="append",
        default=[],
        help="reconstruction JSON or folder; generated synthetically for both train and dev seeds",
    )
    parser.add_argument(
        "--train-family-count",
        type=int,
        default=100,
        help="training worlds per reconstructed family",
    )
    parser.add_argument(
        "--dev-family-count",
        type=int,
        default=40,
        help="independently seeded dev worlds per reconstructed family",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=8e-4)
    parser.add_argument(
        "--source-preservation-weight",
        type=float,
        default=0.0,
        help=(
            "frozen-source preservation weight: full Bernoulli KL on pre-existing "
            "synthetic families plus one-sided no-increase preservation on no-crossing "
            "reconstruction controls; requires --init-model"
        ),
    )
    parser.add_argument(
        "--dataset-workers",
        type=int,
        default=recommended_dataset_workers(),
    )
    parser.add_argument(
        "--supervision-policy",
        choices=SUPERVISION_POLICIES,
        default=DEFAULT_SUPERVISION_POLICY,
        help=(
            "training target policy; causal cross-camera support remains an explicit "
            "experimental option until it beats the fixed-delay physical-truth baseline"
        ),
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--load-model",
        type=Path,
        help=(
            "skip weight training and recalibrate this synthetic-only scene-crossing "
            "checkpoint on the requested synthetic dev population"
        ),
    )
    parser.add_argument(
        "--init-model",
        type=Path,
        help=(
            "initialize weight training from a compatible synthetic-only checkpoint; "
            "epoch 0 remains eligible for selection so fine-tuning cannot silently "
            "replace the source with a higher-dev-loss model"
        ),
    )
    parser.add_argument(
        "--reuse-decoder-from",
        type=Path,
        help=(
            "skip decoder grid search and reuse thresholds/prominence from a compatible "
            "synthetic-only scene-crossing checkpoint; useful for fast weight gating"
        ),
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--report",
        type=Path,
        help="training report; defaults to <checkpoint-stem>-train.json",
    )
    args = parser.parse_args(argv)
    if is_jetson():
        parser.error("Run Passage training and calibration on the development laptop.")
    if args.report is None:
        args.report = args.checkpoint.with_name(f"{args.checkpoint.stem}-train.json")
    if args.load_model is not None and args.init_model is not None:
        parser.error("--load-model and --init-model are mutually exclusive")
    if args.train_scale <= 0.0 or args.dev_scale <= 0.0:
        parser.error("train/dev scale must be positive")
    if min(args.train_multi_crossing, args.dev_multi_crossing) < 0:
        parser.error("multi-crossing counts must be non-negative")
    if min(args.train_continuous_stream, args.dev_continuous_stream) < 0:
        parser.error("continuous-stream counts must be non-negative")
    if min(args.train_local_multiplicity, args.dev_local_multiplicity) < 0:
        parser.error("local-multiplicity counts must be non-negative")
    if min(args.train_handoff_robustness, args.dev_handoff_robustness) < 0:
        parser.error("handoff-robustness counts must be non-negative")
    if min(args.train_dense_crowd, args.dev_dense_crowd) < 0:
        parser.error("dense-crowd counts must be non-negative")
    if min(
        args.train_tangential_edge_transfer,
        args.dev_tangential_edge_transfer,
    ) < 0:
        parser.error("tangential-edge-transfer counts must be non-negative")
    if any(not math.isfinite(value) or value <= 0.0 for value in args.source_fps):
        parser.error("--source-fps values must be finite and positive")
    if args.family_spec and min(args.train_family_count, args.dev_family_count) < 1:
        parser.error("reconstruction family counts must be positive")
    if args.epochs < 1 or args.batch_size < 1 or args.dataset_workers < 1:
        parser.error("epochs, batch-size and dataset-workers must be positive")
    if not math.isfinite(args.source_preservation_weight) or args.source_preservation_weight < 0.0:
        parser.error("--source-preservation-weight must be finite and non-negative")
    if args.source_preservation_weight > 0.0 and args.init_model is None:
        parser.error("--source-preservation-weight requires --init-model")
    family_specs = load_family_specs(args.family_spec)
    device = torch.device(args.device)
    started = time.perf_counter()
    train_examples: list[SceneCrossingExample] = []
    source_training: dict[str, Any] | None = None
    initialization_source: str | None = None
    initial_model: SceneCrossingModel | None = None
    selected_epoch: int | None = None
    selected_dev_loss: float | None = None
    epoch_metrics: list[dict[str, float | int]] = []
    if args.load_model is None:
        if args.init_model is not None:
            initial_model, initial_metadata = _load_weights_for_decoder_recalibration(
                args.init_model
            )
            source_training = dict(initial_metadata.get("training") or {})
            initialization_source = str(args.init_model)
        train_examples = build_examples(
            split="scene-crossing-train",
            scale=args.train_scale,
            seed=args.train_seed,
            multi_crossing=args.train_multi_crossing,
            continuous_stream=args.train_continuous_stream,
            local_multiplicity=args.train_local_multiplicity,
            handoff_robustness=args.train_handoff_robustness,
            dataset_workers=args.dataset_workers,
            dense_crowd=args.train_dense_crowd,
            tangential_edge_transfer=args.train_tangential_edge_transfer,
            source_fps_values=args.source_fps,
            supervision_policy=args.supervision_policy,
            family_specs=family_specs,
            family_count=args.train_family_count,
        )
    dev_examples = build_examples(
        split="scene-crossing-dev",
        scale=args.dev_scale,
        seed=args.dev_seed,
        multi_crossing=args.dev_multi_crossing,
        continuous_stream=args.dev_continuous_stream,
        local_multiplicity=args.dev_local_multiplicity,
        handoff_robustness=args.dev_handoff_robustness,
        dataset_workers=args.dataset_workers,
        dense_crowd=args.dev_dense_crowd,
        tangential_edge_transfer=args.dev_tangential_edge_transfer,
        source_fps_values=args.source_fps,
        supervision_policy=args.supervision_policy,
        family_specs=family_specs,
        family_count=args.dev_family_count,
    )
    print(
        json.dumps(
            {
                "phase": "dataset",
                "train": None if not train_examples else _summary(train_examples),
                "dev": _summary(dev_examples),
                "device": str(device),
            }
        ),
        flush=True,
    )
    if args.load_model is None:
        model, selected_epoch, selected_dev_loss, epoch_metrics = train_model(
            train_examples,
            dev_examples,
            model_seed=args.train_seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            device=device,
            initial_model=initial_model,
            source_preservation_weight=args.source_preservation_weight,
        )
    else:
        model, source_metadata = _load_weights_for_decoder_recalibration(args.load_model)
        source_training = dict(source_metadata.get("training") or {})
        model = model.to(device)
    if args.reuse_decoder_from is None:
        thresholds, peak_prominence, threshold_rows = select_decoder(
            model,
            dev_examples,
            device=device,
        )
        decoder_selection = "minimum_synthetic_full_runtime_fp_plus_fn_then_early_wrong_duplicate"
    else:
        thresholds, peak_prominence = _decoder_settings_from_checkpoint(
            args.reuse_decoder_from
        )
        threshold_rows = []
        decoder_selection = f"reused_from:{args.reuse_decoder_from}"
        print(
            json.dumps(
                {
                    "phase": "decoder_reused",
                    "source": str(args.reuse_decoder_from),
                    "thresholds": list(thresholds),
                    "peak_prominence": peak_prominence,
                }
            ),
            flush=True,
        )
    if args.load_model is None:
        training_metadata: dict[str, Any] = {
            "data_policy": "synthetic_only",
            "window_policy": "production_joint_feature_clock",
            "source_model": initialization_source,
            "source_training": source_training,
            "initialization_policy": (
                "compatible_checkpoint_epoch0_preserved"
                if initialization_source is not None
                else "deterministic_random"
            ),
            "train_seed": args.train_seed,
            "dev_seed": args.dev_seed,
            "train_scale": args.train_scale,
            "dev_scale": args.dev_scale,
            "train_multi_crossing": args.train_multi_crossing,
            "dev_multi_crossing": args.dev_multi_crossing,
            "train_continuous_stream": args.train_continuous_stream,
            "dev_continuous_stream": args.dev_continuous_stream,
            "train_local_multiplicity": args.train_local_multiplicity,
            "dev_local_multiplicity": args.dev_local_multiplicity,
            "train_handoff_robustness": args.train_handoff_robustness,
            "dev_handoff_robustness": args.dev_handoff_robustness,
            "train_dense_crowd": args.train_dense_crowd,
            "dev_dense_crowd": args.dev_dense_crowd,
            "train_tangential_edge_transfer": args.train_tangential_edge_transfer,
            "dev_tangential_edge_transfer": args.dev_tangential_edge_transfer,
            "source_fps_domain_randomization": {
                "policy": (
                    "deterministic_world_assignment_v1"
                    if args.source_fps
                    else "disabled"
                ),
                "values": [float(value) for value in args.source_fps],
                "explicit_family_fps_preserved": True,
            },
            "reconstruction_case_ids": [str(spec["case_id"]) for spec in family_specs],
            "train_reconstruction_worlds_per_family": (
                args.train_family_count if family_specs else 0
            ),
            "dev_reconstruction_worlds_per_family": (
                args.dev_family_count if family_specs else 0
            ),
            "reconstruction_specs_sha256": {
                str(spec["case_id"]): hashlib.sha256(
                    json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
                for spec in family_specs
            },
            "epochs": args.epochs,
            "model_seed": args.train_seed,
            "epoch_selection": (
                "minimum_synthetic_dev_focal_plus_source_preservation"
                if args.source_preservation_weight > 0.0
                else "minimum_synthetic_dev_focal_loss"
            ),
            "selected_epoch": selected_epoch,
            "selected_dev_loss": selected_dev_loss,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "source_function_preservation": {
                "policy": (
                    "frozen_source_full_kl_plus_negative_reconstruction_noincrease"
                    if args.source_preservation_weight > 0.0
                    else "disabled"
                ),
                "weight": args.source_preservation_weight,
                "source_model": initialization_source,
            },
            "adaptation": {"kind": "shared_parameter_finetune"},
            "event_loss": "reusable_two_lane_temporal_heatmap_focal_hard_negative_weighted",
            "event_supervision_policy": args.supervision_policy,
            "event_observability_contract": (
                "anonymous_live_person_support_on_both_camera_roles"
                if args.supervision_policy == SUPERVISION_CAUSAL_SUPPORT
                else "physical_truth"
            ),
            "event_runtime_support_policy": EVENT_SUPPORT_POLICY,
            "event_support_lookback_ms": EVENT_SUPPORT_LOOKBACK_MS,
            "event_support_max_delay_ms": EVENT_SUPPORT_MAX_DELAY_MS,
            "event_support_role_slack_ms": EVENT_SUPPORT_ROLE_SLACK_MS,
            "event_target_min_delay_ms": DECISION_DELAY_MS,
            "event_lane_target_policy": "oldest_reusable_lane_then_oldest_lane",
            "event_lane_reuse_ms": EVENT_LANE_REUSE_MS,
            "event_focal_gamma": EVENT_FOCAL_GAMMA,
            "event_heatmap_negative_beta": EVENT_HEATMAP_NEGATIVE_BETA,
            "event_heatmap_sigma_ms": EVENT_HEATMAP_SIGMA_MS,
            "event_heatmap_radius_ms": EVENT_HEATMAP_RADIUS_MS,
            "hard_negative_sequence_weight": HARD_NEGATIVE_SEQUENCE_WEIGHT,
            "decoder_selection": decoder_selection,
            "decoder_calibration_only": False,
        }
    else:
        training_metadata = {
            "data_policy": str(source_training.get("data_policy", "synthetic_only")),
            "window_policy": str(
                source_training.get("window_policy", "production_joint_feature_clock")
            ),
            "source_model": str(args.load_model),
            "source_training": source_training,
            "decoder_calibration_only": True,
            "event_supervision_policy": str(
                source_training.get(
                    "event_supervision_policy",
                    "legacy_all_physical_truth_positive",
                )
            ),
            "decoder_calibration_dev_seed": args.dev_seed,
            "decoder_calibration_dev_scale": args.dev_scale,
            "decoder_calibration_dev_multi_crossing": args.dev_multi_crossing,
            "decoder_calibration_dev_continuous_stream": args.dev_continuous_stream,
            "decoder_calibration_dev_local_multiplicity": args.dev_local_multiplicity,
            "decoder_calibration_dev_handoff_robustness": args.dev_handoff_robustness,
            "decoder_calibration_dev_dense_crowd": args.dev_dense_crowd,
            "decoder_calibration_dev_tangential_edge_transfer": (
                args.dev_tangential_edge_transfer
            ),
            "decoder_calibration_source_fps": [
                float(value) for value in args.source_fps
            ],
            "decoder_calibration_reconstruction_case_ids": [
                str(spec["case_id"]) for spec in family_specs
            ],
            "decoder_calibration_dev_reconstruction_worlds_per_family": (
                args.dev_family_count if family_specs else 0
            ),
            "decoder_selection": decoder_selection,
        }
    checkpoint = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "state_dict": model.cpu().state_dict(),
        "thresholds": list(thresholds),
        "architecture": {
            "camera_roles": list(CAMERA_ROLES),
            "base_person_dim": BASE_PERSON_DIM,
            "motion_dim": MOTION_DIM,
            "motion_horizons_ms": list(MOTION_HORIZONS_MS),
            "motion_history_max_states": MOTION_HISTORY_MAX_STATES,
            "person_dim": PERSON_DIM,
            "person_embed_dim": PERSON_EMBED_DIM,
            "person_set_slots": PERSON_SET_SLOTS,
            "person_pooling": PERSON_POOLING,
            "event_lanes": list(EVENT_LANES),
            "event_lane_reuse_ms": EVENT_LANE_REUSE_MS,
            "max_people": MAX_PEOPLE,
            "camera_meta_dim": CAMERA_META_DIM,
            "sample_hz": SAMPLE_HZ,
            "sample_policy": SAMPLE_POLICY,
            "max_camera_age_ms": MAX_CAMERA_AGE_MS,
            "decision_delay_ms": DECISION_DELAY_MS,
            "output_contract": OUTPUT_CONTRACT,
            "temporal_normalization": TEMPORAL_NORMALIZATION,
            "decoder_policy": DECODER_POLICY,
            "motion_max_gap_ms": MOTION_MAX_GAP_MS,
            "max_track_states_per_slot": MAX_TRACK_STATES_PER_SLOT,
            "lost_tracklet_policy": LOST_TRACKLET_POLICY,
            "lost_tracklet_max_age_ms": LOST_TRACKLET_MAX_AGE_MS,
            "peak_refractory_ms": PEAK_REFRACTORY_MS,
            "peak_prominence": peak_prominence,
            "dilations": list(SceneCrossingModel.DILATIONS),
            **({"direction_experts": 2} if isinstance(model, SceneCrossingDirectionalModel) else {}),
        },
        "training": training_metadata,
        "training_data_policy": "synthetic_only",
    }
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.checkpoint)
    report = {
        "schema_version": 1,
        "checkpoint": str(args.checkpoint),
        "architecture": checkpoint["architecture"],
        "training": checkpoint["training"],
        "training_data_policy": "synthetic_only",
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "train": None if not train_examples else _summary(train_examples),
        "dev": _summary(dev_examples),
        "selected_thresholds": list(thresholds),
        "selected_peak_prominence": peak_prominence,
        "epoch_metrics": epoch_metrics,
        "dev_thresholds": threshold_rows,
        "timing_seconds": time.perf_counter() - started,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "phase": "done",
                "checkpoint": str(args.checkpoint),
                "report": str(args.report),
                "thresholds": list(thresholds),
                "peak_prominence": peak_prominence,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
