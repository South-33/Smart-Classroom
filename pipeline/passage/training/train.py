"""Shared synthetic observations and event scoring for the current Passage trainer."""
from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence
import torch
from pipeline.passage.training.worlds import (
    CrowdedWorld,
    World,
    _tracker_args,
    synthetic_observation_stress,
)
from pipeline.passage.training.curriculum import CurriculumWorld, _truth
from pipeline.passage.training.geometry import recording_constrained_cameras
from pipeline.passage.training.motion import MOTION_STRESS_STYLES, NORMAL_MOTION_STYLES
from pipeline.passage.training.synthetic import (
    SyntheticCadenceProfile,
    SyntheticDetectorArtifactProfile,
    SyntheticPoseProfile,
    SyntheticVisibilityProfile,
    assert_runtime_boundary,
    camera_domain_variants,
    camera_pitch_variants,
    generate_passage_detection_stream,
    passage_detection_frame_count,
    runtime_track_replay,
)
from pipeline.passage.training.runtime_tape import (
    LifecycleWindow,
    RuntimeTape,
    SettledEvent,
    lifecycle_windows,
)
from pipeline.passage.training.timing import (
    DEFAULT_CAMERA_TIMING_PROFILE,
    DEFAULT_TEMPORAL_PHASE_PROFILE,
    apply_temporal_phase,
    camera_pair_source_skew_ms,
)


_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TRACKER = _REPO_ROOT / "pipeline/tracking/tracktrack.yaml"


DEFAULT_SAMPLE_HZ = 10.0


DEFAULT_HISTORY_SECONDS = 5.0


DEFAULT_EVENT_ASSOCIATION_MS = 3_000.0


DEFAULT_START_OBSERVE_SECONDS = 1.0


DEFAULT_MIN_SEQUENCE_STEPS = 2


@dataclass(slots=True)
class RuntimeDecisionSample:
    """One runtime-eligible decision input with no scorer truth attached."""

    world_id: str
    sample_id: str
    family: str
    camera_role: str
    local_track_id: int
    boundary: str
    evidence_timestamp_ms: float
    window_start_ms: float
    decision_timestamp_ms: float
    decision_frame_index: int
    features: torch.Tensor


@dataclass(slots=True)
class TrackSample(RuntimeDecisionSample):
    """A runtime decision input that also has unambiguous offline supervision."""

    actor_id: str
    label: int
    crossing_event_ms: float | None
    crossing_direction: str | None


@dataclass(frozen=True, slots=True)
class TruthEvent:
    world_id: str
    family: str
    actor_id: str
    direction: str
    timestamp_ms: float

    @property
    def key(self) -> tuple[str, str, str, float]:
        return (
            self.world_id,
            self.actor_id,
            self.direction,
            round(float(self.timestamp_ms), 6),
        )


@dataclass(slots=True)
class WorldSampleBuild:
    samples: list[TrackSample]
    runtime_samples: list[RuntimeDecisionSample]
    mixed_actor_tracks: int
    fragmented_actor_role_pairs: int
    max_track_ids_per_actor_role: int
    insufficient_observation_tracks: int
    ambiguous_scorer_windows: int
    redundant_event_endpoint_labels: int
    conflicting_identical_boundaries: int
    censored_track_ends: int
    missing_terminal_boundaries: int
    observable_event_keys: set[tuple[str, str, str, float]]
    sequence_omitted_event_keys: set[tuple[str, str, str, float]]
    tape: RuntimeTape | None = None
    scorer_labels: tuple[Mapping[str, Any], ...] = ()
    reacquired_actor_role_pairs: int = 0
    max_same_track_gap_ms: float = 0.0
    concurrent_actor_role_pairs: int = 0
    max_concurrent_track_ids_per_actor_role: int = 0
    fragmented_actor_camera_roles: frozenset[tuple[str, str]] = frozenset()


def _as_crowded_world(item: CurriculumWorld) -> CrowdedWorld:
    world = item.world
    if isinstance(world, CrowdedWorld):
        return world
    if isinstance(world, World):
        return CrowdedWorld(
            world_id=world.world_id,
            split=world.split,
            seed=world.seed,
            pattern="ordinary",  # type: ignore[arg-type]
            actors=(world.actor,),
        )
    raise TypeError(f"unsupported synthetic world type: {type(world)!r}")


def _destination_role(direction: str) -> str:
    if direction == "entry":
        return "inside"
    if direction == "exit":
        return "outside"
    raise ValueError(f"unsupported passage direction: {direction!r}")


def _source_role(direction: str) -> str:
    if direction == "entry":
        return "outside"
    if direction == "exit":
        return "inside"
    raise ValueError(f"unsupported passage direction: {direction!r}")


def _boundary_event(
    events: Sequence[tuple[str, float]],
    *,
    camera_role: str,
    boundary: str,
    boundary_timestamp_ms: float,
    decision_timestamp_ms: float,
    max_event_distance_ms: float,
) -> tuple[str, float] | None:
    """Associate scorer truth with one already-built runtime lifecycle window."""

    candidates: list[tuple[float, str, float]] = []
    for direction, event_ms_raw in events:
        event_ms = float(event_ms_raw)
        if boundary == "start":
            if _destination_role(direction) != camera_role or event_ms > decision_timestamp_ms:
                continue
        elif boundary == "end":
            if _source_role(direction) != camera_role:
                continue
        else:
            raise ValueError(f"unsupported lifecycle boundary: {boundary!r}")
        distance = abs(event_ms - boundary_timestamp_ms)
        if distance <= max_event_distance_ms:
            candidates.append((distance, str(direction), event_ms))
    if not candidates:
        return None
    _distance, direction, event_ms = min(candidates, key=lambda item: item[0])
    return direction, event_ms


def _scorer_sources(label: Mapping[str, Any]) -> tuple[str, ...]:
    actor_ids = label.get("actor_ids")
    if isinstance(actor_ids, Sequence) and not isinstance(actor_ids, (str, bytes)):
        return tuple(sorted({str(value) for value in actor_ids if value is not None}))
    actor_id = label.get("actor_id")
    return () if actor_id is None else (str(actor_id),)


def _redundant_event_endpoint_indices(samples: Sequence[TrackSample]) -> set[int]:
    """Find extra same-event endpoint witnesses that should not enter the loss.

    Fragmented camera-local tracks remain separate runtime inputs. Offline actor
    truth may identify that several fragments belong to the same physical event,
    but that hidden fact cannot make one observable fragment ``crossing`` and a
    nearly equivalent fragment ``no_crossing`` merely because one must "own" the
    event. Keep the closest witness as the supervised target and exclude the
    redundant witnesses from the loss. They remain runtime-eligible so event
    scoring still exposes duplicate or ambiguous predictions.
    """

    groups: dict[tuple[str, str, str, float, str], list[int]] = defaultdict(list)
    for index, sample in enumerate(samples):
        if (
            sample.label != 1
            or sample.crossing_direction is None
            or sample.crossing_event_ms is None
        ):
            continue
        endpoint = "source" if sample.boundary == "end" else "destination"
        groups[
            (
                sample.world_id,
                sample.actor_id,
                sample.crossing_direction,
                round(float(sample.crossing_event_ms), 6),
                endpoint,
            )
        ].append(index)

    redundant: set[int] = set()
    for indices in groups.values():
        if len(indices) <= 1:
            continue
        winner = min(
            indices,
            key=lambda index: (
                abs(
                    samples[index].evidence_timestamp_ms
                    - float(samples[index].crossing_event_ms)
                ),
                samples[index].decision_timestamp_ms,
                samples[index].sample_id,
            ),
        )
        for index in indices:
            if index == winner:
                continue
            redundant.add(index)
    return redundant


def _label_lifecycle_windows(
    windows: Sequence[LifecycleWindow],
    scorer_labels: Sequence[Mapping[str, Any]],
    *,
    world_id: str,
    family: str,
    events_by_actor: Mapping[str, Sequence[tuple[str, float]]],
    event_association_ms: float,
    lifecycle_counters: Mapping[str, int],
) -> WorldSampleBuild:
    """Attach offline truth only after causal windows are finalized."""

    sources_by_key: dict[tuple[str, int, int], tuple[str, ...]] = {}
    actors_by_track: dict[tuple[str, int], set[str]] = defaultdict(set)
    track_ids_by_actor_role: dict[tuple[str, str], set[int]] = defaultdict(set)
    track_ids_by_actor_camera_role: dict[
        tuple[str, str], set[int]
    ] = defaultdict(set)
    observation_times_by_actor_track: dict[
        tuple[str, str, int], list[float]
    ] = defaultdict(list)
    track_ids_by_actor_role_frame: dict[
        tuple[str, str, int], set[int]
    ] = defaultdict(set)
    for label in scorer_labels:
        key = (
            str(label["slot_id"]),
            int(label["local_track_id"]),
            int(label["frame_index"]),
        )
        sources = _scorer_sources(label)
        sources_by_key[key] = sources
        actors_by_track[(key[0], key[1])].update(sources)
        for actor_id in sources:
            track_ids_by_actor_role[(key[0], actor_id)].add(key[1])
            track_ids_by_actor_camera_role[
                (str(label["camera_role"]), actor_id)
            ].add(key[1])
            track_ids_by_actor_role_frame[(key[0], actor_id, key[2])].add(key[1])
            if label.get("timestamp_ms") is not None:
                observation_times_by_actor_track[(key[0], actor_id, key[1])].append(
                    float(label["timestamp_ms"])
                )

    reacquired_actor_roles: set[tuple[str, str]] = set()
    max_same_track_gap_ms = 0.0
    for (slot_id, actor_id, _track_id), timestamps in observation_times_by_actor_track.items():
        ordered = sorted(timestamps)
        for left, right in zip(ordered, ordered[1:], strict=False):
            gap_ms = float(right) - float(left)
            max_same_track_gap_ms = max(max_same_track_gap_ms, gap_ms)
            if gap_ms >= 500.0:
                reacquired_actor_roles.add((slot_id, actor_id))

    concurrent_actor_roles = {
        (slot_id, actor_id)
        for (slot_id, actor_id, _frame_index), track_ids in track_ids_by_actor_role_frame.items()
        if len(track_ids) > 1
    }
    max_concurrent_track_ids_per_actor_role = max(
        (len(track_ids) for track_ids in track_ids_by_actor_role_frame.values()),
        default=0,
    )

    runtime_samples = [
        RuntimeDecisionSample(
            world_id=world_id,
            sample_id=f"{world_id}:{window.evidence_id}",
            family=family,
            camera_role=window.camera_role,
            local_track_id=window.local_track_id,
            boundary=window.boundary,
            evidence_timestamp_ms=window.evidence_timestamp_ms,
            window_start_ms=window.window_start_ms,
            decision_timestamp_ms=window.decision_timestamp_ms,
            decision_frame_index=window.decision_frame_index,
            features=window.features,
        )
        for window in windows
    ]
    candidates: list[TrackSample] = []
    ambiguous_scorer_windows = 0
    for window in windows:
        sources = sources_by_key.get(
            (window.slot_id, window.local_track_id, window.evidence_frame_index),
            (),
        )
        if len(sources) != 1:
            ambiguous_scorer_windows += 1
            continue
        actor_id = sources[0]
        matched = _boundary_event(
            events_by_actor.get(actor_id, ()),
            camera_role=window.camera_role,
            boundary=window.boundary,
            boundary_timestamp_ms=window.evidence_timestamp_ms,
            decision_timestamp_ms=window.decision_timestamp_ms,
            max_event_distance_ms=event_association_ms,
        )
        direction = None if matched is None else matched[0]
        event_ms = None if matched is None else matched[1]
        candidates.append(
            TrackSample(
                world_id=world_id,
                sample_id=f"{world_id}:{window.evidence_id}",
                family=family,
                camera_role=window.camera_role,
                local_track_id=window.local_track_id,
                actor_id=actor_id,
                boundary=window.boundary,
                label=int(matched is not None),
                evidence_timestamp_ms=window.evidence_timestamp_ms,
                window_start_ms=window.window_start_ms,
                decision_timestamp_ms=window.decision_timestamp_ms,
                decision_frame_index=window.decision_frame_index,
                crossing_event_ms=event_ms,
                crossing_direction=direction,
                features=window.features,
            )
        )

    redundant_indices = _redundant_event_endpoint_indices(candidates)
    redundant_event_endpoint_labels = len(redundant_indices)
    observable_event_keys = {
        (
            sample.world_id,
            sample.actor_id,
            str(sample.crossing_direction),
            round(float(sample.crossing_event_ms), 6),
        )
        for sample in candidates
        if sample.label == 1 and sample.crossing_event_ms is not None
    }

    # An identical observation sequence with the same lifecycle context cannot
    # legitimately be taught two opposite labels. Start and end are distinct
    # causal decisions and are represented explicitly by the classifier head.
    conflict_indices: set[int] = set()
    conflicting_identical_boundaries = 0
    by_track: dict[tuple[str, int, str], list[int]] = defaultdict(list)
    for index, sample in enumerate(candidates):
        by_track[(sample.camera_role, sample.local_track_id, sample.boundary)].append(index)
    for indices in by_track.values():
        for left_pos, left_index in enumerate(indices):
            for right_index in indices[left_pos + 1 :]:
                left = candidates[left_index]
                right = candidates[right_index]
                if (
                    left.features.shape == right.features.shape
                    and torch.equal(left.features, right.features)
                    and left.label != right.label
                ):
                    conflict_indices.update((left_index, right_index))
                    conflicting_identical_boundaries += 1

    sequence_omitted_event_keys = {
        (
            sample.world_id,
            sample.actor_id,
            str(sample.crossing_direction),
            round(float(sample.crossing_event_ms), 6),
        )
        for index, sample in enumerate(candidates)
        if index in conflict_indices and sample.crossing_event_ms is not None
    }
    drop_indices = redundant_indices | conflict_indices
    samples = [
        sample for index, sample in enumerate(candidates) if index not in drop_indices
    ]
    return WorldSampleBuild(
        samples=samples,
        runtime_samples=runtime_samples,
        mixed_actor_tracks=sum(len(actors) > 1 for actors in actors_by_track.values()),
        fragmented_actor_role_pairs=sum(
            len(track_ids) > 1 for track_ids in track_ids_by_actor_role.values()
        ),
        max_track_ids_per_actor_role=max(
            (len(track_ids) for track_ids in track_ids_by_actor_role.values()),
            default=0,
        ),
        reacquired_actor_role_pairs=len(reacquired_actor_roles),
        max_same_track_gap_ms=max_same_track_gap_ms,
        concurrent_actor_role_pairs=len(concurrent_actor_roles),
        max_concurrent_track_ids_per_actor_role=max_concurrent_track_ids_per_actor_role,
        fragmented_actor_camera_roles=frozenset(
            key
            for key, track_ids in track_ids_by_actor_camera_role.items()
            if len(track_ids) > 1
        ),
        insufficient_observation_tracks=int(lifecycle_counters.get("tracks_without_windows", 0)),
        ambiguous_scorer_windows=ambiguous_scorer_windows,
        redundant_event_endpoint_labels=redundant_event_endpoint_labels,
        conflicting_identical_boundaries=conflicting_identical_boundaries,
        censored_track_ends=int(lifecycle_counters.get("censored_end", 0)),
        missing_terminal_boundaries=int(lifecycle_counters.get("missing_terminal_boundary", 0)),
        observable_event_keys=observable_event_keys,
        sequence_omitted_event_keys=sequence_omitted_event_keys,
    )


def samples_for_world(
    item: CurriculumWorld,
    *,
    tracker_path: Path = DEFAULT_TRACKER,
    sample_hz: float = DEFAULT_SAMPLE_HZ,
    history_seconds: float = DEFAULT_HISTORY_SECONDS,
    event_association_ms: float = DEFAULT_EVENT_ASSOCIATION_MS,
    start_observe_seconds: float = DEFAULT_START_OBSERVE_SECONDS,
    min_sequence_steps: int = DEFAULT_MIN_SEQUENCE_STEPS,
    pose_profile: SyntheticPoseProfile | None = None,
    cadence_profile: SyntheticCadenceProfile | None = None,
    detector_artifact_profile: SyntheticDetectorArtifactProfile | None = None,
    camera_pitch_sensitivity: bool = False,
    retire_tracks: bool = True,
    include_pose: bool = True,
    retain_scorer_labels: bool = False,
) -> WorldSampleBuild:
    """Build samples from one synthetic world through the shared runtime tape."""

    prepared = apply_temporal_phase(item, profile_name=DEFAULT_TEMPORAL_PHASE_PROFILE)
    world = _as_crowded_world(prepared)
    options = item.observation_options or {}
    styles = {style.name: style for style in (*MOTION_STRESS_STYLES, *NORMAL_MOTION_STYLES)}
    cameras = recording_constrained_cameras(scene=world.scene)
    if camera_pitch_sensitivity:
        cameras = camera_pitch_variants(cameras, world_seed=world.seed)
    cameras = camera_domain_variants(cameras, options.get("camera", {}), world_seed=world.seed, scene=world.scene)
    fps = float(options.get("fps", 30.0))
    pair_skew = camera_pair_source_skew_ms(
        world_seed=world.seed,
        frame_count=passage_detection_frame_count(world, fps=fps),
        fps=fps,
        profile_name=DEFAULT_CAMERA_TIMING_PROFILE,
    )
    stream = generate_passage_detection_stream(
        world,
        cameras=dict(cameras),
        scene=world.scene,
        fps=fps,
        stress_profile=replace(
            synthetic_observation_stress(world.seed),
            **options.get("detector", {}),
        ),
        pair_source_skew_ms=pair_skew,
        motion_styles={actor_id: styles[name] for actor_id, name in options.get("motion_styles", {}).items()} or None,
        visibility_profile=SyntheticVisibilityProfile(**options.get("visibility", {})),
    )
    tape, labels = runtime_track_replay(
        world,
        stream,
        cameras=cameras,
        tracker_args=_tracker_args(tracker_path),
        scene=world.scene,
        pose_profile=pose_profile or SyntheticPoseProfile(**options.get("pose", {})),
        cadence_profile=cadence_profile or SyntheticCadenceProfile(**options.get("cadence", {})),
        detector_artifact_profile=detector_artifact_profile or SyntheticDetectorArtifactProfile(**options.get("detector_artifacts", {})),
        visibility_profile=SyntheticVisibilityProfile(**options.get("visibility", {})),
        retire_tracks=retire_tracks,
        include_pose=include_pose,
    )
    assert_runtime_boundary(tape.observations)
    if len(tape.observations) != len(labels):
        raise RuntimeError("runtime observations and synthetic labels are not aligned")
    for observation, label in zip(tape.observations, labels, strict=True):
        observation_key = (
            str(observation["slot_id"]),
            int(observation["local_track_id"]),
            int(observation["frame_index"]),
        )
        label_key = (
            str(label["slot_id"]),
            int(label["local_track_id"]),
            int(label["frame_index"]),
        )
        if observation_key != label_key:
            raise RuntimeError("runtime/label tracker observation alignment changed")

    windows, lifecycle_counters = lifecycle_windows(
        tape,
        sample_hz=sample_hz,
        history_seconds=history_seconds,
        start_observe_seconds=start_observe_seconds,
        min_sequence_steps=min_sequence_steps,
    )
    truth_by_actor: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for event in _truth(prepared.world):
        truth_by_actor[str(event.actor_id)].append(
            (str(event.direction), float(event.timestamp_ms))
        )
    build = _label_lifecycle_windows(
        windows,
        labels,
        world_id=world.world_id,
        family=item.family,
        events_by_actor=truth_by_actor,
        event_association_ms=event_association_ms,
        lifecycle_counters=lifecycle_counters,
    )
    build.tape = tape
    if retain_scorer_labels:
        build.scorer_labels = tuple(dict(label) for label in labels)
    return build


def _quantile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = int(round((len(ordered) - 1) * fraction))
    return ordered[max(0, min(index, len(ordered) - 1))]


def _event_truth_distance(event: SettledEvent, truth: TruthEvent) -> float | None:
    if event.stream_id != truth.world_id or event.direction != truth.direction:
        return None
    if not event.evidence_timestamps_ms:
        return None
    return min(
        abs(float(timestamp_ms) - float(truth.timestamp_ms))
        for timestamp_ms in event.evidence_timestamps_ms
    )


def _match_events_to_truth(
    events: Sequence[SettledEvent],
    truth_events: Sequence[TruthEvent],
    *,
    event_association_ms: float,
) -> tuple[list[tuple[int, int]], set[int], set[int]]:
    """Return the existing deterministic anonymous event/truth assignment."""

    truth_by_stream_direction: dict[tuple[str, str], list[tuple[int, TruthEvent]]] = defaultdict(list)
    for truth_index, truth in enumerate(truth_events):
        truth_by_stream_direction[(truth.world_id, truth.direction)].append((truth_index, truth))

    candidate_matches: list[tuple[float, float, int, int]] = []
    for event_index, event in enumerate(events):
        for truth_index, truth in truth_by_stream_direction.get(
            (event.stream_id, event.direction), ()
        ):
            distance = _event_truth_distance(event, truth)
            if distance is None or distance > event_association_ms:
                continue
            candidate_matches.append(
                (
                    distance,
                    abs(float(event.emitted_at_ms) - float(truth.timestamp_ms)),
                    event_index,
                    truth_index,
                )
            )

    selected_pairs: list[tuple[int, int]] = []
    matched_events: set[int] = set()
    matched_truth: set[int] = set()
    for _distance, _latency_distance, event_index, truth_index in sorted(candidate_matches):
        if event_index in matched_events or truth_index in matched_truth:
            continue
        matched_events.add(event_index)
        matched_truth.add(truth_index)
        selected_pairs.append((event_index, truth_index))
    return selected_pairs, matched_events, matched_truth


def _score_settled_events(
    events: Sequence[SettledEvent],
    *,
    truth_events: Sequence[TruthEvent],
    observable_event_keys: frozenset[tuple[str, str, str, float]] | set[tuple[str, str, str, float]],
    sample_by_id: Mapping[str, RuntimeDecisionSample] | None = None,
    family_by_stream: Mapping[str, str] | None = None,
    boundary_positive_predictions: int | None = None,
    event_association_ms: float = DEFAULT_EVENT_ASSOCIATION_MS,
) -> dict[str, Any]:
    """Score already-settled events with the canonical Passage event matcher.

    Production-runtime replay emits final :class:`SettledEvent` objects directly,
    while the local checkpoint evaluator first settles boundary predictions. Keep
    the truth assignment and failure accounting shared so both paths measure the
    same event semantics.
    """

    sample_by_id = dict(sample_by_id or {})
    family_by_stream = dict(family_by_stream or {})
    observable_event_keys = frozenset(observable_event_keys)

    selected_pairs, matched_events, matched_truth = _match_events_to_truth(
        events,
        truth_events,
        event_association_ms=event_association_ms,
    )
    observable_truth_events = tuple(
        truth for truth in truth_events if truth.key in observable_event_keys
    )
    observable_pairs, _observable_matched_events, _observable_matched_truth = (
        _match_events_to_truth(
            events,
            observable_truth_events,
            event_association_ms=event_association_ms,
        )
    )
    observable_matched_keys = {
        observable_truth_events[truth_index].key
        for _event_index, truth_index in observable_pairs
    }
    latencies_ms = [
        float(events[event_index].emitted_at_ms) - float(truth_events[truth_index].timestamp_ms)
        for event_index, truth_index in selected_pairs
    ]
    observable_latencies_ms = [
        float(events[event_index].emitted_at_ms)
        - float(observable_truth_events[truth_index].timestamp_ms)
        for event_index, truth_index in observable_pairs
    ]
    deadline_recall_ms = (1_000, 2_000, 3_000)

    def deadline_rows(
        latencies: Sequence[float],
        truth_count: int,
    ) -> dict[str, dict[str, float | int]]:
        return {
            str(deadline_ms): {
                "tp": sum(latency <= deadline_ms for latency in latencies),
                "truth_events": int(truth_count),
                "recall": (
                    sum(latency <= deadline_ms for latency in latencies) / truth_count
                    if truth_count
                    else 0.0
                ),
            }
            for deadline_ms in deadline_recall_ms
        }

    true_events = len(selected_pairs)
    false_events = len(events) - true_events
    false_negatives = len(truth_events) - true_events
    unobservable_truth_events = len(truth_events) - len(observable_truth_events)
    unobservable_false_negatives = sum(
        truth.key not in observable_event_keys and truth_index not in matched_truth
        for truth_index, truth in enumerate(truth_events)
    )
    precision = true_events / len(events) if events else 0.0
    recall = true_events / len(truth_events) if truth_events else 0.0
    observable_recall = (
        len(observable_pairs) / len(observable_truth_events)
        if observable_truth_events
        else 0.0
    )
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0

    family_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "fn": 0}
    )
    for sample in sample_by_id.values():
        family_counts[sample.family]  # Retain clean negative families in reports.
    for family in family_by_stream.values():
        family_counts[str(family)]
    for _event_index, truth_index in selected_pairs:
        family_counts[truth_events[truth_index].family]["tp"] += 1
    for truth_index, truth in enumerate(truth_events):
        if truth_index not in matched_truth:
            family_counts[truth.family]["fn"] += 1
    for event_index, event in enumerate(events):
        if event_index in matched_events:
            continue
        family = "unknown"
        for evidence_id in event.evidence_ids:
            sample = sample_by_id.get(evidence_id)
            if sample is not None:
                family = sample.family
                break
        if family == "unknown":
            family = str(family_by_stream.get(event.stream_id, "unknown"))
        family_counts[family]["fp"] += 1

    truth_by_stream: dict[str, list[tuple[int, TruthEvent]]] = defaultdict(list)
    for truth_index, truth in enumerate(truth_events):
        truth_by_stream[truth.world_id].append((truth_index, truth))

    duplicates = 0
    wrong_direction = 0
    for event_index, event in enumerate(events):
        if event_index in matched_events:
            continue
        nearby_matched_same_direction = any(
            truth_index in matched_truth
            and (distance := _event_truth_distance(event, truth)) is not None
            and distance <= event_association_ms
            for truth_index, truth in truth_by_stream.get(event.stream_id, ())
        )
        if nearby_matched_same_direction:
            duplicates += 1
            continue
        for _truth_index, truth in truth_by_stream.get(event.stream_id, ()):
            if event.direction == truth.direction:
                continue
            if min(
                (abs(timestamp_ms - truth.timestamp_ms) for timestamp_ms in event.evidence_timestamps_ms),
                default=float("inf"),
            ) <= event_association_ms:
                wrong_direction += 1
                break

    false_event_preview: list[dict[str, Any]] = []
    false_event_evidence: Counter[str] = Counter()
    missed_truth_preview: list[dict[str, Any]] = []
    for event_index, event in enumerate(events):
        if event_index in matched_events:
            continue
        evidence = [
            {
                "sample_id": sample.sample_id,
                "family": sample.family,
                "camera_role": sample.camera_role,
                "boundary": sample.boundary,
                "evidence_timestamp_ms": sample.evidence_timestamp_ms,
            }
            for evidence_id in event.evidence_ids
            if (sample := sample_by_id.get(evidence_id)) is not None
        ]
        false_event_evidence.update(
            f"{row['camera_role']}:{row['boundary']}" for row in evidence
        )
        false_event_preview.append(
            {
                "kind": "false_event",
                "world_id": event.stream_id,
                "direction": event.direction,
                "emitted_at_ms": event.emitted_at_ms,
                "settlement": event.settlement,
                "evidence_ids": list(event.evidence_ids),
                "evidence": evidence,
            }
        )
    for truth_index, truth in enumerate(truth_events):
        if truth_index in matched_truth:
            continue
        missed_truth_preview.append(
            {
                "kind": "missed_truth_event",
                "world_id": truth.world_id,
                "family": truth.family,
                "direction": truth.direction,
                "crossing_event_ms": truth.timestamp_ms,
                "observable": truth.key in observable_event_keys,
                "covered_in_observable_scoring": truth.key in observable_matched_keys,
            }
        )

    return {
        "truth_events": len(truth_events),
        "observable_truth_events": len(observable_truth_events),
        "unobservable_truth_events": unobservable_truth_events,
        "unobservable_false_negatives": unobservable_false_negatives,
        "boundary_positive_predictions": boundary_positive_predictions,
        "predicted_events": len(events),
        "settlement_counts": dict(Counter(event.settlement for event in events)),
        "duplicates": duplicates,
        "wrong_direction": wrong_direction,
        "confusion": {"tp": true_events, "fp": false_events, "fn": false_negatives},
        "precision": precision,
        "recall": recall,
        "observable_recall": observable_recall,
        "deadline_recall_ms": deadline_rows(latencies_ms, len(truth_events)),
        "observable_deadline_recall_ms": deadline_rows(
            observable_latencies_ms,
            len(observable_truth_events),
        ),
        "f1": f1,
        "latency_ms": {
            "p50": _quantile(latencies_ms, 0.50),
            "p95": _quantile(latencies_ms, 0.95),
            "min": min(latencies_ms) if latencies_ms else None,
            "max": max(latencies_ms) if latencies_ms else None,
            "early_predictions": sum(value < 0.0 for value in latencies_ms),
        },
        "by_family": {family: dict(counts) for family, counts in sorted(family_counts.items())},
        # Evidence contributions, not mutually exclusive event counts: a paired
        # false event contributes to both endpoint groups.
        "false_event_evidence_by_boundary": dict(sorted(false_event_evidence.items())),
        "false_event_preview": false_event_preview[:30],
        "missed_truth_preview": missed_truth_preview[:30],
        "failures": false_event_preview + missed_truth_preview,
        "failure_preview": (false_event_preview + missed_truth_preview)[:30],
    }


def _truth_events(item) -> tuple[TruthEvent, ...]:
    prepared = apply_temporal_phase(item, profile_name=DEFAULT_TEMPORAL_PHASE_PROFILE)
    return tuple(
        TruthEvent(
            world_id=str(item.world.world_id),
            family=str(item.family),
            actor_id=str(event.actor_id),
            direction=str(event.direction),
            timestamp_ms=float(event.timestamp_ms),
        )
        for event in _truth(prepared.world)
    )
