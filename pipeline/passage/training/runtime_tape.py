"""Causal, identity-free Passage observations and offline event settlement.

Passage uses one boundary between perception and Passage. Synthetic replay and
saved production metadata both enter here after tracking/pose association. The
types in this module intentionally cannot carry names, face fields, embeddings,
or synthetic actor truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict
from typing import Any, Iterable, Literal, Mapping, Sequence

import torch

from pipeline.recording.sidecars import camera_evidence_unavailable
from pipeline.passage.track_sequence import TrackSequenceBuffer, TrackSequenceObservation
from pipeline.passage.settlement import (
    BoundaryPrediction,
    DecisionBoundary,
    Direction,
    SettledEvent,
    predicted_direction,
    settle_boundary_predictions,
)

__all__ = [
    "BoundaryKind",
    "BoundaryPrediction",
    "CameraSample",
    "DecisionBoundary",
    "Direction",
    "LifecycleWindow",
    "RUNTIME_OBSERVATION_KEYS",
    "RuntimeTape",
    "SettledEvent",
    "TrackBoundary",
    "lifecycle_windows",
    "predicted_direction",
    "recorded_runtime_tape",
    "settle_boundary_predictions",
]


RUNTIME_OBSERVATION_KEYS = frozenset(
    {
        "slot_id",
        "camera_role",
        "local_track_id",
        "timestamp_ms",
        "frame_index",
        "bbox",
        "frame_size",
        "detection_confidence",
        "association",
        "pose_keypoints",
    }
)

BoundaryKind = Literal["retired", "censored"]


@dataclass(frozen=True, slots=True)
class TrackBoundary:
    slot_id: str
    camera_role: str
    local_track_id: int
    kind: BoundaryKind
    timestamp_ms: float
    frame_index: int


@dataclass(frozen=True, slots=True)
class CameraSample:
    """One processed camera tick, including ticks with zero tracked people."""

    slot_id: str
    camera_role: str
    timestamp_ms: float
    frame_index: int
    # Paired recorder rows share a batch, not a camera frame counter.
    batch_index: int | None = None
    reset_membership: bool = False


@dataclass(frozen=True, slots=True)
class RuntimeTape:
    observations: tuple[dict[str, Any], ...]
    boundaries: tuple[TrackBoundary, ...] = ()
    # Tracks already visible when a recording starts have an unknown birth.
    # They can contribute history but must not masquerade as observed arrivals.
    censored_births: frozenset[tuple[str, int]] = frozenset()
    # Processed ticks let synchronized context distinguish an empty camera from
    # a missing camera without inventing person observations.
    camera_samples: tuple[CameraSample, ...] = ()
    crosses_engine_restart: bool = False




@dataclass(frozen=True, slots=True)
class LifecycleWindow:
    """One causal model decision built only from runtime-visible track state."""

    slot_id: str
    camera_role: str
    local_track_id: int
    boundary: DecisionBoundary
    evidence_timestamp_ms: float
    decision_timestamp_ms: float
    evidence_frame_index: int
    decision_frame_index: int
    window_start_ms: float
    features: torch.Tensor

    @property
    def evidence_id(self) -> str:
        return (
            f"{self.slot_id}:{self.local_track_id}:{self.boundary}:"
            f"{self.decision_frame_index}:{self.decision_timestamp_ms:.6f}"
        )


def _sequence_observation(row: Mapping[str, Any]) -> TrackSequenceObservation:
    pose_value = row.get("pose_keypoints")
    pose = None
    if isinstance(pose_value, Sequence) and not isinstance(pose_value, (str, bytes)):
        pose = tuple(
            (float(point[0]), float(point[1]), float(point[2]))
            for point in pose_value
            if isinstance(point, Sequence)
            and not isinstance(point, (str, bytes))
            and len(point) >= 3
        )
    association = row.get("association")
    association = association if isinstance(association, Mapping) else {}
    return TrackSequenceObservation(
        camera_role=str(row["camera_role"]),  # type: ignore[arg-type]
        timestamp_ms=float(row["timestamp_ms"]),
        bbox=tuple(int(value) for value in row["bbox"]),  # type: ignore[arg-type]
        frame_size=tuple(int(value) for value in row["frame_size"]),  # type: ignore[arg-type]
        detection_confidence=float(row["detection_confidence"]),
        pose_keypoints=pose,
        association_stage=(
            None if association.get("stage") is None else str(association.get("stage"))
        ),
        association_cost=(
            None if association.get("cost") is None else float(association["cost"])
        ),
        association_margin=(
            None if association.get("margin") is None else float(association["margin"])
        ),
        association_reciprocal=(
            None
            if association.get("reciprocal") is None
            else bool(association["reciprocal"])
        ),
    )


def _window_tensor(
    rows: Sequence[Mapping[str, Any]],
    *,
    sample_hz: float,
    history_seconds: float,
    min_sequence_steps: int,
) -> tuple[torch.Tensor, float] | None:
    if not rows:
        return None
    history = TrackSequenceBuffer(
        sample_hz=sample_hz,
        max_history_seconds=history_seconds,
    )
    for row in rows[:-1]:
        history.observe(_sequence_observation(row))
    history.observe(_sequence_observation(rows[-1]), force=True)
    if len(history) < min_sequence_steps:
        return None
    oldest = history.oldest_timestamp_ms
    if oldest is None:
        raise RuntimeError("sampled lifecycle history unexpectedly has no timestamp")
    return history.tensor(), float(oldest)


def lifecycle_windows(
    tape: RuntimeTape,
    *,
    sample_hz: float,
    history_seconds: float,
    start_observe_seconds: float,
    min_sequence_steps: int,
) -> tuple[tuple[LifecycleWindow, ...], dict[str, int]]:
    """Build start/retirement decisions without scorer truth.

    Recorded clip boundaries are censored, so they intentionally do not create
    end decisions. Synthetic replay can emit end decisions only after production
    TrackTrack has actually retired the local track.
    """

    grouped: dict[tuple[str, int], list[Mapping[str, Any]]] = defaultdict(list)
    for observation in tape.observations:
        if frozenset(observation) != RUNTIME_OBSERVATION_KEYS:
            raise RuntimeError("unexpected Passage runtime observation keys")
        grouped[(str(observation["slot_id"]), int(observation["local_track_id"]))].append(observation)

    boundaries: dict[tuple[str, int], TrackBoundary] = {}
    for boundary in tape.boundaries:
        key = (boundary.slot_id, boundary.local_track_id)
        previous = boundaries.get(key)
        if previous is not None and previous != boundary:
            raise RuntimeError(f"multiple terminal boundaries for Passage track {key!r}")
        boundaries[key] = boundary

    output: list[LifecycleWindow] = []
    counters = {
        "tracks": len(grouped),
        "insufficient_start": 0,
        "censored_start": 0,
        "insufficient_end": 0,
        "censored_end": 0,
        "missing_terminal_boundary": 0,
        "tracks_without_windows": 0,
    }
    for (slot_id, local_track_id), raw_rows in sorted(grouped.items()):
        output_before_track = len(output)
        rows = sorted(raw_rows, key=lambda row: float(row["timestamp_ms"]))
        first = rows[0]
        last = rows[-1]
        camera_role = str(first["camera_role"])
        if any(str(row["camera_role"]) != camera_role for row in rows):
            raise RuntimeError("one local Passage track changed camera role")

        terminal = boundaries.get((slot_id, local_track_id))
        track_key = (slot_id, local_track_id)
        if track_key in tape.censored_births:
            counters["censored_start"] += 1
        else:
            start_cutoff_ms = float(first["timestamp_ms"]) + start_observe_seconds * 1_000.0
            decision_rows = [
                row for row in rows
                if float(row["timestamp_ms"]) >= start_cutoff_ms - 1e-9
            ]
            if not decision_rows:
                counters["insufficient_start"] += 1
            else:
                decision_row = decision_rows[0]
                decision_timestamp_ms = float(decision_row["timestamp_ms"])
                if terminal is not None and terminal.timestamp_ms < decision_timestamp_ms - 1e-9:
                    counters["insufficient_start"] += 1
                else:
                    start_rows = [
                        row for row in rows
                        if float(row["timestamp_ms"]) <= decision_timestamp_ms + 1e-9
                    ]
                    start_tensor = _window_tensor(
                        start_rows,
                        sample_hz=sample_hz,
                        history_seconds=history_seconds,
                        min_sequence_steps=min_sequence_steps,
                    )
                    if start_tensor is None:
                        counters["insufficient_start"] += 1
                    else:
                        features, window_start_ms = start_tensor
                        output.append(
                            LifecycleWindow(
                                slot_id=slot_id,
                                camera_role=camera_role,
                                local_track_id=local_track_id,
                                boundary="start",
                                evidence_timestamp_ms=float(first["timestamp_ms"]),
                                decision_timestamp_ms=decision_timestamp_ms,
                                evidence_frame_index=int(first["frame_index"]),
                                decision_frame_index=int(decision_row["frame_index"]),
                                window_start_ms=window_start_ms,
                                features=features,
                            )
                        )

        if terminal is None:
            counters["missing_terminal_boundary"] += 1
        elif terminal.kind == "censored":
            counters["censored_end"] += 1
        else:
            end_tensor = _window_tensor(
                rows,
                sample_hz=sample_hz,
                history_seconds=history_seconds,
                min_sequence_steps=min_sequence_steps,
            )
            if end_tensor is None:
                counters["insufficient_end"] += 1
            else:
                features, window_start_ms = end_tensor
                output.append(
                    LifecycleWindow(
                        slot_id=slot_id,
                        camera_role=camera_role,
                        local_track_id=local_track_id,
                        boundary="end",
                        evidence_timestamp_ms=float(last["timestamp_ms"]),
                        decision_timestamp_ms=float(terminal.timestamp_ms),
                        evidence_frame_index=int(last["frame_index"]),
                        decision_frame_index=int(terminal.frame_index),
                        window_start_ms=window_start_ms,
                        features=features,
                    )
                )
        if len(output) == output_before_track:
            counters["tracks_without_windows"] += 1

    output.sort(
        key=lambda item: (
            item.decision_timestamp_ms,
            item.slot_id,
            item.local_track_id,
            item.boundary,
        )
    )
    return tuple(output), counters


def _clean_association(value: object) -> dict[str, Any]:
    raw = value if isinstance(value, Mapping) else {}
    cost = raw.get("cost")
    margin = raw.get("margin")
    reciprocal = raw.get("reciprocal")
    return {
        "stage": raw.get("stage"),
        "cost": None if cost is None else float(cost),
        "margin": None if margin is None else float(margin),
        "reciprocal": None if reciprocal is None else bool(reciprocal),
    }


def _clean_pose(value: object) -> list[list[float]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return [[0.0, 0.0, 0.0] for _ in range(17)]
    output: list[list[float]] = []
    for point in value[:17]:
        if not isinstance(point, Sequence) or isinstance(point, (str, bytes)) or len(point) < 3:
            output.append([0.0, 0.0, 0.0])
            continue
        output.append([float(point[0]), float(point[1]), float(point[2])])
    while len(output) < 17:
        output.append([0.0, 0.0, 0.0])
    return output


def _recorded_tracker_live_ids(value: object) -> frozenset[int] | None:
    if not isinstance(value, Mapping):
        return None
    output: set[int] = set()
    for key in ("active_track_ids", "lost_track_ids"):
        raw = value.get(key)
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
            return None
        for track_id in raw:
            if not isinstance(track_id, int):
                return None
            output.add(int(track_id))
    return frozenset(output)


def recorded_runtime_tape(
    samples: Iterable[Mapping[str, Any]],
    *,
    camera_roles: Mapping[str, str],
) -> RuntimeTape:
    """Strip a recording sidecar down to the active Passage observation schema.

    New recordings may carry anonymous production TrackTrack membership snapshots.
    A local track is retired only after a later snapshot from the same engine run
    confirms that the ID is absent from both active and lost state. The decision
    timestamp is therefore the first recorded post-retirement confirmation, not
    an invented exact tracker tick. Older recordings without lifecycle snapshots,
    clip ends, blackouts and engine-run changes remain censored.
    """

    observations: list[dict[str, Any]] = []
    camera_samples: list[CameraSample] = []
    last_seen: dict[tuple[str, int], tuple[str, float, int]] = {}
    censored_births: set[tuple[str, int]] = set()
    slots_with_sample: set[str] = set()
    previous_tracker_state: dict[str, frozenset[int]] = {}
    retired_boundaries: dict[tuple[str, int], TrackBoundary] = {}
    censored_boundaries: dict[tuple[str, int], TrackBoundary] = {}
    track_run_ids: dict[tuple[str, int], str] = {}
    lifecycle_censored_births: set[tuple[str, int]] = set()
    slot_last_sample: dict[str, tuple[float, int]] = {}
    frame_sources: dict[tuple[str, str, int], float | None] = {}
    slot_run_ids: dict[str, str] = {}
    crosses_engine_restart = False

    def censor_open_tracks(slot: str, at_ms: float, frame: int, *, run_id: str | None = None) -> None:
        for key, (role, _, _) in last_seen.items():
            if key[0] != slot or key in retired_boundaries or key in censored_boundaries:
                continue
            if run_id is not None and track_run_ids.get(key) != run_id:
                continue
            censored_boundaries[key] = TrackBoundary(
                slot_id=slot, camera_role=role, local_track_id=key[1], kind="censored",
                timestamp_ms=at_ms, frame_index=frame,
            )

    for ordinal, sample in enumerate(samples):
        root = sample.get("tracks")
        root = root if isinstance(root, Mapping) else {}
        monotonic_ns = sample.get("recorded_at_monotonic_ns")
        sample_ms = (
            float(monotonic_ns) / 1_000_000.0
            if isinstance(monotonic_ns, int)
            else None
        )
        sample_index = int(sample.get("sample_index", ordinal))

        for slot_id, camera_role in camera_roles.items():
            slot_id = str(slot_id)
            if slot_id not in sample and slot_id not in root:
                continue  # A one-camera subframe cannot advance the other clock.
            if camera_evidence_unavailable(sample, slot_id):
                # Unknown is not an empty tracker snapshot. Resume from a
                # fresh membership baseline, independent of the other camera.
                previous_tracker_state.pop(slot_id, None)
                slots_with_sample.discard(slot_id)
                prior = slot_last_sample.pop(slot_id, None)
                if prior is not None:
                    censor_open_tracks(slot_id, *prior)
                continue
            stream = root.get(slot_id)
            stream = stream if isinstance(stream, Mapping) else {}
            camera_root = sample.get(slot_id)
            camera_root = camera_root if isinstance(camera_root, Mapping) else {}
            stream_frame_index = int(
                stream.get("frame_index", camera_root.get("frame_index", sample_index))
            )
            captured_at_ns = camera_root.get("captured_at_ns")
            stream_sample_ms = (
                float(captured_at_ns) / 1_000_000.0
                if isinstance(captured_at_ns, int)
                else sample_ms
            )
            run_id_value = camera_root.get("engine_run_id")
            run_id = str(run_id_value).strip() if run_id_value not in (None, "") else ""
            frame_key = (slot_id, run_id, stream_frame_index)
            if frame_key in frame_sources:
                if frame_sources[frame_key] != stream_sample_ms:
                    raise ValueError("Conflicting source clocks for one recorded camera frame")
                continue
            frame_sources[frame_key] = stream_sample_ms
            if stream_sample_ms is not None:
                slot_last_sample[slot_id] = (float(stream_sample_ms), stream_frame_index)

            if run_id:
                prior_run_id = slot_run_ids.get(slot_id, run_id)
                if prior_run_id != run_id:
                    crosses_engine_restart = True
                    slots_with_sample.discard(slot_id)
                    previous_tracker_state.pop(slot_id, None)
                    if stream_sample_ms is not None:
                        censor_open_tracks(slot_id, stream_sample_ms, stream_frame_index, run_id=prior_run_id)
                slot_run_ids[slot_id] = run_id

            live_ids = _recorded_tracker_live_ids(camera_root.get("tracker_lifecycle"))
            previous = previous_tracker_state.get(slot_id)
            reset = slot_id not in slots_with_sample
            if run_id and live_ids is not None:
                if previous is None:
                    lifecycle_censored_births.update(
                        (slot_id, int(track_id)) for track_id in live_ids
                    )
                else:
                    for retired_track_id in sorted(previous - live_ids):
                        key = (slot_id, int(retired_track_id))
                        if (
                            key not in last_seen
                            or track_run_ids.get(key) != run_id
                            or key in retired_boundaries
                            or stream_sample_ms is None
                        ):
                            continue
                        retired_boundaries[key] = TrackBoundary(
                            slot_id=slot_id,
                            camera_role=str(camera_role),
                            local_track_id=int(retired_track_id),
                            kind="retired",
                            timestamp_ms=float(stream_sample_ms),
                            frame_index=stream_frame_index,
                        )
                previous_tracker_state[slot_id] = live_ids

            frame_size = stream.get("frame_size")
            if not isinstance(frame_size, Sequence) or len(frame_size) != 2:
                continue
            if stream_sample_ms is not None:
                camera_samples.append(
                    CameraSample(
                        slot_id=slot_id,
                        camera_role=str(camera_role),
                        timestamp_ms=float(stream_sample_ms),
                        frame_index=stream_frame_index,
                        # Dense main and subframes can share a sample_index.
                        batch_index=ordinal if len(camera_roles) > 1 else None,
                        reset_membership=reset,
                    )
                )
            first_stream_sample = slot_id not in slots_with_sample
            slots_with_sample.add(slot_id)
            tracks = stream.get("tracks")
            if not isinstance(tracks, Sequence):
                continue
            for track in tracks:
                if not isinstance(track, Mapping):
                    continue
                track_id = track.get("track_id")
                bbox = track.get("bbox")
                confidence = track.get("confidence")
                if not isinstance(track_id, int):
                    continue
                if not isinstance(bbox, Sequence) or len(bbox) != 4:
                    continue
                if not isinstance(confidence, (int, float)):
                    continue
                timestamp = track.get("timestamp_ms")
                timestamp_ms = (
                    float(timestamp)
                    if isinstance(timestamp, (int, float))
                    else stream_sample_ms
                )
                if timestamp_ms is None:
                    continue
                frame_index = int(track.get("frame_index", stream_frame_index))
                observation = {
                    "slot_id": slot_id,
                    "camera_role": str(camera_role),
                    "local_track_id": int(track_id),
                    "timestamp_ms": float(timestamp_ms),
                    "frame_index": frame_index,
                    "bbox": [int(round(float(value))) for value in bbox],
                    "frame_size": [int(frame_size[0]), int(frame_size[1])],
                    "detection_confidence": float(confidence),
                    "association": _clean_association(track.get("track_association")),
                    "pose_keypoints": _clean_pose(track.get("pose_keypoints")),
                }
                if frozenset(observation) != RUNTIME_OBSERVATION_KEYS:
                    raise RuntimeError("recorded Passage observation schema changed unexpectedly")
                key = (slot_id, int(track_id))
                if run_id:
                    owner_run_id = track_run_ids.get(key)
                    if owner_run_id is not None and owner_run_id != run_id:
                        raise RuntimeError(
                            "recording reused one local Passage track ID across engine runs; "
                            "split the recording at the engine restart"
                        )
                    track_run_ids[key] = run_id
                observations.append(observation)
                # Reappearance of the same tracker ID does not erase a
                # previously witnessed birth. A later real retirement wins.
                censored_boundaries.pop(key, None)
                if key not in last_seen and (first_stream_sample or key in lifecycle_censored_births):
                    censored_births.add(key)
                last_seen[key] = (
                    str(camera_role),
                    float(timestamp_ms),
                    frame_index,
                )

    boundaries: list[TrackBoundary] = []
    for (slot_id, track_id), (camera_role, timestamp_ms, frame_index) in sorted(last_seen.items()):
        key = (slot_id, track_id)
        retired = retired_boundaries.get(key)
        if retired is not None:
            boundaries.append(retired)
            continue
        censored = censored_boundaries.get(key)
        if censored is not None:
            boundaries.append(censored)
            continue
        terminal_ms, terminal_frame_index = slot_last_sample.get(
            slot_id, (float(timestamp_ms), frame_index)
        )
        boundaries.append(
            TrackBoundary(
                slot_id=slot_id,
                camera_role=camera_role,
                local_track_id=track_id,
                kind="censored",
                timestamp_ms=float(terminal_ms),
                frame_index=int(terminal_frame_index),
            )
        )
    observations.sort(
        key=lambda row: (
            float(row["timestamp_ms"]),
            str(row["slot_id"]),
            int(row["local_track_id"]),
        )
    )
    boundaries.sort(
        key=lambda boundary: (
            boundary.timestamp_ms,
            boundary.slot_id,
            boundary.local_track_id,
        )
    )
    camera_samples.sort(
        key=lambda sample: (sample.timestamp_ms, sample.slot_id, sample.frame_index)
    )
    return RuntimeTape(
        tuple(observations),
        tuple(boundaries),
        frozenset(censored_births),
        tuple(camera_samples),
        crosses_engine_restart=crosses_engine_restart,
    )


def recorded_30fps_runtime_tape(
    rows: Iterable[Mapping[str, Any]],
    *,
    camera_roles: Mapping[str, str],
    frame_sizes: Mapping[str, Sequence[int]],
) -> RuntimeTape:
    """Build a RuntimeTape from a recorder tracks_30fps.jsonl(.gz) sidecar."""
    samples = _dense_samples(rows, camera_roles=camera_roles, frame_sizes=frame_sizes)
    return recorded_runtime_tape(samples, camera_roles=camera_roles)


def _dense_samples(
    rows: Iterable[Mapping[str, Any]],
    *,
    camera_roles: Mapping[str, str],
    frame_sizes: Mapping[str, Sequence[int]],
) -> Iterable[dict[str, Any]]:
    """Adapt one subframe at a time without retaining a second full trace."""
    for ordinal, row in enumerate(rows):
        row_ns = row.get("captured_at_ns")
        if not isinstance(row_ns, int) or row_ns <= 0:
            at_s = row.get("at_seconds")
            row_ns = int(round(float(at_s) * 1_000_000_000.0)) if at_s is not None else None
        sample_out: dict[str, Any] = {
            "sample_index": int(row.get("sample_index", ordinal)),
            "tracks": {},
        }
        if row_ns is not None:
            sample_out["recorded_at_monotonic_ns"] = row_ns
        for slot_id in camera_roles:
            slot_key = str(slot_id)
            cam = row.get(slot_key)
            if not isinstance(cam, Mapping):
                continue
            fsize = frame_sizes.get(slot_key)
            if fsize is None or len(fsize) != 2:
                continue
            cam_ns = cam.get("captured_at_ns")
            # The canonical reader already whitelists observations and
            # consumes lifecycle/availability from the camera metadata.
            if not isinstance(cam_ns, int) or cam_ns <= 0:
                cam = {**cam, "captured_at_ns": row_ns}
            sample_out[slot_key] = cam
            sample_out["tracks"][slot_key] = {
                "frame_index": int(cam.get("frame_index", ordinal)),
                "frame_size": fsize,
                "tracks": cam.get("tracks") or (),
            }
        yield sample_out


