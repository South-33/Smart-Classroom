"""Runtime-visible anonymous token data for the time-set pointer experiment.

The sidecar preserves the exact production Passage feature stream. Synthetic
actor labels are retained only after runtime observations exist and are used
only to build offline training and evaluation targets.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.curriculum import CurriculumCounts, build_curriculum
from pipeline.passage.training.runtime_replay import replay_runtime_tape

SOURCE_FPS = [15.0, 20.0, 30.0]
HISTORY_MS = 1500.0
WAIT_MS = 1500.0
PATTERN_SELECTION = {
    "multi_crossing": ("triple_exit_close", "triple_exit_staggered"),
    "local_multiplicity": ("local_double_exit", "local_exit_single_confuser"),
}


@dataclass(slots=True)
class TokenWorld:
    world_id: str
    family: str
    pattern: str
    timestamps_ms: torch.Tensor
    people: torch.Tensor
    people_mask: torch.Tensor
    camera_meta: torch.Tensor
    lifecycle_events: torch.Tensor
    endpoint_edges: tuple[tuple[Any, ...], ...]
    truth_events: tuple[Any, ...]
    observable_event_keys: frozenset[Any]
    token_label_indices: torch.Tensor
    scorer_labels: tuple[Mapping[str, Any], ...]


class TokenCollector:
    """Exact production features plus scorer-only token labels."""

    settle_ms = 0.0

    def __init__(
        self,
        label_index: Mapping[tuple[str, str, int, int], int],
    ) -> None:
        self.features = live.SceneCrossingFeatureStream(
            capture_endpoint_lifecycle=True
        )
        self.label_index = dict(label_index)
        self.frames: list[live.SceneCrossingFrame] = []
        self.token_label_indices: list[torch.Tensor] = []
        self.endpoint_edges: list[tuple[Any, ...]] = []
        self._pending_edges: list[Any] = []
        self._latest_rows: dict[str, tuple[float, torch.Tensor]] = {}
        self._last_label_by_track: dict[tuple[str, str, int], int] = {}

    def _token_row(
        self,
        *,
        slot_id: str,
        camera_role: str,
        timestamp_ms: float,
        frame_index: int,
        person_tracks: Sequence[Any],
        tracker_lifecycle: Mapping[str, Any],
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
        values: list[int] = []
        for track in ranked:
            track_id = int(track.track_id)
            key = (
                str(slot_id),
                str(camera_role),
                track_id,
                int(frame_index),
            )
            if key not in self.label_index:
                raise RuntimeError(
                    f"missing scorer label for active runtime token: {key}"
                )
            label = int(self.label_index[key])
            self._last_label_by_track[
                (str(slot_id), str(camera_role), track_id)
            ] = label
            values.append(label)

        if self.features.retain_lost_tracklets and len(values) < live.MAX_PEOPLE:
            lost: list[tuple[float, int, int]] = []
            for track_id_value in tracker_lifecycle.get("lost_track_ids") or ():
                track_id = int(track_id_value)
                track_key = (str(slot_id), track_id)
                label = self._last_label_by_track.get(
                    (str(slot_id), str(camera_role), track_id)
                )
                history = self.features._track_motion.get(track_key)
                if (
                    not history
                    or track_key not in self.features._track_last_token
                    or label is None
                ):
                    continue
                age_ms = max(
                    0.0,
                    float(timestamp_ms) - float(history[-1].timestamp_ms),
                )
                if age_ms <= self.features.lost_tracklet_max_age_ms + 1e-9:
                    lost.append((age_ms, track_id, int(label)))
            lost.sort(key=lambda row: (row[0], row[1]))
            values.extend(
                label
                for _age, _track_id, label in lost[
                    : live.MAX_PEOPLE - len(values)
                ]
            )

        row = torch.full((live.MAX_PEOPLE,), -1, dtype=torch.long)
        for index, label in enumerate(values):
            row[index] = int(label)
        return row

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
        self._latest_rows[str(camera_role)] = (
            float(timestamp_ms),
            self._token_row(
                slot_id=str(slot_id),
                camera_role=str(camera_role),
                timestamp_ms=float(timestamp_ms),
                frame_index=int(frame_index),
                person_tracks=person_tracks,
                tracker_lifecycle=tracker_lifecycle,
            ),
        )

    def advance(self, timestamp_ms: float) -> None:
        frame = self.features.advance(timestamp_ms)
        if frame is None:
            return
        rows = torch.full(
            (len(live.CAMERA_ROLES), live.MAX_PEOPLE),
            -1,
            dtype=torch.long,
        )
        for role_index, role in enumerate(live.CAMERA_ROLES):
            latest = self.features._latest.get(role)
            sidecar = self._latest_rows.get(role)
            if latest is None or sidecar is None:
                continue
            age_ms = max(
                0.0,
                float(timestamp_ms) - float(latest.timestamp_ms),
            )
            if age_ms > live.MAX_CAMERA_AGE_MS + 1e-9:
                continue
            if abs(float(sidecar[0]) - float(latest.timestamp_ms)) > 1e-6:
                raise AssertionError("token sidecar source timestamp diverged")
            rows[role_index] = sidecar[1]
            expected = int(frame.people_mask[role_index].sum().item())
            actual = int((rows[role_index] >= 0).sum().item())
            if actual != expected:
                raise AssertionError(
                    f"token sidecar count mismatch role={role}: "
                    f"{actual} != {expected}"
                )
        self.frames.append(frame)
        self.token_label_indices.append(rows)
        self.endpoint_edges.append(tuple(self._pending_edges))
        self._pending_edges.clear()

    def snapshot(self) -> dict[str, Any]:
        return {"events": []}


def _token_world_for_item(
    item,
    *,
    prove_feature_parity: bool = False,
) -> TokenWorld:
    build = training.samples_for_world(
        item,
        start_observe_seconds=1.0,
        retain_scorer_labels=True,
    )
    if build.tape is None:
        raise RuntimeError("token census world did not retain runtime tape")
    if len(build.scorer_labels) != len(build.tape.observations):
        raise RuntimeError("scorer labels no longer align with runtime tape")

    label_index: dict[tuple[str, str, int, int], int] = {}
    for index, (observation, label) in enumerate(
        zip(build.tape.observations, build.scorer_labels, strict=True)
    ):
        observation_key = (
            str(observation["slot_id"]),
            str(observation["camera_role"]),
            int(observation["local_track_id"]),
            int(observation["frame_index"]),
            float(observation["timestamp_ms"]),
        )
        label_key = (
            str(label["slot_id"]),
            str(label["camera_role"]),
            int(label["local_track_id"]),
            int(label["frame_index"]),
            float(label["timestamp_ms"]),
        )
        if observation_key != label_key:
            raise RuntimeError("scorer label key diverged from runtime tape")
        key = label_key[:4]
        if key in label_index:
            raise RuntimeError(f"duplicate scorer label key: {key}")
        label_index[key] = int(index)

    collector = TokenCollector(label_index)
    replay_runtime_tape(collector, build.tape, flush_ms=0.0)
    if not collector.frames:
        raise RuntimeError("token census feature clock emitted no frames")
    if prove_feature_parity:
        reference = training._FeatureCollector()
        replay_runtime_tape(reference, build.tape, flush_ms=0.0)
        if len(reference.frames) != len(collector.frames):
            raise AssertionError("token sidecar changed feature frame count")
        for left, right in zip(reference.frames, collector.frames, strict=True):
            if not torch.equal(left.people, right.people):
                raise AssertionError("token sidecar changed production person tensor")
            if not torch.equal(left.people_mask, right.people_mask):
                raise AssertionError("token sidecar changed production person mask")
            if not torch.equal(left.camera_meta, right.camera_meta):
                raise AssertionError(
                    "token sidecar changed production camera metadata"
                )

    return TokenWorld(
        world_id=str(item.world.world_id),
        family=str(item.family),
        pattern=str(getattr(item.world, "pattern", "unknown")),
        timestamps_ms=torch.tensor(
            [float(frame.timestamp_ms) for frame in collector.frames],
            dtype=torch.float64,
        ),
        people=torch.stack([frame.people for frame in collector.frames]),
        people_mask=torch.stack([frame.people_mask for frame in collector.frames]),
        camera_meta=torch.stack([frame.camera_meta for frame in collector.frames]),
        lifecycle_events=torch.stack(
            [
                frame.lifecycle_events
                if frame.lifecycle_events is not None
                else torch.zeros(live.LIFECYCLE_EVENT_DIM)
                for frame in collector.frames
            ]
        ),
        endpoint_edges=tuple(collector.endpoint_edges),
        truth_events=training._truth_events(item),
        observable_event_keys=frozenset(build.observable_event_keys),
        token_label_indices=torch.stack(collector.token_label_indices),
        scorer_labels=tuple(build.scorer_labels),
    )


def _example(world: TokenWorld) -> training.SceneCrossingExample:
    labels, supervision = training._supervision_for(
        world.timestamps_ms,
        world.camera_meta,
        world.truth_events,
        policy=training.DEFAULT_SUPERVISION_POLICY,
    )
    return training.SceneCrossingExample(
        world_id=world.world_id,
        family=world.family,
        timestamps_ms=world.timestamps_ms,
        people=world.people,
        people_mask=world.people_mask,
        camera_meta=world.camera_meta,
        lifecycle_events=world.lifecycle_events,
        endpoint_edges=world.endpoint_edges,
        event_labels=labels,
        event_supervision_mask=supervision,
        truth_events=world.truth_events,
        observable_event_keys=world.observable_event_keys,
    )


def _counts(values: Mapping[str, int]) -> CurriculumCounts:
    return CurriculumCounts(
        ordinary=0,
        crowded=0,
        mirrored_crowded=0,
        reverse_edge_negative=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
        multi_crossing=int(values["multi_crossing"]),
        continuous_stream=int(values["continuous_stream"]),
        local_multiplicity=int(values["local_multiplicity"]),
        handoff_robustness=int(values["handoff_robustness"]),
        dense_crowd=int(values["dense_crowd"]),
        tangential_edge_transfer=int(values["tangential_edge_transfer"]),
    )


def _selected_items(
    *,
    seed: int,
    counts: Mapping[str, int],
    split: str = "burst-residual-owned-count-time-pointer",
) -> tuple[tuple[Any, ...], dict[str, int]]:
    items = build_curriculum(
        split=str(split),
        counts=_counts(counts),
        base_seed=int(seed),
    )
    selected = []
    pattern_counts = Counter()
    for item in items:
        family = str(item.family)
        pattern = str(getattr(item.world, "pattern", "unknown"))
        patterns = PATTERN_SELECTION.get(family)
        if patterns is not None and pattern not in patterns:
            continue
        pattern_counts[(family, pattern)] += 1
        selected.append(
            training._apply_source_fps_domain_randomization(
                item,
                SOURCE_FPS,
            )
        )
    return tuple(selected), {
        f"{family}:{pattern}": int(count)
        for (family, pattern), count in sorted(pattern_counts.items())
    }


def _decoded_exit_peaks(
    example: training.SceneCrossingExample,
    logits: torch.Tensor,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> list[dict[str, Any]]:
    probabilities = torch.sigmoid(logits.detach().cpu()).tolist()
    decoders = tuple(
        live.SceneCrossingDecoder(
            thresholds[lane],
            peak_prominence=peak_prominence,
        )
        for lane in range(len(thresholds))
    )
    peaks: list[dict[str, Any]] = []
    for timestamp_ms, scores in zip(
        example.timestamps_ms.tolist(),
        probabilities,
        strict=True,
    ):
        for lane_index, decoder in enumerate(decoders):
            lane_scores = tuple(float(row[lane_index]) for row in scores)
            for decoded in decoder.observe_probabilities(timestamp_ms, lane_scores):
                if decoded.direction != "exit":
                    continue
                peaks.append(
                    {
                        "lane": int(lane_index),
                        "evidence_ms": float(decoded.evidence_timestamp_ms),
                        "decision_ms": float(decoded.decision_timestamp_ms),
                    }
                )
    return sorted(
        peaks,
        key=lambda row: (
            float(row["decision_ms"]),
            float(row["evidence_ms"]),
            int(row["lane"]),
        ),
    )


def _bursts(peaks: Sequence[Mapping[str, Any]]) -> list[dict[str, float]]:
    bursts: list[dict[str, float]] = []
    index = 0
    previous_right = -float("inf")
    while index < len(peaks):
        anchor = peaks[index]
        decision_ms = float(anchor["decision_ms"])
        evidence_ms = float(anchor["evidence_ms"])
        deadline_ms = decision_ms + float(WAIT_MS)
        while (
            index < len(peaks)
            and float(peaks[index]["decision_ms"]) <= deadline_ms + 1e-9
        ):
            index += 1
        left_ms = max(
            previous_right,
            evidence_ms - float(HISTORY_MS),
        )
        right_ms = evidence_ms + float(WAIT_MS)
        bursts.append(
            {
                "readout_ms": deadline_ms,
                "left_ms": left_ms,
                "right_ms": right_ms,
            }
        )
        previous_right = right_ms
    return bursts


def _sources(label: Mapping[str, Any]) -> tuple[str, ...]:
    values = label.get("actor_ids")
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        return tuple(sorted({str(value) for value in values if value is not None}))
    actor = label.get("actor_id")
    return () if actor is None else (str(actor),)


