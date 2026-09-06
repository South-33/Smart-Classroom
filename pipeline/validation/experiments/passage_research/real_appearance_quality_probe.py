"""Development-only PersonViT crop-quality probe on archived real recordings.

This module is intentionally separate from candidate replay.  It samples a
bounded number of crops from raw production SFSORT tracklets, caches the
embeddings, and compares fixed gallery-quality views.  Sep-4 is development
data after the frozen V1 candidate failed, so this is architecture diagnosis,
not acceptance evidence.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from smartcampus.person.archive.personvit_encoder import PersonViTEncoder

from .crowded_harness import _AppearancePassageReconciler
from .real_recording_candidate_replay import (
    ReplayUnit,
    SavedCycle,
    Session,
    _VideoReader,
    _clock_mapping,
    _interval,
    _load_sessions,
    _make_units,
    _scaled_detections,
    _window_cycles,
)


@dataclass(frozen=True, slots=True)
class RawObservation:
    unit_id: str
    session_id: str
    session_path: Path
    sample_index: int
    slot: str
    role: str
    raw_track_id: int
    timestamp_ms: float
    bbox: tuple[float, float, float, float]
    frame_size: tuple[int, int]
    confidence: float

    @property
    def center_x(self) -> float:
        x1, _y1, x2, _y2 = self.bbox
        return (x1 + x2) * 0.5 / max(1.0, float(self.frame_size[0]))

    @property
    def foot_y(self) -> float:
        return self.bbox[3] / max(1.0, float(self.frame_size[1]))

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1]) / max(
            1.0, float(self.frame_size[1])
        )

    @property
    def boundary_margin(self) -> float:
        width, height = map(float, self.frame_size)
        x1, y1, x2, y2 = self.bbox
        return min(x1 / width, y1 / height, (width - x2) / width, (height - y2) / height)

    @property
    def unclipped(self) -> bool:
        return self.boundary_margin > 0.01


@dataclass(frozen=True, slots=True)
class Tracklet:
    unit_id: str
    slot: str
    role: str
    raw_track_id: int
    segment_index: int
    observations: tuple[RawObservation, ...]

    @property
    def key(self) -> str:
        return f"{self.unit_id}:{self.slot}:{self.raw_track_id}:{self.segment_index}"

    @property
    def start_ms(self) -> float:
        return self.observations[0].timestamp_ms

    @property
    def end_ms(self) -> float:
        return self.observations[-1].timestamp_ms


def _raw_observations(unit: ReplayUnit, cycles: Sequence[SavedCycle]) -> list[RawObservation]:
    output: list[RawObservation] = []
    seen: set[tuple[str, int, int]] = set()
    for cycle in cycles:
        for slot, role in (("A", "inside"), ("B", "outside")):
            tracks_payload = ((cycle.row.get("tracks") or {}).get(slot) or {})
            frame_size = tuple(int(value) for value in tracks_payload.get("frame_size") or (1920, 1080))
            for track in tracks_payload.get("tracks") or ():
                raw_track_id = int(track["track_id"])
                frame_index = int(track.get("frame_index", cycle.sample_index))
                dedupe = (slot, raw_track_id, frame_index)
                if dedupe in seen:
                    continue
                seen.add(dedupe)
                output.append(
                    RawObservation(
                        unit_id=unit.unit_id,
                        session_id=cycle.session_id,
                        session_path=cycle.session_path,
                        sample_index=int(cycle.sample_index),
                        slot=slot,
                        role=role,
                        raw_track_id=raw_track_id,
                        timestamp_ms=float(track["timestamp_ms"]),
                        bbox=tuple(float(value) for value in track["bbox"]),
                        frame_size=frame_size,
                        confidence=float(track.get("confidence") or 0.0),
                    )
                )
    return output


def _tracklets(
    unit: ReplayUnit,
    cycles: Sequence[SavedCycle],
    *,
    gap_ms: float,
) -> list[Tracklet]:
    grouped: dict[tuple[str, str, int], list[RawObservation]] = defaultdict(list)
    for observation in _raw_observations(unit, cycles):
        grouped[(observation.slot, observation.role, observation.raw_track_id)].append(observation)

    output: list[Tracklet] = []
    for (slot, role, raw_track_id), observations in sorted(grouped.items()):
        observations.sort(key=lambda item: item.timestamp_ms)
        segments: list[list[RawObservation]] = [[]]
        for observation in observations:
            current = segments[-1]
            if current and observation.timestamp_ms - current[-1].timestamp_ms > gap_ms:
                segments.append([])
                current = segments[-1]
            current.append(observation)
        for segment_index, segment in enumerate(segments):
            if not segment:
                continue
            output.append(
                Tracklet(
                    unit_id=unit.unit_id,
                    slot=slot,
                    role=role,
                    raw_track_id=raw_track_id,
                    segment_index=segment_index,
                    observations=tuple(segment),
                )
            )
    return output


def _uniform_indices(count: int, maximum: int) -> list[int]:
    if count <= maximum:
        return list(range(count))
    indices = np.rint(np.linspace(0, count - 1, num=maximum)).astype(np.int64)
    return sorted({0, count - 1, *(int(value) for value in indices)})


def _sample_observations(tracklet: Tracklet, maximum: int) -> list[RawObservation]:
    return [tracklet.observations[index] for index in _uniform_indices(len(tracklet.observations), maximum)]


def _quality_key(observation: RawObservation) -> tuple[float, float, float, float]:
    return (
        1.0 if observation.unclipped else 0.0,
        -abs(observation.height - 0.55),
        observation.confidence,
        observation.boundary_margin,
    )


def _view_indices(observations: Sequence[RawObservation], view: str) -> list[int]:
    if view == "all":
        return list(range(len(observations)))
    if view == "moderate_unclipped":
        return [
            index
            for index, observation in enumerate(observations)
            if 0.25 <= observation.height <= 0.85 and observation.unclipped
        ]
    if view == "top5_quality":
        ranked = sorted(
            range(len(observations)),
            key=lambda index: _quality_key(observations[index]),
            reverse=True,
        )
        return ranked[:5]
    raise ValueError(view)


def _score_view(
    left_embeddings: np.ndarray,
    right_embeddings: np.ndarray,
    left_observations: Sequence[RawObservation],
    right_observations: Sequence[RawObservation],
    *,
    view: str,
) -> float | None:
    left_indices = _view_indices(left_observations, view)
    right_indices = _view_indices(right_observations, view)
    if not left_indices or not right_indices:
        return None
    return _AppearancePassageReconciler._score(
        [left_embeddings[index] for index in left_indices],
        [right_embeddings[index] for index in right_indices],
        top_k=5,
    )


def _distance_to_interval(timestamp_ms: float, interval_ms: tuple[float, float]) -> float:
    if timestamp_ms < interval_ms[0]:
        return interval_ms[0] - timestamp_ms
    if timestamp_ms > interval_ms[1]:
        return timestamp_ms - interval_ms[1]
    return 0.0


def _true_tracklet(
    tracklets: Sequence[Tracklet],
    *,
    slot: str,
    raw_track_id: int,
    endpoint: str,
    truth_interval_ms: tuple[float, float],
) -> Tracklet:
    candidates = [
        item
        for item in tracklets
        if item.slot == slot and item.raw_track_id == raw_track_id
    ]
    if not candidates:
        raise RuntimeError(f"missing true tracklet {slot}:{raw_track_id}")
    if endpoint == "source":
        return min(
            candidates,
            key=lambda item: _distance_to_interval(item.end_ms, truth_interval_ms),
        )
    if endpoint == "arrival":
        return min(
            candidates,
            key=lambda item: _distance_to_interval(item.start_ms, truth_interval_ms),
        )
    raise ValueError(endpoint)


def _negative_pairs(
    unit: ReplayUnit,
    tracklets: Sequence[Tracklet],
    *,
    maximum_transition_ms: float,
) -> list[tuple[Tracklet, Tracklet, str, float]]:
    if not unit.negative_session_ids:
        return []
    output: list[tuple[Tracklet, Tracklet, str, float]] = []
    inside = [item for item in tracklets if item.role == "inside" and len(item.observations) >= 3]
    outside = [item for item in tracklets if item.role == "outside" and len(item.observations) >= 3]
    for outside_track in outside:
        for inside_track in inside:
            entry_delta = inside_track.start_ms - outside_track.end_ms
            if 0.0 <= entry_delta <= maximum_transition_ms:
                output.append((outside_track, inside_track, "entry", entry_delta))
            exit_delta = outside_track.start_ms - inside_track.end_ms
            if 0.0 <= exit_delta <= maximum_transition_ms:
                output.append((inside_track, outside_track, "exit", exit_delta))
    return output


def _quantiles(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"count": 0, "minimum": None, "median": None, "p90": None, "p95": None, "maximum": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(array)),
        "minimum": float(array.min()),
        "median": float(np.quantile(array, 0.5)),
        "p90": float(np.quantile(array, 0.9)),
        "p95": float(np.quantile(array, 0.95)),
        "maximum": float(array.max()),
    }


def evaluate(
    *,
    media_root: Path,
    truth_path: Path,
    replay_plan_path: Path,
    probe_plan_path: Path,
    model_path: Path,
) -> dict[str, Any]:
    truth = json.loads(truth_path.read_text(encoding="utf-8-sig"))
    replay_plan = json.loads(replay_plan_path.read_text(encoding="utf-8-sig"))
    probe_plan = json.loads(probe_plan_path.read_text(encoding="utf-8-sig"))
    sessions = _load_sessions(media_root)
    units = _make_units(truth, sessions)
    unit_by_truth = {
        truth_id: unit
        for unit in units
        for truth_id in unit.positive_truth_ids
    }
    unit_cycles: dict[str, list[SavedCycle]] = {}
    unit_tracklets: dict[str, list[Tracklet]] = {}
    unit_offsets: dict[str, float] = {}
    gap_ms = float(probe_plan["endpoint_probe"]["tracklet_gap_ms"])
    for unit in units:
        group_sessions = [item for item in sessions.values() if item.group_id == unit.group_id]
        cycles = _window_cycles(group_sessions, start=unit.window_start, end=unit.window_end)
        unit_cycles[unit.unit_id] = cycles
        unit_tracklets[unit.unit_id] = _tracklets(unit, cycles, gap_ms=gap_ms)
        unit_offsets[unit.unit_id] = float(_clock_mapping(cycles)["median_offset_seconds"])

    true_specs = list(probe_plan["appearance_probe"]["true_correspondence_tracklets"])
    selected_keys: set[str] = set()
    true_pairs: list[dict[str, Any]] = []
    truth_lookup = {str(item["truth_id"]): item for item in truth["crossings"]}
    for spec in true_specs:
        truth_id = str(spec["truth_id"])
        unit = unit_by_truth[truth_id]
        offset = unit_offsets[unit.unit_id]
        truth_start, truth_end = _interval(str(truth_lookup[truth_id]["time_window_local"]))
        interval_ms = (
            (truth_start.timestamp() - offset) * 1000.0,
            (truth_end.timestamp() - offset) * 1000.0,
        )
        source_slot, source_raw = spec["source"]
        arrival_slot, arrival_raw = spec["arrival"]
        source = _true_tracklet(
            unit_tracklets[unit.unit_id],
            slot=str(source_slot),
            raw_track_id=int(source_raw),
            endpoint="source",
            truth_interval_ms=interval_ms,
        )
        arrival = _true_tracklet(
            unit_tracklets[unit.unit_id],
            slot=str(arrival_slot),
            raw_track_id=int(arrival_raw),
            endpoint="arrival",
            truth_interval_ms=interval_ms,
        )
        selected_keys.update((source.key, arrival.key))
        true_pairs.append(
            {
                "truth_id": truth_id,
                "unit_id": unit.unit_id,
                "source_key": source.key,
                "arrival_key": arrival.key,
                "transition_ms": float(arrival.start_ms - source.end_ms),
            }
        )

    maximum_transition_ms = float(probe_plan["endpoint_probe"]["maximum_transition_ms"])
    negative_pairs: list[tuple[Tracklet, Tracklet, str, float]] = []
    for unit in units:
        for pair in _negative_pairs(
            unit,
            unit_tracklets[unit.unit_id],
            maximum_transition_ms=maximum_transition_ms,
        ):
            negative_pairs.append(pair)
            selected_keys.update((pair[0].key, pair[1].key))

    selected_tracklets = {
        tracklet.key: tracklet
        for tracklets in unit_tracklets.values()
        for tracklet in tracklets
        if tracklet.key in selected_keys
    }
    maximum_samples = int(probe_plan["appearance_probe"]["sampling"]["maximum_samples_per_tracklet"])
    sampled = {
        key: _sample_observations(tracklet, maximum_samples)
        for key, tracklet in selected_tracklets.items()
    }

    encoder = PersonViTEncoder(model_path)
    embeddings_by_key: dict[str, list[np.ndarray | None]] = {
        key: [None] * len(observations) for key, observations in sampled.items()
    }
    requests: dict[tuple[Path, str, int], list[tuple[str, int, RawObservation]]] = defaultdict(list)
    for key, observations in sampled.items():
        for index, observation in enumerate(observations):
            requests[(observation.session_path, observation.slot, observation.sample_index)].append(
                (key, index, observation)
            )

    video = _VideoReader()
    try:
        for (session_path, slot, sample_index), items in sorted(
            requests.items(), key=lambda item: (str(item[0][0]), item[0][1], item[0][2])
        ):
            frame = video.frame(session_path, slot, sample_index)
            detections = _scaled_detections(
                [
                    {"bbox": list(item[2].bbox)}
                    for item in items
                ],
                source_size=items[0][2].frame_size,
                frame_shape=frame.shape,
            )
            embeddings = encoder(frame, detections)
            for (key, index, _observation), embedding in zip(items, embeddings):
                embeddings_by_key[key][index] = np.asarray(embedding, dtype=np.float32)
    finally:
        video.close()

    finalized_embeddings: dict[str, np.ndarray] = {}
    for key, values in embeddings_by_key.items():
        if any(value is None for value in values):
            raise RuntimeError(f"missing sampled embedding for {key}")
        finalized_embeddings[key] = np.asarray(values, dtype=np.float32)

    views = tuple(str(name) for name in probe_plan["appearance_probe"]["quality_views"])
    true_results: list[dict[str, Any]] = []
    for pair in true_pairs:
        source_key = pair["source_key"]
        arrival_key = pair["arrival_key"]
        result = dict(pair)
        result["scores"] = {
            view: _score_view(
                finalized_embeddings[source_key],
                finalized_embeddings[arrival_key],
                sampled[source_key],
                sampled[arrival_key],
                view=view,
            )
            for view in views
        }
        result["sample_counts"] = {
            "source": len(sampled[source_key]),
            "arrival": len(sampled[arrival_key]),
            **{
                f"source_{view}": len(_view_indices(sampled[source_key], view))
                for view in views
            },
            **{
                f"arrival_{view}": len(_view_indices(sampled[arrival_key], view))
                for view in views
            },
        }
        true_results.append(result)

    negative_results: list[dict[str, Any]] = []
    for source, arrival, direction, transition_ms in negative_pairs:
        result = {
            "unit_id": source.unit_id,
            "direction": direction,
            "source_key": source.key,
            "arrival_key": arrival.key,
            "transition_ms": float(transition_ms),
            "scores": {
                view: _score_view(
                    finalized_embeddings[source.key],
                    finalized_embeddings[arrival.key],
                    sampled[source.key],
                    sampled[arrival.key],
                    view=view,
                )
                for view in views
            },
        }
        negative_results.append(result)

    summary: dict[str, Any] = {}
    for view in views:
        true_scores = [
            float(item["scores"][view])
            for item in true_results
            if item["scores"][view] is not None
        ]
        negative_scores = [
            float(item["scores"][view])
            for item in negative_results
            if item["scores"][view] is not None
        ]
        summary[view] = {
            "true": _quantiles(true_scores),
            "negative": _quantiles(negative_scores),
            "at_frozen_v1_threshold_0_50": {
                "true_at_or_above": sum(score >= 0.50 for score in true_scores),
                "true_scored": len(true_scores),
                "negative_at_or_above": sum(score >= 0.50 for score in negative_scores),
                "negative_scored": len(negative_scores),
            },
            "separation": {
                "minimum_true_minus_maximum_negative": (
                    None
                    if not true_scores or not negative_scores
                    else min(true_scores) - max(negative_scores)
                )
            },
        }

    tracklet_manifest = []
    for key, tracklet in sorted(selected_tracklets.items()):
        observations = sampled[key]
        tracklet_manifest.append(
            {
                "key": key,
                "slot": tracklet.slot,
                "role": tracklet.role,
                "raw_track_id": tracklet.raw_track_id,
                "segment_index": tracklet.segment_index,
                "observation_count": len(tracklet.observations),
                "sample_count": len(observations),
                "start_ms": tracklet.start_ms,
                "end_ms": tracklet.end_ms,
                "sample_quality": {
                    "unclipped": sum(item.unclipped for item in observations),
                    "moderate_unclipped": len(_view_indices(observations, "moderate_unclipped")),
                    "height_min": min(item.height for item in observations),
                    "height_max": max(item.height for item in observations),
                },
            }
        )

    return {
        "schema_version": 1,
        "probe_id": str(probe_plan["probe_id"]),
        "purpose": "development-only PersonViT crop-quality and real pair-separation probe",
        "plan_path": str(probe_plan_path),
        "appearance_model": encoder.metadata,
        "runtime": {
            "inference_calls": encoder.inference_calls,
            "inference_images": encoder.inference_images,
            "selected_tracklets": len(selected_tracklets),
        },
        "true_pairs": true_results,
        "negative_pairs": negative_results,
        "summary": summary,
        "tracklets": tracklet_manifest,
        "limits": list(probe_plan["limits"]),
        "replay_geometry_note": replay_plan["geometry"]["note"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--media-root",
        type=Path,
        default=Path("output/experiments/passage_research/sep04_real_pilot_v1_media"),
    )
    parser.add_argument(
        "--truth",
        type=Path,
        default=Path("output/experiments/passage_research/sep04_real_pilot_v1_truth.json"),
    )
    parser.add_argument(
        "--replay-plan",
        type=Path,
        default=Path("output/experiments/passage_research/sep04_real_pilot_v1_plan.json"),
    )
    parser.add_argument(
        "--probe-plan",
        type=Path,
        default=Path("output/experiments/passage_research/sep04_real_dev_v2_probe_plan.json"),
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("output/soma_personvit/personvit_vits16_ain_unified_aug_n.onnx"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/experiments/passage_research/sep04_real_dev_personvit_quality_probe.json"),
    )
    args = parser.parse_args()
    report = evaluate(
        media_root=args.media_root,
        truth_path=args.truth,
        replay_plan_path=args.replay_plan,
        probe_plan_path=args.probe_plan,
        model_path=args.model,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"runtime": report["runtime"], "summary": report["summary"]}, indent=2))


if __name__ == "__main__":
    main()
