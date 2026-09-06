"""Causal PersonViT gallery probe for the Sep-4 development recordings.

The earlier ``real_appearance_quality_probe`` intentionally established that
the archived model can separate the manually corresponding people when future
frames are allowed.  This module fixes the causal contract: source history may
be retained, but arrival appearance is limited to the frozen 400 ms decision
hold.  It also writes a compact embedding cache so subsequent V2 architecture
experiments do not need to rerun PersonViT.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from smartcampus.person.archive.personvit_encoder import PersonViTEncoder

from .crowded_harness import _AppearancePassageReconciler
from .real_appearance_quality_probe import (
    RawObservation,
    Tracklet,
    _distance_to_interval,
    _negative_pairs,
    _quantiles,
    _tracklets,
)
from .real_recording_candidate_replay import (
    _VideoReader,
    _clock_mapping,
    _interval,
    _load_sessions,
    _make_units,
    _scaled_detections,
    _window_cycles,
)


def _sample_indices(
    observations: Sequence[RawObservation],
    *,
    uniform_samples: int,
    dense_endpoint_window_ms: float,
    maximum_total: int,
) -> list[int]:
    count = len(observations)
    if count <= maximum_total:
        return list(range(count))
    uniform = np.rint(np.linspace(0, count - 1, num=min(uniform_samples, count))).astype(np.int64)
    first_ms = observations[0].timestamp_ms
    last_ms = observations[-1].timestamp_ms
    dense = [
        index
        for index, observation in enumerate(observations)
        if observation.timestamp_ms - first_ms <= dense_endpoint_window_ms
        or last_ms - observation.timestamp_ms <= dense_endpoint_window_ms
    ]
    selected = sorted({0, count - 1, *(int(value) for value in uniform), *dense})
    if len(selected) <= maximum_total:
        return selected
    # Preserve both endpoint windows first, then fill the remaining budget with
    # evenly spaced items from the interior.  This thinning rule is data-blind.
    endpoint = sorted({0, count - 1, *dense})
    if len(endpoint) >= maximum_total:
        keep = np.rint(np.linspace(0, len(endpoint) - 1, num=maximum_total)).astype(np.int64)
        return sorted({endpoint[int(value)] for value in keep})
    remaining = maximum_total - len(endpoint)
    interior = [index for index in selected if index not in set(endpoint)]
    if len(interior) <= remaining:
        return selected
    keep = np.rint(np.linspace(0, len(interior) - 1, num=remaining)).astype(np.int64)
    return sorted({*endpoint, *(interior[int(value)] for value in keep)})


def _side_top_margin(observation: RawObservation) -> float:
    width, height = map(float, observation.frame_size)
    x1, y1, x2, _y2 = observation.bbox
    return min(x1 / width, y1 / height, (width - x2) / width)


def _quality_key(observation: RawObservation) -> tuple[float, float, float, float]:
    return (
        1.0 if _side_top_margin(observation) > 0.01 else 0.0,
        -abs(observation.height - 0.55),
        observation.confidence,
        _side_top_margin(observation),
    )


def _gallery_indices(
    observations: Sequence[RawObservation],
    *,
    cutoff_ms: float,
    view: str,
) -> list[int]:
    eligible = [
        index
        for index, observation in enumerate(observations)
        if observation.timestamp_ms <= cutoff_ms + 1e-6
    ]
    if not eligible:
        return []
    if view == "recent5":
        return eligible[-5:]
    if view == "all_past":
        return eligible
    if view == "top5_quality":
        return sorted(
            eligible,
            key=lambda index: _quality_key(observations[index]),
            reverse=True,
        )[:5]
    raise ValueError(view)


def _score(
    left_embeddings: np.ndarray,
    right_embeddings: np.ndarray,
    left_observations: Sequence[RawObservation],
    right_observations: Sequence[RawObservation],
    *,
    left_cutoff_ms: float,
    right_cutoff_ms: float,
    view: str,
) -> tuple[float | None, int, int]:
    left_indices = _gallery_indices(left_observations, cutoff_ms=left_cutoff_ms, view=view)
    right_indices = _gallery_indices(right_observations, cutoff_ms=right_cutoff_ms, view=view)
    if not left_indices or not right_indices:
        return None, len(left_indices), len(right_indices)
    score = _AppearancePassageReconciler._score(
        [left_embeddings[index] for index in left_indices],
        [right_embeddings[index] for index in right_indices],
        top_k=5,
    )
    return score, len(left_indices), len(right_indices)


def _find_true_tracklet(
    tracklets: Sequence[Tracklet],
    *,
    slot: str,
    raw_track_id: int,
    endpoint: str,
    truth_interval_ms: tuple[float, float],
) -> Tracklet:
    candidates = [
        item for item in tracklets if item.slot == slot and item.raw_track_id == raw_track_id
    ]
    if not candidates:
        raise RuntimeError(f"missing true tracklet {slot}:{raw_track_id}")
    if endpoint == "source":
        return min(candidates, key=lambda item: _distance_to_interval(item.end_ms, truth_interval_ms))
    return min(candidates, key=lambda item: _distance_to_interval(item.start_ms, truth_interval_ms))


def evaluate(
    *,
    media_root: Path,
    truth_path: Path,
    plan_path: Path,
    model_path: Path,
    cache_path: Path,
) -> dict[str, Any]:
    truth = json.loads(truth_path.read_text(encoding="utf-8-sig"))
    plan = json.loads(plan_path.read_text(encoding="utf-8-sig"))
    sessions = _load_sessions(media_root)
    units = _make_units(truth, sessions)
    unit_by_truth = {
        truth_id: unit for unit in units for truth_id in unit.positive_truth_ids
    }
    truth_lookup = {str(item["truth_id"]): item for item in truth["crossings"]}

    tracklet_gap_ms = float(plan["tracklet_gap_ms"])
    unit_tracklets: dict[str, list[Tracklet]] = {}
    unit_offsets: dict[str, float] = {}
    for unit in units:
        group_sessions = [item for item in sessions.values() if item.group_id == unit.group_id]
        cycles = _window_cycles(group_sessions, start=unit.window_start, end=unit.window_end)
        unit_tracklets[unit.unit_id] = _tracklets(unit, cycles, gap_ms=tracklet_gap_ms)
        unit_offsets[unit.unit_id] = float(_clock_mapping(cycles)["median_offset_seconds"])

    true_pairs: list[dict[str, Any]] = []
    selected_keys: set[str] = set()
    for spec in plan["true_correspondence_tracklets"]:
        truth_id = str(spec["truth_id"])
        unit = unit_by_truth[truth_id]
        offset = unit_offsets[unit.unit_id]
        truth_start, truth_end = _interval(str(truth_lookup[truth_id]["time_window_local"]))
        truth_interval_ms = (
            (truth_start.timestamp() - offset) * 1000.0,
            (truth_end.timestamp() - offset) * 1000.0,
        )
        source_slot, source_raw = spec["source"]
        arrival_slot, arrival_raw = spec["arrival"]
        source = _find_true_tracklet(
            unit_tracklets[unit.unit_id],
            slot=str(source_slot),
            raw_track_id=int(source_raw),
            endpoint="source",
            truth_interval_ms=truth_interval_ms,
        )
        arrival = _find_true_tracklet(
            unit_tracklets[unit.unit_id],
            slot=str(arrival_slot),
            raw_track_id=int(arrival_raw),
            endpoint="arrival",
            truth_interval_ms=truth_interval_ms,
        )
        selected_keys.update((source.key, arrival.key))
        true_pairs.append(
            {
                "truth_id": truth_id,
                "unit_id": unit.unit_id,
                "source": source,
                "arrival": arrival,
                "transition_ms": float(arrival.start_ms - source.end_ms),
            }
        )

    negative_pairs: list[tuple[Tracklet, Tracklet, str, float]] = []
    maximum_transition_ms = float(plan["maximum_transition_ms"])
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
    sampling = plan["sampling"]
    sampled: dict[str, list[RawObservation]] = {}
    for key, tracklet in selected_tracklets.items():
        indices = _sample_indices(
            tracklet.observations,
            uniform_samples=int(sampling["uniform_samples"]),
            dense_endpoint_window_ms=float(sampling["dense_endpoint_window_ms"]),
            maximum_total=int(sampling["maximum_total_samples_per_tracklet"]),
        )
        sampled[key] = [tracklet.observations[index] for index in indices]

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
                [{"bbox": list(item[2].bbox)} for item in items],
                source_size=items[0][2].frame_size,
                frame_shape=frame.shape,
            )
            embeddings = encoder(frame, detections)
            for (key, index, _observation), embedding in zip(items, embeddings):
                embeddings_by_key[key][index] = np.asarray(embedding, dtype=np.float32)
    finally:
        video.close()

    finalized: dict[str, np.ndarray] = {}
    for key, values in embeddings_by_key.items():
        if any(value is None for value in values):
            raise RuntimeError(f"missing sampled embedding for {key}")
        finalized[key] = np.asarray(values, dtype=np.float32)

    # Persist a flat cache for fast downstream architecture experiments.
    flat_embeddings: list[np.ndarray] = []
    flat_keys: list[str] = []
    flat_timestamps: list[float] = []
    flat_heights: list[float] = []
    flat_confidences: list[float] = []
    flat_margins: list[float] = []
    for key in sorted(sampled):
        for observation, embedding in zip(sampled[key], finalized[key]):
            flat_embeddings.append(embedding)
            flat_keys.append(key)
            flat_timestamps.append(observation.timestamp_ms)
            flat_heights.append(observation.height)
            flat_confidences.append(observation.confidence)
            flat_margins.append(_side_top_margin(observation))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        embeddings=np.asarray(flat_embeddings, dtype=np.float32),
        tracklet_keys=np.asarray(flat_keys, dtype=np.str_),
        timestamps_ms=np.asarray(flat_timestamps, dtype=np.float64),
        heights=np.asarray(flat_heights, dtype=np.float32),
        confidences=np.asarray(flat_confidences, dtype=np.float32),
        side_top_margins=np.asarray(flat_margins, dtype=np.float32),
    )

    hold_ms = float(plan["arrival_decision_hold_ms"])
    views = tuple(str(name) for name in plan["causal_gallery_views"])
    true_results: list[dict[str, Any]] = []
    for pair in true_pairs:
        source: Tracklet = pair["source"]
        arrival: Tracklet = pair["arrival"]
        result: dict[str, Any] = {
            "truth_id": pair["truth_id"],
            "unit_id": pair["unit_id"],
            "source_key": source.key,
            "arrival_key": arrival.key,
            "transition_ms": pair["transition_ms"],
            "scores": {},
            "gallery_counts": {},
        }
        for view in views:
            score, source_count, arrival_count = _score(
                finalized[source.key],
                finalized[arrival.key],
                sampled[source.key],
                sampled[arrival.key],
                left_cutoff_ms=source.end_ms,
                right_cutoff_ms=arrival.start_ms + hold_ms,
                view=view,
            )
            result["scores"][view] = score
            result["gallery_counts"][view] = {
                "source": source_count,
                "arrival": arrival_count,
            }
        true_results.append(result)

    negative_results: list[dict[str, Any]] = []
    for source, arrival, direction, transition_ms in negative_pairs:
        result: dict[str, Any] = {
            "unit_id": source.unit_id,
            "direction": direction,
            "source_key": source.key,
            "arrival_key": arrival.key,
            "transition_ms": float(transition_ms),
            "scores": {},
        }
        for view in views:
            score, _source_count, _arrival_count = _score(
                finalized[source.key],
                finalized[arrival.key],
                sampled[source.key],
                sampled[arrival.key],
                left_cutoff_ms=source.end_ms,
                right_cutoff_ms=arrival.start_ms + hold_ms,
                view=view,
            )
            result["scores"][view] = score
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
            "at_v1_threshold_0_50": {
                "true_at_or_above": sum(score >= 0.50 for score in true_scores),
                "true_scored": len(true_scores),
                "negative_at_or_above": sum(score >= 0.50 for score in negative_scores),
                "negative_scored": len(negative_scores),
            },
            "minimum_true_minus_maximum_negative": (
                None if not true_scores or not negative_scores else min(true_scores) - max(negative_scores)
            ),
        }

    return {
        "schema_version": 1,
        "probe_id": str(plan["probe_id"]),
        "purpose": "causal real PersonViT gallery diagnosis after V1 failure",
        "plan_path": str(plan_path),
        "cache_path": str(cache_path),
        "appearance_model": encoder.metadata,
        "runtime": {
            "selected_tracklets": len(selected_tracklets),
            "sampled_embeddings": len(flat_embeddings),
            "inference_calls": encoder.inference_calls,
            "inference_images": encoder.inference_images,
        },
        "true_pairs": true_results,
        "negative_pairs": negative_results,
        "summary": summary,
        "limits": list(plan["limits"]),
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
        "--plan",
        type=Path,
        default=Path("output/experiments/passage_research/sep04_real_dev_v2_causal_appearance_plan.json"),
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("output/soma_personvit/personvit_vits16_ain_unified_aug_n.onnx"),
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("output/experiments/passage_research/sep04_real_dev_causal_personvit_cache.npz"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/experiments/passage_research/sep04_real_dev_causal_personvit_probe.json"),
    )
    args = parser.parse_args()
    report = evaluate(
        media_root=args.media_root,
        truth_path=args.truth,
        plan_path=args.plan,
        model_path=args.model,
        cache_path=args.cache,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"runtime": report["runtime"], "summary": report["summary"]}, indent=2))


if __name__ == "__main__":
    main()
