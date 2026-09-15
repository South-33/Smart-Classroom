"""Replay the shared anonymous body-continuity boundary on spent real evidence.

This is a development diagnostic, not a passage candidate and not a promotion
gate.  It drives the frozen V32 sparse PersonViT scheduler from saved tracker
rows, reads already-built PersonViT embeddings only for observations selected
by that scheduler, and publishes those vectors into ``ContinuityOwner``.  The
report contains only the owner's bounded relation summaries, never raw body
embeddings or a same-person threshold decision.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from statistics import median
import sys
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
PIPELINE_SRC = ROOT / "pipeline" / "src"
if str(PIPELINE_SRC) not in sys.path:
    sys.path.insert(0, str(PIPELINE_SRC))

from smartcampus.continuity import ContinuityOwner
from smartcampus.passage.logic import HandoffZone
from smartcampus.passage.production_profile import PRODUCTION_PASSAGE_PROFILE_SHA256
from smartcampus.passage.v30_runtime import V30PassageRuntime, V30Track

from .real_recording_v8_replay import _embedding_key, _load_embedding_cache
from .spent_real_passage_suite import ReviewedCase, ReviewedSource, discover_reviewed_cases
from .spent_trace_passage_replay import (
    _load_jsonl,
    _sha256,
    archival_truth_for_session,
    continuity_streams_from_trace_row,
    score_interval_events,
)


OCCURRENCE_TOLERANCE_SECONDS = 1.5


@dataclass(frozen=True, slots=True)
class BodyReviewedSource:
    truth_path: Path
    media_root: Path
    embedding_cache_path: Path


def parse_source(value: str) -> BodyReviewedSource:
    try:
        truth, media, cache = value.split("::", maxsplit=2)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "source must be TRUTH_JSON::MEDIA_ROOT::PERSONVIT_CACHE"
        ) from exc
    source = BodyReviewedSource(Path(truth), Path(media), Path(cache))
    if not source.truth_path.is_file():
        raise argparse.ArgumentTypeError(f"truth file does not exist: {source.truth_path}")
    if not source.media_root.is_dir():
        raise argparse.ArgumentTypeError(f"media root does not exist: {source.media_root}")
    if not source.embedding_cache_path.is_file():
        raise argparse.ArgumentTypeError(
            f"PersonViT cache does not exist: {source.embedding_cache_path}"
        )
    return source


def _zones_from_config(config_path: Path) -> dict[str, HandoffZone]:
    payload = json.loads(config_path.read_text(encoding="utf-8-sig"))
    zones = ((payload.get("passage") or {}).get("handoff_zones") or {})
    if set(zones) != {"inside", "outside"}:
        raise ValueError("config must define inside/outside passage handoff_zones")
    return {role: HandoffZone(*[float(value) for value in zones[role]]) for role in zones}


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))


def _relation_summary(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    similarities = [
        float(relation["similarity"])
        for sample in samples
        for relation in sample.get("relations") or ()
    ]
    ticks_with_relations = sum(bool(sample.get("relations")) for sample in samples)
    return {
        "ticks": len(samples),
        "ticks_with_relations": ticks_with_relations,
        "relation_count": len(similarities),
        "similarity_min": min(similarities) if similarities else None,
        "similarity_median": median(similarities) if similarities else None,
        "similarity_p95": _percentile(similarities, 95.0),
        "similarity_max": max(similarities) if similarities else None,
    }


def _event_relation_windows(
    samples: Sequence[Mapping[str, Any]],
    reviewed_window: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for event in reviewed_window.get("events") or ():
        start = float(event["start_seconds"]) - OCCURRENCE_TOLERANCE_SECONDS
        end = float(event["end_seconds"]) + OCCURRENCE_TOLERANCE_SECONDS
        window_samples = [
            sample for sample in samples if start <= float(sample["review_seconds"]) <= end
        ]
        best: dict[str, Any] | None = None
        for sample in window_samples:
            for relation in sample.get("relations") or ():
                candidate = {
                    "review_seconds": float(sample["review_seconds"]),
                    **dict(relation),
                }
                if best is None or float(candidate["similarity"]) > float(best["similarity"]):
                    best = candidate
        rows.append(
            {
                "event_id": event.get("event_id"),
                "direction": event.get("direction"),
                "reviewed_interval_seconds": [
                    float(event["start_seconds"]),
                    float(event["end_seconds"]),
                ],
                "occurrence_tolerance_seconds": OCCURRENCE_TOLERANCE_SECONDS,
                "relation_window": _relation_summary(window_samples),
                "maximum_similarity_relation": best,
            }
        )
    return rows


def replay_case(
    case: ReviewedCase,
    *,
    embedding_cache: Mapping[str, np.ndarray],
    zones: Mapping[str, HandoffZone],
    include_relation_samples: bool = False,
) -> dict[str, Any]:
    continuity = ContinuityOwner(run_id=f"spent-body:{case.session_id}")
    v32 = V30PassageRuntime(
        zones=dict(zones),
        shadow_only=True,
        run_id=f"spent-body-v32:{case.session_id}",
    )
    target_fps = float(case.manifest.get("target_fps") or 15.0)
    if target_fps <= 0.0:
        raise ValueError(f"invalid target_fps for {case.session_id}")

    relation_samples: list[dict[str, Any]] = []
    cache_hits = 0
    missing_selected_cache_key_count = 0
    missing_selected_cache_keys: list[str] = []
    selected_embeddings = 0
    v32_events: list[dict[str, Any]] = []

    for order, row in enumerate(_load_jsonl(case.trace_path)):
        sample_index = int(row.get("sample_index", order))
        decision_ms, streams = continuity_streams_from_trace_row(row)
        update = continuity.observe(streams)

        # Causal boundary: relations for this decision tick come only from body
        # work completed on earlier ticks.  Same-tick selected embeddings are
        # published below and therefore first appear on the next tick.
        relation_samples.append(
            {
                "sample_index": sample_index,
                "review_seconds": sample_index / target_fps,
                "decision_timestamp_ms": decision_ms,
                "relations": [asdict(relation) for relation in update.body_relations],
            }
        )

        candidates: list[tuple[tuple[float, float, str, int], str, Any, Any, Mapping[str, Any]]] = []
        rows_by_slot: dict[str, Mapping[str, Any]] = {}
        for stream in streams:
            payload = ((row.get("tracks") or {}).get(stream.slot_id) or {})
            rows_by_slot[stream.slot_id] = payload
            track_payloads = list(payload.get("tracks") or ())
            by_raw = {int(item["track_id"]): item for item in track_payloads}
            for track in stream.tracks:
                source = by_raw.get(int(track.track_id))
                if source is None:
                    continue
                timestamp_ms = float(source.get("timestamp_ms", stream.timestamp_ms))
                decision = v32.embedding_schedule_decision(
                    stream.slot_id,
                    int(track.track_id),
                    timestamp_ms,
                    camera_role=stream.camera_role,
                    bbox=track.bbox,
                    frame_size=stream.frame_size,
                )
                if decision is None:
                    continue
                candidates.append(
                    (
                        (*decision.priority, stream.slot_id, int(track.track_id)),
                        stream.slot_id,
                        track,
                        decision,
                        source,
                    )
                )
        candidates.sort(key=lambda item: item[0])
        selected = candidates[: v32.max_embed_batch]
        v32.record_embedding_batch(
            [decision for _priority, _slot, _track, decision, _source in selected],
            eligible_count=len(candidates),
        )

        selected_vectors: dict[tuple[str, int], np.ndarray] = {}
        for _priority, slot_id, track, _decision, source in selected:
            raw_track_id = int(track.track_id)
            slot_payload = rows_by_slot.get(slot_id) or {}
            timestamp_ms = float(
                source.get("timestamp_ms", slot_payload.get("timestamp_ms", 0.0))
            )
            key = _embedding_key(
                case.session_id,
                sample_index,
                slot_id,
                raw_track_id,
                timestamp_ms,
            )
            vector = embedding_cache.get(key)
            if vector is None:
                missing_selected_cache_key_count += 1
                if len(missing_selected_cache_keys) < 20:
                    missing_selected_cache_keys.append(key)
                continue
            cache_hits += 1
            selected_embeddings += 1
            selected_vectors[(slot_id, raw_track_id)] = vector
            continuity_id = continuity.continuity_id_for_raw(slot_id, raw_track_id)
            if continuity_id is None:
                raise RuntimeError(
                    f"selected body work has no active continuity token: {slot_id}/{raw_track_id}"
                )
            if not continuity.record_body_embedding(
                continuity_id,
                timestamp_ms=timestamp_ms,
                embedding=vector,
            ):
                raise RuntimeError(
                    f"selected body work could not bind to continuity token: {slot_id}/{raw_track_id}"
                )

        v32_tracks: list[V30Track] = []
        active_keys: set[tuple[str, int]] = set()
        for stream in streams:
            payload = rows_by_slot[stream.slot_id]
            by_raw = {int(item["track_id"]): item for item in payload.get("tracks") or ()}
            for track in stream.tracks:
                raw_track_id = int(track.track_id)
                source = by_raw.get(raw_track_id)
                if source is None:
                    continue
                timestamp_ms = float(source.get("timestamp_ms", stream.timestamp_ms))
                v32_tracks.append(
                    V30Track(
                        slot_id=stream.slot_id,
                        camera_role=stream.camera_role,
                        raw_track_id=raw_track_id,
                        timestamp_ms=timestamp_ms,
                        frame_index=int(source.get("frame_index", stream.frame_index)),
                        bbox=track.bbox,
                        frame_size=stream.frame_size,
                        embedding=selected_vectors.get((stream.slot_id, raw_track_id)),
                    )
                )
                active_keys.add((stream.slot_id, raw_track_id))
        observed_slots = {stream.slot_id for stream in streams}
        emitted = v32.observe_cycle(
            v32_tracks,
            timestamp_ms=decision_ms,
            observed_slots=observed_slots,
        )
        for event in emitted:
            if event.status != "confirmed":
                continue
            payload = event.payload()
            payload["decision_timestamp_ms"] = float(decision_ms)
            v32_events.append(payload)
        v32.retain_identity_links(
            active_keys,
            timestamp_ms=decision_ms,
            observed_slots=observed_slots,
        )

    reviewed = archival_truth_for_session(case.truth, manifest=case.manifest)
    v32_score = score_interval_events(
        v32_events,
        reviewed,
        tolerance_ms=OCCURRENCE_TOLERANCE_SECONDS * 1_000.0,
    )
    result = {
        "session_id": case.session_id,
        "window_id": case.window_id,
        "truth_events": len(reviewed.get("events") or ()),
        "trace_rows": len(relation_samples),
        "selected_embeddings": selected_embeddings,
        "embedding_cache_hits": cache_hits,
        "missing_selected_cache_key_count": missing_selected_cache_key_count,
        "cache_complete_for_selected_schedule": missing_selected_cache_key_count == 0,
        "missing_selected_cache_keys_sample": missing_selected_cache_keys,
        "v32_sparse_schedule": v32.embedding_schedule_snapshot(),
        "v32_confirmed_events": v32_events,
        "v32_score": v32_score,
        "all_relations": _relation_summary(relation_samples),
        "truth_event_relation_windows": _event_relation_windows(relation_samples, reviewed),
    }
    if include_relation_samples:
        result["relation_samples"] = relation_samples
    return result


def run_suite(
    *,
    sources: Sequence[BodyReviewedSource],
    model_path: Path,
    config_path: Path,
) -> dict[str, Any]:
    zones = _zones_from_config(config_path)
    cases: list[tuple[ReviewedCase, BodyReviewedSource]] = []
    for source in sources:
        reviewed_source = ReviewedSource(source.truth_path, source.media_root)
        cases.extend((case, source) for case in discover_reviewed_cases(reviewed_source))
    if not cases:
        raise ValueError("no spent reviewed cases found")

    cache_by_path: dict[Path, tuple[dict[str, np.ndarray], dict[str, Any]]] = {}
    rows: list[dict[str, Any]] = []
    for case, source in cases:
        cache_entry = cache_by_path.get(source.embedding_cache_path)
        if cache_entry is None:
            cache_entry = _load_embedding_cache(source.embedding_cache_path, model_path=model_path)
            cache_by_path[source.embedding_cache_path] = cache_entry
        embedding_cache, cache_metadata = cache_entry
        row = replay_case(case, embedding_cache=embedding_cache, zones=zones)
        row.update(
            {
                "truth_path": str(case.truth_path),
                "truth_sha256": _sha256(case.truth_path),
                "manifest_sha256": _sha256(case.manifest_path),
                "trace_sha256": _sha256(case.trace_path),
                "embedding_cache": cache_metadata,
            }
        )
        rows.append(row)

    truth_events = sum(int(row["truth_events"]) for row in rows)
    event_windows = [
        event
        for row in rows
        for event in row.get("truth_event_relation_windows") or ()
    ]
    events_with_relation = sum(
        int((event.get("relation_window") or {}).get("relation_count") or 0) > 0
        for event in event_windows
    )
    v32_expected = sum(int(row["v32_score"]["expected_events"]) for row in rows)
    v32_matched = sum(int(row["v32_score"]["matched_events"]) for row in rows)
    v32_false = sum(len(row["v32_score"]["false_events"]) for row in rows)
    v32_precision = v32_matched / max(1, v32_matched + v32_false)
    v32_recall = v32_matched / max(1, v32_expected)
    negative_rows = [row for row in rows if int(row["truth_events"]) == 0]

    return {
        "schema_version": 1,
        "mode": "spent_real_shared_body_relation_sparse_replay",
        "qualification_eligible": False,
        "personvit_model_path": str(model_path),
        "personvit_model_sha256": _sha256(model_path),
        "production_passage_profile_sha256": PRODUCTION_PASSAGE_PROFILE_SHA256,
        "config_path": str(config_path),
        "config_sha256": _sha256(config_path),
        "occurrence_tolerance_seconds": OCCURRENCE_TOLERANCE_SECONDS,
        "aggregate": {
            "cases": len(rows),
            "truth_events": truth_events,
            "truth_events_with_relation_evidence": events_with_relation,
            "truth_event_relation_coverage": events_with_relation / max(1, truth_events),
            "cases_with_complete_selected_cache": sum(
                bool(row["cache_complete_for_selected_schedule"]) for row in rows
            ),
            "selected_embedding_cache_misses": sum(
                int(row["missing_selected_cache_key_count"]) for row in rows
            ),
            "v32_expected_events": v32_expected,
            "v32_matched_events": v32_matched,
            "v32_false_events": v32_false,
            "v32_precision": v32_precision,
            "v32_recall": v32_recall,
            "v32_f1": 2.0 * v32_precision * v32_recall / max(
                1e-12, v32_precision + v32_recall
            ),
            "v32_negative_cases": len(negative_rows),
            "v32_negative_cases_with_zero_events": sum(
                not row["v32_score"]["false_events"] for row in negative_rows
            ),
        },
        "cases": rows,
        "limitations": [
            "All sessions are already-spent development evidence.",
            "Saved tracker rows may predate the current production tracker build.",
            "PersonViT vectors come from frozen spent caches, not a new video pass.",
            "The cache is used only when the frozen V32 sparse scheduler selects an observation.",
            "Similarity is soft anonymous evidence; this replay defines no same-person threshold.",
            "Prospective candidate-blind real evidence and installed-Jetson timing remain required for promotion.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=parse_source, action="append", required=True)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("output/soma_personvit/personvit_vits16_ain_unified_aug_n.onnx"),
    )
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_suite(sources=args.source, model_path=args.model, config_path=args.config)
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
