"""Replay saved controlled-capture tracks through the production V30 runtime.

This adapter deliberately owns no passage thresholds.  It feeds archived
camera-local SFSORT observations and precomputed PersonViT embeddings into the
same :class:`V30PassageRuntime` used by the live engine.  The only scheduling
logic reproduced here is the live engine's bounded PersonViT selection policy.

The saved controlled capture is at >=15 FPS rather than the live 30 FPS camera
cadence.  That sampling limitation is reported by the acceptance evaluator; it
is not hidden by falling back to an older research detector.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from smartcampus.passage.logic import HandoffZone, recording_doorway_relevant
from smartcampus.passage.v30_profile import V30_CANDIDATE_ID, V30_MODEL_SHA256, V30_PROFILE
from smartcampus.passage.v30_runtime import V30PassageRuntime, V30Track

from .real_recording_candidate_replay import (
    ReplayUnit,
    Session,
    _clock_mapping,
    _event_payload,
    _window_cycles,
)
from .real_recording_v8_replay import _embedding_key


def production_v30_runtime_config(config_path: Path) -> dict[str, Any]:
    """Load an explicit historical V30 replay config.

    This research adapter deliberately does not use ``load_production_config``.
    Current production rejects the retired V30/V32 fields, while historical
    replay still needs to read the geometry that was active when that evidence
    was produced.
    """

    payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
    passage = payload.get("passage") if isinstance(payload, Mapping) else None
    passage = passage if isinstance(passage, Mapping) else {}
    if passage.get("enabled") is not True:
        raise RuntimeError("production passage is disabled")
    # Historical V30 configs predate the modern Passage ``mode`` field. Any
    # mode-bearing config is therefore a current runtime/qualification config,
    # not a valid source of retired V30 geometry. Fail on that distinction
    # before inspecting legacy-only fields such as handoff_zones.
    if str(passage.get("mode") or "").strip():
        raise RuntimeError(
            "current Passage runtime config is not an explicit historical V30 replay config"
        )
    raw_zones = passage.get("handoff_zones")
    raw_zones = raw_zones if isinstance(raw_zones, Mapping) else {}
    zones = {
        role: HandoffZone(*values)
        for role, values in raw_zones.items()
        if isinstance(values, (list, tuple))
    }
    if set(zones) != {"inside", "outside"}:
        raise RuntimeError(
            "historical V30 replay config requires inside and outside handoff zones"
        )
    return {
        "zones": zones,
        "shadow_only": bool(passage.get("shadow_only", False)),
        "candidate_id": V30_CANDIDATE_ID,
        "model_sha256": V30_MODEL_SHA256,
    }


def validate_v30_candidate_binding(candidate: Mapping[str, Any]) -> None:
    """Fail closed if the frozen acceptance candidate is not production V30."""

    candidate_id = str(candidate.get("candidate_id") or "")
    if candidate_id != V30_CANDIDATE_ID:
        raise RuntimeError(
            f"controlled acceptance candidate {candidate_id!r} is not production V30 "
            f"{V30_CANDIDATE_ID!r}"
        )
    model_sha = str(
        ((candidate.get("local_appearance") or {}).get("model_sha256") or "")
    ).strip().lower()
    if model_sha and model_sha != V30_MODEL_SHA256:
        raise RuntimeError("controlled acceptance candidate PersonViT SHA is not production V30")


def _accepted_identity(track: Mapping[str, Any]) -> str | None:
    if not bool(track.get("is_known")):
        return None
    if str(track.get("decision_status") or "").strip().casefold() != "accepted":
        return None
    label = str(track.get("decision_label") or "").strip()
    if not label or label.casefold().startswith("unknown"):
        return None
    return label


def _doorway_relevant(
    role: str,
    track: Mapping[str, Any],
    frame_size: tuple[int, int],
) -> bool:
    # Current recordings save this exact production-derived flag.  The fallback
    # keeps synthetic/unit fixtures and older metadata readable while using the
    # same production helper and inputs.
    saved = track.get("doorway_recording_relevant")
    if isinstance(saved, bool):
        return saved
    bbox = tuple(int(round(float(value))) for value in track["bbox"])
    return recording_doorway_relevant(
        role,
        bbox,  # type: ignore[arg-type]
        frame_size,
        has_pose=bool(track.get("pose_keypoints")),
    )


def _selected_embedding_keys(
    runtime: V30PassageRuntime,
    cycle: Any,
) -> tuple[list[tuple[str, Mapping[str, Any], str]], int]:
    """Mirror ``EdgeEngine._service_passage`` PersonViT scheduling exactly.

    Keep this helper deliberately thin.  The runtime owns the endpoint-demand
    scheduling policy, including the hot latch and cold refresh interval.  The
    replay should only reproduce the engine's cross-camera batch ordering and
    cap, otherwise a research replay can silently exercise a different
    PersonViT gallery history than production.
    """

    candidates: list[
        tuple[tuple[float, float, str, int], str, Mapping[str, Any], str, Any]
    ] = []
    for slot, role in (("A", "inside"), ("B", "outside")):
        payload = ((cycle.row.get("tracks") or {}).get(slot) or {})
        if not bool(payload.get("matched")):
            continue
        source_size = payload.get("frame_size") or [1920, 1080]
        frame_size = (int(source_size[0]), int(source_size[1]))
        for track in payload.get("tracks") or []:
            raw_track_id = int(track["track_id"])
            timestamp_ms = float(track["timestamp_ms"])
            bbox = tuple(int(round(float(value))) for value in track["bbox"])
            decision = runtime.embedding_schedule_decision(
                slot,
                raw_track_id,
                timestamp_ms,
                camera_role=role,
                bbox=bbox,  # type: ignore[arg-type]
                frame_size=frame_size,
            )
            if decision is None:
                continue
            key = _embedding_key(
                cycle.session_id,
                cycle.sample_index,
                slot,
                raw_track_id,
                timestamp_ms,
            )
            candidates.append(
                (
                    (*decision.priority, slot, raw_track_id),
                    slot,
                    track,
                    key,
                    decision,
                )
            )
    candidates.sort(key=lambda item: item[0])
    selected_candidates = candidates[: runtime.max_embed_batch]
    runtime.record_embedding_batch(
        [decision for _priority, _slot, _track, _key, decision in selected_candidates],
        eligible_count=len(candidates),
    )
    selected = [
        (slot, track, key)
        for _priority, slot, track, key, _decision in selected_candidates
    ]
    return selected, len(candidates)


def replay_unit_v30(
    unit: ReplayUnit,
    *,
    group_sessions: Sequence[Session],
    replay_plan: Mapping[str, Any],
    runtime_config: Mapping[str, Any],
    embedding_cache: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Replay one exhaustive controlled unit through production V30 semantics."""

    runtime = V30PassageRuntime(
        zones=dict(runtime_config["zones"]),
        shadow_only=bool(runtime_config["shadow_only"]),
        run_id=f"controlled-v30-{unit.unit_id}",
        research_profile=V30_PROFILE,
        research_candidate_id=V30_CANDIDATE_ID,
    )
    if runtime.candidate_id != str(runtime_config["candidate_id"]):
        raise RuntimeError("production V30 runtime candidate identity changed during replay")
    return _replay_unit_with_runtime(
        unit,
        group_sessions=group_sessions,
        replay_plan=replay_plan,
        runtime=runtime,
        embedding_cache=embedding_cache,
        replay_implementation="production_v30_runtime_saved_track_observations",
    )


def _replay_unit_with_runtime(
    unit: ReplayUnit,
    *,
    group_sessions: Sequence[Session],
    replay_plan: Mapping[str, Any],
    runtime: V30PassageRuntime,
    embedding_cache: Mapping[str, np.ndarray],
    replay_implementation: str,
    embedding_selector: Any = _selected_embedding_keys,
) -> dict[str, Any]:
    """Replay saved tracks through an already-constructed V30-family runtime.

    Production acceptance enters through :func:`replay_unit_v30`, which always
    constructs the frozen production runtime first.  Research probes can reuse
    this lower-level ingestion loop with an explicit research runtime and, when
    reconstructing historical behavior, a historical embedding selector.  This
    keeps track ingestion, clock checks, and event serialization identical
    instead of letting one-off diagnostics grow their own subtly different
    replay stack.
    """

    cycles = _window_cycles(
        group_sessions,
        start=unit.window_start,
        end=unit.window_end,
    )
    mapping = _clock_mapping(cycles)
    maximum_span = float(
        replay_plan["replay_scoring"]["maximum_allowed_clock_offset_span_ms"]
    )
    if mapping["span_ms"] > maximum_span:
        raise RuntimeError(
            f"clock mapping span {mapping['span_ms']:.3f} ms exceeds frozen "
            f"{maximum_span:.3f} ms gate"
        )

    cache_hits = 0
    due_total = 0
    selected_total = 0
    saturated_cycles = 0
    maximum_due_in_cycle = 0
    maximum_selected_in_cycle = 0

    for cycle in cycles:
        selected, due_count = embedding_selector(runtime, cycle)
        due_total += due_count
        selected_total += len(selected)
        maximum_due_in_cycle = max(maximum_due_in_cycle, due_count)
        maximum_selected_in_cycle = max(maximum_selected_in_cycle, len(selected))
        if due_count > runtime.max_embed_batch:
            saturated_cycles += 1

        selected_embeddings: dict[tuple[str, int], np.ndarray] = {}
        for slot, track, key in selected:
            embedding = embedding_cache.get(key)
            if embedding is None:
                raise KeyError(f"missing cached PersonViT embedding {key}")
            selected_embeddings[(slot, int(track["track_id"]))] = embedding
            cache_hits += 1

        observed_slots: set[str] = set()
        tracks: list[V30Track] = []
        for slot, role in (("A", "inside"), ("B", "outside")):
            payload = ((cycle.row.get("tracks") or {}).get(slot) or {})
            if not bool(payload.get("matched")):
                continue
            observed_slots.add(slot)
            source_size = payload.get("frame_size") or [1920, 1080]
            frame_size = (int(source_size[0]), int(source_size[1]))
            for track in payload.get("tracks") or []:
                raw_track_id = int(track["track_id"])
                bbox = tuple(int(round(float(value))) for value in track["bbox"])
                identity_label = _accepted_identity(track)
                tracks.append(
                    V30Track(
                        slot_id=slot,
                        camera_role=role,  # type: ignore[arg-type]
                        raw_track_id=raw_track_id,
                        timestamp_ms=float(track["timestamp_ms"]),
                        frame_index=int(track.get("frame_index") or 0),
                        bbox=bbox,  # type: ignore[arg-type]
                        frame_size=frame_size,
                        embedding=selected_embeddings.get((slot, raw_track_id)),
                        identity_label=identity_label,
                        identity_confident=identity_label is not None,
                    )
                )

        runtime.observe_cycle(
            tracks,
            timestamp_ms=float(cycle.cycle_monotonic_ms),
            observed_slots=observed_slots,
        )

    offset = float(mapping["median_offset_seconds"])
    confirmed = [event for event in runtime.reconciler.events if event.status == "confirmed"]
    return {
        "unit": {
            "unit_id": unit.unit_id,
            "group_id": unit.group_id,
            "window_start": unit.window_start.isoformat(),
            "window_end": unit.window_end.isoformat(),
            "positive_truth_ids": list(unit.positive_truth_ids),
            "negative_session_ids": list(unit.negative_session_ids),
        },
        "replay_implementation": replay_implementation,
        "cycle_count": len(cycles),
        "clock_mapping": mapping,
        "embedding_schedule": {
            "interval_ms": runtime.embed_interval_ms,
            "maximum_batch": runtime.max_embed_batch,
            "due_total": due_total,
            "selected_total": selected_total,
            "cache_hits": cache_hits,
            "saturated_cycles": saturated_cycles,
            "maximum_due_in_cycle": maximum_due_in_cycle,
            "maximum_selected_in_cycle": maximum_selected_in_cycle,
        },
        "runtime_snapshot": runtime.snapshot(),
        "confirmed_events": [_event_payload(event, offset) for event in confirmed],
        "all_events": [_event_payload(event, offset) for event in runtime.reconciler.events],
        "observation_payloads": list(runtime.observation_payloads),
    }
