"""End-to-end development regression of frozen V8 on archived Sep-4 recordings.

This is deliberately *not* a fresh-real acceptance test.  V8 was designed
using Sep-4 evidence, so the replay only verifies that the frozen architecture
actually fixes the installed-camera failures it was built to address.

The expensive PersonViT crop encoder is cached independently of the candidate.
Cache keys are archived observation identities, so candidate logic can be
rerun without re-encoding the same saved crops.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from smartcampus.passage.logic import MotionEvidence, TrackObservation
from smartcampus.person.archive.personvit_encoder import PersonViTEncoder

from .candidate_v2_transfer_eval import _policy_from_candidate, _transition_from_candidate
from .crowded_harness import (
    _AppearancePassageReconciler,
    _AppearanceTrackletStabilizer,
    _release_delayed_emergence_evidence,
)
from .physical_harness import passage_policy
from .real_recording_candidate_replay import (
    ReplayUnit,
    Session,
    _VideoReader,
    _clock_mapping,
    _event_payload,
    _load_sessions,
    _make_units,
    _scaled_detections,
    _score,
    _sha256,
    _window_cycles,
    _zones,
)


def _embedding_key(
    session_id: str,
    sample_index: int,
    slot: str,
    raw_track_id: int,
    timestamp_ms: float,
) -> str:
    return (
        f"{session_id}|{int(sample_index)}|{str(slot).upper()}|"
        f"{int(raw_track_id)}|{float(timestamp_ms):.3f}"
    )


def _preprocess_crop(frame: np.ndarray, detection: np.ndarray) -> np.ndarray:
    crop = PersonViTEncoder._crop(frame, detection)
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    crop = cv2.resize(
        crop,
        (PersonViTEncoder.input_width, PersonViTEncoder.input_height),
        interpolation=cv2.INTER_LINEAR,
    ).astype(np.float32)
    crop = (crop / 255.0 - 0.5) / 0.5
    return np.transpose(crop, (2, 0, 1))


def _needed_cycles(
    sessions: Mapping[str, Session],
    units: Sequence[ReplayUnit],
) -> list[Any]:
    by_group: dict[str, list[Session]] = defaultdict(list)
    for session in sessions.values():
        by_group[session.group_id].append(session)
    unique: dict[tuple[str, int], Any] = {}
    for unit in units:
        cycles = _window_cycles(
            by_group[unit.group_id],
            start=unit.window_start,
            end=unit.window_end,
        )
        for cycle in cycles:
            unique[(cycle.session_id, int(cycle.sample_index))] = cycle
    return sorted(unique.values(), key=lambda item: (item.wall_time, item.session_id, item.sample_index))


def build_embedding_cache_for_units(
    *,
    media_root: Path,
    units: Sequence[ReplayUnit],
    model_path: Path,
    cache_path: Path,
    batch_size: int = 64,
) -> dict[str, Any]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    sessions = _load_sessions(media_root)
    cycles = _needed_cycles(sessions, units)
    encoder = PersonViTEncoder(model_path)
    video = _VideoReader()

    keys: list[str] = []
    vectors: list[np.ndarray] = []
    pending_keys: list[str] = []
    pending_tensors: list[np.ndarray] = []
    inference_calls = 0

    def flush() -> None:
        nonlocal inference_calls
        if not pending_tensors:
            return
        batch = np.asarray(pending_tensors, dtype=np.float32)
        output = np.asarray(
            encoder.session.run(["embeddings"], {"images": batch})[0],
            dtype=np.float32,
        )
        norms = np.linalg.norm(output, axis=1, keepdims=True)
        output = output / np.maximum(norms, 1e-12)
        keys.extend(pending_keys)
        vectors.extend(np.ascontiguousarray(row) for row in output)
        pending_keys.clear()
        pending_tensors.clear()
        inference_calls += 1

    try:
        for cycle in cycles:
            for slot in ("A", "B"):
                tracks_payload = ((cycle.row.get("tracks") or {}).get(slot) or {})
                if not bool(tracks_payload.get("matched")):
                    continue
                tracks = list(tracks_payload.get("tracks") or [])
                if not tracks:
                    continue
                frame = video.frame(cycle.session_path, slot, cycle.sample_index)
                source_size = tracks_payload.get("frame_size") or [1920, 1080]
                detections = _scaled_detections(
                    tracks,
                    source_size=source_size,
                    frame_shape=frame.shape,
                )
                for track, detection in zip(tracks, detections):
                    key = _embedding_key(
                        cycle.session_id,
                        cycle.sample_index,
                        slot,
                        int(track["track_id"]),
                        float(track["timestamp_ms"]),
                    )
                    pending_keys.append(key)
                    pending_tensors.append(_preprocess_crop(frame, detection))
                    if len(pending_tensors) >= batch_size:
                        flush()
        flush()
    finally:
        video.close()

    if len(keys) != len(set(keys)):
        raise RuntimeError("embedding cache keys are not unique")
    embeddings = np.asarray(vectors, dtype=np.float32).reshape((-1, 384))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        keys=np.asarray(keys),
        embeddings=embeddings,
        model_sha256=np.asarray([_sha256(model_path)]),
    )
    return {
        "path": str(cache_path),
        "keys": len(keys),
        "inference_calls": inference_calls,
        "batch_size": batch_size,
        "model_sha256": _sha256(model_path),
        "bytes": cache_path.stat().st_size,
    }


def build_embedding_cache_for_trace(
    *,
    trace_path: Path,
    session_path: Path,
    session_id: str,
    model_path: Path,
    cache_path: Path,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Build a PersonViT cache directly from one tracker-boundary trace.

    The archived cache builder above enumerates observations through replay
    units backed by the archive's original ``samples.jsonl``.  Current
    perception diagnostics can produce a different tracker boundary over the
    same already-spent videos, so their observation identity keys no longer
    match that archive cache.  This helper preserves the exact same cache/key
    format while taking the tracker trace itself as the observation source.

    Cache construction stays candidate-independent: every track observation
    in the trace is encoded once. Sparse scheduling remains a replay/runtime
    concern and decides later which cached vectors are consumed.
    """

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not trace_path.is_file():
        raise FileNotFoundError(trace_path)
    if not session_path.is_dir():
        raise FileNotFoundError(session_path)
    if not session_id:
        raise ValueError("session_id must not be empty")

    encoder = PersonViTEncoder(model_path)
    video = _VideoReader()
    keys: list[str] = []
    vectors: list[np.ndarray] = []
    pending_keys: list[str] = []
    pending_tensors: list[np.ndarray] = []
    inference_calls = 0
    trace_rows = 0

    def flush() -> None:
        nonlocal inference_calls
        if not pending_tensors:
            return
        batch = np.asarray(pending_tensors, dtype=np.float32)
        output = np.asarray(
            encoder.session.run(["embeddings"], {"images": batch})[0],
            dtype=np.float32,
        )
        norms = np.linalg.norm(output, axis=1, keepdims=True)
        output = output / np.maximum(norms, 1e-12)
        keys.extend(pending_keys)
        vectors.extend(np.ascontiguousarray(row) for row in output)
        pending_keys.clear()
        pending_tensors.clear()
        inference_calls += 1

    try:
        with trace_path.open("r", encoding="utf-8") as handle:
            for order, raw in enumerate(handle):
                raw = raw.strip()
                if not raw:
                    continue
                trace_rows += 1
                row = json.loads(raw)
                sample_index = int(row.get("sample_index", order))
                tracks_by_slot = row.get("tracks") or {}
                for slot in ("A", "B"):
                    payload = tracks_by_slot.get(slot) or row.get(slot) or {}
                    tracks = list(payload.get("tracks") or ())
                    if not tracks:
                        continue
                    fallback_slot = row.get(slot) or {}
                    frame_index = int(
                        payload.get(
                            "frame_index",
                            fallback_slot.get("frame_index", sample_index),
                        )
                    )
                    frame = video.frame(session_path, slot, frame_index)
                    source_size = payload.get("frame_size") or [1920, 1080]
                    detections = _scaled_detections(
                        tracks,
                        source_size=source_size,
                        frame_shape=frame.shape,
                    )
                    for track, detection in zip(tracks, detections, strict=True):
                        timestamp_ms = float(
                            track.get("timestamp_ms", payload.get("timestamp_ms", 0.0))
                        )
                        key = _embedding_key(
                            session_id,
                            sample_index,
                            slot,
                            int(track["track_id"]),
                            timestamp_ms,
                        )
                        pending_keys.append(key)
                        pending_tensors.append(_preprocess_crop(frame, detection))
                        if len(pending_tensors) >= batch_size:
                            flush()
        flush()
    finally:
        video.close()

    if len(keys) != len(set(keys)):
        raise RuntimeError("embedding cache keys are not unique")
    embeddings = np.asarray(vectors, dtype=np.float32).reshape((-1, 384))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        keys=np.asarray(keys),
        embeddings=embeddings,
        model_sha256=np.asarray([_sha256(model_path)]),
    )
    return {
        "path": str(cache_path),
        "keys": len(keys),
        "trace_rows": trace_rows,
        "trace_sha256": _sha256(trace_path),
        "session_id": session_id,
        "inference_calls": inference_calls,
        "batch_size": batch_size,
        "model_sha256": _sha256(model_path),
        "bytes": cache_path.stat().st_size,
    }


def build_embedding_cache(
    *,
    media_root: Path,
    truth_path: Path,
    model_path: Path,
    cache_path: Path,
    batch_size: int = 64,
    truth_override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    truth = (
        dict(truth_override)
        if truth_override is not None
        else json.loads(truth_path.read_text(encoding="utf-8-sig"))
    )
    sessions = _load_sessions(media_root)
    units = _make_units(truth, sessions)
    return build_embedding_cache_for_units(
        media_root=media_root,
        units=units,
        model_path=model_path,
        cache_path=cache_path,
        batch_size=batch_size,
    )


def _load_embedding_cache(cache_path: Path, *, model_path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    payload = np.load(cache_path)
    keys = [str(value) for value in payload["keys"]]
    embeddings = np.asarray(payload["embeddings"], dtype=np.float32)
    if embeddings.shape != (len(keys), 384):
        raise RuntimeError(f"unexpected real embedding cache shape {embeddings.shape}")
    expected_model = _sha256(model_path)
    cached_model = str(payload["model_sha256"][0])
    if cached_model != expected_model:
        raise RuntimeError("real embedding cache model SHA does not match requested model")
    return (
        {key: np.ascontiguousarray(vector) for key, vector in zip(keys, embeddings)},
        {
            "path": str(cache_path),
            "sha256": _sha256(cache_path),
            "entries": len(keys),
            "model_sha256": cached_model,
        },
    )


def _append_gallery(
    gallery_entries: dict[tuple[str, int], list[tuple[float, np.ndarray]]],
    galleries: dict[tuple[str, int], list[np.ndarray]],
    *,
    key: tuple[str, int],
    timestamp_ms: float,
    embedding: np.ndarray,
    history_ms: float,
    novelty_similarity: float,
) -> None:
    normalized = _AppearanceTrackletStabilizer._normalized(embedding)
    entries = gallery_entries[key]
    cutoff = float(timestamp_ms) - float(history_ms)
    entries[:] = [(ts, item) for ts, item in entries if ts >= cutoff - 1e-9]
    if (
        not entries
        or float(np.dot(normalized, entries[-1][1])) < float(novelty_similarity)
    ):
        entries.append((float(timestamp_ms), np.ascontiguousarray(normalized)))
    galleries[key] = [item for _ts, item in entries]


def _replay_unit_v8(
    unit: ReplayUnit,
    *,
    group_sessions: Sequence[Session],
    plan: Mapping[str, Any],
    candidate: Mapping[str, Any],
    config: Mapping[str, Any],
    embedding_cache: Mapping[str, np.ndarray],
    enforce_clock_span: bool = True,
    capture_observations: bool = False,
) -> dict[str, Any]:
    cycles = _window_cycles(group_sessions, start=unit.window_start, end=unit.window_end)
    mapping = _clock_mapping(cycles)
    maximum_span = float(plan["replay_scoring"]["maximum_allowed_clock_offset_span_ms"])
    if enforce_clock_span and mapping["span_ms"] > maximum_span:
        raise RuntimeError(
            f"clock mapping span {mapping['span_ms']:.3f} ms exceeds frozen {maximum_span:.3f} ms gate"
        )

    local = candidate["local_appearance"]
    pairing = candidate["passage_pairing"]
    appearance = candidate["appearance_gallery"]
    turnover = candidate["local_turnover_suppression"]
    source_continuity = candidate.get("source_continuity", {})
    physical_entry_gate = candidate.get("physical_entry_gate")
    physical_exit_gate = candidate.get("physical_exit_gate")
    raw_shadow_emit_approach = bool(source_continuity.get("emit_approach", True))
    raw_shadow_emit_emergence = bool(source_continuity.get("emit_emergence"))
    raw_shadow_emergence_use_stable_id = bool(
        source_continuity.get("emergence_use_stable_id")
    )
    raw_timing_require_same_lineage_turnover_at_release = bool(
        source_continuity.get("timing_require_same_lineage_turnover_at_release")
    )
    raw_timing_drop_if_stable_same_endpoint = bool(
        source_continuity.get("timing_drop_if_stable_same_endpoint")
    )
    raw_source_require_single_active_lifetime = bool(
        source_continuity.get("require_single_active_source_lifetime")
    )
    raw_source_isolation_history_ms = float(
        source_continuity.get("source_isolation_history_ms", 0.0)
    )
    raw_source_proxy_stable_fragments = bool(
        source_continuity.get("proxy_source_to_stable_fragments")
    )
    raw_source_proxy_first_fragment_only = bool(
        source_continuity.get("proxy_first_stable_fragment_only")
    )
    raw_source_fragment_history_ms = float(
        source_continuity.get(
            "source_fragment_history_ms", appearance["source_history_ms"]
        )
    )
    raw_source_suppress_stable_while_active = bool(
        source_continuity.get("suppress_stable_source_while_raw_active", True)
    )
    raw_source_suppress_stable_while_active_even_if_contested = bool(
        source_continuity.get(
            "suppress_stable_source_while_raw_active_even_if_contested",
            False,
        )
    )
    zones = _zones(plan)
    policy = _policy_from_candidate(passage_policy(dict(config)), candidate)
    transition = _transition_from_candidate(candidate, fallback_zones=zones)
    raw_source_transition = (
        _transition_from_candidate(candidate, fallback_zones=zones)
        if bool(source_continuity.get("enabled"))
        else None
    )
    galleries: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
    gallery_entries: dict[tuple[str, int], list[tuple[float, np.ndarray]]] = defaultdict(list)
    observation_payloads: list[dict[str, Any]] = []
    stabilizers = {
        "inside": _AppearanceTrackletStabilizer(
            match_threshold=float(local["match_threshold"]),
            continuation_threshold=float(local["continuation_threshold"]),
            minimum_margin=float(local["minimum_margin"]),
            stitch_window_ms=float(local["stitch_window_ms"]),
            raw_trust_gap_ms=float(local["raw_trust_gap_ms"]),
            id_base=2_000_000,
            gallery_size=int(local["gallery_size"]),
            gallery_top_k=int(local["gallery_top_k"]),
            gallery_novelty_similarity=float(local["gallery_novelty_similarity"]),
        ),
        "outside": _AppearanceTrackletStabilizer(
            match_threshold=float(local["match_threshold"]),
            continuation_threshold=float(local["continuation_threshold"]),
            minimum_margin=float(local["minimum_margin"]),
            stitch_window_ms=float(local["stitch_window_ms"]),
            raw_trust_gap_ms=float(local["raw_trust_gap_ms"]),
            id_base=3_000_000,
            gallery_size=int(local["gallery_size"]),
            gallery_top_k=int(local["gallery_top_k"]),
            gallery_novelty_similarity=float(local["gallery_novelty_similarity"]),
        ),
    }
    reconciler = _AppearancePassageReconciler(
        policy,
        galleries=galleries,
        match_threshold=float(pairing["personvit_match_threshold"]),
        top_k=int(pairing["personvit_top_k"]),
        appearance_weight=float(pairing["appearance_weight"]),
        reject_active_source=bool(pairing["reject_active_source"]),
        defer_better_active_arrival=bool(pairing["defer_better_active_arrival"]),
        ignore_same_lineage_active_arrival=bool(
            pairing.get("ignore_same_raw_lineage_active_arrival", False)
        ),
        ignore_preexisting_active_arrival_for_entry=bool(
            pairing.get("ignore_preexisting_active_arrival_for_entry", False)
        ),
        reject_preexisting_arrival_lineage=bool(
            pairing.get("reject_preexisting_arrival_lineage", False)
        ),
        minimum_entry_transition_ms=(
            0.0
            if physical_entry_gate is None
            else float(physical_entry_gate.get("minimum_transition_ms", 0.0))
        ),
        maximum_entry_transition_ms=(
            None
            if physical_entry_gate is None
            or physical_entry_gate.get("maximum_transition_ms") is None
            else float(physical_entry_gate["maximum_transition_ms"])
        ),
        minimum_exit_transition_ms=float(
            pairing.get("minimum_exit_transition_ms", 0.0)
        ),
        entry_lineage_source_dedup_ms=(
            0.0
            if physical_entry_gate is None
            else float(physical_entry_gate.get("lineage_source_dedup_ms", 0.0))
        ),
        exit_lineage_source_dedup_ms=(
            0.0
            if physical_exit_gate is None
            else float(physical_exit_gate.get("lineage_source_dedup_ms", 0.0))
        ),
        entry_lineage_source_dedup_similarity_threshold=(
            None
            if physical_entry_gate is None
            or physical_entry_gate.get("lineage_source_dedup_similarity_threshold") is None
            else float(physical_entry_gate["lineage_source_dedup_similarity_threshold"])
        ),
        exit_lineage_source_dedup_similarity_threshold=(
            None
            if physical_exit_gate is None
            or physical_exit_gate.get("lineage_source_dedup_similarity_threshold") is None
            else float(physical_exit_gate["lineage_source_dedup_similarity_threshold"])
        ),
        entry_lineage_pair_dedup_ms=(
            0.0
            if physical_entry_gate is None
            else float(physical_entry_gate.get("lineage_pair_dedup_ms", 0.0))
        ),
        entry_lineage_source_repeat_ms=(
            0.0
            if physical_entry_gate is None
            else float(physical_entry_gate.get("lineage_source_repeat_ms", 0.0))
        ),
        entry_lineage_source_similarity_threshold=(
            None
            if physical_entry_gate is None
            or physical_entry_gate.get("lineage_source_similarity_threshold") is None
            else float(physical_entry_gate["lineage_source_similarity_threshold"])
        ),
        physical_entry_gate_model=(
            None if physical_entry_gate is None else physical_entry_gate["model"]
        ),
        physical_entry_gate_threshold=(
            None if physical_entry_gate is None else float(physical_entry_gate["threshold"])
        ),
        physical_entry_gate_appearance_threshold=(
            None
            if physical_entry_gate is None
            or physical_entry_gate.get("appearance_threshold") is None
            else float(physical_entry_gate["appearance_threshold"])
        ),
        physical_entry_gate_appearance_override_threshold=(
            None
            if physical_entry_gate is None
            or physical_entry_gate.get("appearance_override_physical_threshold") is None
            else float(physical_entry_gate["appearance_override_physical_threshold"])
        ),
        physical_exit_gate_model=(
            None if physical_exit_gate is None else physical_exit_gate["model"]
        ),
        physical_exit_gate_threshold=(
            None if physical_exit_gate is None else float(physical_exit_gate["threshold"])
        ),
        exit_lineage_overlap_dedup_source_similarity_threshold=(
            None
            if physical_exit_gate is None
            or physical_exit_gate.get("lineage_overlap_dedup_source_similarity_threshold") is None
            else float(physical_exit_gate["lineage_overlap_dedup_source_similarity_threshold"])
        ),
        exit_lineage_pair_dedup_ms=(
            0.0
            if physical_exit_gate is None
            else float(physical_exit_gate.get("lineage_pair_dedup_ms", 0.0))
        ),
        capture_pair_diagnostics=True,
        observation_payloads=observation_payloads,
    )
    delayed: list[tuple[float, MotionEvidence]] = []
    decision_delay_ms = float(pairing["decision_delay_ms"])
    all_evidence: list[MotionEvidence] = []
    stable_evidence_history: list[MotionEvidence] = []
    assignment_records: list[dict[str, Any]] = []
    stable_raw_at_timestamp: dict[tuple[str, int, float], int] = {}
    raw_stable_at_timestamp: dict[tuple[str, int, float], int] = {}
    raw_source_contested: set[tuple[str, int]] = set()
    raw_source_history_contested: set[tuple[str, int]] = set()
    raw_last_seen_by_slot_id: dict[tuple[str, int], float] = {}
    raw_stable_history: dict[tuple[str, int], list[tuple[float, int]]] = defaultdict(list)
    raw_timed_emergence_keys: set[tuple[str, int, float]] = set()
    raw_timed_emergence_objects: dict[int, MotionEvidence] = {}
    stable_generation: dict[tuple[str, int], int] = {}
    stable_last_seen_ms: dict[tuple[str, int], float] = {}
    generation_at_timestamp: dict[tuple[str, int, float], int] = {}
    suppressed_turnover: list[dict[str, Any]] = []
    suppressed_stable_source_fragments: list[dict[str, Any]] = []
    cache_hits = 0

    def suppress_turnover(ready: Sequence[MotionEvidence]) -> list[MotionEvidence]:
        if not bool(turnover["enabled"]):
            return list(ready)
        filtered: list[MotionEvidence] = []
        for item in ready:
            if item.state != "emerge_handoff":
                filtered.append(item)
                continue
            generation = generation_at_timestamp.get(
                (item.slot_id, int(item.track_id), round(float(item.timestamp_ms), 3)),
                stable_generation.get((item.slot_id, int(item.track_id)), 0),
            )
            if bool(turnover["resurrected_local_id_required"]) and generation <= 0:
                filtered.append(item)
                continue
            best: tuple[float, MotionEvidence] | None = None
            for prior in stable_evidence_history:
                if prior.state != "approach_handoff":
                    continue
                if prior.slot_id != item.slot_id or prior.track_id == item.track_id:
                    continue
                gap_ms = float(item.timestamp_ms) - float(prior.timestamp_ms)
                if gap_ms < 0 or gap_ms > float(turnover["maximum_gap_ms"]) + 1e-9:
                    continue
                score = reconciler._score(
                    galleries.get((prior.slot_id, int(prior.track_id)), ()),
                    galleries.get((item.slot_id, int(item.track_id)), ()),
                    top_k=reconciler.top_k,
                )
                if score is None or score < float(turnover["appearance_threshold"]):
                    continue
                if best is None or score > best[0]:
                    best = (score, prior)
            if best is None:
                filtered.append(item)
                continue
            score, prior = best
            suppressed_turnover.append(
                {
                    "slot_id": item.slot_id,
                    "emerge_track_id": int(item.track_id),
                    "emerge_timestamp_ms": float(item.timestamp_ms),
                    "emerge_track_generation": generation,
                    "prior_track_id": int(prior.track_id),
                    "prior_timestamp_ms": float(prior.timestamp_ms),
                    "gap_ms": float(item.timestamp_ms) - float(prior.timestamp_ms),
                    "appearance_score": float(score),
                }
            )
        return filtered

    last_timestamp = 0.0
    for cycle in cycles:
        last_timestamp = max(last_timestamp, cycle.cycle_monotonic_ms)
        observations: list[TrackObservation] = []
        raw_source_observations: list[TrackObservation] = []
        raw_source_active_keys: set[tuple[str, int]] = set()
        raw_active_count_by_slot: dict[str, int] = {}
        observed_slots: set[str] = set()
        for slot, role in (("A", "inside"), ("B", "outside")):
            tracks_payload = ((cycle.row.get("tracks") or {}).get(slot) or {})
            if not bool(tracks_payload.get("matched")):
                continue
            observed_slots.add(slot)
            tracks = list(tracks_payload.get("tracks") or [])
            raw_active_count_by_slot[slot] = len(tracks)
            if raw_source_isolation_history_ms > 0.0:
                current_raw_ids = {int(track["track_id"]) for track in tracks}
                current_timestamp_ms = max(
                    (float(track["timestamp_ms"]) for track in tracks),
                    default=float(cycle.cycle_monotonic_ms),
                )
                for raw_track_id in current_raw_ids:
                    prefixed_current = (
                        slot,
                        (8_000_000 if role == "inside" else 9_000_000) + raw_track_id,
                    )
                    for (prior_slot, prior_raw_id), prior_seen_ms in list(
                        raw_last_seen_by_slot_id.items()
                    ):
                        if prior_slot != slot or prior_raw_id == raw_track_id:
                            continue
                        if current_timestamp_ms - prior_seen_ms > raw_source_isolation_history_ms:
                            continue
                        raw_source_history_contested.add(prefixed_current)
                        raw_source_history_contested.add(
                            (
                                slot,
                                (8_000_000 if role == "inside" else 9_000_000) + prior_raw_id,
                            )
                        )
                    raw_last_seen_by_slot_id[(slot, raw_track_id)] = current_timestamp_ms
            if not tracks:
                continue
            source_size = tracks_payload.get("frame_size") or [1920, 1080]
            occupied: set[int] = set()
            for track in tracks:
                raw_track_id = int(track["track_id"])
                timestamp_ms = float(track["timestamp_ms"])
                embedding_key = _embedding_key(
                    cycle.session_id,
                    cycle.sample_index,
                    slot,
                    raw_track_id,
                    timestamp_ms,
                )
                embedding = embedding_cache.get(embedding_key)
                if embedding is None:
                    raise KeyError(f"missing cached PersonViT embedding {embedding_key}")
                cache_hits += 1
                stable_id = stabilizers[role].assign(
                    raw_track_id=raw_track_id,
                    embedding=embedding,
                    timestamp_ms=timestamp_ms,
                    occupied=occupied,
                )
                occupied.add(stable_id)
                _append_gallery(
                    gallery_entries,
                    galleries,
                    key=(slot, stable_id),
                    timestamp_ms=timestamp_ms,
                    embedding=embedding,
                    history_ms=float(appearance["source_history_ms"]),
                    novelty_similarity=float(appearance["novelty_similarity"]),
                )
                if raw_source_transition is not None:
                    raw_source_track_id = (
                        8_000_000 if role == "inside" else 9_000_000
                    ) + raw_track_id
                    _append_gallery(
                        gallery_entries,
                        galleries,
                        key=(slot, raw_source_track_id),
                        timestamp_ms=timestamp_ms,
                        embedding=embedding,
                        history_ms=float(appearance["source_history_ms"]),
                        novelty_similarity=float(appearance["novelty_similarity"]),
                    )

                generation_key = (slot, stable_id)
                previous_seen = stable_last_seen_ms.get(generation_key)
                if generation_key not in stable_generation:
                    stable_generation[generation_key] = 0
                elif (
                    previous_seen is not None
                    and timestamp_ms - previous_seen > float(transition.missing_after_ms) + 1e-9
                ):
                    stable_generation[generation_key] += 1
                stable_last_seen_ms[generation_key] = timestamp_ms
                generation_at_timestamp[(slot, stable_id, round(timestamp_ms, 3))] = stable_generation[generation_key]

                assignment_records.append(
                    {
                        "session_id": cycle.session_id,
                        "sample_index": cycle.sample_index,
                        "slot_id": slot,
                        "camera_role": role,
                        "raw_track_id": raw_track_id,
                        "stable_track_id": stable_id,
                        "stable_generation": stable_generation[generation_key],
                        "timestamp_ms": timestamp_ms,
                        "bbox": [float(value) for value in track["bbox"]],
                        "source_frame_size": [int(value) for value in source_size],
                    }
                )
                bbox = tuple(int(round(float(value))) for value in track["bbox"])
                frame_size = tuple(int(value) for value in source_size)
                observations.append(
                    TrackObservation(
                        slot_id=slot,
                        camera_role=role,
                        track_id=stable_id,
                        timestamp_ms=timestamp_ms,
                        frame_index=int(track.get("frame_index") or 0),
                        bbox=bbox,  # type: ignore[arg-type]
                        frame_size=frame_size,  # type: ignore[arg-type]
                        doorway_position=None,
                    )
                )
                if capture_observations:
                    observation_payloads.append(
                        {
                            "session_id": cycle.session_id,
                            "sample_index": int(cycle.sample_index),
                            "slot_id": slot,
                            "camera_role": role,
                            "track_id": stable_id,
                            "stable_generation": stable_generation[generation_key],
                            "raw_track_id": raw_track_id,
                            "timestamp_ms": timestamp_ms,
                            "bbox": [float(value) for value in track["bbox"]],
                            "frame_size": [int(value) for value in source_size],
                            "appearance_embedding": np.ascontiguousarray(
                                np.asarray(embedding, dtype=np.float32)
                            ),
                        }
                    )
                stable_raw_at_timestamp[
                    (slot, stable_id, round(timestamp_ms, 3))
                ] = raw_track_id
                reconciler.track_lineages[(slot, stable_id)] = raw_track_id
                lineage_key = (slot, raw_track_id)
                previous_first_seen = reconciler.lineage_first_seen_ms.get(lineage_key)
                if previous_first_seen is None or timestamp_ms < previous_first_seen:
                    reconciler.lineage_first_seen_ms[lineage_key] = timestamp_ms
                raw_stable_at_timestamp[
                    (slot, raw_track_id, round(timestamp_ms, 3))
                ] = stable_id
                if raw_source_transition is not None:
                    raw_source_track_id = (
                        8_000_000 if role == "inside" else 9_000_000
                    ) + raw_track_id
                    raw_stable_history[(slot, raw_source_track_id)].append(
                        (timestamp_ms, stable_id)
                    )
                    raw_source_active_keys.add((slot, raw_source_track_id))
                    if (
                        raw_source_require_single_active_lifetime
                        and raw_active_count_by_slot.get(slot, 0) != 1
                    ):
                        raw_source_contested.add((slot, raw_source_track_id))
                    raw_source_observations.append(
                        TrackObservation(
                            slot_id=slot,
                            camera_role=role,
                            track_id=raw_source_track_id,
                            timestamp_ms=timestamp_ms,
                            frame_index=int(track.get("frame_index") or 0),
                            bbox=bbox,  # type: ignore[arg-type]
                            frame_size=frame_size,  # type: ignore[arg-type]
                            doorway_position=None,
                        )
                    )

        reconciler.active_track_keys = {
            (observation.slot_id, int(observation.track_id)) for observation in observations
        }
        stable_evidence = transition.observe(
            observations,
            timestamp_ms=cycle.cycle_monotonic_ms,
            observed_slots=observed_slots,
        )
        stable_evidence_history.extend(stable_evidence)
        shadow_evidence: tuple[MotionEvidence, ...] = ()
        if raw_source_transition is not None:
            shadow_evidence = tuple(
                item
                for item in raw_source_transition.observe(
                    raw_source_observations,
                    timestamp_ms=cycle.cycle_monotonic_ms,
                    observed_slots=observed_slots,
                )
                if (raw_shadow_emit_approach and item.state == "approach_handoff")
                or (raw_shadow_emit_emergence and item.state == "emerge_handoff")
            )
            if raw_shadow_emit_emergence and raw_shadow_emergence_use_stable_id:
                remapped: list[MotionEvidence] = []
                for item in shadow_evidence:
                    if item.state != "emerge_handoff":
                        remapped.append(item)
                        continue
                    raw_track_id = int(item.track_id) - (
                        8_000_000 if item.camera_role == "inside" else 9_000_000
                    )
                    stable_id = raw_stable_at_timestamp.get(
                        (item.slot_id, raw_track_id, round(float(item.timestamp_ms), 3))
                    )
                    if stable_id is None:
                        continue
                    remapped_item = replace(item, track_id=stable_id)
                    remapped.append(remapped_item)
                    raw_timed_emergence_objects[id(remapped_item)] = remapped_item
                    raw_timed_emergence_keys.add(
                        (item.slot_id, stable_id, round(float(item.timestamp_ms), 3))
                    )
                shadow_evidence = tuple(remapped)
        if raw_timing_drop_if_stable_same_endpoint and shadow_evidence:
            stable_emergence_keys = {
                (item.slot_id, int(item.track_id), round(float(item.timestamp_ms), 3))
                for item in stable_evidence
                if item.state == "emerge_handoff"
            }
            shadow_evidence = tuple(
                item
                for item in shadow_evidence
                if raw_timed_emergence_objects.get(id(item)) is not item
                or (item.slot_id, int(item.track_id), round(float(item.timestamp_ms), 3))
                not in stable_emergence_keys
            )
        shadow_approaches = tuple(
            item for item in shadow_evidence if item.state == "approach_handoff"
        )
        if raw_source_require_single_active_lifetime:
            shadow_evidence = tuple(
                item
                for item in shadow_evidence
                if item.state != "approach_handoff"
                or (item.slot_id, int(item.track_id)) not in raw_source_contested
            )
            shadow_approaches = tuple(
                item for item in shadow_evidence if item.state == "approach_handoff"
            )
        if raw_source_isolation_history_ms > 0.0:
            shadow_evidence = tuple(
                item
                for item in shadow_evidence
                if item.state != "approach_handoff"
                or (item.slot_id, int(item.track_id)) not in raw_source_history_contested
            )
            shadow_approaches = tuple(
                item for item in shadow_evidence if item.state == "approach_handoff"
            )
        if raw_source_proxy_stable_fragments and raw_source_fragment_history_ms > 0.0:
            proxied: list[MotionEvidence] = []
            for item in shadow_evidence:
                if item.state != "approach_handoff":
                    proxied.append(item)
                    continue
                cutoff = float(item.timestamp_ms) - raw_source_fragment_history_ms
                stable_ids: list[int] = []
                for seen_ms, stable_id in raw_stable_history.get(
                    (item.slot_id, int(item.track_id)), ()
                ):
                    if seen_ms < cutoff - 1e-9 or seen_ms > float(item.timestamp_ms) + 1e-9:
                        continue
                    if stable_id not in stable_ids:
                        stable_ids.append(stable_id)
                if raw_source_proxy_first_fragment_only and stable_ids:
                    stable_ids = stable_ids[:1]
                proxied.extend(replace(item, track_id=stable_id) for stable_id in stable_ids)
            shadow_evidence = tuple(proxied)
            shadow_approaches = tuple(
                item for item in shadow_evidence if item.state == "approach_handoff"
            )
        shadow_keys = {
            (item.slot_id, int(item.track_id), round(float(item.timestamp_ms), 3))
            for item in shadow_approaches
        }
        effective_stable: list[MotionEvidence] = []
        for item in stable_evidence:
            if item.state != "approach_handoff" or raw_source_transition is None:
                effective_stable.append(item)
                continue
            raw_track_id = stable_raw_at_timestamp.get(
                (item.slot_id, int(item.track_id), round(float(item.timestamp_ms), 3))
            )
            if raw_track_id is None:
                effective_stable.append(item)
                continue
            raw_source_track_id = (
                8_000_000 if item.camera_role == "inside" else 9_000_000
            ) + raw_track_id
            still_active = (
                raw_source_suppress_stable_while_active
                and (item.slot_id, raw_source_track_id) in raw_source_active_keys
                and (
                    raw_source_suppress_stable_while_active_even_if_contested
                    or not raw_source_require_single_active_lifetime
                    or (item.slot_id, raw_source_track_id) not in raw_source_contested
                )
            )
            replaced_by_shadow = (
                item.slot_id,
                raw_source_track_id,
                round(float(item.timestamp_ms), 3),
            ) in shadow_keys
            if not still_active and not replaced_by_shadow:
                effective_stable.append(item)
                continue
            suppressed_stable_source_fragments.append(
                {
                    "slot_id": item.slot_id,
                    "stable_track_id": int(item.track_id),
                    "raw_track_id": raw_track_id,
                    "timestamp_ms": float(item.timestamp_ms),
                    "reason": (
                        "same_raw_track_still_active"
                        if still_active
                        else "replaced_by_raw_source_retirement"
                    ),
                }
            )
        evidence = tuple(effective_stable) + shadow_evidence
        all_evidence.extend(evidence)
        ready = _release_delayed_emergence_evidence(
            evidence,
            now_ms=cycle.cycle_monotonic_ms,
            delay_ms=decision_delay_ms,
            pending=delayed,
        )
        if raw_timing_require_same_lineage_turnover_at_release:
            filtered_ready: list[MotionEvidence] = []
            for item in ready:
                if (
                    item.state != "emerge_handoff"
                    or raw_timed_emergence_objects.get(id(item)) is not item
                ):
                    filtered_ready.append(item)
                    continue
                lineage = reconciler.track_lineages.get((item.slot_id, int(item.track_id)))
                if lineage is None:
                    continue
                if any(
                    active_key != (item.slot_id, int(item.track_id))
                    and active_key[0] == item.slot_id
                    and reconciler.track_lineages.get(active_key) == lineage
                    for active_key in reconciler.active_track_keys
                ):
                    filtered_ready.append(item)
            ready = filtered_ready
        ready = suppress_turnover(ready)
        reconciler.advance(cycle.cycle_monotonic_ms)
        reconciler.observe_many(ready)

    flush_timestamp = last_timestamp + transition.missing_after_ms
    stable_flushed = transition.flush(flush_timestamp)
    stable_evidence_history.extend(stable_flushed)
    shadow_flushed: tuple[MotionEvidence, ...] = ()
    if raw_source_transition is not None:
        shadow_flushed = tuple(
            item
            for item in raw_source_transition.flush(flush_timestamp)
            if (raw_shadow_emit_approach and item.state == "approach_handoff")
            or (raw_shadow_emit_emergence and item.state == "emerge_handoff")
        )
        if raw_shadow_emit_emergence and raw_shadow_emergence_use_stable_id:
            remapped_flushed: list[MotionEvidence] = []
            for item in shadow_flushed:
                if item.state != "emerge_handoff":
                    remapped_flushed.append(item)
                    continue
                raw_track_id = int(item.track_id) - (
                    8_000_000 if item.camera_role == "inside" else 9_000_000
                )
                stable_id = raw_stable_at_timestamp.get(
                    (item.slot_id, raw_track_id, round(float(item.timestamp_ms), 3))
                )
                if stable_id is None:
                    continue
                remapped_item = replace(item, track_id=stable_id)
                remapped_flushed.append(remapped_item)
                raw_timed_emergence_objects[id(remapped_item)] = remapped_item
                raw_timed_emergence_keys.add(
                    (item.slot_id, stable_id, round(float(item.timestamp_ms), 3))
                )
            shadow_flushed = tuple(remapped_flushed)
        if raw_source_require_single_active_lifetime:
            shadow_flushed = tuple(
                item
                for item in shadow_flushed
                if item.state != "approach_handoff"
                or (item.slot_id, int(item.track_id)) not in raw_source_contested
            )
        if raw_source_isolation_history_ms > 0.0:
            shadow_flushed = tuple(
                item
                for item in shadow_flushed
                if item.state != "approach_handoff"
                or (item.slot_id, int(item.track_id)) not in raw_source_history_contested
            )
        if raw_source_proxy_stable_fragments and raw_source_fragment_history_ms > 0.0:
            proxied_flushed: list[MotionEvidence] = []
            for item in shadow_flushed:
                if item.state != "approach_handoff":
                    proxied_flushed.append(item)
                    continue
                cutoff = float(item.timestamp_ms) - raw_source_fragment_history_ms
                stable_ids: list[int] = []
                for seen_ms, stable_id in raw_stable_history.get(
                    (item.slot_id, int(item.track_id)), ()
                ):
                    if seen_ms < cutoff - 1e-9 or seen_ms > float(item.timestamp_ms) + 1e-9:
                        continue
                    if stable_id not in stable_ids:
                        stable_ids.append(stable_id)
                if raw_source_proxy_first_fragment_only and stable_ids:
                    stable_ids = stable_ids[:1]
                proxied_flushed.extend(
                    replace(item, track_id=stable_id) for stable_id in stable_ids
                )
            shadow_flushed = tuple(proxied_flushed)
    shadow_keys = {
        (item.slot_id, int(item.track_id), round(float(item.timestamp_ms), 3))
        for item in shadow_flushed
        if item.state == "approach_handoff"
    }
    effective_stable_flushed: list[MotionEvidence] = []
    for item in stable_flushed:
        if item.state != "approach_handoff" or raw_source_transition is None:
            effective_stable_flushed.append(item)
            continue
        raw_track_id = stable_raw_at_timestamp.get(
            (item.slot_id, int(item.track_id), round(float(item.timestamp_ms), 3))
        )
        if raw_track_id is None:
            effective_stable_flushed.append(item)
            continue
        raw_source_track_id = (
            8_000_000 if item.camera_role == "inside" else 9_000_000
        ) + raw_track_id
        if (
            item.slot_id,
            raw_source_track_id,
            round(float(item.timestamp_ms), 3),
        ) not in shadow_keys:
            effective_stable_flushed.append(item)
            continue
        suppressed_stable_source_fragments.append(
            {
                "slot_id": item.slot_id,
                "stable_track_id": int(item.track_id),
                "raw_track_id": raw_track_id,
                "timestamp_ms": float(item.timestamp_ms),
                "reason": "replaced_by_raw_source_retirement",
            }
        )
    flushed = tuple(effective_stable_flushed) + shadow_flushed
    all_evidence.extend(flushed)
    reconciler.active_track_keys = set()
    ready = _release_delayed_emergence_evidence(
        flushed,
        now_ms=flush_timestamp,
        delay_ms=decision_delay_ms,
        pending=delayed,
    )
    if raw_timing_require_same_lineage_turnover_at_release:
        ready = [
            item
            for item in ready
            if (
                item.state != "emerge_handoff"
                or raw_timed_emergence_objects.get(id(item)) is not item
            )
        ]
    ready = suppress_turnover(ready)
    reconciler.advance(flush_timestamp)
    reconciler.observe_many(ready)
    if delayed:
        final_release = max(item[0] for item in delayed)
        ready = _release_delayed_emergence_evidence(
            (),
            now_ms=final_release,
            delay_ms=decision_delay_ms,
            pending=delayed,
        )
        ready = suppress_turnover(ready)
        reconciler.advance(final_release)
        reconciler.observe_many(ready)
    reconciler.advance(
        last_timestamp
        + policy.pending_ttl_ms
        + transition.missing_after_ms
        + decision_delay_ms
        + 1.0
    )

    offset = float(mapping["median_offset_seconds"])
    confirmed = [event for event in reconciler.events if event.status == "confirmed"]
    evidence_track_ids = {(item.slot_id, int(item.track_id)) for item in all_evidence}
    return {
        "unit": {
            "unit_id": unit.unit_id,
            "group_id": unit.group_id,
            "window_start": unit.window_start.isoformat(),
            "window_end": unit.window_end.isoformat(),
            "positive_truth_ids": list(unit.positive_truth_ids),
            "negative_session_ids": list(unit.negative_session_ids),
        },
        "cycle_count": len(cycles),
        "embedding_cache_hits": cache_hits,
        "clock_mapping": mapping,
        "clock_span_gate_enforced": bool(enforce_clock_span),
        "evidence": [asdict(item) for item in all_evidence],
        "confirmed_events": [_event_payload(event, offset) for event in confirmed],
        "all_events": [_event_payload(event, offset) for event in reconciler.events],
        "suppressed_local_turnover": suppressed_turnover,
        "suppressed_stable_source_fragments": suppressed_stable_source_fragments,
        "evidence_track_assignments": [
            item
            for item in assignment_records
            if (str(item["slot_id"]), int(item["stable_track_id"])) in evidence_track_ids
        ],
        "pair_diagnostics": reconciler.pair_diagnostics,
        "research_observations": observation_payloads if capture_observations else None,
    }


def evaluate(
    *,
    media_root: Path,
    base_plan_path: Path,
    truth_path: Path,
    candidate_path: Path,
    config_path: Path,
    model_path: Path,
    cache_path: Path,
    rebuild_cache: bool = False,
    cache_batch_size: int = 64,
) -> dict[str, Any]:
    plan = json.loads(base_plan_path.read_text(encoding="utf-8-sig"))
    truth = json.loads(truth_path.read_text(encoding="utf-8-sig"))
    candidate = json.loads(candidate_path.read_text(encoding="utf-8-sig"))
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    if not truth.get("frozen_before_candidate_replay"):
        raise RuntimeError("truth artifact is not frozen")
    if not candidate.get("do_not_tune_on_transfer"):
        raise RuntimeError("candidate is not frozen")

    sessions = _load_sessions(media_root)
    units = _make_units(truth, sessions)
    cache_build = None
    if rebuild_cache or not cache_path.is_file():
        cache_build = build_embedding_cache(
            media_root=media_root,
            truth_path=truth_path,
            model_path=model_path,
            cache_path=cache_path,
            batch_size=cache_batch_size,
        )
    embedding_cache, cache_metadata = _load_embedding_cache(cache_path, model_path=model_path)

    sessions_by_group: dict[str, list[Session]] = defaultdict(list)
    for session in sessions.values():
        sessions_by_group[session.group_id].append(session)
    reports = [
        _replay_unit_v8(
            unit,
            group_sessions=sessions_by_group[unit.group_id],
            plan=plan,
            candidate=candidate,
            config=config,
            embedding_cache=embedding_cache,
        )
        for unit in units
    ]
    score = _score(truth, sessions, reports, plan)
    return {
        "schema_version": 1,
        "evaluation_id": "sep04_v8_development_regression",
        "purpose": "development-only end-to-end regression of frozen V8 on Sep-4 installed-camera recordings",
        "acceptance_eligible": False,
        "acceptance_ineligibility_reason": "all 63 available Sep-4 sessions were referenced during prior selection/review/context and V8 was designed from Sep-4 evidence",
        "candidate": {
            "path": str(candidate_path),
            "sha256": _sha256(candidate_path),
            "candidate_id": candidate["candidate_id"],
            "parameters": candidate,
        },
        "truth": {
            "path": str(truth_path),
            "sha256": _sha256(truth_path),
            "crossings": len(truth["crossings"]),
            "noncrossing_targets": len(truth["noncrossing_targets"]),
        },
        "embedding_cache": cache_metadata,
        "embedding_cache_build": cache_build,
        "units": reports,
        "score": score,
        "fidelity_limits": list(plan["fidelity_limits_known_before_scoring"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--media-root",
        type=Path,
        default=Path("output/experiments/passage_research/sep04_real_pilot_v1_media"),
    )
    parser.add_argument(
        "--base-plan",
        type=Path,
        default=Path("output/experiments/passage_research/sep04_real_pilot_v1_plan.json"),
    )
    parser.add_argument(
        "--truth",
        type=Path,
        default=Path("output/experiments/passage_research/sep04_real_pilot_v1_truth.json"),
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        default=Path("output/experiments/passage_research/candidate_hybrid_resurrection_v8.json"),
    )
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("output/soma_personvit/personvit_vits16_ain_unified_aug_n.onnx"),
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("output/experiments/passage_research/sep04_real_all_personvit_cache_v8.npz"),
    )
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--cache-batch-size", type=int, default=64)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/experiments/passage_research/sep04_v8_development_regression.json"),
    )
    args = parser.parse_args()
    report = evaluate(
        media_root=args.media_root,
        base_plan_path=args.base_plan,
        truth_path=args.truth,
        candidate_path=args.candidate,
        config_path=args.config,
        model_path=args.model,
        cache_path=args.cache,
        rebuild_cache=args.rebuild_cache,
        cache_batch_size=args.cache_batch_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "score": report["score"],
                "embedding_cache": report["embedding_cache"],
                "embedding_cache_build": report["embedding_cache_build"],
                "acceptance_eligible": report["acceptance_eligible"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

