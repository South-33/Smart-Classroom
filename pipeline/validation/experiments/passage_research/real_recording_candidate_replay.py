"""Offline replay of the frozen passage finalist on archived real recordings.

This evaluator intentionally does not rerun detection or SFSORT. It consumes the
saved production track observations and their original capture timestamps, adds
the frozen PersonViT appearance layer from clean saved video crops, and then
executes the same handoff transition/reconciliation logic used by the synthetic
candidate experiments.

Ground truth is loaded from a separately frozen manual-review artifact. The
candidate output therefore cannot affect selection or labels.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np

from smartcampus.passage.logic import (
    HandoffTransitionDetector,
    HandoffZone,
    PassageReconciler,
    TrackObservation,
)

from .crowded_harness import (
    _AppearancePassageReconciler,
    _AppearanceTrackletStabilizer,
    _release_delayed_emergence_evidence,
)
from smartcampus.person.archive.personvit_encoder import PersonViTEncoder
from .physical_harness import passage_policy


UTC = timezone.utc


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_datetime(value: str) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"timezone-aware datetime required: {value}")
    return parsed.astimezone(UTC)


def _interval(value: str) -> tuple[datetime, datetime]:
    start, end = str(value).split("/", 1)
    return _parse_datetime(start), _parse_datetime(end)


@dataclass(frozen=True, slots=True)
class Session:
    session_id: str
    path: Path
    manifest: dict[str, Any]
    group_id: str
    started_at: datetime
    finished_at: datetime
    fps: float


@dataclass(frozen=True, slots=True)
class SavedCycle:
    session_id: str
    session_path: Path
    sample_index: int
    wall_time: datetime
    cycle_monotonic_ms: float
    fps: float
    row: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ReplayUnit:
    unit_id: str
    group_id: str
    window_start: datetime
    window_end: datetime
    positive_truth_ids: tuple[str, ...]
    negative_session_ids: tuple[str, ...]


class _VideoReader:
    def __init__(self) -> None:
        self._captures: dict[tuple[Path, str], cv2.VideoCapture] = {}
        self._next_index: dict[tuple[Path, str], int] = {}

    def close(self) -> None:
        for capture in self._captures.values():
            capture.release()
        self._captures.clear()
        self._next_index.clear()

    def frame(self, session_path: Path, slot: str, sample_index: int) -> np.ndarray:
        slot = str(slot).upper()
        key = (session_path, slot)
        capture = self._captures.get(key)
        if capture is None:
            filename = "camera_a.mp4" if slot == "A" else "camera_b.mp4"
            capture = cv2.VideoCapture(str(session_path / filename))
            if not capture.isOpened():
                raise FileNotFoundError(session_path / filename)
            self._captures[key] = capture
            self._next_index[key] = 0

        target = int(sample_index)
        next_index = self._next_index[key]
        if target != next_index:
            capture.set(cv2.CAP_PROP_POS_FRAMES, target)
            next_index = target
        ok, frame = capture.read()
        if not ok or frame is None:
            raise RuntimeError(
                f"could not decode {slot} sample {sample_index} from {session_path.name}"
            )
        self._next_index[key] = next_index + 1
        return frame


class _DiagnosticAppearancePassageReconciler(_AppearancePassageReconciler):
    """Frozen reconciler with read-only pair rejection diagnostics."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.pair_diagnostics: list[dict[str, Any]] = []

    def _pair_cost(self, direction: str, first: Any, second: Any) -> float | None:
        approach = first if first.state == "approach_handoff" else second
        active_source = (
            self.reject_active_source
            and (approach.slot_id, approach.track_id) in self.active_track_keys
        )
        base = PassageReconciler._pair_cost(self, direction, first, second)
        appearance_score = self._score(
            self.galleries.get((first.slot_id, first.track_id), ()),
            self.galleries.get((second.slot_id, second.track_id), ()),
            top_k=self.top_k,
        )
        if active_source:
            result = None
            reason = "active_source"
        elif base is None:
            result = None
            reason = "base_pair_rejected"
        elif appearance_score is None:
            result = None
            reason = "missing_appearance"
        elif appearance_score < self.match_threshold:
            result = None
            reason = "appearance_below_threshold"
        else:
            result = base + self.appearance_weight * (1.0 - appearance_score)
            reason = "accepted"
        self.pair_diagnostics.append(
            {
                "direction": direction,
                "first": asdict(first),
                "second": asdict(second),
                "active_source": active_source,
                "base_cost": base,
                "appearance_score": appearance_score,
                "match_threshold": self.match_threshold,
                "reason": reason,
                "result_cost": result,
            }
        )
        return result


def _load_sessions(media_root: Path) -> dict[str, Session]:
    sessions: dict[str, Session] = {}
    for path in sorted(item for item in media_root.iterdir() if item.is_dir()):
        manifest_path = path / "manifest.json"
        samples_path = path / "samples.jsonl"
        if not manifest_path.is_file() or not samples_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        session_id = str(manifest.get("session_id") or path.name)
        group_id = str((manifest.get("metadata") or {}).get("event_group_id") or session_id)
        started = _parse_datetime(str(manifest["started_at"]))
        finished = _parse_datetime(str(manifest["finished_at"]))
        fps = float(manifest.get("target_fps") or 0.0)
        if fps <= 0.0:
            raise RuntimeError(f"invalid target_fps in {manifest_path}")
        sessions[session_id] = Session(
            session_id=session_id,
            path=path,
            manifest=manifest,
            group_id=group_id,
            started_at=started,
            finished_at=finished,
            fps=fps,
        )
    if not sessions:
        raise RuntimeError(f"no recording sessions found under {media_root}")
    return sessions


def _session_samples(session: Session) -> Iterable[SavedCycle]:
    timing_offsets_ms: dict[int, float] = {}
    timing_path = session.path / "timing.jsonl"
    if timing_path.is_file():
        with timing_path.open("r", encoding="utf-8") as timing_handle:
            for timing_order, timing_raw in enumerate(timing_handle):
                timing_raw = timing_raw.strip()
                if not timing_raw:
                    continue
                timing_row = json.loads(timing_raw)
                sample_index = int(timing_row.get("sample_index", timing_order))
                observed_wall_offset_ms = timing_row.get("observed_wall_offset_ms")
                if observed_wall_offset_ms is not None:
                    timing_offsets_ms[sample_index] = float(observed_wall_offset_ms)

    path = session.path / "samples.jsonl"
    with path.open("r", encoding="utf-8") as handle:
        for order, raw in enumerate(handle):
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            sample_index = int(row.get("sample_index", order))
            cameras = [row.get(slot) for slot in ("A", "B")]
            captured_ns = [
                int(camera["captured_at_ns"])
                for camera in cameras
                if isinstance(camera, Mapping) and camera.get("captured_at_ns") is not None
            ]
            if not captured_ns:
                continue
            cycle_ms = max(captured_ns) / 1_000_000.0
            observed_wall_offset_ms = timing_offsets_ms.get(sample_index)
            wall_time = (
                session.started_at + timedelta(milliseconds=observed_wall_offset_ms)
                if observed_wall_offset_ms is not None
                else session.started_at + timedelta(seconds=sample_index / session.fps)
            )
            yield SavedCycle(
                session_id=session.session_id,
                session_path=session.path,
                sample_index=sample_index,
                wall_time=wall_time,
                cycle_monotonic_ms=cycle_ms,
                fps=session.fps,
                row=row,
            )


def _cycle_key(cycle: SavedCycle) -> tuple[int | None, int | None, int]:
    a = cycle.row.get("A") or {}
    b = cycle.row.get("B") or {}
    a_index = None if a.get("frame_index") is None else int(a["frame_index"])
    b_index = None if b.get("frame_index") is None else int(b["frame_index"])
    if a_index is None and b_index is None:
        return None, None, int(round(cycle.cycle_monotonic_ms))
    return a_index, b_index, 0


def _window_cycles(
    sessions: Sequence[Session],
    *,
    start: datetime,
    end: datetime,
) -> list[SavedCycle]:
    chosen: dict[tuple[int | None, int | None, int], SavedCycle] = {}
    for session in sessions:
        if session.finished_at < start or session.started_at > end:
            continue
        for cycle in _session_samples(session):
            if cycle.wall_time < start or cycle.wall_time > end:
                continue
            key = _cycle_key(cycle)
            previous = chosen.get(key)
            if previous is None or (cycle.fps, cycle.session_id) > (previous.fps, previous.session_id):
                chosen[key] = cycle
    return sorted(chosen.values(), key=lambda item: (item.cycle_monotonic_ms, item.session_id))


def _clock_mapping(cycles: Sequence[SavedCycle]) -> dict[str, float]:
    offsets = np.asarray(
        [cycle.wall_time.timestamp() - cycle.cycle_monotonic_ms / 1000.0 for cycle in cycles],
        dtype=np.float64,
    )
    if not len(offsets):
        raise RuntimeError("replay window contains no saved cycles")
    return {
        "median_offset_seconds": float(np.median(offsets)),
        "minimum_offset_seconds": float(offsets.min()),
        "maximum_offset_seconds": float(offsets.max()),
        "span_ms": float((offsets.max() - offsets.min()) * 1000.0),
        "sample_count": int(len(offsets)),
    }


def _event_wall_interval(event: Any, offset_seconds: float) -> tuple[datetime, datetime]:
    timestamps = [float(event.source.timestamp_ms)]
    if event.arrival is not None:
        timestamps.append(float(event.arrival.timestamp_ms))
    low = min(timestamps) / 1000.0 + offset_seconds
    high = max(timestamps) / 1000.0 + offset_seconds
    return datetime.fromtimestamp(low, tz=UTC), datetime.fromtimestamp(high, tz=UTC)


def _overlaps(left: tuple[datetime, datetime], right: tuple[datetime, datetime]) -> bool:
    return left[0] <= right[1] and right[0] <= left[1]


def _scaled_detections(
    tracks: Sequence[Mapping[str, Any]],
    *,
    source_size: Sequence[int],
    frame_shape: Sequence[int],
) -> np.ndarray:
    source_width, source_height = int(source_size[0]), int(source_size[1])
    frame_height, frame_width = int(frame_shape[0]), int(frame_shape[1])
    if source_width <= 0 or source_height <= 0:
        raise ValueError(f"invalid source frame size: {source_size}")
    scale_x = frame_width / source_width
    scale_y = frame_height / source_height
    rows: list[list[float]] = []
    for track in tracks:
        x1, y1, x2, y2 = [float(value) for value in track["bbox"]]
        x1 *= scale_x
        x2 *= scale_x
        y1 *= scale_y
        y2 *= scale_y
        rows.append([(x1 + x2) * 0.5, (y1 + y2) * 0.5, x2 - x1, y2 - y1])
    return np.asarray(rows, dtype=np.float32).reshape((-1, 4))


def _zones(plan: Mapping[str, Any]) -> dict[str, HandoffZone]:
    geometry = plan["geometry"]
    result: dict[str, HandoffZone] = {}
    for role in ("inside", "outside"):
        values = geometry[role]
        result[role] = HandoffZone(
            float(values[0]),
            float(values[1]),
            minimum_foot_y=float(values[2]),
            maximum_foot_y=float(values[3]),
            minimum_box_height=float(values[4]),
        )
    return result


def _make_units(
    truth: Mapping[str, Any], sessions: Mapping[str, Session]
) -> list[ReplayUnit]:
    positive_by_group: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    negative_by_group: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for crossing in truth["crossings"]:
        session = sessions[str(crossing["anchor_session_id"])]
        positive_by_group[session.group_id].append(crossing)
    for target in truth["noncrossing_targets"]:
        session = sessions[str(target["session_id"])]
        negative_by_group[session.group_id].append(target)

    units: list[ReplayUnit] = []
    for group_id in sorted(set(positive_by_group) | set(negative_by_group)):
        positives = positive_by_group.get(group_id, [])
        negatives = negative_by_group.get(group_id, [])
        anchors: list[Session] = []
        anchors.extend(sessions[str(item["anchor_session_id"])] for item in positives)
        anchors.extend(sessions[str(item["session_id"])] for item in negatives)
        start = min(item.started_at for item in anchors) - timedelta(seconds=15)
        end = max(item.finished_at for item in anchors) + timedelta(seconds=15)
        unit_id = "__".join(sorted(item.session_id for item in anchors))
        units.append(
            ReplayUnit(
                unit_id=unit_id,
                group_id=group_id,
                window_start=start,
                window_end=end,
                positive_truth_ids=tuple(str(item["truth_id"]) for item in positives),
                negative_session_ids=tuple(str(item["session_id"]) for item in negatives),
            )
        )
    return units


def _event_payload(event: Any, offset_seconds: float) -> dict[str, Any]:
    payload = asdict(event)
    wall_start, wall_end = _event_wall_interval(event, offset_seconds)
    payload["wall_interval_utc"] = [wall_start.isoformat(), wall_end.isoformat()]
    return payload


def _replay_unit(
    unit: ReplayUnit,
    *,
    group_sessions: Sequence[Session],
    plan: Mapping[str, Any],
    candidate: Mapping[str, Any],
    config: Mapping[str, Any],
    encoder: PersonViTEncoder,
) -> dict[str, Any]:
    cycles = _window_cycles(group_sessions, start=unit.window_start, end=unit.window_end)
    mapping = _clock_mapping(cycles)
    maximum_span = float(plan["replay_scoring"]["maximum_allowed_clock_offset_span_ms"])
    if mapping["span_ms"] > maximum_span:
        raise RuntimeError(
            f"clock mapping span {mapping['span_ms']:.3f} ms exceeds frozen {maximum_span:.3f} ms gate"
        )

    local = candidate["local_appearance"]
    pairing = candidate["passage_pairing"]
    zones = _zones(plan)
    policy = passage_policy(dict(config))
    transition = HandoffTransitionDetector(zones)
    galleries: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
    stabilizers = {
        "inside": _AppearanceTrackletStabilizer(
            match_threshold=float(local["match_threshold"]),
            continuation_threshold=float(local["continuation_threshold"]),
            minimum_margin=float(local["minimum_margin"]),
            stitch_window_ms=float(local["stitch_window_ms"]),
            raw_trust_gap_ms=float(local["raw_trust_gap_ms"]),
            id_base=2_000_000,
            gallery_size=5,
            gallery_top_k=int(local["gallery_top_k"]),
            gallery_novelty_similarity=0.9995,
        ),
        "outside": _AppearanceTrackletStabilizer(
            match_threshold=float(local["match_threshold"]),
            continuation_threshold=float(local["continuation_threshold"]),
            minimum_margin=float(local["minimum_margin"]),
            stitch_window_ms=float(local["stitch_window_ms"]),
            raw_trust_gap_ms=float(local["raw_trust_gap_ms"]),
            id_base=3_000_000,
            gallery_size=5,
            gallery_top_k=int(local["gallery_top_k"]),
            gallery_novelty_similarity=0.9995,
        ),
    }
    reconciler = _DiagnosticAppearancePassageReconciler(
        policy,
        galleries=galleries,
        match_threshold=float(pairing["match_threshold"]),
        top_k=int(pairing["top_k"]),
        appearance_weight=float(pairing["appearance_weight"]),
        reject_active_source=bool(pairing["reject_active_source"]),
    )
    delayed: list[tuple[float, Any]] = []
    decision_delay_ms = float(pairing["decision_delay_ms"])
    video = _VideoReader()
    frames_with_tracks = 0
    crop_count = 0
    all_evidence: list[Any] = []
    assignment_records: list[dict[str, Any]] = []
    try:
        last_timestamp = 0.0
        for cycle in cycles:
            last_timestamp = max(last_timestamp, cycle.cycle_monotonic_ms)
            observations: list[TrackObservation] = []
            observed_slots: set[str] = set()
            for slot, role in (("A", "inside"), ("B", "outside")):
                tracks_payload = ((cycle.row.get("tracks") or {}).get(slot) or {})
                if not bool(tracks_payload.get("matched")):
                    continue
                observed_slots.add(slot)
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
                embeddings = encoder(frame, detections)
                frames_with_tracks += 1
                crop_count += len(embeddings)
                occupied: set[int] = set()
                for track, embedding in zip(tracks, embeddings):
                    raw_track_id = int(track["track_id"])
                    timestamp_ms = float(track["timestamp_ms"])
                    stable_id = stabilizers[role].assign(
                        raw_track_id=raw_track_id,
                        embedding=np.asarray(embedding, dtype=np.float32),
                        timestamp_ms=timestamp_ms,
                        occupied=occupied,
                    )
                    occupied.add(stable_id)
                    assignment_records.append(
                        {
                            "session_id": cycle.session_id,
                            "sample_index": cycle.sample_index,
                            "slot_id": slot,
                            "camera_role": role,
                            "raw_track_id": raw_track_id,
                            "stable_track_id": stable_id,
                            "timestamp_ms": timestamp_ms,
                            "bbox": [float(value) for value in track["bbox"]],
                            "source_frame_size": [int(value) for value in source_size],
                        }
                    )
                    normalized = _AppearanceTrackletStabilizer._normalized(
                        np.asarray(embedding, dtype=np.float32)
                    )
                    gallery = galleries[(slot, stable_id)]
                    if (
                        not gallery
                        or float(np.dot(normalized, gallery[-1])) < 0.9995
                    ):
                        gallery.append(np.ascontiguousarray(normalized))
                        if len(gallery) > 5:
                            del gallery[: len(gallery) - 5]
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

            reconciler.active_track_keys = {
                (observation.slot_id, observation.track_id) for observation in observations
            }
            evidence = transition.observe(
                observations,
                timestamp_ms=cycle.cycle_monotonic_ms,
                observed_slots=observed_slots,
            )
            all_evidence.extend(evidence)
            ready = _release_delayed_emergence_evidence(
                evidence,
                now_ms=cycle.cycle_monotonic_ms,
                delay_ms=decision_delay_ms,
                pending=delayed,
            )
            reconciler.advance(cycle.cycle_monotonic_ms)
            reconciler.observe_many(ready)

        flush_timestamp = last_timestamp + transition.missing_after_ms
        flushed = transition.flush(flush_timestamp)
        all_evidence.extend(flushed)
        reconciler.active_track_keys = set()
        ready = _release_delayed_emergence_evidence(
            flushed,
            now_ms=flush_timestamp,
            delay_ms=decision_delay_ms,
            pending=delayed,
        )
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
            reconciler.advance(final_release)
            reconciler.observe_many(ready)
        reconciler.advance(
            last_timestamp
            + policy.pending_ttl_ms
            + transition.missing_after_ms
            + decision_delay_ms
            + 1.0
        )
    finally:
        video.close()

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
        "frames_with_tracks": frames_with_tracks,
        "appearance_crop_count": crop_count,
        "clock_mapping": mapping,
        "evidence": [asdict(item) for item in all_evidence],
        "confirmed_events": [_event_payload(event, offset) for event in confirmed],
        "all_events": [_event_payload(event, offset) for event in reconciler.events],
        "pair_diagnostics": reconciler.pair_diagnostics,
        "evidence_track_assignments": [
            item
            for item in assignment_records
            if (str(item["slot_id"]), int(item["stable_track_id"])) in evidence_track_ids
        ],
    }


def _score(
    truth: Mapping[str, Any],
    sessions: Mapping[str, Session],
    unit_reports: Sequence[Mapping[str, Any]],
    plan: Mapping[str, Any],
) -> dict[str, Any]:
    crossings = {str(item["truth_id"]): item for item in truth["crossings"]}
    matched_truth: set[str] = set()
    matched_events: set[tuple[int, int]] = set()
    wrong_direction: list[dict[str, Any]] = []
    false_negative_events: list[dict[str, Any]] = []
    matches: list[dict[str, Any]] = []

    for unit_index, report in enumerate(unit_reports):
        events = list(report["confirmed_events"])
        unit = report["unit"]
        truth_ids = list(unit["positive_truth_ids"])
        for truth_id in truth_ids:
            crossing = crossings[truth_id]
            truth_interval = _interval(str(crossing["time_window_local"]))
            compatible: list[tuple[float, int, Mapping[str, Any]]] = []
            for event_index, event in enumerate(events):
                if (unit_index, event_index) in matched_events:
                    continue
                event_interval = (
                    _parse_datetime(event["wall_interval_utc"][0]),
                    _parse_datetime(event["wall_interval_utc"][1]),
                )
                if not _overlaps(event_interval, truth_interval):
                    continue
                if str(event["direction"]) != str(crossing["direction"]):
                    wrong_direction.append(
                        {
                            "truth_id": truth_id,
                            "event": event,
                        }
                    )
                    continue
                truth_mid = (truth_interval[0].timestamp() + truth_interval[1].timestamp()) * 0.5
                event_mid = (event_interval[0].timestamp() + event_interval[1].timestamp()) * 0.5
                compatible.append((abs(event_mid - truth_mid), event_index, event))
            if compatible:
                _, event_index, event = min(compatible, key=lambda item: (item[0], item[1]))
                matched_truth.add(truth_id)
                matched_events.add((unit_index, event_index))
                matches.append({"truth_id": truth_id, "event": event})

        for target_session_id in unit["negative_session_ids"]:
            target_session = sessions[str(target_session_id)]
            target_interval = (target_session.started_at, target_session.finished_at)
            for event_index, event in enumerate(events):
                event_interval = (
                    _parse_datetime(event["wall_interval_utc"][0]),
                    _parse_datetime(event["wall_interval_utc"][1]),
                )
                if _overlaps(event_interval, target_interval):
                    false_negative_events.append(
                        {
                            "session_id": target_session_id,
                            "event": event,
                        }
                    )

    misses = [truth_id for truth_id in crossings if truth_id not in matched_truth]
    false_events = wrong_direction + false_negative_events
    true_positive = len(matched_truth)
    predictions = true_positive + len(false_events)
    precision = true_positive / max(1, predictions)
    recall = true_positive / max(1, len(crossings))
    known_easy_truth_ids = {"manual-69-entry", "manual-109-entry"}
    acceptance = plan["pilot_acceptance"]
    checks = {
        "minimum_reviewed_true_crossings": len(crossings)
        >= int(acceptance["minimum_reviewed_true_crossings"]),
        "minimum_reviewed_crowded_noncrossing_clips": len(truth["noncrossing_targets"])
        >= int(acceptance["minimum_reviewed_crowded_noncrossing_clips"]),
        "candidate_wrong_person_or_wrong_direction_events": len(wrong_direction)
        <= int(acceptance["candidate_wrong_person_or_wrong_direction_events"]),
        "candidate_precision_minimum": precision >= float(acceptance["candidate_precision_minimum"]),
        "candidate_recall_minimum": recall >= float(acceptance["candidate_recall_minimum"]),
        "known_easy_entries_must_both_be_detected": known_easy_truth_ids <= matched_truth,
    }
    return {
        "truth_crossings": len(crossings),
        "reviewed_noncrossing_targets": len(truth["noncrossing_targets"]),
        "true_positive": true_positive,
        "false_events": len(false_events),
        "wrong_direction_events": len(wrong_direction),
        "negative_target_false_events": len(false_negative_events),
        "precision": precision,
        "recall": recall,
        "matches": matches,
        "misses": misses,
        "wrong_direction": wrong_direction,
        "negative_false_events": false_negative_events,
        "acceptance_checks": checks,
        "pilot_pass": all(checks.values()),
    }


def evaluate(
    *,
    media_root: Path,
    plan_path: Path,
    truth_path: Path,
    candidate_path: Path,
    config_path: Path,
    model_path: Path,
    limit_units: int | None = None,
    unit_index: int | None = None,
) -> dict[str, Any]:
    plan = json.loads(plan_path.read_text(encoding="utf-8-sig"))
    truth = json.loads(truth_path.read_text(encoding="utf-8-sig"))
    candidate = json.loads(candidate_path.read_text(encoding="utf-8-sig"))
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    if not truth.get("frozen_before_candidate_replay"):
        raise RuntimeError("truth artifact is not marked frozen before candidate replay")
    if candidate.get("candidate_id") != plan["candidate"]["candidate_id"]:
        raise RuntimeError("candidate does not match frozen real-pilot plan")
    if not candidate.get("do_not_tune_on_transfer"):
        raise RuntimeError("candidate is not marked do-not-tune")

    sessions = _load_sessions(media_root)
    units = _make_units(truth, sessions)
    if unit_index is not None:
        index = int(unit_index)
        if index < 0 or index >= len(units):
            raise IndexError(f"unit index {index} outside 0..{len(units) - 1}")
        units = [units[index]]
    elif limit_units is not None:
        units = units[: max(0, int(limit_units))]
    sessions_by_group: dict[str, list[Session]] = defaultdict(list)
    for session in sessions.values():
        sessions_by_group[session.group_id].append(session)

    encoder = PersonViTEncoder(model_path)
    reports = [
        _replay_unit(
            unit,
            group_sessions=sessions_by_group[unit.group_id],
            plan=plan,
            candidate=candidate,
            config=config,
            encoder=encoder,
        )
        for unit in units
    ]
    partial = limit_units is not None or unit_index is not None
    score = None if partial else _score(truth, sessions, reports, plan)
    return {
        "schema_version": 1,
        "evaluation_id": plan["evaluation_id"],
        "purpose": "frozen finalist replay on independently reviewed Sep-4 real recordings",
        "candidate": {
            "path": str(candidate_path),
            "sha256": _sha256(candidate_path),
            "candidate_id": candidate["candidate_id"],
            "parameters": {
                "local_appearance": candidate["local_appearance"],
                "passage_pairing": candidate["passage_pairing"],
                "implicit_frozen_gallery_defaults": {
                    "gallery_size": 5,
                    "gallery_novelty_similarity": 0.9995,
                },
            },
        },
        "truth": {
            "path": str(truth_path),
            "sha256": _sha256(truth_path),
            "crossings": len(truth["crossings"]),
            "noncrossing_targets": len(truth["noncrossing_targets"]),
        },
        "appearance_model": encoder.metadata,
        "appearance_runtime": {
            "inference_calls": encoder.inference_calls,
            "inference_images": encoder.inference_images,
        },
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
        "--plan",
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
        default=Path("output/experiments/passage_research/finalist_candidate_v1.json"),
    )
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("output/soma_personvit/personvit_vits16_ain_unified_aug_n.onnx"),
    )
    parser.add_argument("--limit-units", type=int)
    parser.add_argument("--unit-index", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(
        media_root=args.media_root,
        plan_path=args.plan,
        truth_path=args.truth,
        candidate_path=args.candidate,
        config_path=args.config,
        model_path=args.model,
        limit_units=args.limit_units,
        unit_index=args.unit_index,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"score": report["score"], "appearance_runtime": report["appearance_runtime"]}, indent=2))


if __name__ == "__main__":
    main()
