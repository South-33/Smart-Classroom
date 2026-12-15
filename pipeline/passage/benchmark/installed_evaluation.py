from __future__ import annotations
from collections import Counter
from copy import deepcopy
import gzip
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence
import torch
from pipeline.passage.event_history import events_since
from pipeline.passage.scene_crossing import (
    DECISION_DELAY_MS,
    EVENT_SUPPORT_LOOKBACK_MS,
    EVENT_SUPPORT_MAX_DELAY_MS,
    EVENT_SUPPORT_ROLE_QUANTIZATION_MS,
    EVENT_SUPPORT_ROLE_SLACK_MS,
    SAMPLE_PERIOD_MS,
    SceneCrossingDirectionalModel,
    SceneCrossingRuntime,
)
from pipeline.passage.benchmark.installed_replay import (
    _master_seconds_to_role_seconds,
    _timing_report,
)
from pipeline.passage.training.runtime_tape import RuntimeTape, SettledEvent, recorded_runtime_tape
from pipeline.passage.training.runtime_replay import (
    extend_bounded_snapshot_history,
    replay_runtime_tape,
    settled_events_from_snapshot,
)
from pipeline.passage.training.source_binding import (
    require_stable_source_binding,
    sha256_file,
    source_bindings,
)


CAMERA_ROLES = {"A": "inside", "B": "outside"}


def map_reviewed_intervals_to_capture_time(
    truth: Mapping[str, Any], frame_times_seconds: Sequence[float],
) -> dict[str, Any]:
    """Map saved-video review intervals to their original camera clock."""
    if not frame_times_seconds or any(
        left > right for left, right in zip(frame_times_seconds, frame_times_seconds[1:])
    ):
        raise ValueError("Review scoring requires ordered source frame times")
    fps = float(truth["source_videos"]["inside"]["fps"])

    def capture_seconds(media_seconds: float) -> float:
        position = media_seconds * fps
        last = len(frame_times_seconds) - 1
        if position >= last or last == 0:
            # The last frame holds for one video tick, not a repeat of the last gap.
            return frame_times_seconds[last] + (position - last) / fps
        index = max(0, math.floor(position))
        first, second = frame_times_seconds[index:index + 2]
        return first + (position - index) * (second - first)

    result = deepcopy(truth)
    for key in ("events", "hard_negative_intervals", "reviewed_intervals"):
        for interval in result.get(key) or []:
            for edge in ("start_seconds", "end_seconds"):
                interval[edge] = capture_seconds(float(interval[edge]))
    return result


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    rows: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(row)
    return rows


def _review_edge_tolerance_seconds(truth: Mapping[str, Any]) -> float:
    source_videos = truth.get("source_videos")
    if not isinstance(source_videos, Mapping):
        return 0.0
    frame_seconds = []
    for source in source_videos.values():
        if not isinstance(source, Mapping):
            continue
        fps = float(source.get("fps") or 0.0)
        if math.isfinite(fps) and fps > 0.0:
            frame_seconds.append(1.0 / fps)
    return max(frame_seconds, default=0.0)


def _settled_event_truth_status(
    event: SettledEvent,
    truth: Mapping[str, Any],
) -> dict[str, Any]:
    """Join reviewed truth to one already-settled anonymous event.

    Positive event intervals and hard-negative intervals are review coverage,
    not runtime inputs. Events outside both remain unlabelled rather than being
    silently treated as false positives.
    """

    evidence_seconds = [float(value) / 1000.0 for value in event.evidence_timestamps_ms]
    review_edge_tolerance_s = _review_edge_tolerance_seconds(truth)
    positive_matches: list[str] = []
    wrong_direction_matches: list[str] = []
    for truth_event in truth.get("events", []):
        start_s = float(truth_event["start_seconds"]) - review_edge_tolerance_s
        end_s = float(truth_event["end_seconds"]) + review_edge_tolerance_s
        if not any(start_s <= value <= end_s for value in evidence_seconds):
            continue
        event_id = str(truth_event["event_id"])
        if str(truth_event["direction"]) == event.direction:
            positive_matches.append(event_id)
        else:
            wrong_direction_matches.append(event_id)

    negative_matches: list[int] = []
    for index, interval in enumerate(truth.get("hard_negative_intervals", [])):
        start_s = float(interval["start_seconds"])
        end_s = float(interval["end_seconds"])
        if evidence_seconds and all(start_s <= value <= end_s for value in evidence_seconds):
            negative_matches.append(index)

    if positive_matches:
        status = "positive_candidate"
    elif wrong_direction_matches:
        status = "wrong_direction_candidate"
    elif negative_matches:
        status = "reviewed_negative"
    else:
        status = "unlabelled"
    return {
        "status": status,
        "positive_matches": positive_matches,
        "wrong_direction_matches": wrong_direction_matches,
        "negative_matches": negative_matches,
        "review_edge_tolerance_ms": round(review_edge_tolerance_s * 1000.0, 6),
    }


def _score_settled_events(
    events: Sequence[SettledEvent],
    truth: Mapping[str, Any],
) -> dict[str, Any]:
    """Score settled events only where human review establishes event truth."""

    rows: list[dict[str, Any]] = []
    for index, event in enumerate(events):
        truth_status = _settled_event_truth_status(event, truth)
        row = {
            "direction": event.direction,
            "emitted_at_ms": round(float(event.emitted_at_ms), 6),
            "evidence_ids": list(event.evidence_ids),
            "evidence_timestamps_ms": [round(float(value), 6) for value in event.evidence_timestamps_ms],
            "settlement": event.settlement,
            **truth_status,
        }
        rows.append(row)
    truth_by_id = {str(event["event_id"]): event for event in truth.get("events", [])}
    def distance(index: int, event_id: str) -> float:
        event = truth_by_id[event_id]
        midpoint = 500.0 * (float(event["start_seconds"]) + float(event["end_seconds"]))
        return min(abs(float(at) - midpoint) for at in events[index].evidence_timestamps_ms)

    candidates = {index: sorted(row["positive_matches"], key=lambda event_id: (distance(index, event_id), event_id))
                  for index, row in enumerate(rows) if row["positive_matches"]}
    assigned: dict[str, int] = {}
    def match(index: int, visited: set[str]) -> bool:
        # Augmenting paths preserve maximum cardinality when review intervals overlap.
        for event_id in candidates[index]:
            if event_id in visited:
                continue
            visited.add(event_id)
            if event_id not in assigned or match(assigned[event_id], visited):
                assigned[event_id] = index
                return True
        return False
    for index in sorted(candidates, key=lambda index: (len(candidates[index]),
                        min(distance(index, event_id) for event_id in candidates[index]), events[index].emitted_at_ms, index)):
        match(index, set())
    matched_event_indices = set(assigned.values())
    matched_truth_ids = set(assigned)
    duplicate_indices = set(candidates) - matched_event_indices
    for event_id, index in assigned.items():
        rows[index]["matched_truth_event_id"] = event_id

    false_event_indices = {
        index
        for index, row in enumerate(rows)
        if row["status"] in {"reviewed_negative", "wrong_direction_candidate"}
    } | duplicate_indices
    wrong_direction_indices = {
        index for index, row in enumerate(rows) if row["status"] == "wrong_direction_candidate"
    }
    unlabelled_indices = {
        index for index, row in enumerate(rows) if row["status"].startswith("unlabelled")
    }
    ambiguous_indices = {
        index for index, row in enumerate(rows) if row["status"].startswith("ambiguous_")
    }
    for index, row in enumerate(rows):
        if index in matched_event_indices:
            row["outcome"] = "tp"
        elif index in duplicate_indices:
            row["outcome"] = "duplicate"
        elif index in wrong_direction_indices:
            row["outcome"] = "wrong_direction"
        elif index in false_event_indices:
            row["outcome"] = "fp"
        elif index in ambiguous_indices:
            row["outcome"] = "ambiguous"
        else:
            row["outcome"] = "unlabelled"

    truth_events = list(truth.get("events", []))
    tp = len(matched_event_indices)
    fp = len(false_event_indices)
    fn = len(truth_events) - len(matched_truth_ids)
    scored_emitted = tp + fp
    return {
        "matching_policy": "one_to_one_reviewed_direction_and_evidence_time",
        "truth_events": len(truth_events),
        "emitted_events": len(events),
        "scored_emitted_events": scored_emitted,
        "unlabelled_emitted_events": len(unlabelled_indices),
        "ambiguous_emitted_events": len(ambiguous_indices),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "duplicates": len(duplicate_indices),
        "wrong_direction": len(wrong_direction_indices),
        "review_edge_tolerance_ms": round(
            _review_edge_tolerance_seconds(truth) * 1000.0,
            6,
        ),
        "precision_on_reviewed_event_coverage": (
            round(tp / scored_emitted, 6) if scored_emitted else None
        ),
        "recall": round(tp / len(truth_events), 6) if truth_events else None,
        "zero_reviewed_event_errors": fp == 0 and fn == 0,
        "events": rows,
        "missed_truth_event_ids": sorted(set(truth_by_id) - matched_truth_ids),
    }


def _require_complete_source_trace(
    rows: Sequence[Mapping[str, Any]],
    *,
    truth: Mapping[str, Any],
    slot_id: str,
    role: str,
    trace_path: Path,
) -> None:
    """Reject interrupted or non-contiguous replay traces before real scoring."""

    source_videos = truth.get("source_videos")
    source = source_videos.get(role) if isinstance(source_videos, Mapping) else None
    if not isinstance(source, Mapping) or source.get("frames") is None:
        raise ValueError(
            f"installed Passage ground truth is missing source_videos.{role}.frames"
        )
    expected_frames = int(source["frames"])
    if len(rows) != expected_frames:
        raise ValueError(
            "installed Passage replay trace is incomplete: "
            f"camera={slot_id} role={role} expected_rows={expected_frames} "
            f"actual_rows={len(rows)} path={trace_path}"
        )
    for expected_index, row in enumerate(rows):
        camera_root = row.get(slot_id)
        camera_root = camera_root if isinstance(camera_root, Mapping) else {}
        actual_index = int(camera_root.get("frame_index", row.get("sample_index", -1)))
        if actual_index != expected_index:
            raise ValueError(
                "installed Passage replay trace is not contiguous: "
                f"camera={slot_id} role={role} expected_frame={expected_index} "
                f"actual_frame={actual_index} path={trace_path}"
            )


def _require_replay_report_binding(
    *,
    trace_dir: Path,
    truth: Mapping[str, Any],
    report: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Bind real scoring to the replay receipt and its exact reviewed sources."""

    report_path = trace_dir / "report.json"
    if not report_path.is_file():
        raise FileNotFoundError(
            f"missing installed Passage replay receipt: {report_path}"
        )
    report = report if report is not None else json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(report, Mapping):
        raise ValueError(f"installed Passage replay receipt must be a JSON object: {report_path}")

    truth_session_id = str(truth.get("session_id") or "")
    report_session_id = str(report.get("session_id") or "")
    if truth_session_id and report_session_id != truth_session_id:
        raise ValueError(
            "installed Passage replay receipt session mismatch: "
            f"truth={truth_session_id!r} receipt={report_session_id!r} path={report_path}"
        )

    truth_sources = truth.get("source_videos")
    report_sources = report.get("sources")
    if not isinstance(truth_sources, Mapping) or not isinstance(report_sources, Mapping):
        raise ValueError(
            f"installed Passage replay receipt is missing source bindings: {report_path}"
        )
    cameras = report.get("cameras")
    cameras = cameras if isinstance(cameras, Mapping) else {}
    for slot_id, role in CAMERA_ROLES.items():
        expected = truth_sources.get(role)
        actual = report_sources.get(role)
        if not isinstance(expected, Mapping) or not isinstance(actual, Mapping):
            raise ValueError(
                f"installed Passage replay receipt is missing {role} source binding: {report_path}"
            )
        expected_frames = int(expected.get("frames", -1))
        actual_frames = int(actual.get("frames", -1))
        if expected_frames < 0 or actual_frames != expected_frames:
            raise ValueError(
                "installed Passage replay receipt frame binding mismatch: "
                f"role={role} truth={expected_frames} receipt={actual_frames} path={report_path}"
            )
        expected_fps = float(expected.get("fps", 0.0))
        actual_fps = float(actual.get("fps", 0.0))
        if expected_fps <= 0.0 or not math.isclose(actual_fps, expected_fps, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(
                "installed Passage replay receipt FPS binding mismatch: "
                f"role={role} truth={expected_fps} receipt={actual_fps} path={report_path}"
            )
        expected_sha256 = str(expected.get("sha256") or "")
        actual_sha256 = str(actual.get("sha256") or "")
        if not expected_sha256 or actual_sha256 != expected_sha256:
            raise ValueError(
                "installed Passage replay receipt source hash mismatch: "
                f"role={role} path={report_path}"
            )
        camera = cameras.get(slot_id)
        if not isinstance(camera, Mapping):
            raise ValueError(
                f"installed Passage replay receipt is missing camera {slot_id}: {report_path}"
            )
        if report.get("origin") == "recorded_person_metadata":
            trace_path = trace_dir / f"camera_{slot_id}.samples.jsonl.gz"
            if sha256_file(trace_path) != camera.get("sha256"):
                raise ValueError("frozen observation bytes differ from their receipt")
        if int(camera.get("source_frames", -1)) != expected_frames:
            raise ValueError(
                "installed Passage replay receipt camera frame mismatch: "
                f"camera={slot_id} expected={expected_frames} path={report_path}"
            )
        if str(camera.get("trace_file") or "") != f"camera_{slot_id}.samples.jsonl.gz":
            raise ValueError(
                "installed Passage replay receipt trace binding mismatch: "
                f"camera={slot_id} path={report_path}"
            )

    return {"path": str(report_path), "sha256": sha256_file(report_path)}


def _combined_recorded_runtime_tape(
    *,
    trace_dir: Path,
    truth: Mapping[str, Any],
    normalize_legacy_to_master: bool,
    use_recorded_clock: bool,
) -> tuple[RuntimeTape, dict[str, Any], Mapping[str, Any]]:
    observations = []
    boundaries = []
    censored_births: set[tuple[str, int]] = set()
    camera_samples = []
    crosses_engine_restart = False
    bindings: dict[str, Any] = {}
    aligned_truth = truth
    for slot_id, role in CAMERA_ROLES.items():
        trace_path = trace_dir / f"camera_{slot_id}.samples.jsonl.gz"
        if not trace_path.is_file():
            raise FileNotFoundError(f"missing installed Passage replay trace: {trace_path}")
        rows = _load_jsonl(trace_path)
        _require_complete_source_trace(
            rows,
            truth=truth,
            slot_id=slot_id,
            role=role,
            trace_path=trace_path,
        )
        if normalize_legacy_to_master:
            rows = _legacy_master_aligned_rows(
                rows,
                slot_id=slot_id,
                role=role,
                truth=truth,
            )
        if use_recorded_clock and role == "inside":
            # An unavailable detector still has a saved frame. Map review
            # intervals before the replay adapter removes unusable evidence.
            timestamps = [row[slot_id].get("captured_at_ns") for row in rows]
            if any(not isinstance(ns, int) for ns in timestamps):
                raise ValueError("Missing inside frame time in recorded Passage review")
            aligned_truth = map_reviewed_intervals_to_capture_time(
                truth, [ns / 1_000_000_000 for ns in timestamps],
            )
        tape = recorded_runtime_tape(rows, camera_roles={slot_id: role})
        observations.extend(tape.observations)
        boundaries.extend(tape.boundaries)
        censored_births.update(tape.censored_births)
        camera_samples.extend(tape.camera_samples)
        crosses_engine_restart |= tape.crosses_engine_restart
        bindings[slot_id] = {
            "path": str(trace_path),
            "sha256": sha256_file(trace_path),
            "rows": len(rows),
            "timestamps_normalized_to_master": normalize_legacy_to_master,
        }
    return (
        RuntimeTape(
            observations=tuple(observations),
            boundaries=tuple(boundaries),
            censored_births=frozenset(censored_births),
            camera_samples=tuple(camera_samples),
            crosses_engine_restart=crosses_engine_restart,
        ),
        bindings,
        aligned_truth,
    )


def _legacy_master_aligned_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    slot_id: str,
    role: str,
    truth: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Resample one legacy camera trace onto the reviewed inside-video clock.

    Session4 was reviewed with normalized frame position, not a shared capture
    clock.  Joint-scene diagnostics must therefore replay the exact same offline
    alignment rather than merely relabel timestamps after source-frame batching.
    This helper is intentionally used only by the explicit legacy diagnostic
    path above.
    """

    source_by_frame: dict[int, Mapping[str, Any]] = {}
    for ordinal, row in enumerate(rows):
        track_root = row.get("tracks")
        track_root = track_root if isinstance(track_root, Mapping) else {}
        stream = track_root.get(slot_id)
        stream = stream if isinstance(stream, Mapping) else {}
        camera_root = row.get(slot_id)
        camera_root = camera_root if isinstance(camera_root, Mapping) else {}
        frame_index = int(
            stream.get(
                "frame_index",
                camera_root.get("frame_index", row.get("sample_index", ordinal)),
            )
        )
        source_by_frame[frame_index] = row

    master = truth["source_videos"]["inside"]
    source = truth["source_videos"][role]
    master_frames = int(master["frames"])
    master_fps = float(master["fps"])
    source_fps = float(source["fps"])
    output: list[dict[str, Any]] = []
    for master_index in range(master_frames):
        master_seconds = master_index / master_fps
        source_seconds = _master_seconds_to_role_seconds(
            master_seconds,
            role=role,
            truth=truth,
        )
        source_index = int(round(source_seconds * source_fps))
        raw = source_by_frame.get(source_index)
        if raw is None:
            raise ValueError(
                f"legacy Passage trace for camera {slot_id} is missing source frame "
                f"{source_index} required by master frame {master_index}"
            )

        row = deepcopy(dict(raw))
        timestamp_ms = master_seconds * 1_000.0
        captured_at_ns = int(round(timestamp_ms * 1_000_000.0))
        row["sample_index"] = master_index
        row["recorded_at_monotonic_ns"] = captured_at_ns

        camera_root = row.get(slot_id)
        if isinstance(camera_root, dict):
            camera_root["frame_index"] = master_index
            camera_root["captured_at_ns"] = captured_at_ns

        track_root = row.get("tracks")
        if isinstance(track_root, dict):
            stream = track_root.get(slot_id)
            if isinstance(stream, dict):
                stream["frame_index"] = master_index
                tracks = stream.get("tracks")
                if isinstance(tracks, list):
                    for track in tracks:
                        if not isinstance(track, dict):
                            continue
                        track["frame_index"] = master_index
                        track["timestamp_ms"] = timestamp_ms
        output.append(row)
    return output


class _SceneFeatureReplay:
    """Record the production clock and lifecycle actions before model scoring."""

    def __init__(self, runtime: SceneCrossingRuntime) -> None:
        self.features = runtime.features
        self.settle_ms = runtime.settle_ms
        self.frames: list[Any] = []
        self.actions: list[tuple[str, Any]] = []

    def observe_stream(self, **kwargs: Any) -> None:
        kwargs.pop("frame_index")
        edges = self.features.observe_stream(**kwargs)
        if edges:
            self.actions.append(("edges", edges))

    def advance(self, timestamp_ms: float) -> None:
        frame = self.features.advance(timestamp_ms)
        if frame is not None:
            self.actions.append(("frame", len(self.frames)))
            self.frames.append(frame)

    def flush(self, timestamp_ms: float) -> None:
        self.actions.append(("flush", timestamp_ms))

    def snapshot(self) -> dict[str, Any]:
        return {"events": []}


@torch.inference_mode()
def _replay_batched_scene(
    runtime: SceneCrossingRuntime,
    tape: RuntimeTape,
    *,
    on_advance=None,
    advance_period_ms: float | None = None,
) -> dict[str, Any]:
    """Batch a causal TCN while replaying all settlement actions in source order.

    Real observations remain evaluation-only. This changes offline execution,
    not the live worker, feature clock, neural receptive field or event policy.
    """

    capture = _SceneFeatureReplay(runtime)
    replay_runtime_tape(capture, tape, advance_period_ms=advance_period_ms)
    frames = capture.frames
    started = time.perf_counter()
    if frames:
        logits = runtime.model(
            torch.stack([frame.people for frame in frames]).unsqueeze(0),
            torch.stack([frame.people_mask for frame in frames]).unsqueeze(0),
            torch.stack([frame.camera_meta for frame in frames]).unsqueeze(0),
        )[0]
        probabilities = torch.sigmoid(logits).tolist()
    else:
        probabilities = []
    runtime.inference_seconds += time.perf_counter() - started
    for kind, value in capture.actions:
        if kind == "edges":
            runtime._record_support_endpoint_lifecycle(value)
        elif kind == "frame":
            frame = frames[value]
            runtime.sample_count += 1
            runtime.inference_count += 1
            runtime.settle_frame(frame, probabilities[value])
            if on_advance is not None:
                on_advance(frame.timestamp_ms, runtime.snapshot())
        else:
            runtime.flush(value)
            if on_advance is not None:
                on_advance(value, runtime.snapshot())
    return runtime.snapshot()


def evaluate_installed_scene_crossing(
    *,
    trace_dir: Path,
    ground_truth_path: Path,
    model_path: Path,
    fixed_feature_hz: float | None = None,
    event_transform: Callable[
        [Sequence[SettledEvent], Sequence[Mapping[str, Any]], SceneCrossingRuntime],
        Sequence[SettledEvent],
    ] | None = None,
) -> dict[str, Any]:
    runtime_source_sha256 = source_bindings(scored_runtime_only=True)
    truth = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    if not isinstance(truth, Mapping):
        raise ValueError("installed Passage ground truth must be a JSON object")
    replay_report = json.loads((trace_dir / "report.json").read_text(encoding="utf-8"))
    replay_report_binding = _require_replay_report_binding(
        trace_dir=trace_dir, truth=truth, report=replay_report,
    )
    timing = _timing_report(truth)
    normalize_legacy = False
    evidence_scope = "reviewed-real shared-clock evaluation"
    if not timing.get("cross_camera_timing_usable"):
        if str(timing.get("mode")) != "legacy_normalized_position":
            raise ValueError(
                "joint installed runtime evaluation requires usable cross-camera timing "
                "or the explicit legacy normalized-position diagnostic contract"
            )
        normalize_legacy = True
        evidence_scope = (
            "development diagnostic only; legacy normalized frame position mapped to "
            "the inside-video master timeline"
        )
    use_recorded_clock = replay_report.get("origin") == "recorded_person_metadata"
    tape, trace_bindings, truth = _combined_recorded_runtime_tape(
        trace_dir=trace_dir,
        truth=truth,
        normalize_legacy_to_master=normalize_legacy,
        use_recorded_clock=use_recorded_clock,
    )
    if use_recorded_clock:
        evidence_scope = "reviewed-real recorded person observations with original capture cadence"
    runtime = SceneCrossingRuntime(
        checkpoint_path=model_path,
        run_id=str(truth.get("session_id", "installed-scene-crossing")),
    )
    score_trace: list[dict[str, Any]] = []
    support_decision_trace: list[dict[str, Any]] = []
    support_edge_trace: list[dict[str, Any]] = []
    previous_support_decisions: list[dict[str, Any]] = []
    previous_support_edges: list[dict[str, Any]] = []
    last_sample_total = -1
    all_events: list[dict[str, Any]] = []
    seen_events = 0

    def capture_scores(_timestamp_ms: float, snapshot: Mapping[str, Any]) -> None:
        nonlocal last_sample_total, previous_support_decisions, previous_support_edges, seen_events
        history = snapshot.get("events") or ()
        total = int(snapshot.get("event_history_total", len(history)))
        all_events.extend(dict(event) for event in events_since(history, total, seen_events))
        seen_events = total
        current_decisions = [
            dict(row) for row in snapshot.get("recent_support_decisions") or ()
        ]
        current_edges = [
            dict(row) for row in snapshot.get("recent_support_edges") or ()
        ]
        _extend_bounded_history(
            support_decision_trace,
            previous_support_decisions,
            current_decisions,
        )
        _extend_bounded_history(
            support_edge_trace,
            previous_support_edges,
            current_edges,
        )
        previous_support_decisions = current_decisions
        previous_support_edges = current_edges
        sample_total = int(snapshot.get("sample_total", 0))
        latest = snapshot.get("latest_scores")
        if sample_total == last_sample_total or not isinstance(latest, Mapping):
            return
        last_sample_total = sample_total
        score_trace.append(dict(latest))

    advance_period_ms = (
        None if fixed_feature_hz is None else 1_000.0 / float(fixed_feature_hz)
    )
    batched = type(runtime.model) is SceneCrossingDirectionalModel
    replay = _replay_batched_scene if batched else replay_runtime_tape
    snapshot = replay(
        runtime,
        tape,
        on_advance=capture_scores,
        advance_period_ms=advance_period_ms,
    )
    snapshot["events"] = all_events
    events = settled_events_from_snapshot(
        snapshot,
        stream_id=str(truth.get("session_id", "installed-scene-crossing")),
    )
    require_stable_source_binding(runtime_source_sha256, scored_runtime_only=True)
    baseline_metrics = _score_settled_events(events, truth)
    if event_transform is not None:
        # The callback receives neural scores and settled outputs, never truth.
        # Both candidates are scored once against the same bound review scope.
        events = tuple(event_transform(events, tuple(score_trace), runtime))
        if any(not isinstance(event, SettledEvent) for event in events):
            raise TypeError("offline event_transform must return settled events")
        metrics = _score_settled_events(events, truth)
    else:
        metrics = baseline_metrics
    score_diagnostics = _scene_crossing_score_diagnostics(
        score_trace,
        truth=truth,
        thresholds=runtime.thresholds,
    )
    result = {
        "schema_version": 1,
        "purpose": "Evaluate complete anonymous joint-scene Passage runtime on reviewed installed traces",
        "session_id": str(truth.get("session_id", "")),
        "evidence_scope": evidence_scope,
        "privacy": (
            "camera-local TrackTrack boxes/confidence, bbox-normalized pose/missingness, "
            "association diagnostics, camera role and timing only"
        ),
        "timing": timing,
        "bindings": {
            "ground_truth": {
                "path": str(ground_truth_path),
                "sha256": sha256_file(ground_truth_path),
            },
            "model": {"path": str(model_path), "sha256": sha256_file(model_path)},
            "replay_report": replay_report_binding,
            "traces": trace_bindings,
            "runtime_source_sha256": runtime_source_sha256,
        },
        "runtime": {
            "mode": snapshot.get("mode"),
            "inference_backend": "causal_batch_evaluation" if batched else "streaming_evaluation",
            "fixed_feature_hz": fixed_feature_hz,
            "thresholds": snapshot.get("thresholds"),
            "sample_total": snapshot.get("sample_total"),
            "inference_total": snapshot.get("inference_total"),
            "inference_seconds": snapshot.get("inference_seconds"),
            "pending_boundary_evidence": snapshot.get("pending_boundary_evidence", 0),
            "event_support_policy": snapshot.get("event_support_policy"),
            "support_deferred_total": snapshot.get("support_deferred_total", 0),
            "support_confirmed_total": snapshot.get("support_confirmed_total", 0),
            "support_expired_total": snapshot.get("support_expired_total", 0),
            "counterflow_confirmed_total": snapshot.get("counterflow_confirmed_total", 0),
            "recent_support_decisions": list(
                snapshot.get("recent_support_decisions") or ()
            ),
            "recent_support_edges": list(snapshot.get("recent_support_edges") or ()),
            "active_track_buffers": snapshot.get("active_track_buffers", 0),
            "emitted_event_diagnostics": list(snapshot.get("events") or ()),
        },
        "metrics": metrics,
        "score_diagnostics": score_diagnostics,
        "support_diagnostics": _scene_crossing_support_diagnostics(
            support_decision_trace,
            support_edge_trace,
            score_diagnostics=score_diagnostics,
            missed_truth_event_ids=metrics.get("missed_truth_event_ids") or (),
        ),
        "observation_diagnostics": _scene_crossing_observation_diagnostics(
            tape,
            truth=truth,
        ),
        "limits": [
            "Reviewed truth is joined only after the runtime emits anonymous events.",
            "No seed, epoch, threshold or model weight is selected from this installed-camera result.",
            (
                "This session is diagnostic-only because the legacy camera pair is aligned by normalized frame position, not capture-time synchronization."
                if normalize_legacy
                else "The ground-truth timing receipt permits cross-camera event scoring."
            ),
            "Events outside reviewed positive or hard-negative intervals remain explicitly unlabelled.",
        ],
    }
    if event_transform is not None:
        result["baseline_metrics"] = baseline_metrics
    return result


def _extend_bounded_history(
    output: list[dict[str, Any]],
    previous: Sequence[Mapping[str, Any]],
    current: Sequence[Mapping[str, Any]],
) -> None:
    """Recover newly appended rows from a bounded runtime history snapshot."""
    extend_bounded_snapshot_history(output, previous, current)


def _scene_crossing_support_diagnostics(
    decisions: Sequence[Mapping[str, Any]],
    edges: Sequence[Mapping[str, Any]],
    *,
    score_diagnostics: Mapping[str, Any],
    missed_truth_event_ids: Sequence[str],
) -> dict[str, Any]:
    """Retain causal support evidence for reviewed misses without tuning on it."""
    missed = {str(event_id) for event_id in missed_truth_event_ids}
    role_slack_ms = float(EVENT_SUPPORT_ROLE_SLACK_MS + EVENT_SUPPORT_ROLE_QUANTIZATION_MS)
    rows: list[dict[str, Any]] = []
    for score_row in score_diagnostics.get("truth_events") or ():
        event_id = str(score_row.get("event_id") or "")
        if event_id not in missed:
            continue
        direction = str(score_row.get("direction") or "")
        peak = score_row.get("peak")
        if not isinstance(peak, Mapping):
            rows.append(
                {
                    "event_id": event_id,
                    "direction": direction,
                    "peak": None,
                    "matching_decisions": [],
                    "competing_decisions": [],
                    "source_departures": [],
                    "destination_arrivals": [],
                }
            )
            continue

        evidence_ms = float(peak["evidence_timestamp_ms"])
        source_role = "outside" if direction == "entry" else "inside"
        destination_role = "inside" if direction == "entry" else "outside"
        matching_decisions = [
            dict(row)
            for row in decisions
            if str(row.get("direction") or "") == direction
            and abs(float(row.get("evidence_timestamp_ms", math.inf)) - evidence_ms)
            <= float(SAMPLE_PERIOD_MS) + 1e-6
        ]
        competing_decisions = [
            dict(row)
            for row in decisions
            if str(row.get("direction") or "") == direction
            and evidence_ms - float(EVENT_SUPPORT_MAX_DELAY_MS) - 1e-9
            <= float(row.get("evidence_timestamp_ms", math.inf))
            <= evidence_ms + float(EVENT_SUPPORT_MAX_DELAY_MS) + 1e-9
            and row not in matching_decisions
        ]
        source_departures = [
            dict(row)
            for row in edges
            if str(row.get("role") or "") == source_role
            and str(row.get("kind") or "") == "departure"
            and evidence_ms - float(EVENT_SUPPORT_LOOKBACK_MS) - 1e-9
            <= float(row.get("timestamp_ms", math.inf))
            <= evidence_ms + role_slack_ms + 1e-9
        ]
        destination_arrivals = [
            dict(row)
            for row in edges
            if str(row.get("role") or "") == destination_role
            and str(row.get("kind") or "") == "arrival"
            and evidence_ms - role_slack_ms - 1e-9
            <= float(row.get("timestamp_ms", math.inf))
            <= evidence_ms + float(EVENT_SUPPORT_MAX_DELAY_MS) + 1e-9
        ]
        rows.append(
            {
                "event_id": event_id,
                "direction": direction,
                "peak": dict(peak),
                "matching_decisions": matching_decisions,
                "competing_decisions": competing_decisions,
                "source_departures": source_departures,
                "destination_arrivals": destination_arrivals,
            }
        )
    return {
        "evidence_scope": "diagnostic_only_reviewed_misses",
        "history_capture": "full_replay_recovered_from_bounded_runtime_snapshots",
        "truth_events": rows,
    }


def _scene_crossing_score_diagnostics(
    scores: Sequence[Mapping[str, Any]],
    *,
    truth: Mapping[str, Any],
    thresholds: Sequence[Any],
) -> dict[str, Any]:
    """Summarize fixed-checkpoint scores around reviewed real intervals."""

    delay_ms = float(DECISION_DELAY_MS)

    def threshold(*, lane_index: int, direction: str) -> float:
        direction_index = 0 if direction == "entry" else 1
        if thresholds and isinstance(thresholds[0], Sequence) and not isinstance(
            thresholds[0], (str, bytes)
        ):
            return float(thresholds[lane_index][direction_index])
        # Legacy single-lane diagnostics used one threshold per direction.
        return float(thresholds[direction_index])

    def peak(
        *,
        direction: str,
        start_seconds: float,
        end_seconds: float,
    ) -> dict[str, Any] | None:
        key = f"{direction}_probability"
        start_ms = 1_000.0 * float(start_seconds) + delay_ms
        end_ms = 1_000.0 * float(end_seconds) + delay_ms
        candidates = [
            row
            for row in scores
            if start_ms - 1e-9 <= float(row["timestamp_ms"]) <= end_ms + 1e-9
        ]
        if not candidates:
            return None
        winner = max(candidates, key=lambda row: float(row[key]))
        result = {
            "score_timestamp_ms": float(winner["timestamp_ms"]),
            "evidence_timestamp_ms": round(
                float(winner["timestamp_ms"]) - delay_ms, 3
            ),
            "probability": float(winner[key]),
            "threshold": threshold(lane_index=0, direction=direction),
            "inside_people": int(winner["inside_people"]),
            "outside_people": int(winner["outside_people"]),
        }
        overflow_key = f"{direction}_overflow_probability"
        overflow_candidates = [row for row in candidates if overflow_key in row]
        if overflow_candidates:
            overflow_winner = max(
                overflow_candidates,
                key=lambda row: float(row[overflow_key]),
            )
            result["overflow_peak"] = {
                "score_timestamp_ms": float(overflow_winner["timestamp_ms"]),
                "evidence_timestamp_ms": round(
                    float(overflow_winner["timestamp_ms"]) - delay_ms, 3
                ),
                "probability": float(overflow_winner[overflow_key]),
                "threshold": threshold(lane_index=1, direction=direction),
                "inside_people": int(overflow_winner["inside_people"]),
                "outside_people": int(overflow_winner["outside_people"]),
            }
        return result

    truth_rows = []
    for event in truth.get("events", []):
        direction = str(event["direction"])
        truth_rows.append(
            {
                "event_id": str(event["event_id"]),
                "direction": direction,
                "peak": peak(
                    direction=direction,
                    start_seconds=float(event["start_seconds"]),
                    end_seconds=float(event["end_seconds"]),
                ),
            }
        )

    negative_rows = []
    for index, interval in enumerate(truth.get("hard_negative_intervals", [])):
        negative_rows.append(
            {
                "interval_index": index,
                "description": str(interval.get("description", "")),
                "entry_peak": peak(
                    direction="entry",
                    start_seconds=float(interval["start_seconds"]),
                    end_seconds=float(interval["end_seconds"]),
                ),
                "exit_peak": peak(
                    direction="exit",
                    start_seconds=float(interval["start_seconds"]),
                    end_seconds=float(interval["end_seconds"]),
                ),
            }
        )
    return {
        "evidence_scope": "diagnostic_only_fixed_checkpoint_scores",
        "decision_delay_ms": delay_ms,
        "truth_events": truth_rows,
        "hard_negative_intervals": negative_rows,
    }


def _scene_crossing_observation_diagnostics(
    tape: RuntimeTape,
    *,
    truth: Mapping[str, Any],
) -> dict[str, Any]:
    """Summarize anonymous person-stack observability around reviewed intervals."""

    def summarize(start_ms: float, end_ms: float) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for role in CAMERA_ROLES.values():
            samples = [
                sample
                for sample in tape.camera_samples
                if sample.camera_role == role
                and start_ms - 1e-9 <= sample.timestamp_ms <= end_ms + 1e-9
            ]
            observations = [
                row
                for row in tape.observations
                if str(row["camera_role"]) == role
                and start_ms - 1e-9 <= float(row["timestamp_ms"]) <= end_ms + 1e-9
            ]
            occupied_frames = {
                (str(row["slot_id"]), int(row["frame_index"])) for row in observations
            }
            counts: Counter[tuple[str, int]] = Counter(
                (str(row["slot_id"]), int(row["frame_index"])) for row in observations
            )
            result[role] = {
                "camera_samples": len(samples),
                "samples_with_people": len(occupied_frames),
                "max_people": max(counts.values(), default=0),
                "distinct_local_track_ids": sorted(
                    {int(row["local_track_id"]) for row in observations}
                ),
                "first_observation_ms": (
                    round(min(float(row["timestamp_ms"]) for row in observations), 3)
                    if observations
                    else None
                ),
                "last_observation_ms": (
                    round(max(float(row["timestamp_ms"]) for row in observations), 3)
                    if observations
                    else None
                ),
            }
        return result

    def interval_row(
        *,
        start_seconds: float,
        end_seconds: float,
    ) -> dict[str, Any]:
        start_ms = 1_000.0 * float(start_seconds)
        end_ms = 1_000.0 * float(end_seconds)
        return {
            "evidence_window": summarize(start_ms, end_ms),
            "delayed_score_window": summarize(
                start_ms + float(DECISION_DELAY_MS),
                end_ms + float(DECISION_DELAY_MS),
            ),
        }

    return {
        "evidence_scope": "diagnostic_only_anonymous_person_stack",
        "truth_events": [
            {
                "event_id": str(event["event_id"]),
                "direction": str(event["direction"]),
                **interval_row(
                    start_seconds=float(event["start_seconds"]),
                    end_seconds=float(event["end_seconds"]),
                ),
            }
            for event in truth.get("events", [])
        ],
        "hard_negative_intervals": [
            {
                "interval_index": index,
                "description": str(interval.get("description", "")),
                **interval_row(
                    start_seconds=float(interval["start_seconds"]),
                    end_seconds=float(interval["end_seconds"]),
                ),
            }
            for index, interval in enumerate(truth.get("hard_negative_intervals", []))
        ],
    }
