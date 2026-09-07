"""Protocol-safe acceptance scoring for the frozen controlled real passage holdout.

The controlled holdout differs from the older Sep-4 development replay in two
important ways:

* every crossing/noncrossing bout is reviewed exhaustively before candidate
  replay, so every unmatched confirmed candidate event is a false event; and
* wrong-person linkage is prediction-specific and must be reviewed after truth
  is frozen.  A run cannot pass until every emitted event has that linkage
  review.

Replay uses the production ``V30PassageRuntime`` directly.  The older V8/V20
research harness is used only as a candidate-independent PersonViT crop cache;
it does not own passage decisions.  Production code and root configuration are
not changed by this evaluator.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import median
from typing import Any, Mapping, Sequence

from .real_recording_candidate_replay import (
    Session,
    _interval,
    _load_sessions,
    _make_units,
    _overlaps,
    _parse_datetime,
    _session_samples,
    _sha256,
)
from .real_recording_v8_replay import (
    _load_embedding_cache,
    build_embedding_cache,
)
from .controlled_v30_replay import (
    production_v30_runtime_config,
    replay_unit_v30,
    validate_v30_candidate_binding,
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _event_key(unit: Mapping[str, Any], event: Mapping[str, Any]) -> str:
    return f"{unit['unit_id']}::{event['event_id']}"


def _wilson_interval(
    successes: int, total: int, *, z: float = 1.959963984540054
) -> tuple[float, float]:
    """Return the two-sided Wilson 95% interval for a binomial proportion."""

    if total <= 0:
        return (0.0, 1.0)
    if successes < 0 or successes > total:
        raise ValueError("successes must be between zero and total")
    proportion = successes / total
    z2 = z * z
    denominator = 1.0 + z2 / total
    center = (proportion + z2 / (2.0 * total)) / denominator
    half = (
        z
        * math.sqrt((proportion * (1.0 - proportion) + z2 / (4.0 * total)) / total)
        / denominator
    )
    return (max(0.0, center - half), min(1.0, center + half))


def _validate_script_completion(
    plan: Mapping[str, Any], truth: Mapping[str, Any]
) -> None:
    planned_bouts = {int(item["bout"]) for item in plan["script"]}
    completed_bouts = {int(value) for value in truth.get("completed_bouts") or []}
    if completed_bouts != planned_bouts:
        missing = sorted(planned_bouts - completed_bouts)
        extra = sorted(completed_bouts - planned_bouts)
        raise RuntimeError(
            f"controlled capture bouts incomplete; missing={missing}, extra={extra}"
        )

    if not any("repetitions" in item for item in plan["script"]):
        return
    planned_repetitions = {
        str(int(item["bout"])): int(item.get("repetitions") or 1)
        for item in plan["script"]
    }
    completed_repetitions = {
        str(key): int(value)
        for key, value in (truth.get("completed_repetitions_by_bout") or {}).items()
    }
    if completed_repetitions != planned_repetitions:
        raise RuntimeError(
            "controlled capture repetition counts do not match the frozen script"
        )


def _dependency_sha(
    plan: Mapping[str, Any], dependency_name: str
) -> str | None:
    dependency = (plan.get("frozen_dependencies") or {}).get(dependency_name)
    if not isinstance(dependency, Mapping):
        return None
    value = str(dependency.get("sha256") or "").strip().lower()
    return value or None


def _validate_runtime_dependencies(
    *,
    acceptance_plan: Mapping[str, Any],
    candidate: Mapping[str, Any],
    config_path: Path,
    model_path: Path,
) -> dict[str, Any]:
    validate_v30_candidate_binding(candidate)
    actual_config_sha = _sha256(config_path)
    expected_config_sha = _dependency_sha(acceptance_plan, "production_config")
    if expected_config_sha is not None and actual_config_sha != expected_config_sha:
        raise RuntimeError("production config SHA256 does not match frozen acceptance plan")

    actual_model_sha = _sha256(model_path)
    expected_model_sha = _dependency_sha(acceptance_plan, "personvit_model")
    candidate_model_sha = str(
        ((candidate.get("local_appearance") or {}).get("model_sha256") or "")
    ).strip().lower()
    if expected_model_sha is not None and actual_model_sha != expected_model_sha:
        raise RuntimeError("PersonViT model SHA256 does not match frozen acceptance plan")
    if candidate_model_sha and actual_model_sha != candidate_model_sha:
        raise RuntimeError("PersonViT model SHA256 does not match frozen candidate")

    v30_runtime = production_v30_runtime_config(config_path)
    if str(v30_runtime["model_sha256"]) != actual_model_sha:
        raise RuntimeError("production V30 profile PersonViT SHA256 does not match model artifact")

    source_files: dict[str, dict[str, str]] = {}
    for dependency_name in (
        "acceptance_evaluator_source",
        "controlled_v30_replay_source",
        "shared_recording_replay_source",
        "embedding_cache_replay_source",
        "production_config_source",
        "runtime_backends_source",
        "frame_signal_source",
        "person_tracker_source",
        "topdown_pose_tracker_source",
        "tracker_config",
        "yolo_pose_frame_source",
        "passage_logic_source",
        "v30_source",
        "v30_runtime_source",
        "v30_profile_source",
        "personvit_runtime_source",
        "edge_engine_source",
        "automatic_recording_source",
        "recording_sessions_source",
        "controlled_capture_helper",
        "controlled_blind_review_source",
    ):
        dependency = (acceptance_plan.get("frozen_dependencies") or {}).get(dependency_name)
        if not isinstance(dependency, Mapping):
            continue
        path_value = str(dependency.get("path") or "").strip()
        expected_sha = str(dependency.get("sha256") or "").strip().lower()
        if not path_value or not expected_sha:
            raise RuntimeError(f"frozen dependency {dependency_name} is incomplete")
        source_path = Path(path_value)
        if not source_path.is_file():
            raise RuntimeError(f"frozen dependency file is missing: {source_path}")
        actual_sha = _sha256(source_path)
        if actual_sha != expected_sha:
            raise RuntimeError(f"{dependency_name} SHA256 does not match frozen acceptance plan")
        source_files[dependency_name] = {
            "path": str(source_path),
            "sha256": actual_sha,
        }

    return {
        "production_config": {
            "path": str(config_path),
            "sha256": actual_config_sha,
        },
        "personvit_model": {
            "path": str(model_path),
            "sha256": actual_model_sha,
        },
        "passage_runtime": {
            "implementation": "V30PassageRuntime",
            "candidate_id": str(v30_runtime["candidate_id"]),
            "shadow_only": bool(v30_runtime["shadow_only"]),
            "handoff_zones": {
                role: asdict(zone)
                for role, zone in v30_runtime["zones"].items()
            },
        },
        "source_files": source_files,
    }


def _validate_capture_rates(
    *,
    acceptance_plan: Mapping[str, Any],
    truth: Mapping[str, Any],
    sessions: Mapping[str, Session],
) -> dict[str, Any]:
    minimum_fps = float(
        (acceptance_plan.get("capture_precondition") or {}).get("minimum_saved_fps") or 0.0
    )
    if minimum_fps <= 0.0:
        return {"minimum_saved_fps": None, "checked_sessions": []}

    session_ids = {
        str(item["anchor_session_id"])
        for item in truth.get("crossings") or []
        if item.get("anchor_session_id")
    }
    session_ids.update(
        str(item["session_id"])
        for item in truth.get("noncrossing_targets") or []
        if item.get("session_id")
    )
    checked: list[dict[str, Any]] = []
    low_rate: list[dict[str, Any]] = []
    for session_id in sorted(session_ids):
        if session_id not in sessions:
            raise RuntimeError(f"truth references missing recording session: {session_id}")
        fps = float(sessions[session_id].fps)
        row = {"session_id": session_id, "target_fps": fps}
        checked.append(row)
        if fps + 1e-6 < minimum_fps:
            low_rate.append(row)
    if low_rate:
        raise RuntimeError(
            f"controlled holdout contains recording sessions below {minimum_fps:g} FPS: {low_rate}"
        )
    return {"minimum_saved_fps": minimum_fps, "checked_sessions": checked}


def _truth_session_ids(truth: Mapping[str, Any]) -> set[str]:
    session_ids = {
        str(item["anchor_session_id"])
        for item in truth.get("crossings") or []
        if item.get("anchor_session_id")
    }
    session_ids.update(
        str(item["session_id"])
        for item in truth.get("noncrossing_targets") or []
        if item.get("session_id")
    )
    return session_ids


def _capture_session_ids(capture_manifest: Mapping[str, Any]) -> list[str]:
    session_ids = [
        str(item.get("session_id") or "").strip()
        for item in capture_manifest.get("sessions") or []
    ]
    if not session_ids or any(not value for value in session_ids):
        raise RuntimeError("capture manifest contains no complete session list")
    if len(session_ids) != len(set(session_ids)):
        raise RuntimeError("capture manifest contains duplicate session ids")
    return session_ids


def _capture_manifest_binding(
    *,
    plan: Mapping[str, Any],
    truth: Mapping[str, Any],
    capture_manifest_path: Path | None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    protocol = plan.get("truth_protocol") or {}
    required = bool(protocol.get("capture_manifest_required"))
    if capture_manifest_path is None:
        if required:
            raise RuntimeError("controlled truth requires a blind-safe capture manifest")
        return None, {"required": False}

    capture_manifest = _read_json(capture_manifest_path)
    capture_sha = _sha256(capture_manifest_path)
    capture_id = str(capture_manifest.get("capture_id") or "").strip()
    if not capture_id:
        raise RuntimeError("capture manifest is missing capture_id")
    if not capture_manifest.get("capture_valid_for_review"):
        raise RuntimeError("capture manifest failed its pre-candidate capture checks")
    review_inputs = list(capture_manifest.get("review_inputs_only") or [])
    if set(review_inputs) != {"camera_a.mp4", "camera_b.mp4", "timing.jsonl"}:
        raise RuntimeError("capture manifest does not preserve the blind review input boundary")
    _capture_session_ids(capture_manifest)

    if bool(protocol.get("capture_plan_binding_required")):
        capture_plan_id = str(capture_manifest.get("acceptance_plan_id") or "").strip()
        capture_plan_sha = str(capture_manifest.get("acceptance_plan_sha256") or "").strip().lower()
        if capture_plan_id != str(plan.get("plan_id") or ""):
            raise RuntimeError("capture manifest is bound to a different acceptance plan")
        truth_plan_sha = str(truth.get("acceptance_plan_sha256") or "").strip().lower()
        if capture_plan_sha != truth_plan_sha:
            raise RuntimeError("capture manifest does not match the acceptance-plan bytes used for truth")

    if bool(protocol.get("capture_deployment_binding_required")):
        deployed = capture_manifest.get("deployed_dependencies")
        if not isinstance(deployed, Mapping):
            raise RuntimeError("capture manifest is missing deployed runtime dependency hashes")
        for dependency_name in protocol.get("capture_deployment_dependency_names") or []:
            dependency_name = str(dependency_name)
            expected = (plan.get("frozen_dependencies") or {}).get(dependency_name)
            actual = deployed.get(dependency_name)
            if not isinstance(expected, Mapping) or not isinstance(actual, Mapping):
                raise RuntimeError(
                    f"capture manifest is missing deployed dependency binding: {dependency_name}"
                )
            if str(actual.get("path") or "") != str(expected.get("path") or ""):
                raise RuntimeError(
                    f"capture manifest deployed dependency path mismatch: {dependency_name}"
                )
            if str(actual.get("sha256") or "").lower() != str(expected.get("sha256") or "").lower():
                raise RuntimeError(
                    f"capture manifest deployed dependency SHA256 mismatch: {dependency_name}"
                )

    if truth.get("capture_id") != capture_id:
        raise RuntimeError("truth artifact is bound to a different controlled capture")
    if truth.get("capture_manifest_sha256") != capture_sha:
        raise RuntimeError("truth artifact does not match the capture-manifest bytes")
    if required and not truth.get("exhaustive_capture_review"):
        raise RuntimeError("truth artifact is not marked exhaustive over the full capture manifest")

    return (
        capture_manifest,
        {
            "required": required,
            "path": str(capture_manifest_path),
            "sha256": capture_sha,
            "capture_id": capture_id,
            "acceptance_plan_id": capture_manifest.get("acceptance_plan_id"),
            "acceptance_plan_sha256": capture_manifest.get("acceptance_plan_sha256"),
            "deployed_dependencies": capture_manifest.get("deployed_dependencies"),
            "sessions": len(capture_manifest["sessions"]),
            "capture_valid_for_review": True,
        },
    )


def _validate_capture_universe(
    *,
    acceptance_plan: Mapping[str, Any],
    truth: Mapping[str, Any],
    capture_manifest: Mapping[str, Any],
    sessions: Mapping[str, Session],
) -> dict[str, Any]:
    capture_rows = {
        str(item["session_id"]): item
        for item in capture_manifest.get("sessions") or []
    }
    capture_ids = set(_capture_session_ids(capture_manifest))
    extra_media_sessions = sorted(set(sessions) - capture_ids)
    if extra_media_sessions:
        raise RuntimeError(
            "media root contains sessions outside the frozen controlled capture: "
            f"{extra_media_sessions}"
        )
    outside_truth = sorted(_truth_session_ids(truth) - capture_ids)
    if outside_truth:
        raise RuntimeError(
            f"truth references sessions outside the frozen controlled capture: {outside_truth}"
        )

    minimum_fps = float(
        (acceptance_plan.get("capture_precondition") or {}).get("minimum_saved_fps") or 0.0
    )
    checked: list[dict[str, Any]] = []
    for session_id in sorted(capture_ids):
        session = sessions.get(session_id)
        if session is None:
            raise RuntimeError(f"capture manifest session is missing from media root: {session_id}")
        manifest_fps = float(capture_rows[session_id].get("target_fps") or 0.0)
        if abs(float(session.fps) - manifest_fps) > 1e-6:
            raise RuntimeError(
                f"capture manifest/media FPS mismatch for {session_id}: "
                f"{manifest_fps:g} vs {session.fps:g}"
            )
        if minimum_fps > 0.0 and float(session.fps) + 1e-6 < minimum_fps:
            raise RuntimeError(
                f"capture manifest contains session below {minimum_fps:g} FPS: {session_id}"
            )
        expected_files = {
            "manifest.json",
            "samples.jsonl",
            "timing.jsonl",
            "camera_a.mp4",
            "camera_b.mp4",
        }
        frozen_files = capture_rows[session_id].get("files")
        if not isinstance(frozen_files, Mapping) or set(frozen_files) != expected_files:
            raise RuntimeError(
                f"capture manifest does not freeze the exact required file set for {session_id}"
            )
        verified_files: dict[str, dict[str, Any]] = {}
        for name in sorted(expected_files):
            file_path = session.path / name
            frozen = frozen_files[name]
            if not isinstance(frozen, Mapping) or not frozen.get("present"):
                raise RuntimeError(f"capture manifest marks required file absent: {session_id}/{name}")
            if not file_path.is_file():
                raise RuntimeError(f"capture media is missing frozen file: {session_id}/{name}")
            expected_bytes = int(frozen.get("bytes") or -1)
            actual_bytes = file_path.stat().st_size
            if actual_bytes != expected_bytes:
                raise RuntimeError(
                    f"capture media byte-size mismatch for {session_id}/{name}: "
                    f"{actual_bytes} vs {expected_bytes}"
                )
            expected_sha = str(frozen.get("sha256") or "")
            actual_sha = _sha256(file_path)
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"capture media SHA256 mismatch for {session_id}/{name}"
                )
            verified_files[name] = {
                "bytes": actual_bytes,
                "sha256": actual_sha,
            }
        checked.append(
            {
                "session_id": session_id,
                "target_fps": float(session.fps),
                "group_id": session.group_id,
                "files": verified_files,
            }
        )
    return {
        "capture_session_ids": sorted(capture_ids),
        "checked_sessions": checked,
        "truth_session_ids": sorted(_truth_session_ids(truth)),
    }


def _augment_truth_for_capture(
    truth: Mapping[str, Any], capture_manifest: Mapping[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    augmented = deepcopy(dict(truth))
    augmented["crossings"] = [dict(item) for item in truth.get("crossings") or []]
    augmented["noncrossing_targets"] = [
        dict(item) for item in truth.get("noncrossing_targets") or []
    ]
    referenced = _truth_session_ids(augmented)
    added: list[str] = []
    for session_id in _capture_session_ids(capture_manifest):
        if session_id in referenced:
            continue
        augmented["noncrossing_targets"].append(
            {
                "session_id": session_id,
                "slice": "capture_coverage",
                "coverage_only": True,
                "review_note": (
                    "automatic replay anchor for a capture-manifest segment already covered "
                    "by exhaustive blind review"
                ),
            }
        )
        added.append(session_id)
    return augmented, added


def _capture_sessions_covered_by_units(
    *,
    capture_manifest: Mapping[str, Any],
    sessions: Mapping[str, Session],
    units: Sequence[Any],
) -> dict[str, Any]:
    uncovered: list[str] = []
    for session_id in _capture_session_ids(capture_manifest):
        session = sessions[session_id]
        covered = any(
            unit.group_id == session.group_id
            and unit.window_start <= session.finished_at
            and unit.window_end >= session.started_at
            for unit in units
        )
        if not covered:
            uncovered.append(session_id)
    return {
        "all_capture_sessions_replayed": not uncovered,
        "uncovered_session_ids": uncovered,
    }


def _live_event_interval(
    event: Mapping[str, Any], *, wall_minus_monotonic_seconds: float
) -> tuple[str, str]:
    source = event.get("source")
    arrival = event.get("arrival")
    if not isinstance(source, Mapping) or not isinstance(arrival, Mapping):
        raise RuntimeError("confirmed live V30 event is missing source/arrival evidence")
    try:
        source_ms = float(source["timestamp_ms"])
        arrival_ms = float(arrival["timestamp_ms"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("confirmed live V30 event has invalid endpoint timestamps") from exc
    low = min(source_ms, arrival_ms) / 1000.0 + wall_minus_monotonic_seconds
    high = max(source_ms, arrival_ms) / 1000.0 + wall_minus_monotonic_seconds
    return (
        datetime.fromtimestamp(low, tz=timezone.utc).isoformat(),
        datetime.fromtimestamp(high, tz=timezone.utc).isoformat(),
    )


def _live_v30_capture_reports(
    *,
    acceptance_plan: Mapping[str, Any],
    replay_plan: Mapping[str, Any],
    truth: Mapping[str, Any],
    capture_manifest: Mapping[str, Any],
    sessions: Mapping[str, Session],
    expected_candidate_id: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Recover the exact live V30 event stream committed inside samples.jsonl.

    The engine exposes a bounded recent-event ring. The recorder also stores a
    monotonically increasing finished-event counter. Checking every counter
    increase against newly observed ring IDs proves that no ring rollover hid
    an event between recorder samples. This makes the live 30 FPS production
    output the primary score while keeping saved-track replay diagnostic only.
    """

    evidence_policy = acceptance_plan.get("live_output_evidence") or {}
    ring_size = int(evidence_policy.get("event_ring_size") or 20)
    expected_mode = str(evidence_policy.get("mode") or "v30_personvit")
    if ring_size <= 0:
        raise RuntimeError("live V30 evidence ring size must be positive")

    capture_start = _parse_datetime(str(capture_manifest["capture_started_at_utc"]))
    capture_stop = _parse_datetime(str(capture_manifest["capture_stopped_at_utc"]))
    if capture_stop <= capture_start:
        raise RuntimeError("controlled capture has an invalid start/stop interval")

    cycles = []
    for session_id in _capture_session_ids(capture_manifest):
        session = sessions[session_id]
        cycles.extend(
            cycle
            for cycle in _session_samples(session)
            if capture_start <= cycle.wall_time <= capture_stop
        )
    cycles.sort(key=lambda item: (item.cycle_monotonic_ms, item.session_id, item.sample_index))
    if not cycles:
        raise RuntimeError("controlled capture contains no in-window saved samples")

    offsets = [
        cycle.wall_time.timestamp() - cycle.cycle_monotonic_ms / 1000.0
        for cycle in cycles
    ]
    offset_span_ms = (max(offsets) - min(offsets)) * 1000.0
    maximum_span_ms = float(
        (replay_plan.get("replay_scoring") or {}).get(
            "maximum_allowed_clock_offset_span_ms", 250.0
        )
    )
    if offset_span_ms > maximum_span_ms + 1e-9:
        raise RuntimeError(
            f"live V30 clock mapping span {offset_span_ms:.3f} ms exceeds frozen "
            f"{maximum_span_ms:.3f} ms gate"
        )
    wall_minus_monotonic_seconds = float(median(offsets))

    run_id: str | None = None
    previous_total: int | None = None
    first_total: int | None = None
    seen_event_ids: set[str] = set()
    latest_events: dict[str, dict[str, Any]] = {}
    counter_increases: list[dict[str, Any]] = []

    for cycle in cycles:
        tracks = cycle.row.get("tracks")
        tracks = tracks if isinstance(tracks, Mapping) else {}
        passage = tracks.get("passage")
        if not isinstance(passage, Mapping):
            raise RuntimeError(
                f"live V30 provenance is missing from {cycle.session_id} sample {cycle.sample_index}"
            )
        sample_run_id = str(passage.get("run_id") or "").strip()
        sample_mode = str(passage.get("mode") or "").strip()
        sample_candidate = str(passage.get("candidate_id") or "").strip()
        if not sample_run_id:
            raise RuntimeError("live V30 sample is missing passage run_id")
        if sample_mode != expected_mode:
            raise RuntimeError(
                f"live passage mode changed during capture: {sample_mode!r} != {expected_mode!r}"
            )
        if sample_candidate != expected_candidate_id:
            raise RuntimeError("live passage candidate does not match frozen V30 candidate")
        if run_id is None:
            run_id = sample_run_id
        elif sample_run_id != run_id:
            raise RuntimeError("passage engine run changed during controlled capture")

        raw_total = passage.get("event_history_total")
        try:
            total = int(raw_total)
        except (TypeError, ValueError) as exc:
            raise RuntimeError("live V30 sample is missing event_history_total") from exc
        if total < 0:
            raise RuntimeError("live V30 event_history_total is negative")

        raw_events = passage.get("events")
        if not isinstance(raw_events, list):
            raise RuntimeError("live V30 sample is missing the recent event ring")
        events = [event for event in raw_events if isinstance(event, Mapping)]
        if len(events) != len(raw_events):
            raise RuntimeError("live V30 recent event ring contains a non-object row")
        current_ids: set[str] = set()
        for event in events:
            event_id = str(event.get("event_id") or "").strip()
            if not event_id:
                raise RuntimeError("live V30 recent event ring contains an event without event_id")
            if event_id in current_ids:
                raise RuntimeError("live V30 recent event ring contains duplicate event ids")
            if not event_id.startswith(f"passage:{sample_run_id}:"):
                raise RuntimeError("live V30 event id is not bound to the active passage run")
            current_ids.add(event_id)
            revision = int(event.get("revision") or 1)
            previous = latest_events.get(event_id)
            previous_revision = int((previous or {}).get("revision") or 0)
            if previous is None or revision >= previous_revision:
                latest_events[event_id] = dict(event)

        expected_ring_count = min(total, ring_size)
        if len(current_ids) != expected_ring_count:
            raise RuntimeError(
                "live V30 event ring length does not match event_history_total; "
                f"expected {expected_ring_count}, saw {len(current_ids)}"
            )

        if previous_total is None:
            first_total = total
            seen_event_ids.update(current_ids)
        else:
            delta = total - previous_total
            if delta < 0:
                raise RuntimeError("live V30 event_history_total decreased during capture")
            new_ids = current_ids - seen_event_ids
            if len(new_ids) != delta:
                raise RuntimeError(
                    "live V30 event ring lost or invented events between recorder samples; "
                    f"counter advanced by {delta}, newly observed ids={len(new_ids)}"
                )
            if delta:
                counter_increases.append(
                    {
                        "session_id": cycle.session_id,
                        "sample_index": cycle.sample_index,
                        "delta": delta,
                        "new_event_ids": sorted(new_ids),
                    }
                )
            seen_event_ids.update(current_ids)
        previous_total = total

    assert run_id is not None and first_total is not None and previous_total is not None

    evidence_start = cycles[0].wall_time
    evidence_end = cycles[-1].wall_time
    for crossing in truth.get("crossings") or []:
        truth_start, truth_end = _interval(str(crossing["time_window_local"]))
        if truth_start < evidence_start or truth_end > evidence_end:
            raise RuntimeError(
                f"truth crossing {crossing.get('truth_id')} falls outside complete live-output evidence"
            )

    confirmed_events: list[dict[str, Any]] = []
    capture_interval = (capture_start, capture_stop)
    for event_id, event in sorted(latest_events.items()):
        if str(event.get("status") or "").casefold() != "confirmed":
            continue
        if str(event.get("direction") or "") not in {"entry", "exit"}:
            raise RuntimeError(f"confirmed live V30 event has invalid direction: {event_id}")
        wall_interval = _live_event_interval(
            event, wall_minus_monotonic_seconds=wall_minus_monotonic_seconds
        )
        parsed_interval = (_parse_datetime(wall_interval[0]), _parse_datetime(wall_interval[1]))
        if not _overlaps(parsed_interval, capture_interval):
            continue
        payload = dict(event)
        payload["wall_interval_utc"] = list(wall_interval)
        confirmed_events.append(payload)

    unit_id = f"live::{capture_manifest['capture_id']}"
    reports = [
        {
            "unit": {
                "unit_id": unit_id,
                "group_id": "controlled_capture_live_output",
                "window_start": capture_start.isoformat(),
                "window_end": capture_stop.isoformat(),
                "positive_truth_ids": [
                    str(item["truth_id"]) for item in truth.get("crossings") or []
                ],
                "negative_session_ids": _capture_session_ids(capture_manifest),
            },
            "confirmed_events": confirmed_events,
        }
    ]
    evidence = {
        "complete": True,
        "source": "hash-bound samples.jsonl tracks.passage.events",
        "mode": expected_mode,
        "candidate_id": expected_candidate_id,
        "run_id": run_id,
        "ring_size": ring_size,
        "samples_checked": len(cycles),
        "first_event_history_total": first_total,
        "last_event_history_total": previous_total,
        "events_finished_after_first_sample": previous_total - first_total,
        "unique_ring_events_observed": len(seen_event_ids),
        "confirmed_capture_events": len(confirmed_events),
        "counter_increases": counter_increases,
        "evidence_interval_utc": [evidence_start.isoformat(), evidence_end.isoformat()],
        "clock_mapping": {
            "median_wall_minus_monotonic_seconds": wall_minus_monotonic_seconds,
            "span_ms": offset_span_ms,
            "maximum_allowed_span_ms": maximum_span_ms,
        },
    }
    return reports, evidence


def validate_frozen_inputs(
    *,
    acceptance_plan_path: Path,
    replay_plan_path: Path,
    candidate_path: Path,
    truth_path: Path | None = None,
    capture_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Validate protocol invariants before any candidate scoring is consumed."""

    plan = _read_json(acceptance_plan_path)
    replay_plan = _read_json(replay_plan_path)
    candidate = _read_json(candidate_path)
    plan_sha = _sha256(acceptance_plan_path)
    candidate_sha = _sha256(candidate_path)
    replay_plan_sha = _sha256(replay_plan_path)

    if not plan.get("created_before_capture"):
        raise RuntimeError("acceptance plan is not marked created before capture")
    if not all(bool(value) for value in (plan.get("production_constraints") or {}).values()):
        raise RuntimeError("acceptance plan does not preserve all production constraints")
    planned_candidate = plan.get("candidate") or {}
    if candidate.get("candidate_id") != planned_candidate.get("candidate_id"):
        raise RuntimeError("candidate id does not match controlled acceptance plan")
    if candidate_sha != str(planned_candidate.get("sha256") or ""):
        raise RuntimeError("candidate sha256 does not match controlled acceptance plan")
    if not planned_candidate.get("frozen") or not planned_candidate.get("no_tuning_from_this_capture"):
        raise RuntimeError("controlled acceptance plan does not freeze candidate selection")
    if not candidate.get("do_not_tune_on_transfer"):
        raise RuntimeError("candidate is not marked do-not-tune")
    if candidate.get("production_changes_allowed") is not False:
        raise RuntimeError("candidate must remain research-only for controlled acceptance")

    if "geometry" not in replay_plan or "replay_scoring" not in replay_plan:
        raise RuntimeError("replay support plan is missing frozen geometry/scoring fidelity settings")
    expected_replay_sha = _dependency_sha(plan, "installed_camera_replay_plan")
    if expected_replay_sha is not None and replay_plan_sha != expected_replay_sha:
        raise RuntimeError("installed-camera replay plan SHA256 does not match frozen acceptance plan")

    acceptance = plan["acceptance"]
    if "false_event_wilson_upper95_max" in acceptance:
        maximum_upper = float(acceptance["false_event_wilson_upper95_max"])
        minimum_emitted = int(acceptance.get("minimum_emitted_events") or 0)
        if not 0.0 < maximum_upper < 1.0:
            raise RuntimeError("false-event Wilson upper95 acceptance bound must be between 0 and 1")
        if minimum_emitted <= 0:
            raise RuntimeError("Wilson-bounded acceptance requires minimum_emitted_events")
        _, best_case_upper = _wilson_interval(0, minimum_emitted)
        if best_case_upper > maximum_upper:
            raise RuntimeError(
                "controlled acceptance is statistically underpowered for its false-event Wilson bound"
            )
        minimum_truth = int(acceptance["minimum_true_crossings"])
        recall_min = float(acceptance["recall_min"])
        if math.floor(minimum_truth * recall_min + 1e-12) < minimum_emitted:
            raise RuntimeError(
                "controlled acceptance cannot reach minimum_emitted_events at its recall floor"
            )

    live_policy = plan.get("live_output_evidence") or {}
    if bool(live_policy.get("required_for_primary_score")):
        truth_protocol = plan.get("truth_protocol") or {}
        review_inputs = set(truth_protocol.get("review_inputs_only") or [])
        if "samples.jsonl" in review_inputs:
            raise RuntimeError("live-output acceptance leaks samples.jsonl into blind truth review")
        if not truth_protocol.get("blind_to_candidate_and_production_passage_output"):
            raise RuntimeError("live-output acceptance must keep truth blind to production output")
        if not truth_protocol.get("capture_manifest_required"):
            raise RuntimeError("live-output acceptance requires a hash-bound capture manifest")
        if str(live_policy.get("mode") or "") != "v30_personvit":
            raise RuntimeError("live-output acceptance is not bound to production V30 mode")
        if int(live_policy.get("event_ring_size") or 0) != 20:
            raise RuntimeError("live-output acceptance must bind the production 20-event status ring")
        if str(live_policy.get("primary_score_source") or "") != (
            "hash-bound samples.jsonl tracks.passage.events"
        ):
            raise RuntimeError("live-output acceptance has an unexpected primary score source")

    result: dict[str, Any] = {
        "plan_id": plan["plan_id"],
        "acceptance_plan_sha256": plan_sha,
        "candidate_id": candidate["candidate_id"],
        "candidate_sha256": candidate_sha,
        "replay_plan_sha256": replay_plan_sha,
        "truth_ready": False,
    }
    if truth_path is None:
        return result

    truth = _read_json(truth_path)
    truth_sha = _sha256(truth_path)
    if not truth.get("frozen_before_candidate_replay"):
        raise RuntimeError("truth artifact is not frozen before candidate replay")
    if truth.get("acceptance_plan_id") != plan["plan_id"]:
        raise RuntimeError("truth artifact is bound to a different acceptance plan")
    if truth.get("acceptance_plan_sha256") != plan_sha:
        raise RuntimeError("truth artifact does not match the frozen acceptance-plan bytes")
    if not truth.get("candidate_blind_review"):
        raise RuntimeError("truth artifact is not marked candidate-blind")
    if int(truth.get("review_passes_completed") or 0) < 2:
        raise RuntimeError("controlled truth requires two completed blind review passes")
    if not truth.get("exhaustive_within_scored_units"):
        raise RuntimeError("controlled truth must be exhaustive within every scored replay unit")

    _validate_script_completion(plan, truth)

    crossings = list(truth.get("crossings") or [])
    noncrossings = list(truth.get("noncrossing_targets") or [])
    acceptance = plan["acceptance"]
    if len(crossings) < int(acceptance["minimum_true_crossings"]):
        raise RuntimeError("truth does not meet minimum controlled crossing coverage")
    if len(noncrossings) < int(acceptance["minimum_crowded_noncrossing_bouts"]):
        raise RuntimeError("truth does not meet minimum crowded noncrossing coverage")

    for crossing in crossings:
        if crossing.get("direction") not in {"entry", "exit"}:
            raise RuntimeError(f"invalid crossing direction: {crossing.get('direction')}")
        if not crossing.get("truth_id") or not crossing.get("anchor_session_id"):
            raise RuntimeError("every crossing needs truth_id and anchor_session_id")
        _interval(str(crossing["time_window_local"]))
        if not crossing.get("slice"):
            raise RuntimeError("every controlled crossing needs a slice label")
    for target in noncrossings:
        if not target.get("session_id"):
            raise RuntimeError("every controlled noncrossing target needs session_id")
        if not target.get("slice"):
            raise RuntimeError("every controlled noncrossing target needs a slice label")

    slices = {str(item["slice"]) for item in crossings + noncrossings}
    minimum_truth_by_slice = acceptance.get("minimum_truth_by_slice") or {}
    if minimum_truth_by_slice:
        truth_counts_by_slice: dict[str, int] = defaultdict(int)
        for item in crossings + noncrossings:
            truth_counts_by_slice[str(item["slice"])] += 1
        coverage_gaps = {
            str(slice_name): {
                "required": int(required),
                "actual": truth_counts_by_slice.get(str(slice_name), 0),
            }
            for slice_name, required in minimum_truth_by_slice.items()
            if truth_counts_by_slice.get(str(slice_name), 0) < int(required)
        }
        if coverage_gaps:
            raise RuntimeError(
                f"controlled truth does not meet minimum per-slice coverage: {coverage_gaps}"
            )
    if acceptance.get("easy_entries_required") and "easy_entry" not in slices:
        raise RuntimeError("controlled truth is missing required easy-entry coverage")
    if acceptance.get("crowded_cases_required") and not any(item.startswith("crowded_") for item in slices):
        raise RuntimeError("controlled truth is missing required crowded coverage")

    _capture_manifest, capture_binding = _capture_manifest_binding(
        plan=plan,
        truth=truth,
        capture_manifest_path=capture_manifest_path,
    )

    result.update(
        {
            "truth_ready": True,
            "truth_sha256": truth_sha,
            "truth_crossings": len(crossings),
            "truth_noncrossing_targets": len(noncrossings),
            "truth_slices": sorted(slices),
            "capture_manifest": capture_binding,
        }
    )
    return result


def _match_reports(
    truth: Mapping[str, Any],
    unit_reports: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Score an exhaustively reviewed controlled holdout one-to-one."""

    crossings = {str(item["truth_id"]): item for item in truth["crossings"]}
    matched_truth: set[str] = set()
    matched_events: set[tuple[int, int]] = set()
    matches: list[dict[str, Any]] = []

    for unit_index, report in enumerate(unit_reports):
        events = list(report["confirmed_events"])
        for truth_id in report["unit"]["positive_truth_ids"]:
            crossing = crossings[str(truth_id)]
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
                    continue
                truth_mid = (truth_interval[0].timestamp() + truth_interval[1].timestamp()) * 0.5
                event_mid = (event_interval[0].timestamp() + event_interval[1].timestamp()) * 0.5
                compatible.append((abs(event_mid - truth_mid), event_index, event))
            if compatible:
                _, event_index, event = min(compatible, key=lambda item: (item[0], item[1]))
                matched_truth.add(str(truth_id))
                matched_events.add((unit_index, event_index))
                matches.append(
                    {
                        "truth_id": str(truth_id),
                        "slice": crossing["slice"],
                        "event_key": _event_key(report["unit"], event),
                        "event": event,
                    }
                )

    unmatched_events: list[dict[str, Any]] = []
    wrong_direction_events: list[dict[str, Any]] = []
    duplicate_events: list[dict[str, Any]] = []
    for unit_index, report in enumerate(unit_reports):
        for event_index, event in enumerate(report["confirmed_events"]):
            if (unit_index, event_index) in matched_events:
                continue
            event_interval = (
                _parse_datetime(event["wall_interval_utc"][0]),
                _parse_datetime(event["wall_interval_utc"][1]),
            )
            overlapping = [
                crossing
                for truth_id in report["unit"]["positive_truth_ids"]
                for crossing in [crossings[str(truth_id)]]
                if _overlaps(event_interval, _interval(str(crossing["time_window_local"])))
            ]
            payload = {
                "event_key": _event_key(report["unit"], event),
                "event": event,
            }
            if any(str(event["direction"]) != str(item["direction"]) for item in overlapping):
                payload["overlapping_truth_ids"] = [str(item["truth_id"]) for item in overlapping]
                wrong_direction_events.append(payload)
            elif overlapping:
                payload["overlapping_truth_ids"] = [str(item["truth_id"]) for item in overlapping]
                duplicate_events.append(payload)
            unmatched_events.append(payload)

    misses = sorted(set(crossings) - matched_truth)
    true_positive = len(matched_truth)
    false_positive = len(unmatched_events)
    emitted_events = true_positive + false_positive
    precision = true_positive / max(1, emitted_events)
    recall = true_positive / max(1, len(crossings))
    precision_wilson_lower95, _ = _wilson_interval(true_positive, emitted_events)
    recall_wilson_lower95, _ = _wilson_interval(true_positive, len(crossings))
    _, false_event_wilson_upper95 = _wilson_interval(false_positive, emitted_events)

    by_slice: dict[str, dict[str, int | float]] = {}
    slice_truth_ids: dict[str, set[str]] = defaultdict(set)
    for truth_id, crossing in crossings.items():
        slice_truth_ids[str(crossing["slice"])].add(truth_id)
    for slice_name, truth_ids in sorted(slice_truth_ids.items()):
        tp = len(truth_ids & matched_truth)
        by_slice[slice_name] = {
            "truth": len(truth_ids),
            "true_positive": tp,
            "false_negative": len(truth_ids) - tp,
            "recall": tp / max(1, len(truth_ids)),
        }

    return {
        "truth_crossings": len(crossings),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": len(misses),
        "precision": precision,
        "recall": recall,
        "precision_wilson_lower95": precision_wilson_lower95,
        "recall_wilson_lower95": recall_wilson_lower95,
        "false_event_wilson_upper95": false_event_wilson_upper95,
        "emitted_events": emitted_events,
        "matches": matches,
        "misses": misses,
        "unmatched_events": unmatched_events,
        "wrong_direction_events": wrong_direction_events,
        "duplicate_events": duplicate_events,
        "by_slice": by_slice,
    }


def _linkage_review_status(
    *,
    unit_reports: Sequence[Mapping[str, Any]],
    truth_sha256: str,
    candidate_sha256: str,
    linkage_review_path: Path | None,
) -> dict[str, Any]:
    expected_events = {
        _event_key(report["unit"], event)
        for report in unit_reports
        for event in report["confirmed_events"]
    }
    template = {
        "schema_version": 1,
        "truth_sha256": truth_sha256,
        "candidate_sha256": candidate_sha256,
        "review_complete": False,
        "links": [
            {
                "event_key": _event_key(report["unit"], event),
                "direction": event["direction"],
                "wall_interval_utc": event["wall_interval_utc"],
                "source": {
                    "slot_id": event["source"]["slot_id"],
                    "track_id": event["source"]["track_id"],
                },
                "arrival": None
                if event.get("arrival") is None
                else {
                    "slot_id": event["arrival"]["slot_id"],
                    "track_id": event["arrival"]["track_id"],
                },
                "same_physical_person": None,
                "review_note": "",
            }
            for report in unit_reports
            for event in report["confirmed_events"]
        ],
    }
    template["links"].sort(key=lambda item: item["event_key"])
    if linkage_review_path is None:
        return {
            "complete": not expected_events,
            "wrong_person_events": 0 if not expected_events else None,
            "template": template,
        }

    review = _read_json(linkage_review_path)
    if review.get("truth_sha256") != truth_sha256:
        raise RuntimeError("linkage review is bound to a different truth artifact")
    if review.get("candidate_sha256") != candidate_sha256:
        raise RuntimeError("linkage review is bound to a different candidate")
    if not review.get("review_complete"):
        raise RuntimeError("linkage review is not marked complete")
    rows = {str(item["event_key"]): item for item in review.get("links") or []}
    if set(rows) != expected_events:
        raise RuntimeError("linkage review does not cover exactly the emitted candidate events")
    if any(item.get("same_physical_person") not in {True, False} for item in rows.values()):
        raise RuntimeError("every linkage review row needs a boolean same_physical_person")
    wrong = sorted(key for key, item in rows.items() if item["same_physical_person"] is False)
    return {
        "complete": True,
        "wrong_person_events": len(wrong),
        "wrong_person_event_keys": wrong,
        "path": str(linkage_review_path),
        "sha256": _sha256(linkage_review_path),
        "template": template,
    }


def evaluate(
    *,
    media_root: Path,
    acceptance_plan_path: Path,
    replay_plan_path: Path,
    truth_path: Path,
    capture_manifest_path: Path | None,
    candidate_path: Path,
    config_path: Path,
    model_path: Path,
    cache_path: Path,
    linkage_review_path: Path | None = None,
    rebuild_cache: bool = False,
    cache_batch_size: int = 64,
) -> dict[str, Any]:
    protocol = validate_frozen_inputs(
        acceptance_plan_path=acceptance_plan_path,
        replay_plan_path=replay_plan_path,
        candidate_path=candidate_path,
        truth_path=truth_path,
        capture_manifest_path=capture_manifest_path,
    )
    acceptance_plan = _read_json(acceptance_plan_path)
    replay_plan = _read_json(replay_plan_path)
    truth = _read_json(truth_path)
    candidate = _read_json(candidate_path)
    runtime_dependencies = _validate_runtime_dependencies(
        acceptance_plan=acceptance_plan,
        candidate=candidate,
        config_path=config_path,
        model_path=model_path,
    )
    runtime_config = production_v30_runtime_config(config_path)
    capture_manifest = (
        None if capture_manifest_path is None else _read_json(capture_manifest_path)
    )

    sessions = _load_sessions(media_root)
    capture_universe = None
    coverage_truth = truth
    coverage_added_session_ids: list[str] = []
    if capture_manifest is not None:
        capture_universe = _validate_capture_universe(
            acceptance_plan=acceptance_plan,
            truth=truth,
            capture_manifest=capture_manifest,
            sessions=sessions,
        )
        coverage_truth, coverage_added_session_ids = _augment_truth_for_capture(
            truth, capture_manifest
        )
    capture_rate = _validate_capture_rates(
        acceptance_plan=acceptance_plan,
        truth=coverage_truth,
        sessions=sessions,
    )
    units = _make_units(coverage_truth, sessions)
    capture_coverage = None
    if capture_manifest is not None:
        capture_coverage = _capture_sessions_covered_by_units(
            capture_manifest=capture_manifest,
            sessions=sessions,
            units=units,
        )
        capture_coverage["coverage_anchor_session_ids_added"] = coverage_added_session_ids
        if not capture_coverage["all_capture_sessions_replayed"]:
            raise RuntimeError(
                "controlled replay does not cover every capture-manifest session: "
                f"{capture_coverage['uncovered_session_ids']}"
            )
    cache_build = None
    if rebuild_cache or not cache_path.is_file():
        cache_build = build_embedding_cache(
            media_root=media_root,
            truth_path=truth_path,
            model_path=model_path,
            cache_path=cache_path,
            batch_size=cache_batch_size,
            truth_override=coverage_truth,
        )
    embedding_cache, cache_metadata = _load_embedding_cache(cache_path, model_path=model_path)
    sessions_by_group: dict[str, list[Session]] = defaultdict(list)
    for session in sessions.values():
        sessions_by_group[session.group_id].append(session)
    reports = [
        replay_unit_v30(
            unit,
            group_sessions=sessions_by_group[unit.group_id],
            replay_plan=replay_plan,
            runtime_config=runtime_config,
            embedding_cache=embedding_cache,
        )
        for unit in units
    ]
    replay_score = _match_reports(truth, reports)
    live_output = None
    score_reports = reports
    live_policy = acceptance_plan.get("live_output_evidence") or {}
    if bool(live_policy.get("required_for_primary_score")):
        if capture_manifest is None:
            raise RuntimeError("primary live V30 scoring requires a controlled capture manifest")
        score_reports, live_output = _live_v30_capture_reports(
            acceptance_plan=acceptance_plan,
            replay_plan=replay_plan,
            truth=truth,
            capture_manifest=capture_manifest,
            sessions=sessions,
            expected_candidate_id=str(candidate["candidate_id"]),
        )
    score = _match_reports(truth, score_reports)
    linkage = _linkage_review_status(
        unit_reports=score_reports,
        truth_sha256=protocol["truth_sha256"],
        candidate_sha256=protocol["candidate_sha256"],
        linkage_review_path=linkage_review_path,
    )

    acceptance = acceptance_plan["acceptance"]
    checks: dict[str, bool | None] = {
        "minimum_true_crossings": score["truth_crossings"] >= int(acceptance["minimum_true_crossings"]),
        "minimum_crowded_noncrossing_bouts": len(truth["noncrossing_targets"])
        >= int(acceptance["minimum_crowded_noncrossing_bouts"]),
        "recall_min": score["recall"] >= float(acceptance["recall_min"]),
        "precision_min": score["precision"] >= float(acceptance["precision_min"]),
        "wrong_direction_events_max": len(score["wrong_direction_events"])
        <= int(acceptance["wrong_direction_events_max"]),
        "wrong_person_events_max": None
        if not linkage["complete"]
        else int(linkage["wrong_person_events"]) <= int(acceptance["wrong_person_events_max"]),
    }
    if "false_event_wilson_upper95_max" in acceptance:
        checks["false_event_wilson_upper95_max"] = (
            score["false_event_wilson_upper95"]
            <= float(acceptance["false_event_wilson_upper95_max"])
        )
    if "minimum_emitted_events" in acceptance:
        checks["minimum_emitted_events"] = score["emitted_events"] >= int(
            acceptance["minimum_emitted_events"]
        )
    if bool(live_policy.get("required_for_primary_score")):
        checks["live_v30_output_complete"] = bool(live_output and live_output["complete"])
    if bool((acceptance_plan.get("truth_protocol") or {}).get("capture_manifest_required")):
        checks["capture_manifest_valid"] = bool(
            capture_manifest is not None and capture_manifest.get("capture_valid_for_review")
        )
        checks["all_capture_sessions_replayed"] = bool(
            capture_coverage and capture_coverage["all_capture_sessions_replayed"]
        )
    complete = all(value is not None for value in checks.values())
    passed = all(bool(value) for value in checks.values()) if complete else None

    return {
        "schema_version": 1,
        "evaluation_id": acceptance_plan["plan_id"],
        "purpose": acceptance_plan["purpose"],
        "acceptance_eligible": True,
        "protocol": protocol,
        "candidate": {
            "path": str(candidate_path),
            "sha256": protocol["candidate_sha256"],
            "candidate_id": candidate["candidate_id"],
        },
        "truth": {
            "path": str(truth_path),
            "sha256": protocol["truth_sha256"],
            "crossings": len(truth["crossings"]),
            "noncrossing_targets": len(truth["noncrossing_targets"]),
        },
        "capture_rate": capture_rate,
        "runtime_dependencies": runtime_dependencies,
        "capture_universe": capture_universe,
        "capture_coverage": capture_coverage,
        "embedding_cache": cache_metadata,
        "embedding_cache_build": cache_build,
        "score_source": (
            "live_v30_capture_output"
            if bool(live_policy.get("required_for_primary_score"))
            else "saved_track_replay"
        ),
        "units": score_reports,
        "live_output_evidence": live_output,
        "replay_units": reports,
        "replay_score": replay_score,
        "score": score,
        "linkage_review": linkage,
        "acceptance_checks": checks,
        "acceptance_complete": complete,
        "pass": passed,
        "fidelity_limits": list(replay_plan["fidelity_limits_known_before_scoring"])
        + [
            "Saved-track replay feeds >=15 FPS observations into production V30 while the live "
            "engine observes cameras at 30 FPS, so replay remains a secondary consistency check "
            "and is not the primary acceptance score when live-output evidence is required.",
            "PersonViT embeddings are precomputed offline from the saved 960x540 crops, but "
            "their admission cadence, priority order, and maximum batch of eight mirror the "
            "live EdgeEngine V30 scheduling path.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--acceptance-plan",
        type=Path,
        default=Path(
            "pipeline/validation/experiments/passage_research/frozen/"
            "sep07_controlled_real_acceptance_v9_bound_runtime_live_v30.json"
        ),
    )
    parser.add_argument(
        "--replay-plan",
        type=Path,
        default=Path(
            "pipeline/validation/experiments/passage_research/frozen/"
            "installed_camera_replay_plan_v1.json"
        ),
        help=(
            "Frozen installed-camera replay clock-fidelity contract. Production V30 handoff "
            "zones come from the hash-bound root config, exactly as in the live engine."
        ),
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        default=Path(
            "pipeline/validation/experiments/passage_research/frozen/"
            "candidate_v30_ignore_preexisting_active_arrival.json"
        ),
    )
    parser.add_argument("--truth", type=Path)
    parser.add_argument("--capture-manifest", type=Path)
    parser.add_argument("--media-root", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("output/soma_personvit/personvit_vits16_ain_unified_aug_n.onnx"),
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path(
            "output/experiments/passage_research/sep07_controlled_real_v30_personvit_cache.npz"
        ),
    )
    parser.add_argument("--linkage-review", type=Path)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--cache-batch-size", type=int, default=64)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()

    if args.preflight:
        report = validate_frozen_inputs(
            acceptance_plan_path=args.acceptance_plan,
            replay_plan_path=args.replay_plan,
            candidate_path=args.candidate,
            truth_path=args.truth,
            capture_manifest_path=args.capture_manifest,
        )
        report["runtime_dependencies"] = _validate_runtime_dependencies(
            acceptance_plan=_read_json(args.acceptance_plan),
            candidate=_read_json(args.candidate),
            config_path=args.config,
            model_path=args.model,
        )
    else:
        if args.truth is None or args.media_root is None or args.output is None:
            parser.error("scoring requires --truth, --media-root, and --output")
        report = evaluate(
            media_root=args.media_root,
            acceptance_plan_path=args.acceptance_plan,
            replay_plan_path=args.replay_plan,
            truth_path=args.truth,
            capture_manifest_path=args.capture_manifest,
            candidate_path=args.candidate,
            config_path=args.config,
            model_path=args.model,
            cache_path=args.cache,
            linkage_review_path=args.linkage_review,
            rebuild_cache=args.rebuild_cache,
            cache_batch_size=args.cache_batch_size,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.preflight:
        summary = report
    else:
        summary = {
            key: report.get(key)
            for key in (
                "evaluation_id",
                "protocol",
                "score",
                "acceptance_checks",
                "acceptance_complete",
                "pass",
            )
            if key in report
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
