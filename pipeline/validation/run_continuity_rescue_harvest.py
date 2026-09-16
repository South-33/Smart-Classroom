"""Harvest current-tracker continuity rescue evidence from automatic recordings.

Only event groups explicitly tagged ``continuity_rescue_candidate`` are opened.
The marker itself carries physical track lineage, not an identity claim.  This
harvester joins it with independently accepted face decisions already stored in
the recording sidecars, anonymizes labels in its report, and can optionally
copy the whole event group outside automatic-retention storage before scoring a
learned challenger.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import sys
from uuid import uuid4
from typing import Any, Iterable, Mapping

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "pipeline" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from smartcampus.runtime.automatic_recording import (
    CONTINUITY_RESCUE_TRIGGER_REASON,
    RETENTION_CONTEXT,
    RETENTION_EVENT,
)
from smartcampus.runtime.preview_ipc import STATUS_FILENAME, default_ipc_dir
from smartcampus.runtime.recording_sidecars import open_jsonl_text

TRIGGER_REASON = CONTINUITY_RESCUE_TRIGGER_REASON
DEFAULT_RECORDING_ROOT = Path("output/automatic_recordings")
DEFAULT_OUTPUT = Path("output/validation/continuity_rescue_harvest.json")


@dataclass(frozen=True, slots=True)
class SessionRef:
    path: Path
    name: str
    state: str
    started_at: str
    finished_at: str
    duration_seconds: float
    engine_run_id: str
    event_group_id: str
    retention_class: str
    trigger_reasons: tuple[str, ...]
    samples_file: str


def _path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _display(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_session(path: Path) -> SessionRef | None:
    try:
        payload = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    metadata = payload.get("metadata")
    metadata = metadata if isinstance(metadata, Mapping) else {}
    engine_run_id = str(metadata.get("engine_run_id") or "").strip()
    event_group_id = str(metadata.get("event_group_id") or "").strip()
    reasons = tuple(sorted(str(item) for item in metadata.get("trigger_reasons") or () if item))
    samples_file = str(payload.get("samples_file") or "samples.jsonl").strip()
    if not engine_run_id or Path(samples_file).name != samples_file:
        return None
    timing = payload.get("timing")
    timing = timing if isinstance(timing, Mapping) else {}
    duration_value = timing.get("coverage_duration_seconds")
    if duration_value is None:
        duration_value = payload.get("duration_seconds")
    try:
        duration_seconds = max(0.0, float(duration_value or 0.0))
    except (TypeError, ValueError):
        duration_seconds = 0.0
    return SessionRef(
        path=path,
        name=path.name,
        state=str(payload.get("state") or ""),
        started_at=str(payload.get("started_at") or ""),
        finished_at=str(payload.get("finished_at") or ""),
        duration_seconds=duration_seconds,
        engine_run_id=engine_run_id,
        event_group_id=event_group_id,
        retention_class=str(metadata.get("retention_class") or "").strip(),
        trigger_reasons=reasons,
        samples_file=samples_file,
    )


def scan_recording_sessions(
    recording_root: Path,
    *,
    since_session: str | None = None,
    engine_run_id: str | None = None,
) -> list[SessionRef]:
    sessions: list[SessionRef] = []
    for manifest_path in recording_root.glob("*/manifest.json"):
        session_name = manifest_path.parent.name
        if since_session and session_name < since_session:
            continue
        session = _load_session(manifest_path.parent)
        if session is None:
            continue
        if engine_run_id and session.engine_run_id != engine_run_id:
            continue
        sessions.append(session)
    return sorted(sessions, key=lambda item: (item.started_at, item.name))


def _candidate_groups(sessions: Iterable[SessionRef]) -> dict[tuple[str, str], list[SessionRef]]:
    groups: dict[tuple[str, str], list[SessionRef]] = defaultdict(list)
    for session in sessions:
        if session.event_group_id:
            groups[(session.engine_run_id, session.event_group_id)].append(session)
    return {
        key: sorted(rows, key=lambda item: (item.started_at, item.name))
        for key, rows in groups.items()
        if any(TRIGGER_REASON in row.trigger_reasons for row in rows)
        and all(row.state != "recording" for row in rows)
    }


def discover_candidate_groups(
    recording_root: Path,
    *,
    since_session: str | None = None,
    engine_run_id: str | None = None,
) -> dict[tuple[str, str], list[SessionRef]]:
    return _candidate_groups(
        scan_recording_sessions(
            recording_root,
            since_session=since_session,
            engine_run_id=engine_run_id,
        )
    )


def current_engine_run_id(status_path: Path | None = None) -> str:
    path = default_ipc_dir() / STATUS_FILENAME if status_path is None else Path(status_path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError) as exc:
        raise RuntimeError(f"could not read current engine status: {path}") from exc
    run_id = str(payload.get("engine_run_id") or "").strip()
    if not run_id:
        raise RuntimeError(f"current engine status has no engine_run_id: {path}")
    return run_id


def retained_recording_census(sessions: Iterable[SessionRef]) -> dict[str, Any]:
    sessions = list(sessions)
    closed = [session for session in sessions if session.state != "recording"]
    activity = [
        session
        for session in closed
        if session.retention_class in {RETENTION_CONTEXT, RETENTION_EVENT}
    ]
    candidate_tagged = sum(
        TRIGGER_REASON in session.trigger_reasons for session in closed
    )
    retention_counts: dict[str, int] = defaultdict(int)
    for session in closed:
        retention_counts[session.retention_class or "unknown"] += 1
    started = sorted(session.started_at for session in closed if session.started_at)
    finished = sorted(session.finished_at for session in closed if session.finished_at)
    return {
        "closed_sessions_scanned": len(closed),
        "active_sessions_excluded": sum(session.state == "recording" for session in sessions),
        "retained_recording_coverage_seconds": round(
            sum(session.duration_seconds for session in closed),
            3,
        ),
        "activity_linked_sessions": len(activity),
        "activity_linked_coverage_seconds": round(
            sum(session.duration_seconds for session in activity),
            3,
        ),
        "earliest_retained_started_at": started[0] if started else None,
        "latest_retained_finished_at": finished[-1] if finished else None,
        "candidate_tagged_sessions": candidate_tagged,
        "candidate_observation_state": (
            "candidate_tags_observed"
            if candidate_tagged
            else "activity_observed_without_candidate_tags"
            if activity
            else "no_retained_activity_sessions"
        ),
        "retention_classes": dict(sorted(retention_counts.items())),
        "scope_note": (
            "This is retained recorder coverage, not total camera uptime; retention cleanup and real recording gaps can reduce it."
        ),
    }


def _iter_tracks(sessions: Iterable[SessionRef]) -> Iterable[tuple[str, Mapping[str, Any]]]:
    for session in sessions:
        samples_path = session.path / session.samples_file
        if not samples_path.is_file():
            continue
        with open_jsonl_text(samples_path) as handle:
            for line in handle:
                try:
                    sample = json.loads(line)
                except (TypeError, ValueError):
                    continue
                tracks = sample.get("tracks") if isinstance(sample, Mapping) else None
                tracks = tracks if isinstance(tracks, Mapping) else {}
                for slot in ("A", "B"):
                    slot_payload = tracks.get(slot)
                    slot_payload = slot_payload if isinstance(slot_payload, Mapping) else {}
                    for track in slot_payload.get("tracks") or ():
                        if isinstance(track, Mapping):
                            yield slot, track


def _track_time(track: Mapping[str, Any]) -> float | None:
    try:
        return float(track.get("timestamp_ms"))
    except (TypeError, ValueError):
        return None


def _track_id(track: Mapping[str, Any]) -> int | None:
    try:
        return int(track.get("track_id"))
    except (TypeError, ValueError):
        return None


def _accepted_label(track: Mapping[str, Any]) -> str | None:
    if str(track.get("decision_status") or "").casefold() != "accepted":
        return None
    value = str(track.get("decision_label") or "").strip()
    return value or None


def _bbox(track: Mapping[str, Any]) -> list[int] | None:
    raw = track.get("bbox")
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        return [int(value) for value in raw]
    except (TypeError, ValueError):
        return None


def analyze_group(sessions: list[SessionRef]) -> list[dict[str, Any]]:
    observations: dict[tuple[str, int], list[Mapping[str, Any]]] = defaultdict(list)
    candidate_sources: dict[tuple[str, int], set[int]] = defaultdict(set)
    candidate_times: dict[tuple[str, int], list[float]] = defaultdict(list)
    candidate_boxes: dict[tuple[str, int], list[tuple[float, list[int]]]] = defaultdict(list)

    for slot, track in _iter_tracks(sessions):
        track_id = _track_id(track)
        timestamp_ms = _track_time(track)
        if track_id is None or timestamp_ms is None:
            continue
        key = (slot, track_id)
        observations[key].append(track)
        candidate = track.get("appearance_recovery_candidate")
        if not isinstance(candidate, Mapping):
            continue
        source_ids: set[int] = set()
        for value in candidate.get("source_track_ids") or ():
            try:
                source_ids.add(int(value))
            except (TypeError, ValueError):
                continue
        if not source_ids:
            continue
        candidate_sources[key].update(source_ids)
        candidate_times[key].append(timestamp_ms)
        box = _bbox(track)
        if box is not None:
            candidate_boxes[key].append((timestamp_ms, box))

    for rows in observations.values():
        rows.sort(key=lambda row: _track_time(row) or 0.0)

    events: list[dict[str, Any]] = []
    for (slot, candidate_track_id), source_ids in sorted(candidate_sources.items()):
        times = candidate_times[(slot, candidate_track_id)]
        first_ms = min(times)
        last_ms = max(times)
        candidate_rows = observations[(slot, candidate_track_id)]

        source_truth: dict[int, tuple[str, float]] = {}
        for source_id in sorted(source_ids):
            accepted = [
                (_accepted_label(row), _track_time(row))
                for row in observations.get((slot, source_id), ())
                if _accepted_label(row) is not None
                and _track_time(row) is not None
                and float(_track_time(row)) <= first_ms
            ]
            if accepted:
                label, timestamp_ms = max(accepted, key=lambda item: float(item[1]))
                source_truth[source_id] = (str(label), float(timestamp_ms))

        face_proofs = [
            (_accepted_label(row), _track_time(row))
            for row in candidate_rows
            if _accepted_label(row) is not None and _track_time(row) is not None
        ]
        later_face = [item for item in face_proofs if float(item[1]) > first_ms]
        same_cycle_face = [item for item in face_proofs if float(item[1]) == first_ms]
        proof = min(later_face, key=lambda item: float(item[1])) if later_face else (
            min(same_cycle_face, key=lambda item: float(item[1])) if same_cycle_face else None
        )
        truth_label = None if proof is None else str(proof[0])
        proof_ms = None if proof is None else float(proof[1])
        truth_source = (
            "unproven"
            if proof is None
            else "independent_later_face"
            if proof_ms is not None and proof_ms > first_ms
            else "same_cycle_face"
        )

        appearance_links: list[tuple[int, str | None]] = []
        proof_limit = float("inf") if proof_ms is None else proof_ms
        for row in candidate_rows:
            row_ms = _track_time(row)
            if row_ms is None or row_ms < first_ms or row_ms > proof_limit:
                continue
            appearance = row.get("appearance_identity")
            if not isinstance(appearance, Mapping):
                continue
            try:
                source_id = int(appearance.get("source_track_id"))
            except (TypeError, ValueError):
                continue
            appearance_links.append((source_id, str(appearance.get("label") or "").strip() or None))

        cpu_outcome = "abstained"
        linked_source_id = None
        if appearance_links:
            linked_source_id = appearance_links[0][0]
            cpu_outcome = "linked"
            if truth_label is not None:
                linked_truth = source_truth.get(linked_source_id)
                if linked_truth is not None and linked_truth[0] != truth_label:
                    cpu_outcome = "wrong_link"

        source_labels = {value[0] for value in source_truth.values()}
        truth_class = "unproven"
        if truth_label is not None and source_labels:
            truth_class = "same_person" if truth_label in source_labels else "different_person"

        first_box = None
        if candidate_boxes[(slot, candidate_track_id)]:
            first_box = min(candidate_boxes[(slot, candidate_track_id)], key=lambda item: item[0])[1]

        events.append(
            {
                "camera": slot,
                "candidate_track_id": candidate_track_id,
                "source_track_ids": sorted(source_ids),
                "source_truth": source_truth,
                "candidate_truth_label": truth_label,
                "candidate_first_ms": first_ms,
                "candidate_last_ms": last_ms,
                "candidate_bbox": first_box,
                "face_proof_ms": proof_ms,
                "face_proof_delay_ms": None if proof_ms is None else round(proof_ms - first_ms, 3),
                "truth_source": truth_source,
                "truth_class": truth_class,
                "source_face_truth_available": bool(source_truth),
                "candidate_face_truth_available": proof is not None,
                "cpu_appearance_outcome": cpu_outcome,
                "cpu_linked_source_track_id": linked_source_id,
            }
        )
    return events


def _anonymize_groups(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    labels: set[str] = set()
    for group in groups:
        for event in group["events"]:
            labels.update(value[0] for value in event["source_truth"].values())
            if event["candidate_truth_label"]:
                labels.add(event["candidate_truth_label"])
    tokens = {label: f"identity_{index:03d}" for index, label in enumerate(sorted(labels), start=1)}

    result: list[dict[str, Any]] = []
    for group in groups:
        sanitized = dict(group)
        sanitized_events = []
        for event in group["events"]:
            clean = {key: value for key, value in event.items() if key not in {"source_truth", "candidate_truth_label"}}
            clean["source_identity_tokens"] = {
                str(track_id): tokens[label]
                for track_id, (label, _timestamp_ms) in event["source_truth"].items()
            }
            clean["candidate_identity_token"] = (
                None if event["candidate_truth_label"] is None else tokens[event["candidate_truth_label"]]
            )
            sanitized_events.append(clean)
        sanitized["events"] = sanitized_events
        result.append(sanitized)
    return result


def freeze_group(
    sessions: list[SessionRef],
    freeze_root: Path,
) -> tuple[list[SessionRef], list[dict[str, Any]]]:
    """Freeze one candidate group and return refs backed by the frozen bytes.

    Once a group is frozen, every later analysis must read the immutable copy,
    not the recorder retention directory.  Otherwise a repaired/recovered
    sidecar in the mutable source tree could silently change the reported truth
    while the supposedly frozen media stayed unchanged.
    """

    group_id = sessions[0].event_group_id
    target_group = freeze_root / group_id
    target_group.mkdir(parents=True, exist_ok=True)
    frozen_sessions: list[SessionRef] = []
    frozen: list[dict[str, Any]] = []
    for session in sessions:
        target = target_group / session.name
        if not target.exists():
            temporary = target_group / f".{session.name}.tmp-{uuid4().hex}"
            try:
                shutil.copytree(session.path, temporary)
                temporary.replace(target)
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
        frozen_session = _load_session(target)
        if frozen_session is None:
            raise RuntimeError(f"frozen continuity session is unreadable: {target}")
        if (
            frozen_session.engine_run_id != session.engine_run_id
            or frozen_session.event_group_id != session.event_group_id
        ):
            raise RuntimeError(
                "frozen continuity session lineage does not match its source group: "
                f"{target}"
            )
        frozen_sessions.append(frozen_session)
        files = [
            {"path": child.relative_to(target_group).as_posix(), "sha256": _sha256(child), "bytes": child.stat().st_size}
            for child in sorted(target.rglob("*"))
            if child.is_file()
        ]
        frozen.append({"session": session.name, "path": _display(target), "files": files})
    return frozen_sessions, frozen


def harvest(
    recording_root: Path,
    *,
    since_session: str | None = None,
    census_engine_run_id: str | None = None,
    freeze_root: Path | None = None,
) -> dict[str, Any]:
    recording_root = _path(recording_root)
    scanned_sessions = scan_recording_sessions(recording_root, since_session=since_session)
    census_sessions = (
        scanned_sessions
        if census_engine_run_id is None
        else [
            session
            for session in scanned_sessions
            if session.engine_run_id == census_engine_run_id
        ]
    )
    groups = _candidate_groups(scanned_sessions)
    raw_groups: list[dict[str, Any]] = []
    for (engine_run_id, event_group_id), sessions in sorted(groups.items()):
        if freeze_root is None:
            evidence_sessions = sessions
            frozen: list[dict[str, Any]] = []
        else:
            evidence_sessions, frozen = freeze_group(sessions, _path(freeze_root))
        events = analyze_group(evidence_sessions)
        raw_groups.append(
            {
                "engine_run_id": engine_run_id,
                "event_group_id": event_group_id,
                "sessions": [session.name for session in sessions],
                "events": events,
                "frozen_media": frozen,
            }
        )
    sanitized = _anonymize_groups(raw_groups)
    events = [event for group in sanitized for event in group["events"]]
    later = [event for event in events if event["truth_source"] == "independent_later_face"]
    return {
        "schema_version": 1,
        "mode": "current_tracker_continuity_rescue_harvest",
        "qualification_eligible": False,
        "recording_root": _display(recording_root),
        "since_session": since_session,
        "census_engine_run_id": census_engine_run_id,
        "trigger_reason": TRIGGER_REASON,
        "retained_recording_census": retained_recording_census(census_sessions),
        "groups": sanitized,
        "summary": {
            "candidate_event_groups": len(sanitized),
            "candidate_events": len(events),
            "later_face_proven_events": len(later),
            "same_cycle_face_events": sum(
                event["truth_source"] == "same_cycle_face" for event in events
            ),
            "unproven_events": sum(event["truth_class"] == "unproven" for event in events),
            "missing_source_face_truth": sum(
                not bool(event["source_face_truth_available"]) for event in events
            ),
            "missing_candidate_face_truth": sum(
                not bool(event["candidate_face_truth_available"]) for event in events
            ),
            "same_person": sum(event["truth_class"] == "same_person" for event in later),
            "different_person": sum(event["truth_class"] == "different_person" for event in later),
            "cpu_abstentions": sum(event["cpu_appearance_outcome"] == "abstained" for event in later),
            "cpu_wrong_links": sum(event["cpu_appearance_outcome"] == "wrong_link" for event in later),
            "promotion_eligible_residuals": sum(
                event["truth_class"] == "same_person"
                and event["cpu_appearance_outcome"] in {"abstained", "wrong_link"}
                for event in later
            ),
            "hard_negatives": sum(event["truth_class"] == "different_person" for event in later),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording-root", type=Path, default=DEFAULT_RECORDING_ROOT)
    parser.add_argument("--since-session")
    run_scope = parser.add_mutually_exclusive_group()
    run_scope.add_argument("--census-engine-run-id")
    run_scope.add_argument(
        "--current-engine-census",
        "--current-engine-only",
        dest="current_engine_census",
        action="store_true",
        help=(
            "Scope only the retained-coverage census to the engine run in the live IPC status "
            "document. Tagged candidate evidence is still harvested across retained engine runs."
        ),
    )
    parser.add_argument("--freeze-root", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    census_engine_run_id = (
        current_engine_run_id()
        if args.current_engine_census
        else args.census_engine_run_id
    )
    result = harvest(
        args.recording_root,
        since_session=args.since_session,
        census_engine_run_id=census_engine_run_id,
        freeze_root=args.freeze_root,
    )
    output = _path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], sort_keys=True))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
