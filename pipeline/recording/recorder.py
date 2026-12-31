from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import shutil
import signal
import threading
import time
from typing import Any, Iterable, Mapping
from uuid import uuid4

from pipeline.passage.review import recording_has_saved_review

from pipeline.recording.policy import (
    AutomaticRecordingPolicy,
    _validation_audit_window_bounds,
)
from pipeline.recording.continuity import (
    RecordingContinuityLedger,
    default_continuity_log_path,
)

from pipeline.runtime.doorway import PASSAGE_CONTACT_PAIR_SECONDS
from pipeline.preview.ipc import default_ipc_dir, read_status
from pipeline.recording.ipc import (
    RecordingFrame,
    RecordingStreamReader,
    request_recording_pair,
)
from pipeline.recording.library import RecordingLibrary
from pipeline.recording.sidecars import compress_samples_sidecar
from pipeline.recording.status import default_recorder_status_path
from pipeline.recording.writer import (
    DualPreviewRecorder,
    RECORDING_COMPLETE_MARKER,
    REVIEW_LEASE_MARKER,
    VALIDATION_AUDIT_COMPLETE_MARKER,
    VALIDATION_AUDIT_MARKER,
    build_recording_review_summary,
    iter_recordings,
    load_manifest,
    manifest_has_attendance_evidence,
    publish_recording_attendance_index,
    recover_fragmented_recording,
    update_recording_metadata,
)
from pipeline.recording.timing import (
    build_timing_summary,
    load_timing_rows,
    read_boot_id,
)
from pipeline.runtime.logging_config import configure_application_logging


logger = logging.getLogger(__name__)


GIB = 1024**3
MIB = 1024**2
AUTOMATIC_METADATA_KEY = "automatic"
RETENTION_BACKGROUND = "background"
RETENTION_CONTEXT = "context"
RETENTION_EVENT = "event"
RETENTION_CLASSES = (RETENTION_BACKGROUND, RETENTION_CONTEXT, RETENTION_EVENT)


def _review_lease_protected(session_dir: Path, *, now_unix: float) -> bool:
    """Honor short-lived review leases without pinning recordings forever."""
    marker = session_dir / REVIEW_LEASE_MARKER
    if not marker.is_file():
        return False
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
        expires_at = float(payload.get("expires_at_unix"))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        marker.unlink(missing_ok=True)
        return False
    if expires_at <= float(now_unix):
        marker.unlink(missing_ok=True)
        return False
    return True

RECORDING_TRACK_FIELDS = (
    "track_id",
    "frame_index",
    "timestamp_ms",
    "bbox",
    "confidence",
    "label",
    "is_known",
    "decision_status",
    "decision_label",
    "decision_score",
    "decision_reason",
    "candidate_label",
    "candidate_score",
    "second_candidate_label",
    "second_candidate_score",
    "candidate_margin",
    "match_frame_index",
    "face_bbox",
    "metering_face_bbox",
    "face_age_frames",
    "face_confidence",
    "face_blur_score",
    "face_brightness_score",
    "face_quality_metrics",
    "face_capture",
    "face_checks",
    "face_rejection_reason",
    "face_work_status",
    "passage_identity",
    "pad_status",
    "pad_checks",
    "pad_frame_index",
    "pad_live_score",
    "pad_spoof_score",
    "pad_device_overlap",
    "pad_device_class",
    "pose_keypoints",
    "pose_direction",
    "track_association",
    "appearance",
)

PASSAGE_PROVENANCE_FIELDS = (
    "enabled",
    "mode",
    "candidate_id",
    "run_id",
    "model_sha256",
    "profile_sha256",
)
SOURCE_REQUEST_LEAD_SECONDS = 1.0 / 30.0
RECORDING_LOOKBACK_SECONDS = PASSAGE_CONTACT_PAIR_SECONDS + 3.0
STATUS_FRESH_SECONDS = 2.0
STATUS_LIVE_PAIR_LIMIT_SECONDS = 5.0
FACE_EVIDENCE_POST_ROLL_SECONDS = 3.0
VALIDATION_AUDIT_PASSAGE_BINDING_FIELDS = tuple(
    field
    for field in PASSAGE_PROVENANCE_FIELDS
    if field not in {"enabled", "run_id"}
)

PASSAGE_EVENT_FIELDS = (
    "event_id",
    "direction",
    "status",
    "timestamp_ms",
    "identity_label",
    "identity_source",
    "identity_confidence",
    "confidence",
    "reason",
)
VALIDATION_AUDIT_SCHEDULE_VERSION = 1
VALIDATION_AUDIT_START_LATE_TOLERANCE_SECONDS = 2.0


def _next_periodic_deadline(deadline: float, now: float, interval: float) -> float:
    """Advance a periodic clock without accumulating delay or catching up in bursts."""
    if interval <= 0.0:
        return now
    if deadline <= 0.0:
        return now + interval
    next_deadline = deadline + interval
    if next_deadline <= now:
        skipped = int((now - next_deadline) / interval) + 1
        next_deadline += skipped * interval
    return next_deadline


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(dict(payload), separators=(",", ":")) + "\n", encoding="utf-8")
    temporary.replace(path)


def _append_jsonl_durable(path: Path, payload: Mapping[str, Any]) -> None:
    """Append one small evidence row and make it durable before returning."""

    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(dict(payload), separators=(",", ":")) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())


@dataclass(frozen=True, slots=True)
class RecorderHealthDecision:
    allowed: bool
    max_fps: float
    reasons: tuple[str, ...]


class RecorderHealthGate:
    """Fail recording first when engine, capture, memory, or thermals are stressed."""

    def __init__(self, policy: AutomaticRecordingPolicy) -> None:
        self.policy = policy
        self._last_ring_counts: dict[str, int] = {}
        self._suspended_until = 0.0

    def evaluate(
        self,
        status: Mapping[str, Any] | None,
        *,
        now: float | None = None,
    ) -> RecorderHealthDecision:
        current = time.monotonic() if now is None else float(now)
        if not status:
            return RecorderHealthDecision(False, 0.0, ("engine_status_unavailable",))
        if status.get("state") != "running":
            return RecorderHealthDecision(False, 0.0, ("engine_not_running",))

        health = status.get("health") if isinstance(status.get("health"), Mapping) else {}
        streams = status.get("streams") if isinstance(status.get("streams"), Mapping) else {}
        hard_reasons: list[str] = []
        degrade_reasons: list[str] = []

        pressure = str(health.get("memory_pressure") or "unknown")
        if pressure == "critical":
            hard_reasons.append("memory_critical")
        elif pressure == "warning":
            degrade_reasons.append("memory_warning")

        temperatures = [
            float(value)
            for value in (health.get("cpu_temp_c"), health.get("gpu_temp_c"))
            if isinstance(value, (int, float))
        ]
        hottest = max(temperatures, default=0.0)
        if hottest >= self.policy.temperature_suspend_c:
            hard_reasons.append("temperature_high")
        elif hottest >= self.policy.temperature_degrade_c:
            degrade_reasons.append("temperature_warm")

        ring_incremented = False
        for slot_id, raw_stream in streams.items():
            if not isinstance(raw_stream, Mapping):
                continue
            capture_health = raw_stream.get("capture_health")
            capture_health = capture_health if isinstance(capture_health, Mapping) else {}
            ring_count = int(capture_health.get("ring_no_free_slots") or 0)
            previous = self._last_ring_counts.get(str(slot_id))
            if previous is not None and ring_count > previous:
                ring_incremented = True
            self._last_ring_counts[str(slot_id)] = ring_count

        if ring_incremented:
            hard_reasons.append("camera_ring_backpressure")

        # Gate on ring exhaustion, not engine throughput; recorder is deprioritized and non-blocking.

        if hard_reasons:
            self._suspended_until = max(
                self._suspended_until,
                current + self.policy.health_suspend_seconds,
            )
        if current < self._suspended_until:
            reasons = hard_reasons or ["health_cooldown"]
            return RecorderHealthDecision(False, 0.0, tuple(reasons))

        if degrade_reasons:
            return RecorderHealthDecision(
                True,
                self.policy.degraded_event_fps,
                tuple(degrade_reasons),
            )
        return RecorderHealthDecision(True, self.policy.event_fps, ())


def activity_from_status(status: Mapping[str, Any]) -> tuple[bool, tuple[str, ...]]:
    """Both cameras touched bottom within the contact pairing window, in either order."""
    streams = status.get("streams") if isinstance(status.get("streams"), Mapping) else {}
    inside = int(streams.get("A", {}).get("last_bottom_contact_at_ns") or 0)
    outside = int(streams.get("B", {}).get("last_bottom_contact_at_ns") or 0)
    published = int(status.get("published_at_monotonic_ns") or 0)
    pair_ns = int(PASSAGE_CONTACT_PAIR_SECONDS * 1_000_000_000)
    paired = (
        min(inside, outside) > 0
        and abs(inside - outside) <= pair_ns
        and 0 <= published - max(inside, outside) <= pair_ns
    )
    return (True, ("paired_bottom_contact",)) if paired else (False, ())


def passage_event_ids_from_status(status: Mapping[str, Any]) -> tuple[set[str], set[str]]:
    """Return (all_event_ids, fresh_event_ids) from status['passage']['events']."""
    passage = status.get("passage")
    if not isinstance(passage, Mapping):
        return set(), set()
    raw_events = passage.get("events")
    if not isinstance(raw_events, list) or not raw_events:
        return set(), set()
    published_ns = int(status.get("published_at_monotonic_ns") or 0)
    published_ms = published_ns / 1_000_000.0 if published_ns > 0 else None
    all_ids: set[str] = set()
    fresh_ids: set[str] = set()
    max_age_s = RECORDING_LOOKBACK_SECONDS + 2.0
    for event in raw_events:
        if not isinstance(event, Mapping):
            continue
        event_id = str(event.get("event_id") or "").strip()
        if not event_id:
            continue
        event_status = str(event.get("status") or "").strip().lower()
        if event_status in {"rejected", "cancelled", "ignored"}:
            continue
        all_ids.add(event_id)
        raw_ts = event.get("timestamp_ms")
        if published_ms is not None and raw_ts is not None:
            try:
                age_s = (published_ms - float(raw_ts)) / 1_000.0
            except (TypeError, ValueError):
                age_s = 0.0
            if -2.0 <= age_s <= max_age_s:
                fresh_ids.add(event_id)
        else:
            fresh_ids.add(event_id)
    return all_ids, fresh_ids


def useful_face_capture_epochs(status: Mapping[str, Any]) -> set[tuple[str, int, int]]:
    """Return tracker epochs that queued one useful candidate face.

    This is an acquisition hint only. It does not imply a known identity and it
    never participates in recognition or Passage routing.
    """

    streams = status.get("streams") if isinstance(status.get("streams"), Mapping) else {}
    result: set[tuple[str, int, int]] = set()

    def add_queued_epoch(slot: str, track: Mapping[str, Any]) -> bool:
        if track.get("track_id") is None:
            return False
        queued_frame = track.get("last_queued_source_frame_index")
        if queued_frame is None:
            capture = track.get("face_capture")
            capture = capture if isinstance(capture, Mapping) else {}
            queued_frame = capture.get("last_queued_source_frame_index")
            queued_epoch = capture.get("last_queued_track_epoch_frame_index")
        else:
            queued_epoch = track.get("last_queued_track_epoch_frame_index")
        if queued_frame is None:
            return False
        epoch = queued_frame if queued_epoch is None else queued_epoch
        try:
            result.add((str(slot), int(track["track_id"]), int(epoch)))
        except (TypeError, ValueError):
            return False
        return True

    for slot, stream in streams.items():
        if not isinstance(stream, Mapping):
            continue
        tracks = stream.get("tracks")
        if not isinstance(tracks, list):
            continue
        for track in tracks:
            if not isinstance(track, Mapping) or track.get("track_id") is None:
                continue
            capture = track.get("face_capture")
            if not isinstance(capture, Mapping):
                continue
            if add_queued_epoch(str(slot), track):
                continue
            quality = capture.get("quality")
            quality = quality if isinstance(quality, Mapping) else {}
            if capture.get("pad_status") != "live" or quality.get("eligible") is not True:
                continue
            epoch = capture.get("track_epoch_frame_index")
            if epoch is None:
                epoch = capture.get("source_frame_index")
            if epoch is None:
                continue
            try:
                result.add((str(slot), int(track["track_id"]), int(epoch)))
            except (TypeError, ValueError):
                continue
        progress = stream.get("recognition_progress")
        progress = progress if isinstance(progress, Mapping) else {}
        recent_retirements = progress.get("recent_retirements")
        if isinstance(recent_retirements, list):
            for retired in recent_retirements:
                if isinstance(retired, Mapping):
                    add_queued_epoch(str(slot), retired)
    return result


def _recording_metadata(manifest: Mapping[str, Any]) -> dict[str, Any]:
    metadata = manifest.get("metadata")
    return dict(metadata) if isinstance(metadata, Mapping) else {}


def _retention_class(manifest: Mapping[str, Any]) -> str | None:
    value = str(_recording_metadata(manifest).get("retention_class") or "")
    return value if value in RETENTION_CLASSES else None


def _event_group_id(manifest: Mapping[str, Any]) -> str | None:
    value = str(_recording_metadata(manifest).get("event_group_id") or "").strip()
    return value or None


def _has_passage_evidence(manifest: Mapping[str, Any]) -> bool:
    """Return whether a session already contains or is linked to Passage evidence."""

    metadata = _recording_metadata(manifest)
    reasons = {str(value) for value in metadata.get("trigger_reasons") or ()}
    if reasons & {"passage_confirmed", "passage_expired"}:
        return True
    review = manifest.get("review_summary")
    review = review if isinstance(review, Mapping) else {}
    events = review.get("passage_events")
    return isinstance(events, list) and any(isinstance(event, Mapping) for event in events)


def _has_enrolled_passage_evidence(manifest: Mapping[str, Any]) -> bool:
    """Return whether a session contains a Passage event for an enrolled identity."""
    review = manifest.get("review_summary")
    review = review if isinstance(review, Mapping) else {}
    events = review.get("passage_events")
    has_event = isinstance(events, list) and any(isinstance(event, Mapping) for event in events)
    if isinstance(events, list):
        for event in events:
            if isinstance(event, Mapping) and str(event.get("identity_label") or "").strip():
                return True
    if has_event and bool(review.get("known_presence")):
        return True
    metadata = _recording_metadata(manifest)
    linked = metadata.get("linked_events")
    if isinstance(linked, list):
        for event in linked:
            if isinstance(event, Mapping) and str(event.get("identity_label") or "").strip():
                return True
    return False


def _directory_size(path: Path) -> int:
    total = 0
    for child in path.rglob("*"):
        try:
            if child.is_file():
                total += child.stat().st_size
        except OSError:
            continue
    return total


def _session_size_bytes(session_dir: Path, manifest: Mapping[str, Any]) -> int:
    cached_bytes = manifest.get("payload_bytes")
    if (
        manifest.get("state") != "recording"
        and isinstance(cached_bytes, int)
        and cached_bytes > 0
    ):
        return cached_bytes
    return _directory_size(session_dir)


class RecordingRetention:
    def __init__(self, policy: AutomaticRecordingPolicy) -> None:
        self.policy = policy
        self._manifest_cache: dict[str, tuple[tuple[int, int, bool], dict[str, Any]]] = {}

    def _scan_session_record(
        self,
        session_dir: Path,
        *,
        now_unix: float,
    ) -> dict[str, Any] | None:
        manifest_path = session_dir / "manifest.json"
        try:
            st = manifest_path.stat()
        except OSError:
            return None
        val_audit = (session_dir / VALIDATION_AUDIT_MARKER).is_file()
        cache_key = (st.st_mtime_ns, st.st_size, val_audit)
        cached = self._manifest_cache.get(session_dir.name)
        if cached is not None and cached[0] == cache_key:
            base = dict(cached[1])
        else:
            try:
                manifest = load_manifest(session_dir)
            except (OSError, ValueError, TypeError):
                return None
            retention_class = _retention_class(manifest)
            if retention_class is None:
                return None
            base = {
                "path": session_dir,
                "class": retention_class,
                "event_group_id": _event_group_id(manifest),
                "passage_direct": _has_passage_evidence(manifest),
                "enrolled_passage_direct": _has_enrolled_passage_evidence(manifest),
                "recognized_event": retention_class != RETENTION_BACKGROUND
                and bool((manifest.get("review_summary") or {}).get("known_presence")),
                "useful_face_capture": "useful_face_capture"
                in set(_recording_metadata(manifest).get("sampling_reasons") or ()),
                "has_people": bool((manifest.get("review_summary") or {}).get("has_people")),
                "attendance_evidence": manifest_has_attendance_evidence(manifest),
                "started_at": str(manifest.get("started_at") or ""),
                "day_segments": RecordingLibrary._manifest_day_segments(manifest),
                "bytes": _session_size_bytes(session_dir, manifest),
                "active": manifest.get("state") == "recording",
                "validation_audit": val_audit,
            }
            self._manifest_cache[session_dir.name] = (cache_key, base)
            base = dict(base)
        base["saved_review"] = recording_has_saved_review(session_dir.name)
        base["review_lease_protected"] = _review_lease_protected(
            session_dir,
            now_unix=now_unix,
        )
        return base

    def snapshot(self) -> dict[str, Any]:
        root = self.policy.root
        usage = {name: 0 for name in RETENTION_CLASSES}
        counts = {name: 0 for name in RETENTION_CLASSES}
        day_segments: list[tuple[str, float, float]] = []
        background_bytes = 0
        background_count = 0
        validation_audit_bytes = 0
        validation_audit_count = 0
        if root.exists():
            for session_dir, manifest in iter_recordings(root):
                retention_class = _retention_class(manifest)
                if retention_class is None:
                    continue
                day_segments.extend(RecordingLibrary._manifest_day_segments(manifest))
                session_bytes = _session_size_bytes(session_dir, manifest)
                usage[retention_class] += session_bytes
                counts[retention_class] += 1
                if retention_class == RETENTION_BACKGROUND:
                    if (session_dir / VALIDATION_AUDIT_MARKER).is_file():
                        validation_audit_bytes += session_bytes
                        validation_audit_count += 1
                    else:
                        background_bytes += session_bytes
                        background_count += 1
        try:
            disk = shutil.disk_usage(root if root.exists() else root.parent)
            free_bytes = int(disk.free)
            total_bytes = int(disk.total)
        except OSError:
            free_bytes = 0
            total_bytes = 0
        return {
            "bytes": usage,
            "counts": counts,
            "disk_free_bytes": free_bytes,
            "disk_total_bytes": total_bytes,
            "reserve_bytes": int(self.policy.recording_reserve_bytes),
            "continuous_review_seconds": float(self.policy.continuous_review_seconds),
            "background_bytes": background_bytes,
            "background_count": background_count,
            "pre_roll_fps": float(self.policy.background_fps),
            "pre_roll_chunk_seconds": float(self.policy.background_chunk_seconds),
            "pre_roll_chunks": int(self.policy.pre_roll_chunks),
            "validation_audit_bytes": validation_audit_bytes,
            "validation_audit_count": validation_audit_count,
            "day_summaries": RecordingLibrary._summarize_day_segments(day_segments),
            "storage_pressure": free_bytes < self.policy.recording_reserve_bytes,
        }

    def enforce(
        self,
        *,
        now: datetime | None = None,
        protected_paths: Iterable[Path] = (),
    ) -> dict[str, Any]:
        root = self.policy.root
        current_time = datetime.now(timezone.utc) if now is None else now
        if current_time.tzinfo is None:
            raise ValueError("retention enforcement requires a timezone-aware current time")
        protected = {Path(path) for path in protected_paths}
        now_unix = current_time.timestamp()
        root.mkdir(parents=True, exist_ok=True)
        free_bytes = int(shutil.disk_usage(root).free)
        all_sessions: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        for entry in sorted(root.iterdir(), key=lambda p: p.name):
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            record = self._scan_session_record(entry, now_unix=now_unix)
            if record is None:
                continue
            seen_names.add(entry.name)
            all_sessions.append(record)
        if len(self._manifest_cache) > len(seen_names):
            for stale_name in set(self._manifest_cache) - seen_names:
                self._manifest_cache.pop(stale_name, None)
        passage_groups = {
            str(item["event_group_id"])
            for item in all_sessions
            if item.get("passage_direct") and item.get("event_group_id")
        }
        enrolled_passage_groups = {
            str(item["event_group_id"])
            for item in all_sessions
            if item.get("enrolled_passage_direct") and item.get("event_group_id")
        }
        recognized_groups = {
            str(item["event_group_id"]) for item in all_sessions
            if item["recognized_event"] and item.get("event_group_id")
        }
        for item in all_sessions:
            item["recognized_event"] = item["recognized_event"] or (
                str(item.get("event_group_id")) in recognized_groups
            )
            item["passage_evidence"] = bool(
                item.get("passage_direct")
                or (
                    item.get("event_group_id")
                    and str(item["event_group_id"]) in passage_groups
                )
            )
            item["enrolled_passage_evidence"] = bool(
                item.get("enrolled_passage_direct")
                or (
                    item.get("event_group_id")
                    and str(item["event_group_id"]) in enrolled_passage_groups
                )
            )
        sessions = [item for item in all_sessions if not item["active"]]

        deleted: list[str] = []
        cleanup_target = self.policy.recording_reserve_bytes + self.policy.recording_working_bytes

        # Reclaim sidecar text bloat (typically 7-10x via gzip) before evicting any footage.
        compressed_count = 0
        compressed_bytes = 0
        max_compress = 16 if free_bytes < cleanup_target else 8
        for item in sessions:
            if compressed_count >= max_compress:
                break
            session_path = Path(item["path"])
            if session_path in protected:
                continue
            saved = compress_samples_sidecar(session_path)
            if saved > 0:
                compressed_count += 1
                compressed_bytes += saved
                item["bytes"] = max(0, int(item["bytes"]) - saved)
        if compressed_bytes > 0:
            free_bytes = int(shutil.disk_usage(root).free)

        def younger_than(item: Mapping[str, Any], minimum_age: float) -> bool:
            if minimum_age <= 0.0:
                return False
            raw_started_at = str(item.get("started_at") or "").strip()
            try:
                started_at = datetime.fromisoformat(raw_started_at.replace("Z", "+00:00"))
            except ValueError:
                return False
            if started_at.tzinfo is None:
                return False
            age_seconds = max(0.0, (current_time - started_at).total_seconds())
            return age_seconds < minimum_age

        def reserve_protects_validation_audit(item: Mapping[str, Any]) -> bool:
            if not item.get("validation_audit"):
                return False
            return younger_than(item, float(self.policy.validation_audit_min_retention_seconds))

        def reserve_protects_continuous_review(item: Mapping[str, Any]) -> bool:
            return younger_than(item, float(self.policy.continuous_review_seconds))

        def remove_session(item: Mapping[str, Any]) -> bool:
            nonlocal free_bytes
            path = Path(item["path"])
            if (
                not path.exists()
                or path in protected
                or bool(item.get("saved_review"))
                or recording_has_saved_review(path.name)
                or bool(item.get("review_lease_protected"))
                or _review_lease_protected(path, now_unix=time.time())
            ):
                return False
            shutil.rmtree(path, ignore_errors=False)
            self._manifest_cache.pop(path.name, None)
            deleted.append(path.name)
            free_bytes = int(shutil.disk_usage(root).free)
            return True

        def evidence_priority(item: Mapping[str, Any]) -> int:
            if bool(item.get("enrolled_passage_evidence")):
                return 6
            if bool(item.get("passage_evidence")):
                return 5
            if bool(item.get("recognized_event")) or bool(item.get("useful_face_capture")):
                return 4
            rclass = str(item["class"])
            if rclass == RETENTION_BACKGROUND:
                return 1 if bool(item.get("has_people")) else 0
            return {
                RETENTION_CONTEXT: 2,
                RETENTION_EVENT: 3,
            }.get(rclass, 3)

        def is_empty_background(item: Mapping[str, Any]) -> bool:
            return (
                str(item["class"]) == RETENTION_BACKGROUND
                and not bool(item.get("has_people"))
                and not bool(item.get("passage_evidence"))
                and not bool(item.get("enrolled_passage_evidence"))
                and not bool(item.get("recognized_event"))
                and not bool(item.get("useful_face_capture"))
                and not bool(item.get("validation_audit"))
            )

        # Proactively expire empty (zero-people) background sessions past the configured
        # age limit so dark/empty corridors never crowd out real classroom events.
        empty_max_age = float(self.policy.empty_background_max_age_seconds)
        if empty_max_age > 0.0:
            expired_empty = [
                item for item in sessions
                if is_empty_background(item) and not younger_than(item, empty_max_age)
            ]
            expired_empty.sort(key=lambda item: str(item["started_at"]))
            for victim in expired_empty:
                remove_session(victim)

        recent_review = [
            item for item in sessions
            if reserve_protects_continuous_review(item)
            and not reserve_protects_validation_audit(item)
        ]
        ordinary = [
            item for item in sessions
            if not reserve_protects_validation_audit(item)
            and not reserve_protects_continuous_review(item)
        ]
        recent_audits = [item for item in sessions if reserve_protects_validation_audit(item)]
        ordinary.sort(
            key=lambda item: (
                evidence_priority(item),
                str(item["started_at"]),
            )
        )
        recent_review.sort(
            key=lambda item: (
                evidence_priority(item),
                str(item["started_at"]),
            )
        )
        recent_audits.sort(key=lambda item: str(item["started_at"]))
        for victim in ordinary:
            if free_bytes >= cleanup_target:
                break
            remove_session(victim)

        if free_bytes < self.policy.recording_reserve_bytes:
            for victim in [*recent_review, *recent_audits]:
                if free_bytes >= self.policy.recording_reserve_bytes:
                    break
                remove_session(victim)

        surviving = [item for item in all_sessions if Path(item["path"]).exists()]
        usage = {name: 0 for name in RETENTION_CLASSES}
        counts = {name: 0 for name in RETENTION_CLASSES}
        background_bytes = 0
        background_count = 0
        validation_audit_bytes = 0
        validation_audit_count = 0
        passage_evidence_bytes = 0
        passage_evidence_count = 0
        saved_review_bytes = 0
        saved_review_count = 0
        day_segments: list[tuple[str, float, float]] = []
        for item in surviving:
            retention_class = str(item["class"])
            usage[retention_class] += int(item["bytes"])
            counts[retention_class] += 1
            if item.get("saved_review"):
                saved_review_bytes += int(item["bytes"])
                saved_review_count += 1
            if item.get("passage_evidence"):
                passage_evidence_bytes += int(item["bytes"])
                passage_evidence_count += 1
            day_segments.extend(item.get("day_segments") or ())
            if retention_class == RETENTION_BACKGROUND:
                if item.get("validation_audit"):
                    validation_audit_bytes += int(item["bytes"])
                    validation_audit_count += 1
                else:
                    background_bytes += int(item["bytes"])
                    background_count += 1
        publish_recording_attendance_index(
            root,
            {
                Path(item["path"]).name
                for item in surviving
                if item.get("attendance_evidence")
            },
        )
        try:
            disk = shutil.disk_usage(root)
            free_bytes = int(disk.free)
            total_bytes = int(disk.total)
        except OSError:
            free_bytes = 0
            total_bytes = 0
        return {
            "bytes": usage,
            "counts": counts,
            "disk_free_bytes": free_bytes,
            "disk_total_bytes": total_bytes,
            "reserve_bytes": int(self.policy.recording_reserve_bytes),
            "continuous_review_seconds": float(self.policy.continuous_review_seconds),
            "background_bytes": background_bytes,
            "background_count": background_count,
            "pre_roll_fps": float(self.policy.background_fps),
            "pre_roll_chunk_seconds": float(self.policy.background_chunk_seconds),
            "pre_roll_chunks": int(self.policy.pre_roll_chunks),
            "validation_audit_bytes": validation_audit_bytes,
            "validation_audit_count": validation_audit_count,
            "passage_evidence_bytes": passage_evidence_bytes,
            "passage_evidence_count": passage_evidence_count,
            "saved_review_bytes": saved_review_bytes,
            "saved_review_count": saved_review_count,
            "day_summaries": RecordingLibrary._summarize_day_segments(day_segments),
            "storage_pressure": free_bytes < self.policy.recording_reserve_bytes,
            "deleted": deleted,
        }


def recover_interrupted_sessions(root: Path) -> int:
    """Make crashed automatic sessions eligible for later retention cleanup."""
    recovered = 0
    if not root.exists():
        return recovered
    for session_dir in root.iterdir():
        if not session_dir.is_dir():
            continue
        if (session_dir / RECORDING_COMPLETE_MARKER).is_file():
            continue
        try:
            manifest = load_manifest(session_dir)
        except (OSError, ValueError, TypeError):
            continue
        if manifest.get("state") != "recording":
            continue
        metadata = _recording_metadata(manifest)
        if not metadata.get(AUTOMATIC_METADATA_KEY):
            continue
        if manifest.get("video_encoding") == "fragmented_mp4":
            recover_fragmented_recording(session_dir, manifest)
        timing = manifest.get("timing")
        timing = timing if isinstance(timing, Mapping) else {}
        anchor = timing.get("anchor")
        anchor = anchor if isinstance(anchor, Mapping) else {}
        timing_rows = load_timing_rows(session_dir, manifest)
        if timing_rows and anchor:
            timing_summary = build_timing_summary(
                timing_rows,
                anchor=anchor,
                fps=float(manifest.get("target_fps") or 0.0),
            )
            timing_summary["anchor"] = dict(anchor)
            manifest["timing"] = timing_summary
            manifest["paired_samples"] = max(
                int(manifest.get("paired_samples") or 0),
                len(timing_rows),
            )
        manifest["state"] = "interrupted"
        manifest["finished_at"] = _utc_now()
        manifest["error"] = "automatic recorder stopped before clean finalization"
        temporary = session_dir / "manifest.tmp"
        temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        temporary.replace(session_dir / "manifest.json")
        if timing_rows:
            try:
                build_recording_review_summary(session_dir)
            except (OSError, ValueError, TypeError):
                pass
        recovered += 1
    return recovered


class AutomaticRecorder:
    def __init__(
        self,
        policy: AutomaticRecordingPolicy | None = None,
        *,
        ipc_dir: Path | None = None,
        status_path: Path | None = None,
    ) -> None:
        self.policy = AutomaticRecordingPolicy.from_config() if policy is None else policy
        self.implementation_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.ipc_dir = default_ipc_dir() if ipc_dir is None else Path(ipc_dir)
        self.status_path = default_recorder_status_path() if status_path is None else Path(status_path)
        self.readers = {
            "A": RecordingStreamReader("A", ipc_dir=self.ipc_dir),
            "B": RecordingStreamReader("B", ipc_dir=self.ipc_dir),
        }
        self.health_gate = RecorderHealthGate(self.policy)
        self.retention = RecordingRetention(self.policy)
        self.continuity = RecordingContinuityLedger(
            log_path=default_continuity_log_path(self.status_path),
        )
        self.stop_event = threading.Event()
        self.recorder: DualPreviewRecorder | None = None
        self.mode = "idle"
        self.current_session: Path | None = None
        self.session_started_at = 0.0
        self.latest_status: dict[str, Any] | None = None
        self.latest_previews: dict[str, RecordingFrame] = {}
        self.sequences: dict[str, int | None] = {"A": None, "B": None}
        self.next_sample_at = 0.0
        self._source_request_token: int | None = None
        self.next_status_poll_at = 0.0
        self.next_retention_at = 0.0
        self.next_state_publish_at = 0.0
        self.next_validation_audit_at = 0.0
        self.validation_audit_schedule_path = self.status_path.with_name("validation_audit_schedule.json")
        self.validation_audit_opportunities_path = self.status_path.with_name(
            "validation_audit_opportunities.jsonl"
        )
        self.validation_audit_schedule_boot_id = read_boot_id()
        self.validation_audit_schedule_loaded = False
        self.validation_audit_schedule_persisted = False
        self.validation_audit_missed_count = 0
        self.validation_audit_schedule_reset_count = 0
        self.validation_audit_opportunity_count = 0
        self.validation_audit_input_usable_count = 0
        self.validation_audit_input_unavailable_count = 0
        self.validation_audit_input_unknown_count = 0
        self.validation_audit_operational_missed_count = 0
        self._pending_validation_audit_opportunity: dict[str, Any] | None = None
        self.validation_audit_until = 0.0
        self.event_until = 0.0
        self.event_started_at = 0.0
        self.face_evidence_until = 0.0
        self.face_evidence_started_at = 0.0
        self._face_evidence_epochs: set[tuple[str, int, int]] = set()
        self._seen_passage_event_ids: set[str] = set()
        self._passage_events_seeded = False
        self._pending_pairs: deque[tuple[float, RecordingFrame, RecordingFrame, dict[str, Any], bool, float]] = deque()
        self._buffer_limit = math.ceil(RECORDING_LOOKBACK_SECONDS * min(30.0, self.policy.event_fps)) + 2
        # Reuse 960x540x3 frame buffers instead of allocating/freeing 46 MB/s on the
        # glibc brk heap, which fragments RSS across long-running 24/7 recorder sessions.
        self._pool_lock = threading.Lock()
        self._frame_pool: deque[bytearray] = deque(maxlen=self._buffer_limit * 2 + 72)
        self._latest_backing: dict[str, int] = {}
        self._in_flight_backings: set[int] = set()
        self._buffer_dropped_pairs = 0
        self._next_write_at = 0.0
        self.event_reasons: set[str] = set()
        self._background_history: deque[Path] = deque()
        self._event_group_id: str | None = None
        self._session_validation_audit = False
        self._audit_random = random.SystemRandom()
        self._last_health = RecorderHealthDecision(False, 0.0, ("starting",))
        self._effective_fps = 0.0
        self._last_error: str | None = None
        self._last_retention: dict[str, Any] = {}
        self._storage: dict[str, Any] = {}
        self._retention_running = False
        self._retention_run_count = 0
        self._retention_last_duration_seconds: float | None = None
        self._retention_last_started_at: str | None = None
        self._retention_last_completed_at: str | None = None
        self._retention_wake = threading.Event()
        self._retention_thread: threading.Thread | None = None
        self._pending_compress: deque[Path] = deque(maxlen=64)
        self._last_source_pair_at = 0.0
        self.engine_run_id: str | None = None

    @staticmethod
    def _frame_backing(item: RecordingFrame | None) -> bytearray | None:
        if item is None:
            return None
        backing = getattr(item.frame, "base", None)
        return backing if isinstance(backing, bytearray) else None

    def _acquire_frame_buffer(self) -> bytearray | None:
        with self._pool_lock:
            try:
                return self._frame_pool.popleft()
            except IndexError:
                return None

    def _return_frame_buffer(self, buf: bytearray) -> None:
        with self._pool_lock:
            self._frame_pool.append(buf)

    def _set_latest_preview(self, slot_id: str, item: RecordingFrame) -> None:
        old = self.latest_previews.get(slot_id)
        self.latest_previews[slot_id] = item
        new_backing = self._frame_backing(item)
        old_backing = self._frame_backing(old)
        with self._pool_lock:
            if new_backing is not None:
                self._latest_backing[slot_id] = id(new_backing)
            else:
                self._latest_backing.pop(slot_id, None)
            if (
                old_backing is not None
                and old_backing is not new_backing
                and id(old_backing) not in self._in_flight_backings
                and id(old_backing) not in self._latest_backing.values()
            ):
                self._frame_pool.append(old_backing)

    def _release_in_flight_pair(self, camera_a: RecordingFrame, camera_b: RecordingFrame) -> None:
        with self._pool_lock:
            latest_ids = set(self._latest_backing.values())
            for item in (camera_a, camera_b):
                backing = self._frame_backing(item)
                if backing is None:
                    continue
                bid = id(backing)
                self._in_flight_backings.discard(bid)
                if bid not in latest_ids:
                    self._frame_pool.append(backing)

    def _clear_latest_previews(self) -> None:
        items = list(self.latest_previews.values())
        self.latest_previews.clear()
        with self._pool_lock:
            self._latest_backing.clear()
            for item in items:
                backing = self._frame_backing(item)
                if backing is not None and id(backing) not in self._in_flight_backings:
                    self._frame_pool.append(backing)

    def request_stop(self, *_args: Any) -> None:
        self.stop_event.set()
        self._retention_wake.set()

    def _run_retention_once(self, *, raise_on_error: bool = False) -> None:
        """Run archive maintenance without making it part of the sample clock."""

        started_monotonic = time.monotonic()
        self._retention_running = True
        self._retention_last_started_at = _utc_now()
        try:
            current_session = self.current_session
            self._last_retention = self.retention.enforce(
                protected_paths=(() if current_session is None else (current_session,))
            )
            self._retention_run_count += 1
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            self._last_retention = {
                "state": "error",
                "error": message,
            }
            self._last_error = f"retention: {message}"
            logger.error("automatic recorder retention error: %s", message)
            if raise_on_error:
                raise
        finally:
            self._retention_last_duration_seconds = round(
                max(0.0, time.monotonic() - started_monotonic),
                3,
            )
            self._retention_last_completed_at = _utc_now()
            self._retention_running = False

    def _run_retention_worker(self) -> None:
        interval = self.policy.retention_check_seconds
        while not self.stop_event.is_set():
            now = time.monotonic()
            wait_seconds = max(0.0, self.next_retention_at - now)
            self._retention_wake.wait(wait_seconds)
            self._retention_wake.clear()
            if self.stop_event.is_set():
                return
            compressed_any = False
            while self._pending_compress and not self.stop_event.is_set():
                session_path = self._pending_compress.popleft()
                if session_path != self.current_session:
                    compressed_any = True
                    try:
                        compress_samples_sidecar(session_path)
                    except OSError:
                        pass
            started_at = time.monotonic()
            if (
                not compressed_any
                or started_at >= self.next_retention_at
                or bool(self._storage.get("cleanup_needed"))
            ):
                self.next_retention_at = started_at + interval
                self._run_retention_once()

    def _start_retention_worker(self, *, run_immediately: bool = False) -> None:
        if self.stop_event.is_set() or self._retention_thread is not None:
            return
        self.next_retention_at = (
            time.monotonic()
            if run_immediately
            else time.monotonic() + self.policy.retention_check_seconds
        )
        self._retention_thread = threading.Thread(
            target=self._run_retention_worker,
            name="recording-retention",
            daemon=True,
        )
        self._retention_thread.start()

    def _stop_retention_worker(self) -> None:
        self.request_stop()
        thread = self._retention_thread
        if thread is not None and thread.ident is not None:
            thread.join(timeout=5.0)

    def run(self) -> int:
        signal.signal(signal.SIGTERM, self.request_stop)
        signal.signal(signal.SIGINT, self.request_stop)
        if not self.policy.enabled:
            self.mode = "disabled"
            self._publish_state(force=True)
            while not self.stop_event.wait(30.0):
                self._publish_state(force=True)
            self.mode = "stopped"
            self._publish_state(force=True)
            return 0
        # Publish ownership immediately before slow startup recovery/retention scans.
        self.mode = "starting"
        now = time.monotonic()
        if (
            self.policy.validation_audit_interval_seconds > 0.0
            and self.policy.validation_audit_duration_seconds > 0.0
        ):
            self._load_validation_audit_schedule(now)
        else:
            self._validation_audit_active(now, available=False)
        self._last_retention = {"state": "starting"}
        self._publish_state(force=True)
        self.policy.root.mkdir(parents=True, exist_ok=True)
        startup_event = self.continuity.record_startup()
        if startup_event and startup_event.get("event") == "recording_gap":
            logger.warning(
                "recording gap before startup cause=%s duration=%ss prev_session=%s",
                startup_event.get("cause"),
                startup_event.get("duration_seconds"),
                startup_event.get("previous_session_id"),
            )
        recovered = recover_interrupted_sessions(self.policy.root)
        if recovered:
            logger.warning("automatic recorder recovered %d interrupted session(s)", recovered)
        self._restore_pre_roll_history()
        self._start_retention_worker(run_immediately=True)
        logger.info(
            "automatic recorder started root=%s preroll=%gfps %gsx%d event=%gfps validation_audit=%gs/%gs",
            self.policy.root,
            self.policy.background_fps,
            self.policy.background_chunk_seconds,
            self.policy.pre_roll_chunks,
            self.policy.event_fps,
            self.policy.validation_audit_duration_seconds,
            self.policy.validation_audit_interval_seconds,
        )
        try:
            while not self.stop_event.is_set():
                now = time.monotonic()
                if now >= self.next_status_poll_at:
                    self._poll_status(now)
                    self.next_status_poll_at = now + self.policy.status_poll_seconds
                self._sample_if_due(now)
                self._flush_pending(now)
                self._publish_state()
                self.continuity.heartbeat(
                    monotonic_now=now,
                    session_id=None if self.current_session is None else self.current_session.name,
                    engine_run_id=self.engine_run_id,
                )
                self.stop_event.wait(self._seconds_until_next_work())
        finally:
            self._stop_retention_worker()
            self._flush_pending(time.monotonic(), drain=True)
            last_closed = self._close_session()
            self.continuity.record_shutdown(
                session_id=None if last_closed is None else last_closed.name,
                engine_run_id=self.engine_run_id,
            )
            for reader in self.readers.values():
                reader.close()
            self.mode = "stopped"
            self._effective_fps = 0.0
            self._publish_state(force=True)
        return 0

    def _seconds_until_next_work(self) -> float:
        """Sleep until the next real recorder deadline instead of polling at 50 Hz."""

        now = time.monotonic()
        acquisition_fps = self._acquisition_fps()
        # Do not let a later status/retention deadline mask an overdue A/B sample retry.
        if (
            acquisition_fps > 0.0
            and self.next_sample_at <= now
        ):
            return 0.01
        deadlines = [
            self.next_status_poll_at,
            self.next_state_publish_at,
        ]
        if self.next_validation_audit_at > now:
            deadlines.append(self.next_validation_audit_at)
        if self.validation_audit_until > now:
            deadlines.append(self.validation_audit_until)
        if acquisition_fps > 0.0:
            interval = 1.0 / acquisition_fps
            if self._source_request_token is None:
                request_at = self.next_sample_at - min(
                    interval,
                    SOURCE_REQUEST_LEAD_SECONDS,
                )
                if request_at <= now:
                    return 0.001
                deadlines.append(request_at)
            deadlines.append(self.next_sample_at)
        if self.event_until > now:
            deadlines.append(self.event_until)
        waits = [deadline - now for deadline in deadlines if deadline > now]
        if not waits:
            return 0.01
        return max(0.001, min(0.25, min(waits)))

    def _has_live_pair(self, now: float, status: Mapping[str, Any]) -> bool:
        """Only a recently advancing, paired dispatch can bridge a late status publication."""
        if not self._pending_pairs or not self.engine_run_id or status.get("engine_run_id") != self.engine_run_id:
            return False
        sampled, a, b, *_ = self._pending_pairs[-1]
        return (
            0 <= now - sampled <= 0.5
            and a.metadata.get("engine_run_id") == b.metadata.get("engine_run_id") == self.engine_run_id
            and bool(a.metadata.get("dispatch_id"))
            and a.metadata.get("dispatch_id") == b.metadata.get("dispatch_id")
            and all(frame.age_seconds <= 1.0 and frame.metadata.get("recording_available", True) for frame in (a, b))
        )

    def _poll_status(self, now: float) -> None:
        # A slow status writer is not a stopped engine. Preserve the existing
        # lookback only while both feeds are still advancing on the same run.
        status = read_status(ipc_dir=self.ipc_dir, max_age_seconds=STATUS_LIVE_PAIR_LIMIT_SECONDS)
        delayed = bool(status and status.get("age_seconds", 0.0) > STATUS_FRESH_SECONDS)
        health = self.health_gate.evaluate(status, now=now)
        self.latest_status = None if delayed else status
        if delayed and status and health.allowed:
            if self._last_health.allowed and self._has_live_pair(now, status):
                health = RecorderHealthDecision(True, health.max_fps, (*health.reasons, "engine_status_delayed"))
                # Keep source geometry and model provenance if a clip opens
                # here, but never replay stale contacts, names or audit signals.
                self.latest_status = {
                    "streams": {
                        slot: {"camera": stream.get("camera"), "frame_size": stream.get("frame_size")}
                        for slot, stream in (status.get("streams") or {}).items()
                        if isinstance(stream, Mapping)
                    },
                    "passage": self._passage_provenance(status),
                }
            else:
                health = RecorderHealthDecision(False, 0.0, ("engine_status_unavailable",))
        needed_cleanup = bool(self._storage.get("cleanup_needed"))
        try:
            root = self.policy.root
            disk = shutil.disk_usage(root if root.exists() else root.parent)
            self._storage = {
                "disk_free_bytes": int(disk.free),
                "disk_total_bytes": int(disk.total),
                "storage_pressure": disk.free < self.policy.recording_reserve_bytes,
                "cleanup_needed": disk.free < (
                    self.policy.recording_reserve_bytes + self.policy.recording_working_bytes // 2
                ),
            }
            storage_reason = "storage_pressure"
        except OSError:
            self._storage = {
                "disk_free_bytes": None,
                "disk_total_bytes": None,
                "storage_pressure": True,
                "cleanup_needed": False,
            }
            storage_reason = "storage_unavailable"
        if self._storage["cleanup_needed"] and not needed_cleanup:
            self._retention_wake.set()
        if self._storage["storage_pressure"]:
            reasons = tuple(dict.fromkeys((*health.reasons, storage_reason)))
            health = RecorderHealthDecision(False, 0.0, reasons)
        # Drain already-captured lookback frames before any non-storage suspension so
        # transient thermal/camera/engine hiccups never discard 8s of healthy footage.
        if (
            self._last_health.allowed
            and not health.allowed
            and not (set(health.reasons) & {"storage_pressure", "storage_unavailable"})
        ):
            self._flush_pending(now, drain=True)
        self._last_health = health
        self.continuity.observe_health(allowed=health.allowed, reasons=health.reasons)
        if not delayed:
            self.continuity.observe_cameras(status)
        if status is None or delayed:
            return
        incoming_run_id = str(status.get("engine_run_id") or "").strip() or None
        if self.engine_run_id is not None and incoming_run_id != self.engine_run_id:
            previous_run_id = self.engine_run_id
            self._flush_pending(now, drain=True)
            closed = self._close_session()
            if closed is not None:
                try:
                    update_recording_metadata(
                        closed,
                        {"ended_reason": "engine_run_changed"},
                    )
                except (OSError, ValueError, TypeError):
                    pass
            self.continuity.record_engine_restart(
                previous_run_id=previous_run_id,
                new_run_id=incoming_run_id,
                closed_session_id=None if closed is None else closed.name,
            )
            logger.info(
                "engine run changed previous=%s new=%s closed=%s",
                previous_run_id,
                incoming_run_id,
                None if closed is None else closed.name,
            )
            self.mode = "idle"
            self._clear_latest_previews()
            self.sequences = {"A": None, "B": None}
            self._source_request_token = None
            self.event_until = 0.0
            self.event_started_at = 0.0
            self.face_evidence_until = 0.0
            self.face_evidence_started_at = 0.0
            self._face_evidence_epochs.clear()
            self._seen_passage_event_ids.clear()
            self._passage_events_seeded = False
            self.event_reasons.clear()
            self._event_group_id = None
            # Audit clock survives engine restarts so restarts cannot postpone audit samples.
        self.engine_run_id = incoming_run_id
        capture_epochs = useful_face_capture_epochs(status)
        new_capture_epochs = capture_epochs - self._face_evidence_epochs
        self._face_evidence_epochs.update(capture_epochs)
        if len(self._face_evidence_epochs) > 512:
            self._face_evidence_epochs = set(capture_epochs)
        all_passage_ids, fresh_passage_ids = passage_event_ids_from_status(status)
        if not self._passage_events_seeded:
            self._passage_events_seeded = True
            new_passage_ids = fresh_passage_ids - self._seen_passage_event_ids
        else:
            new_passage_ids = all_passage_ids - self._seen_passage_event_ids
        self._seen_passage_event_ids.update(all_passage_ids)
        if len(self._seen_passage_event_ids) > 512:
            self._seen_passage_event_ids = set(all_passage_ids)
        active, reasons = activity_from_status(status)
        if new_passage_ids:
            active = True
            reasons = (*reasons, "passage_confirmed")
        if not self._last_health.allowed:
            return
        if new_capture_epochs:
            start = now - RECORDING_LOOKBACK_SECONDS
            self.face_evidence_started_at = (
                start
                if start > self.face_evidence_until
                else min(self.face_evidence_started_at, start)
            )
            self.face_evidence_until = max(
                self.face_evidence_until,
                now + FACE_EVIDENCE_POST_ROLL_SECONDS,
            )
        if active:
            start = now - RECORDING_LOOKBACK_SECONDS
            self.event_started_at = start if start > self.event_until else min(self.event_started_at, start)
            self.event_reasons.update(reasons)
            self.event_until = max(
                self.event_until,
                now + self.policy.event_post_roll_seconds,
            )

    def _persist_validation_audit_schedule(self) -> None:
        try:
            _atomic_json(
                self.validation_audit_schedule_path,
                {
                    "version": VALIDATION_AUDIT_SCHEDULE_VERSION,
                    "boot_id": self.validation_audit_schedule_boot_id,
                    "next_monotonic_seconds": self.next_validation_audit_at,
                    "missed_count": self.validation_audit_missed_count,
                    "reset_count": self.validation_audit_schedule_reset_count,
                    "opportunity_count": self.validation_audit_opportunity_count,
                    "input_usable_count": self.validation_audit_input_usable_count,
                    "input_unavailable_count": self.validation_audit_input_unavailable_count,
                    "input_unknown_count": self.validation_audit_input_unknown_count,
                    "operational_missed_count": self.validation_audit_operational_missed_count,
                },
            )
            self.validation_audit_schedule_persisted = True
        except OSError as exc:
            self.validation_audit_schedule_persisted = False
            self._last_error = f"validation_audit_schedule_write: {type(exc).__name__}: {exc}"

    def _load_validation_audit_schedule(self, now: float) -> None:
        if self.validation_audit_schedule_loaded:
            return
        self.validation_audit_schedule_loaded = True
        if self.next_validation_audit_at > 0.0:
            self._persist_validation_audit_schedule()
            return
        invalid_persisted_state = False
        try:
            payload = json.loads(self.validation_audit_schedule_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            payload = None
        except (OSError, ValueError, TypeError) as exc:
            payload = None
            invalid_persisted_state = True
            self._last_error = f"validation_audit_schedule_read: {type(exc).__name__}: {exc}"

        if isinstance(payload, Mapping):
            try:
                version = int(payload.get("version") or 0)
                saved_boot_id = payload.get("boot_id")
                next_deadline = float(payload.get("next_monotonic_seconds") or 0.0)
                missed_count = max(0, int(payload.get("missed_count") or 0))
                reset_count = max(0, int(payload.get("reset_count") or 0))
                opportunity_count = max(0, int(payload.get("opportunity_count") or 0))
                input_usable_count = max(0, int(payload.get("input_usable_count") or 0))
                input_unavailable_count = max(
                    0, int(payload.get("input_unavailable_count") or 0)
                )
                input_unknown_count = max(0, int(payload.get("input_unknown_count") or 0))
                operational_missed_count = max(
                    0, int(payload.get("operational_missed_count") or 0)
                )
            except (TypeError, ValueError):
                version = 0
                saved_boot_id = None
                next_deadline = 0.0
                missed_count = 0
                reset_count = 0
                opportunity_count = 0
                input_usable_count = 0
                input_unavailable_count = 0
                input_unknown_count = 0
                operational_missed_count = 0
                invalid_persisted_state = True
            if version == VALIDATION_AUDIT_SCHEDULE_VERSION:
                self.validation_audit_missed_count = missed_count
                self.validation_audit_schedule_reset_count = reset_count
                self.validation_audit_opportunity_count = opportunity_count
                self.validation_audit_input_usable_count = input_usable_count
                self.validation_audit_input_unavailable_count = input_unavailable_count
                self.validation_audit_input_unknown_count = input_unknown_count
                self.validation_audit_operational_missed_count = operational_missed_count
                valid_deadline = math.isfinite(next_deadline) and next_deadline > 0.0
                if (
                    self.validation_audit_schedule_boot_id is not None
                    and saved_boot_id == self.validation_audit_schedule_boot_id
                    and valid_deadline
                ):
                    self.next_validation_audit_at = next_deadline
                    self.validation_audit_schedule_persisted = True
                    return
                if valid_deadline:
                    self.validation_audit_schedule_reset_count += 1
                elif next_deadline != 0.0:
                    invalid_persisted_state = True
            else:
                invalid_persisted_state = True
        elif payload is not None:
            invalid_persisted_state = True

        if invalid_persisted_state:
            self.validation_audit_schedule_reset_count += 1

        self.next_validation_audit_at = now + self._next_validation_audit_delay()
        self._persist_validation_audit_schedule()

    def _advance_validation_audit_schedule(self, scheduled_at: float, *, persist: bool = True) -> None:
        self.next_validation_audit_at = scheduled_at + self._next_validation_audit_delay()
        if persist:
            self._persist_validation_audit_schedule()

    def _next_validation_audit_delay(self) -> float:
        interval = float(self.policy.validation_audit_interval_seconds)
        duration = float(self.policy.validation_audit_duration_seconds)
        if interval <= 0.0 or duration <= 0.0:
            return 0.0
        jitter = min(
            float(self.policy.validation_audit_jitter_seconds),
            max(0.0, interval - duration - 1.0),
        )
        offset = self._audit_random.uniform(-jitter, jitter) if jitter > 0.0 else 0.0
        return max(duration + 1.0, interval + offset)

    def _validation_audit_deadline_local_time(
        self,
        scheduled_at: float,
        *,
        now_monotonic: float,
        now_wall_seconds: float | None = None,
    ) -> datetime:
        """Map a same-boot monotonic audit deadline onto the frozen site clock."""

        wall_now = time.time() if now_wall_seconds is None else float(now_wall_seconds)
        scheduled_wall = wall_now + (float(scheduled_at) - float(now_monotonic))
        offset = timezone(timedelta(minutes=int(self.policy.validation_audit_local_utc_offset_minutes)))
        return datetime.fromtimestamp(scheduled_wall, tz=offset)

    def _validation_audit_deadline_in_scope(
        self,
        scheduled_at: float,
        *,
        now_monotonic: float,
        now_wall_seconds: float | None = None,
    ) -> bool:
        """Return whether a full audit belongs to the predeclared clock-time stratum.

        Scope filtering happens before opportunity accounting. A deadline outside
        the declared weekday/window population is neither an acquisition
        opportunity nor a miss; it simply is not part of that prospective
        population. When no scope is configured, legacy all-clock behavior is
        preserved exactly.
        """

        weekdays = tuple(int(value) for value in self.policy.validation_audit_weekdays)
        windows = tuple(str(value) for value in self.policy.validation_audit_local_windows)
        if not weekdays and not windows:
            return True
        local = self._validation_audit_deadline_local_time(
            scheduled_at,
            now_monotonic=now_monotonic,
            now_wall_seconds=now_wall_seconds,
        )
        if weekdays and local.isoweekday() not in weekdays:
            return False
        if not windows:
            return True
        start_seconds = (
            local.hour * 60 * 60
            + local.minute * 60
            + local.second
            + local.microsecond / 1_000_000.0
        )
        finish_seconds = start_seconds + float(self.policy.validation_audit_duration_seconds)
        return any(
            float(window_start) <= start_seconds and finish_seconds <= float(window_end)
            for window_start, window_end in (
                _validation_audit_window_bounds(window) for window in windows
            )
        )

    @staticmethod
    def _safe_signal_number(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        number = float(value)
        return number if math.isfinite(number) else None

    def _validation_audit_passage_input(self) -> tuple[str, dict[str, Any]]:
        """Return the pre-outcome Camera A acquisition state for an audit deadline."""

        status = self.latest_status if isinstance(self.latest_status, Mapping) else {}
        streams = status.get("streams") if isinstance(status.get("streams"), Mapping) else {}
        stream = streams.get("A") if isinstance(streams, Mapping) else {}
        stream = stream if isinstance(stream, Mapping) else {}
        signal = stream.get("detector_signal")
        signal = signal if isinstance(signal, Mapping) else {}
        enabled = signal.get("enabled") if isinstance(signal.get("enabled"), bool) else None
        usable = signal.get("usable") if isinstance(signal.get("usable"), bool) else None
        snapshot = {
            "camera": "A",
            "signal_gate_enabled": enabled,
            "usable": usable,
            "luma": self._safe_signal_number(signal.get("luma")),
            "contrast": self._safe_signal_number(signal.get("contrast")),
        }
        if enabled is not True or usable is None:
            return "unknown", snapshot
        return ("usable" if usable else "unavailable"), snapshot

    def _validation_audit_runtime_binding(self) -> dict[str, Any]:
        status = self.latest_status if isinstance(self.latest_status, Mapping) else {}
        passage = status.get("passage") if isinstance(status.get("passage"), Mapping) else {}
        return {
            field: passage.get(field)
            for field in VALIDATION_AUDIT_PASSAGE_BINDING_FIELDS
            if passage.get(field) not in (None, "")
        }

    @staticmethod
    def _unknown_validation_audit_input_snapshot() -> dict[str, Any]:
        return {
            "camera": "A",
            "signal_gate_enabled": None,
            "usable": None,
            "luma": None,
            "contrast": None,
        }

    def _validation_audit_opportunity_id(self, scheduled_at: float) -> str:
        boot_id = str(self.validation_audit_schedule_boot_id or "unknown")
        return f"{boot_id}:{scheduled_at:.6f}"

    def _append_validation_audit_opportunity(
        self,
        *,
        scheduled_at: float,
        lateness: float,
        disposition: str,
        input_snapshot: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        row = {
            "schema_version": 1,
            "opportunity_id": self._validation_audit_opportunity_id(scheduled_at),
            "observed_at_utc": _utc_now(),
            "boot_id": self.validation_audit_schedule_boot_id,
            "scheduled_monotonic_seconds": round(float(scheduled_at), 6),
            "lateness_seconds": round(max(0.0, float(lateness)), 6),
            "disposition": disposition,
            "input": dict(input_snapshot),
            "runtime_binding": self._validation_audit_runtime_binding(),
        }
        try:
            _append_jsonl_durable(self.validation_audit_opportunities_path, row)
        except OSError as exc:
            self._last_error = f"validation_audit_opportunity_write: {type(exc).__name__}: {exc}"
            return None
        return row

    def _append_validation_audit_opportunity_outcome(
        self,
        disposition: str,
        *,
        session_id: str | None = None,
    ) -> None:
        pending = self._pending_validation_audit_opportunity
        if pending is None:
            return
        row = {
            **pending,
            "observed_at_utc": _utc_now(),
            "disposition": disposition,
        }
        if session_id:
            row["session_id"] = session_id
        try:
            _append_jsonl_durable(self.validation_audit_opportunities_path, row)
        except OSError as exc:
            self._last_error = f"validation_audit_opportunity_write: {type(exc).__name__}: {exc}"
        finally:
            self._pending_validation_audit_opportunity = None

    def _validation_audit_active(self, now: float, *, available: bool = True) -> bool:
        """Advance the process-independent high-rate audit schedule.

        Deadlines persist across recorder service restarts on the same Linux
        boot. A due audit that cannot start is counted and skipped rather than
        shifted into a later healthy period, which would bias the sample.
        """

        if (
            self.policy.validation_audit_interval_seconds <= 0.0
            or self.policy.validation_audit_duration_seconds <= 0.0
        ):
            # Persist disabled state once (keeping prior counters) so re-enabling cannot revive a stale deadline.
            if not self.validation_audit_schedule_loaded:
                self._load_validation_audit_schedule(now)
            if (
                self.next_validation_audit_at > 0.0
                or self.validation_audit_until > 0.0
            ):
                self.next_validation_audit_at = 0.0
                self.validation_audit_until = 0.0
                self._persist_validation_audit_schedule()
            return False
        self._load_validation_audit_schedule(now)
        if self.validation_audit_until > now:
            return True
        schedule_changed = False
        while now >= self.next_validation_audit_at:
            scheduled_at = self.next_validation_audit_at
            lateness = max(0.0, now - scheduled_at)
            if not self._validation_audit_deadline_in_scope(
                scheduled_at,
                now_monotonic=now,
            ):
                self._advance_validation_audit_schedule(scheduled_at, persist=False)
                schedule_changed = True
                continue
            if self.policy.validation_audit_require_passage_input_usable:
                self.validation_audit_opportunity_count += 1
            if available and not self.validation_audit_schedule_persisted:
                self._persist_validation_audit_schedule()
            if (
                available
                and self.validation_audit_schedule_persisted
                and lateness <= VALIDATION_AUDIT_START_LATE_TOLERANCE_SECONDS
            ):
                if self.policy.validation_audit_require_passage_input_usable:
                    input_state, input_snapshot = self._validation_audit_passage_input()
                    disposition = {
                        "usable": "recording_eligible",
                        "unavailable": "input_unavailable",
                        "unknown": "input_unknown",
                    }[input_state]
                    opportunity = self._append_validation_audit_opportunity(
                        scheduled_at=scheduled_at,
                        lateness=lateness,
                        disposition=disposition,
                        input_snapshot=input_snapshot,
                    )
                    if opportunity is None:
                        self.validation_audit_missed_count += 1
                        self.validation_audit_operational_missed_count += 1
                        self._advance_validation_audit_schedule(scheduled_at, persist=False)
                        schedule_changed = True
                        continue
                    if input_state == "unavailable":
                        self.validation_audit_input_unavailable_count += 1
                        self._advance_validation_audit_schedule(scheduled_at, persist=False)
                        schedule_changed = True
                        continue
                    if input_state == "unknown":
                        self.validation_audit_input_unknown_count += 1
                        self._advance_validation_audit_schedule(scheduled_at, persist=False)
                        schedule_changed = True
                        continue
                    self.validation_audit_input_usable_count += 1
                    self._pending_validation_audit_opportunity = opportunity
                self.validation_audit_until = now + self.policy.validation_audit_duration_seconds
                self._advance_validation_audit_schedule(scheduled_at)
                return True
            if self.policy.validation_audit_require_passage_input_usable:
                if not available:
                    disposition = "recorder_unavailable"
                elif not self.validation_audit_schedule_persisted:
                    disposition = "schedule_not_durable"
                else:
                    disposition = "deadline_late"
                self._append_validation_audit_opportunity(
                    scheduled_at=scheduled_at,
                    lateness=lateness,
                    disposition=disposition,
                    input_snapshot=self._unknown_validation_audit_input_snapshot(),
                )
                self.validation_audit_operational_missed_count += 1
            self.validation_audit_missed_count += 1
            self._advance_validation_audit_schedule(scheduled_at, persist=False)
            schedule_changed = True
        if schedule_changed:
            self._persist_validation_audit_schedule()
        self.validation_audit_until = 0.0
        return False

    def _record_validation_audit_start_failure(self) -> None:
        """Count a due audit that could not create its marked recording."""

        self._append_validation_audit_opportunity_outcome("recording_start_failed")
        self.validation_audit_missed_count += 1
        if self.policy.validation_audit_require_passage_input_usable:
            self.validation_audit_operational_missed_count += 1
        self.validation_audit_until = 0.0
        self._persist_validation_audit_schedule()

    def _service_mode(self, now: float, *, validation_audit_active: bool | None = None) -> None:
        health = self._last_health
        if validation_audit_active is None:
            validation_audit_active = self._validation_audit_active(now, available=health.allowed)
        if not health.allowed:
            was_suspended = self.mode == "suspended"
            if self.mode != "suspended" or self.recorder is not None:
                closed = self._close_session()
                if closed is not None:
                    try:
                        update_recording_metadata(
                            closed,
                            {
                                "ended_reason": "health_suspension",
                                "health_reasons": list(health.reasons),
                            },
                        )
                    except (OSError, ValueError, TypeError):
                        pass
                self.mode = "suspended"
                self._effective_fps = 0.0
                if not was_suspended:
                    reasons_text = ",".join(health.reasons) or "unknown"
                    if set(health.reasons) <= {"engine_not_running", "engine_status_unavailable"}:
                        logger.info("automatic recorder suspended reasons=%s", reasons_text)
                    else:
                        logger.warning(
                            "automatic recorder suspended reasons=%s",
                            reasons_text,
                        )
            return

        event_active = self.event_started_at <= now < self.event_until
        face_evidence_active = self.face_evidence_started_at <= now < self.face_evidence_until
        target_mode = "event" if event_active else "background"
        if validation_audit_active and self._session_validation_audit and self.mode in {"background", "event"}:
            target_mode = self.mode
        requested = (
            self.policy.event_fps
            if target_mode == "event" or validation_audit_active or face_evidence_active
            else self.policy.background_fps
        )
        effective_fps = min(requested, health.max_fps)
        if self.recorder is not None and (not self.recorder.active or self.recorder.error):
            self._last_error = self.recorder.error or "recording writer stopped unexpectedly"
            logger.warning(
                "automatic recorder rotating after writer stop: %s",
                self._last_error,
            )
            self._rotate_current(
                now,
                fps=effective_fps,
                validation_audit=validation_audit_active,
            )
            self._effective_fps = effective_fps
            return
        if self.mode != target_mode:
            if target_mode == "event":
                self._enter_event(
                    now,
                    fps=effective_fps,
                    validation_audit=validation_audit_active,
                )
            else:
                self._enter_background(
                    now,
                    fps=effective_fps,
                    validation_audit=validation_audit_active,
                )
        elif self.recorder is not None and self._session_validation_audit != validation_audit_active:
            self._rotate_current(
                now,
                fps=effective_fps,
                validation_audit=validation_audit_active,
            )
        elif self.recorder is not None and abs(self.recorder.fps - effective_fps) > 1e-6:
            # VideoWriter FPS is fixed in the header; rotate on rate change.
            self._rotate_current(
                now,
                fps=effective_fps,
                validation_audit=validation_audit_active,
            )
        elif (
            not validation_audit_active
            and self.mode == "background"
            and now - self.session_started_at >= self.policy.background_chunk_seconds
        ):
            self._rotate_background(
                now,
                fps=effective_fps,
                validation_audit=validation_audit_active,
            )
        elif (
            not validation_audit_active
            and self.mode == "event"
            and now - self.session_started_at >= self.policy.event_chunk_seconds
        ):
            self._rotate_event(
                now,
                fps=effective_fps,
                validation_audit=validation_audit_active,
            )

        self._effective_fps = effective_fps

    def _rotate_current(
        self,
        now: float,
        *,
        fps: float | None = None,
        validation_audit: bool = False,
    ) -> None:
        if self.mode == "event":
            self._rotate_event(now, fps=fps, validation_audit=validation_audit)
        else:
            self._rotate_background(now, fps=fps, validation_audit=validation_audit)

    def _enter_event(
        self,
        now: float,
        *,
        fps: float | None = None,
        validation_audit: bool = False,
    ) -> None:
        closed = self._close_session()
        if self.recorder is not None:
            return
        if closed is not None and _retention_class(load_manifest(closed)) == RETENTION_BACKGROUND:
            self._remember_pre_roll(closed)
        if self._event_group_id is None:
            self._event_group_id = uuid4().hex
            contexts = [context for context in self._background_history if context.exists()]
            for context in contexts:
                update_recording_metadata(context, self._event_link_metadata(RETENTION_CONTEXT))
            self._background_history.clear()
        self.mode = "event"
        self._start_session(
            now,
            RETENTION_EVENT,
            fps=fps,
            validation_audit=validation_audit,
        )

    def _enter_background(
        self,
        now: float,
        *,
        fps: float | None = None,
        validation_audit: bool = False,
    ) -> None:
        self._close_session()
        if self.recorder is not None:
            return
        self.event_reasons.clear()
        self._event_group_id = None
        self.mode = "background"
        self._start_session(
            now,
            RETENTION_BACKGROUND,
            fps=fps,
            validation_audit=validation_audit,
        )

    def _rotate_background(
        self,
        now: float,
        *,
        fps: float | None = None,
        validation_audit: bool = False,
    ) -> None:
        closed = self._close_session()
        if self.recorder is not None:
            return
        if closed is not None:
            self._remember_pre_roll(closed)
        self._start_session(
            now,
            RETENTION_BACKGROUND,
            fps=fps,
            validation_audit=validation_audit,
        )

    def _remember_pre_roll(self, session_dir: Path) -> None:
        if not session_dir.exists():
            return
        try:
            manifest = load_manifest(session_dir)
        except (OSError, ValueError, TypeError):
            return
        if _retention_class(manifest) != RETENTION_BACKGROUND:
            return
        if (session_dir / VALIDATION_AUDIT_MARKER).is_file():
            return
        self._background_history.append(session_dir)
        while len(self._background_history) > int(self.policy.pre_roll_chunks):
            self._background_history.popleft()

    def _restore_pre_roll_history(self) -> None:
        needed = int(self.policy.pre_roll_chunks)
        self._background_history.clear()
        if needed <= 0 or not self.policy.root.exists():
            return
        recent_dirs = sorted(
            (entry for entry in self.policy.root.iterdir() if entry.is_dir()),
            key=lambda entry: entry.name,
            reverse=True,
        )
        candidates: list[tuple[str, Path]] = []
        now_unix = time.time()
        for scanned, session_dir in enumerate(recent_dirs):
            if scanned >= 200 and candidates:
                break
            try:
                manifest = load_manifest(session_dir)
            except (OSError, ValueError, TypeError):
                continue
            if manifest.get("state") == "recording":
                continue
            if _retention_class(manifest) != RETENTION_BACKGROUND:
                continue
            if (session_dir / VALIDATION_AUDIT_MARKER).is_file():
                continue
            if _review_lease_protected(session_dir, now_unix=now_unix):
                continue
            candidates.append((str(manifest.get("started_at") or ""), session_dir))
            if len(candidates) >= needed:
                break
        candidates.sort(key=lambda item: item[0])
        for _started_at, session_dir in candidates[-needed:]:
            self._background_history.append(session_dir)

    def _rotate_event(
        self,
        now: float,
        *,
        fps: float | None = None,
        validation_audit: bool = False,
    ) -> None:
        self._close_session()
        if self.recorder is not None:
            return
        self._start_session(
            now,
            RETENTION_EVENT,
            fps=fps,
            validation_audit=validation_audit,
        )

    def _start_session(
        self,
        now: float,
        retention_class: str,
        *,
        fps: float | None = None,
        validation_audit: bool = False,
    ) -> None:
        if self.recorder is not None:
            return
        status = self.latest_status or {}
        if fps is None:
            fps = (
                self.policy.event_fps
                if retention_class == RETENTION_EVENT
                else self.policy.background_fps
            )
        recorder = DualPreviewRecorder(
            self.policy.root,
            fps=fps,
            source="clean_recording_shared_memory_960x540",
            output_size=(
                (
                    self.policy.validation_audit_output_width,
                    self.policy.validation_audit_output_height,
                )
                if validation_audit and self.policy.validation_audit_output_width > 0
                else None
            ),
            on_pair_done=self._release_in_flight_pair,
        )
        metadata = {
            AUTOMATIC_METADATA_KEY: True,
            "recorder_implementation_sha256": self.implementation_sha256,
            "lookback_seconds": RECORDING_LOOKBACK_SECONDS,
            "acquisition_target_fps": min(30.0, self.policy.event_fps),
            "retention_class": retention_class,
            "validation_audit": bool(validation_audit),
            "engine_run_id": self.engine_run_id,
            "pairing_policy": "same_engine_dispatch_when_available",
            "trigger_reasons": sorted(self.event_reasons) if retention_class == RETENTION_EVENT else [],
            "event_group_id": self._event_group_id if retention_class == RETENTION_EVENT else None,
        }
        if (
            retention_class == RETENTION_BACKGROUND
            and self.face_evidence_started_at <= now < self.face_evidence_until
        ):
            metadata["sampling_reasons"] = ["useful_face_capture"]
        passage_provenance = self._passage_provenance(status)
        if passage_provenance:
            metadata["passage"] = passage_provenance
        health = status.get("health")
        health = health if isinstance(health, Mapping) else {}
        inference = health.get("recording_evidence")
        if isinstance(inference, Mapping):
            metadata["inference"] = dict(inference)
        try:
            self.current_session = recorder.start(
                camera_metadata=self._camera_metadata(status),
                metadata=metadata,
            )
        except Exception:
            if validation_audit:
                self._record_validation_audit_start_failure()
            raise
        self.recorder = recorder
        try:
            if validation_audit:
                (self.current_session / VALIDATION_AUDIT_MARKER).touch(exist_ok=False)
            self._session_validation_audit = bool(validation_audit)
        except OSError:
            recorder.stop()
            self.recorder = None
            self.current_session = None
            self._session_validation_audit = False
            if validation_audit:
                self._record_validation_audit_start_failure()
            raise
        if validation_audit:
            self._append_validation_audit_opportunity_outcome(
                "recording_started",
                session_id=self.current_session.name,
            )
        self.session_started_at = now
        self._next_write_at = 0.0
        if retention_class == RETENTION_BACKGROUND and not validation_audit:
            logger.debug("automatic recorder mode=%s session=%s", retention_class, self.current_session.name)
        else:
            logger.info("automatic recorder mode=%s session=%s", retention_class, self.current_session.name)

    def _close_session(self) -> Path | None:
        recorder = self.recorder
        session = self.current_session
        validation_audit = self._session_validation_audit
        if recorder is None:
            return session
        try:
            completed = recorder.stop()
            self.recorder = None
            self.current_session = None
            self._session_validation_audit = False
            if recorder.error:
                self._last_error = recorder.error
            if completed is not None:
                closed_manifest: dict[str, Any] = {}
                try:
                    closed_manifest = load_manifest(completed)
                    if _retention_class(closed_manifest) == RETENTION_EVENT:
                        closed_manifest = update_recording_metadata(
                            completed,
                            self._event_link_metadata(RETENTION_EVENT),
                        )
                except (OSError, ValueError, TypeError):
                    closed_manifest = {}
                if recorder.error is None:
                    # Completion sentinel written only after writer drain and file close.
                    (completed / RECORDING_COMPLETE_MARKER).touch(exist_ok=False)
                    if self._last_error == "RuntimeError: Recording writer did not stop cleanly":
                        self._last_error = None
                    self._pending_compress.append(completed)
                    self._retention_wake.set()
                if validation_audit and recorder.error is None:
                    # Audit completion sentinel written only after writer drain and file close.
                    (completed / VALIDATION_AUDIT_COMPLETE_MARKER).touch(exist_ok=False)
                coverage_gaps = (
                    (closed_manifest.get("timing") or {}).get("coverage_gaps")
                    if isinstance(closed_manifest, Mapping)
                    else None
                )
                self.continuity.record_session_issues(
                    session_id=completed.name,
                    written_pairs=recorder.written_pairs,
                    dropped_pairs=recorder.dropped_pairs,
                    coverage_gaps=coverage_gaps if isinstance(coverage_gaps, list) else None,
                    error=recorder.error,
                )
                if recorder.dropped_pairs > 0 or recorder.error:
                    logger.warning(
                        "automatic recorder closed session=%s pairs=%d drops=%d error=%s",
                        completed.name,
                        recorder.written_pairs,
                        recorder.dropped_pairs,
                        recorder.error,
                    )
                else:
                    logger.debug(
                        "automatic recorder closed session=%s pairs=%d drops=0",
                        completed.name,
                        recorder.written_pairs,
                    )
            return completed
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            logger.error("automatic recorder stop error: %s", self._last_error)
            return None

    def _event_link_metadata(self, retention_class: str) -> dict[str, Any]:
        return {
            "retention_class": retention_class,
            "trigger_reasons": sorted(self.event_reasons),
            "event_group_id": self._event_group_id,
        }

    def _acquisition_fps(self) -> float:
        return min(30.0, self.policy.event_fps, self._last_health.max_fps) if self._last_health.allowed else 0.0

    def _flush_pending(self, now: float, *, drain: bool = False) -> None:
        if not self._last_health.allowed:
            self._buffer_dropped_pairs += len(self._pending_pairs)
            while self._pending_pairs:
                _, dropped_a, dropped_b, _, _, _ = self._pending_pairs.popleft()
                self._release_in_flight_pair(dropped_a, dropped_b)
            self._clear_latest_previews()
            self._source_request_token = None
            self._service_mode(now, validation_audit_active=False)
            return
        cutoff = math.inf if drain else now - RECORDING_LOOKBACK_SECONDS
        current_status, current_previews = self.latest_status, self.latest_previews
        try:
            while self._pending_pairs and self._pending_pairs[0][0] <= cutoff:
                captured_at, camera_a, camera_b, status, audit, acquisition_fps = self._pending_pairs.popleft()
                self.latest_status = status
                self._service_mode(captured_at, validation_audit_active=audit)
                if self.recorder is None or self._effective_fps <= 0.0:
                    self._release_in_flight_pair(camera_a, camera_b)
                    continue
                if self._effective_fps < acquisition_fps and captured_at + 1e-6 < self._next_write_at:
                    self._release_in_flight_pair(camera_a, camera_b)
                    continue
                try:
                    camera_a, camera_b = camera_a.for_writer(), camera_b.for_writer()
                except ValueError as exc:
                    self._last_error = str(exc)
                    self._buffer_dropped_pairs += 1
                    self._release_in_flight_pair(camera_a, camera_b)
                    continue
                self.latest_previews = {"A": camera_a, "B": camera_b}
                submitted = self.recorder.submit(
                    camera_a, camera_b, tracks=self._track_metadata(status),
                    timeout=0.1 if drain else 0.0,
                )
                if not submitted:
                    self._release_in_flight_pair(camera_a, camera_b)
                    # Advance the cadence clock on drop so a full queue at 2 FPS is not
                    # hammered at 15 FPS on every subsequent lookback frame.
                    self._next_write_at = _next_periodic_deadline(
                        self._next_write_at, captured_at, 1.0 / self._effective_fps,
                    )
                    continue
                self._next_write_at = _next_periodic_deadline(
                    self._next_write_at, captured_at, 1.0 / self._effective_fps,
                )
        finally:
            self.latest_status, self.latest_previews = current_status, current_previews

    def _sample_if_due(self, now: float) -> None:
        audit = self._validation_audit_active(now, available=self._last_health.allowed)
        fps = self._acquisition_fps()
        if fps <= 0.0:
            return
        interval = 1.0 / fps
        # Prime one frame early to overlap engine dispatch without changing the anchored deadline.
        request_lead = min(interval, SOURCE_REQUEST_LEAD_SECONDS)
        if (
            self._source_request_token is None
            and now >= self.next_sample_at - request_lead
        ):
            self._source_request_token = request_recording_pair(self.ipc_dir)
        if now < self.next_sample_at:
            return
        for slot_id, reader in self.readers.items():
            if isinstance(reader, RecordingStreamReader):
                buf = self._acquire_frame_buffer()
                item = reader.read(
                    after_sequence=self.sequences[slot_id],
                    buffer=buf,
                    allocate_reusable=True,
                    for_lookback=True,
                )
                if item is None and buf is not None:
                    self._return_frame_buffer(buf)
            else:
                item = reader.read(after_sequence=self.sequences[slot_id])
            if item is None:
                continue
            self._set_latest_preview(slot_id, item)
        if not all(slot_id in self.latest_previews for slot_id in ("A", "B")):
            return
        if any(
            int(item.metadata.get("request_token", 0))
            < (self._source_request_token or 0)
            for item in self.latest_previews.values()
        ):
            return
        # Retry the same slot until both A and B advance; skip genuinely missed periods afterward.
        if any(
            self.sequences[slot_id] is not None
            and self.latest_previews[slot_id].sequence == self.sequences[slot_id]
            for slot_id in ("A", "B")
        ):
            return
        if any(self.latest_previews[slot_id].age_seconds > 1.0 for slot_id in ("A", "B")):
            self._source_request_token = None
            return
        dispatch_ids = {
            slot_id: str(self.latest_previews[slot_id].metadata.get("dispatch_id") or "").strip()
            for slot_id in ("A", "B")
        }
        if all(dispatch_ids.values()) and dispatch_ids["A"] != dispatch_ids["B"]:
            return
        run_ids = {
            slot_id: str(self.latest_previews[slot_id].metadata.get("engine_run_id") or "").strip()
            for slot_id in ("A", "B")
        }
        if all(run_ids.values()) and run_ids["A"] != run_ids["B"]:
            return
        if self.engine_run_id and any(run and run != self.engine_run_id for run in run_ids.values()):
            return
        self._last_source_pair_at = now
        if len(self._pending_pairs) >= self._buffer_limit:
            _, dropped_a, dropped_b, _, _, _ = self._pending_pairs.popleft()
            self._release_in_flight_pair(dropped_a, dropped_b)
            self._buffer_dropped_pairs += 1
        camera_a, camera_b = self.latest_previews["A"], self.latest_previews["B"]
        with self._pool_lock:
            for item in (camera_a, camera_b):
                backing = self._frame_backing(item)
                if backing is not None:
                    self._in_flight_backings.add(id(backing))
        self._pending_pairs.append((
            now, camera_a, camera_b, self.latest_status or {}, audit, fps,
        ))
        for slot_id in ("A", "B"):
            self.sequences[slot_id] = self.latest_previews[slot_id].sequence
        self.next_sample_at = _next_periodic_deadline(self.next_sample_at, now, interval)
        self._source_request_token = None

    @staticmethod
    def _camera_metadata(status: Mapping[str, Any]) -> dict[str, Any]:
        streams = status.get("streams") if isinstance(status.get("streams"), Mapping) else {}
        metadata: dict[str, Any] = {}
        for slot_id in ("A", "B"):
            stream = streams.get(slot_id) if isinstance(streams, Mapping) else {}
            stream = stream if isinstance(stream, Mapping) else {}
            camera = stream.get("camera")
            camera = camera if isinstance(camera, Mapping) else {}
            frame_size = stream.get("frame_size")
            metadata[slot_id] = {
                "name": camera.get("name"),
                "role": camera.get("role"),
                "source_width": frame_size[0] if isinstance(frame_size, (list, tuple)) and len(frame_size) == 2 else None,
                "source_height": frame_size[1] if isinstance(frame_size, (list, tuple)) and len(frame_size) == 2 else None,
            }
        return metadata

    def _track_metadata(self, status: Mapping[str, Any]) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        for slot_id in ("A", "B"):
            preview = self.latest_previews.get(slot_id)
            metadata = preview.metadata if preview is not None else {}
            raw_tracks = list(metadata.get("tracks") or []) if preview is not None else []
            payload[slot_id] = {
                "matched": preview is not None,
                "frame_index": None if preview is None else preview.frame_index,
                "frame_size": metadata.get("source_frame_size") if preview is not None else None,
                "tracks": [
                    self._recording_track(track)
                    for track in raw_tracks
                    if type(track) is dict or isinstance(track, Mapping)
                ],
                "recording_available": (
                    bool(metadata.get("recording_available", True))
                    if preview is not None
                    else False
                ),
                "recording_unavailable_reason": (
                    metadata.get("recording_unavailable_reason")
                    if preview is not None
                    else "source_unavailable"
                ),
                "detector_signal": (
                    metadata.get("detector_signal") if preview is not None else None
                ),
            }
        passage = status.get("passage")
        if type(passage) is dict or isinstance(passage, Mapping):
            raw_events = passage.get("events")
            if type(raw_events) is list and raw_events:
                events = [
                    self._recording_passage_event(event)
                    for event in raw_events
                    if type(event) is dict or isinstance(event, Mapping)
                ]
                if events:
                    payload["passage"] = {"events": events}
            elif not raw_events:
                last_event = passage.get("last_event")
                if type(last_event) is dict or isinstance(last_event, Mapping):
                    payload["passage"] = {
                        "last_event": self._recording_passage_event(last_event),
                    }
        return payload

    @staticmethod
    def _recording_track(track: Mapping[str, Any]) -> dict[str, Any]:
        """Project live track diagnostics onto the durable recording contract."""

        return {
            key: track[key]
            for key in RECORDING_TRACK_FIELDS
            if key in track and track[key] is not None
        }

    @staticmethod
    def _recording_passage_event(event: Mapping[str, Any]) -> dict[str, Any]:
        payload = {
            key: event[key]
            for key in PASSAGE_EVENT_FIELDS
            if key in event and event[key] not in (None, "")
        }
        for side in ("source", "arrival"):
            value = event.get(side)
            if type(value) is not dict and not isinstance(value, Mapping):
                continue
            compact = {
                key: value[key]
                for key in ("slot_id", "camera_role", "track_id", "evidence_timestamp_ms")
                if key in value and value[key] not in (None, "")
            }
            if compact:
                payload[side] = compact
        return payload

    @staticmethod
    def _passage_provenance(status: Mapping[str, Any]) -> dict[str, Any]:
        passage = status.get("passage")
        if not isinstance(passage, Mapping):
            return {}
        return {
            key: passage[key]
            for key in PASSAGE_PROVENANCE_FIELDS
            if key in passage and passage[key] not in (None, "")
        }

    def _publish_state(self, *, force: bool = False, mode: str | None = None) -> None:
        now = time.monotonic()
        if not force and now < self.next_state_publish_at:
            return
        self.next_state_publish_at = now + 1.0
        retention = self._status_retention(self._last_retention or self.retention.snapshot())
        retention.update(self._storage)
        recorder = self.recorder
        source_age_seconds = (
            None
            if self._last_source_pair_at <= 0.0
            else round(max(0.0, now - self._last_source_pair_at), 3)
        )
        payload = {
            "version": 1,
            "pid": os.getpid(),
            "implementation_sha256": self.implementation_sha256,
            "updated_at": _utc_now(),
            "mode": self.mode if mode is None else mode,
            "effective_fps": round(self._effective_fps, 3),
            "acquisition_fps": self._acquisition_fps(),
            "lookback_seconds": RECORDING_LOOKBACK_SECONDS,
            "buffered_pairs": len(self._pending_pairs),
            "buffer_dropped_pairs": self._buffer_dropped_pairs,
            "settings": self.policy.payload(),
            "health_allowed": self._last_health.allowed,
            "health_reasons": list(self._last_health.reasons),
            "session": None if self.current_session is None else self.current_session.name,
            "session_started_at_monotonic_ns": (
                None if self.current_session is None else int(self.session_started_at * 1e9)
            ),
            "session_age_seconds": (
                0.0 if self.current_session is None else round(max(0.0, now - self.session_started_at), 3)
            ),
            "event_group_id": self._event_group_id,
            "validation_audit_active": self._session_validation_audit,
            "validation_audit_remaining_seconds": (
                round(max(0.0, self.validation_audit_until - now), 3)
                if self._session_validation_audit
                else 0.0
            ),
            "validation_audit_missed_count": self.validation_audit_missed_count,
            "validation_audit_schedule_reset_count": self.validation_audit_schedule_reset_count,
            "validation_audit_opportunity_count": self.validation_audit_opportunity_count,
            "validation_audit_input_usable_count": self.validation_audit_input_usable_count,
            "validation_audit_input_unavailable_count": self.validation_audit_input_unavailable_count,
            "validation_audit_input_unknown_count": self.validation_audit_input_unknown_count,
            "validation_audit_operational_missed_count": (
                self.validation_audit_operational_missed_count
            ),
            "validation_audit_require_passage_input_usable": (
                self.policy.validation_audit_require_passage_input_usable
            ),
            "validation_audit_opportunities_path": str(self.validation_audit_opportunities_path),
            "validation_audit_schedule_persisted": self.validation_audit_schedule_persisted,
            "validation_audit_schedule_boot_id": self.validation_audit_schedule_boot_id,
            "validation_audit_interval_seconds": self.policy.validation_audit_interval_seconds,
            "validation_audit_duration_seconds": self.policy.validation_audit_duration_seconds,
            "validation_audit_jitter_seconds": self.policy.validation_audit_jitter_seconds,
            "validation_audit_local_utc_offset_minutes": (
                self.policy.validation_audit_local_utc_offset_minutes
            ),
            "validation_audit_weekdays": list(self.policy.validation_audit_weekdays),
            "validation_audit_local_windows": list(self.policy.validation_audit_local_windows),
            "validation_audit_current_time_in_scope": self._validation_audit_deadline_in_scope(
                now,
                now_monotonic=now,
            ),
            "validation_audit_output_size": (
                None
                if self.policy.validation_audit_output_width <= 0
                else [
                    self.policy.validation_audit_output_width,
                    self.policy.validation_audit_output_height,
                ]
            ),
            "next_validation_audit_seconds": (
                None
                if self.next_validation_audit_at <= 0.0
                else round(max(0.0, self.next_validation_audit_at - now), 3)
            ),
            "writer_pairs": 0 if recorder is None else recorder.written_pairs,
            "writer_drops": 0 if recorder is None else recorder.dropped_pairs,
            "writer_queue_pressure": None if recorder is None else recorder.queue_pressure,
            "source_age_seconds": source_age_seconds,
            "retention_running": self._retention_running,
            "retention_run_count": self._retention_run_count,
            "retention_last_duration_seconds": self._retention_last_duration_seconds,
            "retention_last_started_at": self._retention_last_started_at,
            "retention_last_completed_at": self._retention_last_completed_at,
            "next_retention_seconds": (
                None
                if self.next_retention_at <= 0.0
                else round(max(0.0, self.next_retention_at - now), 3)
            ),
            "source_frame_sizes": {
                slot_id: (
                    None
                    if item is None
                    else [int(item.frame.shape[1]), int(item.frame.shape[0])]
                )
                for slot_id, item in (
                    (slot_id, self.latest_previews.get(slot_id)) for slot_id in ("A", "B")
                )
            },
            "last_error": self._last_error,
            "retention": retention,
            "root": str(self.policy.root),
        }
        try:
            _atomic_json(self.status_path, payload)
        except OSError as exc:
            self._last_error = f"status_write: {type(exc).__name__}: {exc}"

    @staticmethod
    def _status_retention(retention: Mapping[str, Any]) -> dict[str, Any]:
        """Project retention maintenance results onto the small live status contract."""

        payload = {
            key: value
            for key, value in retention.items()
            if key != "deleted"
        }
        deleted = retention.get("deleted")
        if isinstance(deleted, list):
            payload["deleted_count"] = len(deleted)
        return payload


def main() -> int:
    configure_application_logging()
    return AutomaticRecorder().run()


if __name__ == "__main__":
    raise SystemExit(main())
