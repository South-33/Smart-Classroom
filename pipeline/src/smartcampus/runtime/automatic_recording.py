from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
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

import cv2

from .preview_ipc import default_ipc_dir, read_status
from .recording_ipc import RecordingFrame, RecordingStreamReader, request_recording_pair
from .recorder_status import default_recorder_status_path
from .recording_sessions import (
    DualPreviewRecorder,
    RECORDING_COMPLETE_MARKER,
    REVIEW_LEASE_MARKER,
    VALIDATION_AUDIT_COMPLETE_MARKER,
    VALIDATION_AUDIT_MARKER,
    build_recording_review_summary,
    iter_recordings,
    load_manifest,
    update_recording_metadata,
)
from .recording_timing import build_timing_summary, load_timing_rows, read_boot_id


GIB = 1024**3
MIB = 1024**2
AUTOMATIC_METADATA_KEY = "automatic"
RETENTION_BACKGROUND = "background"
RETENTION_CONTEXT = "context"
RETENTION_EVENT = "event"
RETENTION_CLASSES = (RETENTION_BACKGROUND, RETENTION_CONTEXT, RETENTION_EVENT)
CONTINUITY_RESCUE_TRIGGER_REASON = "continuity_rescue_candidate"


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
    "passage_identity",
    "appearance_identity",
    "pad_status",
    "pose_keypoints",
    "track_association",
)

PASSAGE_PROVENANCE_FIELDS = (
    "enabled",
    "mode",
    "candidate_id",
    "shadow",
    "run_id",
    "model_sha256",
    "profile_sha256",
    "parent_model_sha256",
    "retirement_start_model_sha256",
)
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
    "confidence",
    "reason",
)
VALIDATION_AUDIT_SCHEDULE_VERSION = 1
VALIDATION_AUDIT_START_LATE_TOLERANCE_SECONDS = 2.0


class ValidationAuditRecorder(DualPreviewRecorder):
    """Audit-only saved-pixel resize without changing source-coordinate samples.

    This small adapter intentionally lives in the automatic-recorder module so
    the acquisition policy can bind and deploy one implementation file.  The
    underlying recording-session writer still receives ordinary source frames
    for every non-audit session.  For validation audits only, ``submit`` makes
    a frame copy at the declared saved-video size while preserving sequence,
    timing, metadata, and the independent ``tracks`` payload unchanged.

    Keeping this adapter above the generic writer also avoids coupling the
    prospective camera experiment to unrelated recording-session changes.
    """

    def __init__(self, *args: Any, output_size: tuple[int, int] | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if output_size is not None:
            width, height = (int(value) for value in output_size)
            if width <= 0 or height <= 0:
                raise ValueError("output_size dimensions must be positive")
            self.output_size: tuple[int, int] | None = (width, height)
        else:
            self.output_size = None
        self._audit_source_frame_sizes: dict[str, list[int]] = {}

    def start(
        self,
        *,
        camera_metadata: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        session_dir = super().start(camera_metadata=camera_metadata, metadata=metadata)
        if self.output_size is not None and self._manifest is not None:
            self._manifest["saved_video_size"] = list(self.output_size)
            self._manifest["source_frame_sizes"] = {}
            self._manifest["sample_coordinate_space"] = "source_frame_pixels"
            _atomic_json(session_dir / "manifest.json", self._manifest)
        return session_dir

    def submit(
        self,
        camera_a: RecordingFrame,
        camera_b: RecordingFrame,
        *,
        tracks: dict[str, Any] | None = None,
    ) -> bool:
        if self.output_size is None:
            return super().submit(camera_a, camera_b, tracks=tracks)

        resized: list[RecordingFrame] = []
        for item in (camera_a, camera_b):
            source_height, source_width = item.frame.shape[:2]
            self._audit_source_frame_sizes[item.slot_id] = [source_width, source_height]
            frame = cv2.resize(item.frame, self.output_size, interpolation=cv2.INTER_AREA)
            resized.append(
                RecordingFrame(
                    slot_id=item.slot_id,
                    sequence=item.sequence,
                    frame_index=item.frame_index,
                    captured_at_ns=item.captured_at_ns,
                    published_at_ns=item.published_at_ns,
                    frame=frame,
                    metadata=dict(item.metadata),
                )
            )
        if self._manifest is not None:
            self._manifest["source_frame_sizes"] = dict(self._audit_source_frame_sizes)
        return super().submit(resized[0], resized[1], tracks=tracks)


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


def _bool_env(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _float_env(name: str, default: float) -> float:
    value = os.environ.get(name)
    return default if value in (None, "") else float(value)


def _int_env(name: str, default: int) -> int:
    value = os.environ.get(name)
    return default if value in (None, "") else int(value)


def default_automatic_recordings_dir() -> Path:
    return Path(__file__).resolve().parents[4] / "output" / "automatic_recordings"


def _validation_audit_weekdays_env(name: str) -> tuple[int, ...]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return ()
    try:
        values = tuple(sorted({int(part.strip()) for part in raw.split(",") if part.strip()}))
    except ValueError as exc:
        raise ValueError(f"{name} must contain comma-separated ISO weekdays 1..7") from exc
    if not values or any(value < 1 or value > 7 for value in values):
        raise ValueError(f"{name} must contain comma-separated ISO weekdays 1..7")
    return values


def _validation_audit_clock_seconds(value: str, *, allow_24: bool = False) -> int:
    parts = str(value).strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"invalid validation-audit local clock {value!r}; expected HH:MM")
    try:
        hour, minute = (int(part) for part in parts)
    except ValueError as exc:
        raise ValueError(f"invalid validation-audit local clock {value!r}; expected HH:MM") from exc
    if allow_24 and hour == 24 and minute == 0:
        return 24 * 60 * 60
    if hour < 0 or hour > 23 or minute < 0 or minute > 59:
        raise ValueError(f"invalid validation-audit local clock {value!r}; expected HH:MM")
    return hour * 60 * 60 + minute * 60


def _validation_audit_window_bounds(value: str) -> tuple[int, int]:
    parts = str(value).strip().split("-")
    if len(parts) != 2:
        raise ValueError(
            f"invalid validation-audit local window {value!r}; expected HH:MM-HH:MM"
        )
    start = _validation_audit_clock_seconds(parts[0])
    end = _validation_audit_clock_seconds(parts[1], allow_24=True)
    if end <= start:
        raise ValueError(
            f"validation-audit local window must end after it starts on the same day: {value!r}"
        )
    return start, end


def _validation_audit_windows_env(name: str) -> tuple[str, ...]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return ()
    values = tuple(part.strip() for part in raw.split(",") if part.strip())
    for value in values:
        _validation_audit_window_bounds(value)
    return values

@dataclass(frozen=True, slots=True)
class AutomaticRecordingPolicy:
    root: Path
    background_fps: float = 2.0
    event_fps: float = 15.0
    degraded_event_fps: float = 5.0
    background_chunk_seconds: float = 30.0
    pre_roll_chunks: int = 2
    event_chunk_seconds: float = 60.0
    event_post_roll_seconds: float = 10.0
    validation_audit_interval_seconds: float = 900.0
    validation_audit_duration_seconds: float = 60.0
    validation_audit_jitter_seconds: float = 300.0
    validation_audit_min_retention_seconds: float = 7 * 24 * 60 * 60
    validation_audit_require_passage_input_usable: bool = False
    validation_audit_output_width: int = 0
    validation_audit_output_height: int = 0
    # Optional predeclared local-time sampling scope. ISO weekdays are 1=Mon
    # through 7=Sun. Empty weekdays means every day; empty windows means all
    # day. A fixed UTC offset is intentional for this installed-camera site so
    # the acquisition claim does not depend on host timezone configuration.
    validation_audit_local_utc_offset_minutes: int = 0
    validation_audit_weekdays: tuple[int, ...] = ()
    validation_audit_local_windows: tuple[str, ...] = ()
    status_poll_seconds: float = 0.25
    retention_check_seconds: float = 1800.0
    health_suspend_seconds: float = 30.0
    temperature_degrade_c: float = 65.0
    temperature_suspend_c: float = 70.0
    recording_reserve_bytes: int = 64 * GIB
    enabled: bool = True

    def __post_init__(self) -> None:
        width = int(self.validation_audit_output_width)
        height = int(self.validation_audit_output_height)
        if (width == 0) != (height == 0):
            raise ValueError(
                "validation audit output width and height must both be zero or both be set"
            )
        if width < 0 or height < 0:
            raise ValueError("validation audit output dimensions cannot be negative")
        offset = int(self.validation_audit_local_utc_offset_minutes)
        if offset < -12 * 60 or offset > 14 * 60:
            raise ValueError("validation audit local UTC offset must be between -720 and +840 minutes")
        weekdays = tuple(int(value) for value in self.validation_audit_weekdays)
        if len(set(weekdays)) != len(weekdays) or any(value < 1 or value > 7 for value in weekdays):
            raise ValueError("validation audit weekdays must be unique ISO weekdays 1..7")
        for window in self.validation_audit_local_windows:
            _validation_audit_window_bounds(window)
        if int(self.pre_roll_chunks) < 1:
            raise ValueError("pre-roll chunks must be at least one")

    @classmethod
    def from_environment(cls) -> "AutomaticRecordingPolicy":
        audit_interval = max(
            0.0,
            _float_env("SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_INTERVAL_SECONDS", 900.0),
        )
        audit_duration = max(
            0.0,
            _float_env("SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_DURATION_SECONDS", 60.0),
        )
        return cls(
            root=default_automatic_recordings_dir(),
            background_fps=max(0.2, _float_env("SMARTCAMPUS_RECORDING_BACKGROUND_FPS", 2.0)),
            event_fps=max(1.0, _float_env("SMARTCAMPUS_RECORDING_EVENT_FPS", 15.0)),
            degraded_event_fps=max(
                1.0,
                _float_env("SMARTCAMPUS_RECORDING_DEGRADED_EVENT_FPS", 5.0),
            ),
            background_chunk_seconds=max(
                10.0,
                _float_env("SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS", 30.0),
            ),
            pre_roll_chunks=max(
                1,
                _int_env("SMARTCAMPUS_RECORDING_PRE_ROLL_CHUNKS", 2),
            ),
            event_chunk_seconds=max(
                30.0,
                _float_env("SMARTCAMPUS_RECORDING_EVENT_CHUNK_SECONDS", 60.0),
            ),
            event_post_roll_seconds=max(
                0.0,
                _float_env("SMARTCAMPUS_RECORDING_POST_ROLL_SECONDS", 10.0),
            ),
            validation_audit_interval_seconds=audit_interval,
            validation_audit_duration_seconds=audit_duration,
            validation_audit_jitter_seconds=min(
                max(
                    0.0,
                    _float_env("SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_JITTER_SECONDS", 300.0),
                ),
                max(0.0, audit_interval - audit_duration - 1.0),
            ),
            validation_audit_min_retention_seconds=max(
                0.0,
                _float_env(
                    "SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_MIN_RETENTION_SECONDS",
                    7 * 24 * 60 * 60,
                ),
            ),
            validation_audit_require_passage_input_usable=_bool_env(
                "SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_REQUIRE_PASSAGE_INPUT_USABLE",
                False,
            ),
            validation_audit_output_width=_int_env(
                "SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_OUTPUT_WIDTH", 0
            ),
            validation_audit_output_height=_int_env(
                "SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_OUTPUT_HEIGHT", 0
            ),
            validation_audit_local_utc_offset_minutes=_int_env(
                "SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_LOCAL_UTC_OFFSET_MINUTES", 0
            ),
            validation_audit_weekdays=_validation_audit_weekdays_env(
                "SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_WEEKDAYS"
            ),
            validation_audit_local_windows=_validation_audit_windows_env(
                "SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_LOCAL_WINDOWS"
            ),
            status_poll_seconds=max(
                0.1,
                _float_env("SMARTCAMPUS_RECORDING_STATUS_POLL_SECONDS", 0.25),
            ),
            retention_check_seconds=max(
                30.0,
                _float_env("SMARTCAMPUS_RECORDING_RETENTION_CHECK_SECONDS", 1800.0),
            ),
            health_suspend_seconds=max(
                5.0,
                _float_env("SMARTCAMPUS_RECORDING_HEALTH_SUSPEND_SECONDS", 30.0),
            ),
            recording_reserve_bytes=max(
                0,
                _int_env("SMARTCAMPUS_RECORDING_RESERVE_GIB", 64) * GIB,
            ),
            enabled=_bool_env("SMARTCAMPUS_RECORDING_ENABLED", True),
        )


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
        if not status or status.get("state") != "running":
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

        # Engine throughput is deliberately not a recorder health gate. The
        # recorder is already CPU/IO deprioritized, bounded, and non-blocking;
        # ring exhaustion is the direct signal that it is interfering with
        # capture. Installed-camera evidence showed person-heavy throughput
        # dips persisted after recording stopped while ring_no_free_slots stayed
        # at zero. Suspending on the correlated throughput metric therefore hid
        # the crossings we need to preserve without relieving engine load.
        # Persistent telemetry remains responsible for reporting throughput.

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
    """Return current high-rate recording activity from shared engine state."""
    reasons: list[str] = []
    streams = status.get("streams") if isinstance(status.get("streams"), Mapping) else {}
    doorway_person = False
    continuity_rescue_candidate = False
    for stream in streams.values():
        if not isinstance(stream, Mapping):
            continue
        tracks = [track for track in (stream.get("tracks") or ()) if isinstance(track, Mapping)]
        if any(
            isinstance(track.get("appearance_recovery_candidate"), Mapping)
            for track in tracks
        ):
            continuity_rescue_candidate = True
        if any(bool(track.get("doorway_recording_relevant")) for track in tracks):
            doorway_person = True
    if doorway_person:
        reasons.append("doorway_person")
    if continuity_rescue_candidate:
        reasons.append(CONTINUITY_RESCUE_TRIGGER_REASON)
    return bool(reasons), tuple(reasons)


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


def _directory_size(path: Path) -> int:
    total = 0
    for child in path.rglob("*"):
        try:
            if child.is_file():
                total += child.stat().st_size
        except OSError:
            continue
    return total


class RecordingRetention:
    def __init__(self, policy: AutomaticRecordingPolicy) -> None:
        self.policy = policy

    def snapshot(self) -> dict[str, Any]:
        root = self.policy.root
        usage = {name: 0 for name in RETENTION_CLASSES}
        counts = {name: 0 for name in RETENTION_CLASSES}
        pre_roll_bytes = 0
        pre_roll_count = 0
        validation_audit_bytes = 0
        validation_audit_count = 0
        if root.exists():
            for session_dir, manifest in iter_recordings(root):
                retention_class = _retention_class(manifest)
                if retention_class is None:
                    continue
                session_bytes = _directory_size(session_dir)
                usage[retention_class] += session_bytes
                counts[retention_class] += 1
                if retention_class == RETENTION_BACKGROUND:
                    if (session_dir / VALIDATION_AUDIT_MARKER).is_file():
                        validation_audit_bytes += session_bytes
                        validation_audit_count += 1
                    else:
                        pre_roll_bytes += session_bytes
                        pre_roll_count += 1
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
            "pre_roll_bytes": pre_roll_bytes,
            "pre_roll_count": pre_roll_count,
            "pre_roll_fps": float(self.policy.background_fps),
            "pre_roll_chunk_seconds": float(self.policy.background_chunk_seconds),
            "pre_roll_chunks": int(self.policy.pre_roll_chunks),
            "validation_audit_bytes": validation_audit_bytes,
            "validation_audit_count": validation_audit_count,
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
        all_sessions: list[dict[str, Any]] = []
        for session_dir, manifest in iter_recordings(root):
            retention_class = _retention_class(manifest)
            if retention_class is None:
                continue
            cached_bytes = manifest.get("payload_bytes")
            all_sessions.append(
                {
                    "path": session_dir,
                    "class": retention_class,
                    "event_group_id": _event_group_id(manifest),
                    "passage_direct": _has_passage_evidence(manifest),
                    "started_at": str(manifest.get("started_at") or ""),
                    "bytes": (
                        int(cached_bytes)
                        if isinstance(cached_bytes, int) and cached_bytes >= 0
                        else _directory_size(session_dir)
                    ),
                    "active": manifest.get("state") == "recording",
                    "validation_audit": (session_dir / VALIDATION_AUDIT_MARKER).is_file(),
                    "review_lease_protected": _review_lease_protected(
                        session_dir,
                        now_unix=now_unix,
                    ),
                }
            )
        passage_groups = {
            str(item["event_group_id"])
            for item in all_sessions
            if item.get("passage_direct") and item.get("event_group_id")
        }
        for item in all_sessions:
            item["passage_evidence"] = bool(
                item.get("passage_direct")
                or (
                    item.get("event_group_id")
                    and str(item["event_group_id"]) in passage_groups
                )
            )
        sessions = [item for item in all_sessions if not item["active"]]

        deleted: list[str] = []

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

        try:
            free_bytes = int(shutil.disk_usage(root).free)
        except OSError:
            free_bytes = 0
        def remove_session(item: Mapping[str, Any]) -> bool:
            nonlocal free_bytes
            path = Path(item["path"])
            if (
                not path.exists()
                or path in protected
                or bool(item.get("review_lease_protected"))
            ):
                return False
            shutil.rmtree(path, ignore_errors=False)
            deleted.append(path.name)
            try:
                free_bytes = int(shutil.disk_usage(root).free)
            except OSError:
                free_bytes += int(item["bytes"])
            return True

        # Background is not historical evidence anymore. It is a bounded
        # on-disk pre-roll ring. Keep only the newest completed chunks even
        # when storage is otherwise healthy. Validation audits and actively
        # reviewed clips are separate evidence and are not part of this ring.
        pre_roll = [
            item
            for item in sessions
            if item["class"] == RETENTION_BACKGROUND
            and not item.get("validation_audit")
            and not item.get("review_lease_protected")
            and Path(item["path"]) not in protected
        ]
        pre_roll.sort(key=lambda item: str(item["started_at"]), reverse=True)
        for stale in pre_roll[int(self.policy.pre_roll_chunks):]:
            remove_session(stale)

        # Keep one disk reserve, but spend it on the most useful evidence.
        # Passage-linked sessions (including pre-roll context in the same
        # event group) outlive ordinary event footage because those clips are
        # directly useful for crossing review and later evaluation. Within a
        # value tier, overwrite oldest-first. Recent validation audits remain
        # last because they serve an independent coverage contract.
        def evidence_priority(item: Mapping[str, Any]) -> int:
            if bool(item.get("passage_evidence")):
                return 3
            return {
                RETENTION_BACKGROUND: 0,
                RETENTION_CONTEXT: 1,
                RETENTION_EVENT: 2,
            }.get(str(item["class"]), 2)

        ordinary = [item for item in sessions if not reserve_protects_validation_audit(item)]
        recent_audits = [item for item in sessions if reserve_protects_validation_audit(item)]
        ordinary.sort(
            key=lambda item: (
                evidence_priority(item),
                str(item["started_at"]),
            )
        )
        recent_audits.sort(key=lambda item: str(item["started_at"]))
        for victim in [*ordinary, *recent_audits]:
            if free_bytes >= self.policy.recording_reserve_bytes:
                break
            remove_session(victim)

        # ``all_sessions`` already contains the exact byte counts collected for
        # this enforcement pass. Re-walking every surviving recording just to
        # publish status doubles the maintenance I/O and CPU cost on a device
        # with thousands of small recording directories.
        surviving = [item for item in all_sessions if Path(item["path"]).exists()]
        usage = {name: 0 for name in RETENTION_CLASSES}
        counts = {name: 0 for name in RETENTION_CLASSES}
        pre_roll_bytes = 0
        pre_roll_count = 0
        validation_audit_bytes = 0
        validation_audit_count = 0
        passage_evidence_bytes = 0
        passage_evidence_count = 0
        for item in surviving:
            retention_class = str(item["class"])
            usage[retention_class] += int(item["bytes"])
            counts[retention_class] += 1
            if item.get("passage_evidence"):
                passage_evidence_bytes += int(item["bytes"])
                passage_evidence_count += 1
            if retention_class == RETENTION_BACKGROUND:
                if item.get("validation_audit"):
                    validation_audit_bytes += int(item["bytes"])
                    validation_audit_count += 1
                else:
                    pre_roll_bytes += int(item["bytes"])
                    pre_roll_count += 1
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
            "pre_roll_bytes": pre_roll_bytes,
            "pre_roll_count": pre_roll_count,
            "pre_roll_fps": float(self.policy.background_fps),
            "pre_roll_chunk_seconds": float(self.policy.background_chunk_seconds),
            "pre_roll_chunks": int(self.policy.pre_roll_chunks),
            "validation_audit_bytes": validation_audit_bytes,
            "validation_audit_count": validation_audit_count,
            "passage_evidence_bytes": passage_evidence_bytes,
            "passage_evidence_count": passage_evidence_count,
            "storage_pressure": free_bytes < self.policy.recording_reserve_bytes,
            "deleted": deleted,
        }


def recover_interrupted_sessions(root: Path) -> int:
    """Make crashed automatic sessions eligible for later retention cleanup."""
    recovered = 0
    if not root.exists():
        return recovered
    for session_dir, manifest in iter_recordings(root):
        if manifest.get("state") != "recording":
            continue
        metadata = _recording_metadata(manifest)
        if not metadata.get(AUTOMATIC_METADATA_KEY):
            continue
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
        self.policy = AutomaticRecordingPolicy.from_environment() if policy is None else policy
        self.implementation_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.ipc_dir = default_ipc_dir() if ipc_dir is None else Path(ipc_dir)
        self.status_path = default_recorder_status_path() if status_path is None else Path(status_path)
        self.readers = {
            "A": RecordingStreamReader("A", ipc_dir=self.ipc_dir),
            "B": RecordingStreamReader("B", ipc_dir=self.ipc_dir),
        }
        self.health_gate = RecorderHealthGate(self.policy)
        self.retention = RecordingRetention(self.policy)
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
        self._next_source_request_at = 0.0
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
        self.event_reasons: set[str] = set()
        self._background_history: deque[Path] = deque()
        self._event_group_id: str | None = None
        self._session_validation_audit = False
        self._audit_random = random.SystemRandom()
        self._last_health = RecorderHealthDecision(False, 0.0, ("starting",))
        self._effective_fps = 0.0
        self._last_error: str | None = None
        self._last_retention: dict[str, Any] = {}
        self._retention_running = False
        self._retention_run_count = 0
        self._retention_last_duration_seconds: float | None = None
        self._retention_last_started_at: str | None = None
        self._retention_last_completed_at: str | None = None
        self._retention_stop_event = threading.Event()
        self._retention_thread: threading.Thread | None = None
        self._last_source_pair_at = 0.0
        self.engine_run_id: str | None = None

    def request_stop(self, *_args: Any) -> None:
        self.stop_event.set()
        self._retention_stop_event.set()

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
            print(f"automatic recorder retention error: {message}", flush=True)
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
        while not self._retention_stop_event.is_set():
            now = time.monotonic()
            wait_seconds = max(0.0, self.next_retention_at - now)
            if self._retention_stop_event.wait(wait_seconds):
                return
            started_at = time.monotonic()
            # Preserve the old start-to-start cadence. A slow maintenance pass
            # must not drift forever, but it also must never block sampling.
            self.next_retention_at = started_at + interval
            self._run_retention_once()

    def _start_retention_worker(self) -> None:
        if self.stop_event.is_set() or self._retention_thread is not None:
            return
        self.next_retention_at = time.monotonic() + self.policy.retention_check_seconds
        self._retention_thread = threading.Thread(
            target=self._run_retention_worker,
            name="recording-retention",
            daemon=True,
        )
        self._retention_thread.start()

    def _stop_retention_worker(self) -> None:
        self._retention_stop_event.set()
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
        # Publish ownership immediately. Startup recovery/retention can take
        # several seconds on a large archive; leaving the previous process's
        # final ``stopped`` record in place makes a healthy restart look dead.
        # Restore the audit deadline before that scan, but do not consume an
        # overdue deadline until the recorder is actually ready to start it.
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
        recovered = recover_interrupted_sessions(self.policy.root)
        if recovered:
            print(f"automatic recorder recovered {recovered} interrupted session(s)", flush=True)
        # Startup keeps the historical fail-closed behavior: if storage
        # maintenance cannot establish a sane archive state before recording
        # begins, surface that failure instead of silently running on. Only
        # later periodic maintenance is isolated from the sampling clock.
        self._run_retention_once(raise_on_error=True)
        self._restore_pre_roll_history()
        self._start_retention_worker()
        print(
            "automatic recorder started "
            f"root={self.policy.root} preroll={self.policy.background_fps:g}fps "
            f"{self.policy.background_chunk_seconds:g}s"
            f"x{self.policy.pre_roll_chunks} "
            f"event={self.policy.event_fps:g}fps "
            f"validation_audit={self.policy.validation_audit_duration_seconds:g}s/"
            f"{self.policy.validation_audit_interval_seconds:g}s",
            flush=True,
        )
        try:
            while not self.stop_event.is_set():
                now = time.monotonic()
                if now >= self.next_status_poll_at:
                    self._poll_status(now)
                    self.next_status_poll_at = now + self.policy.status_poll_seconds
                self._service_mode(now)
                self._sample_if_due(now)
                self._publish_state()
                self.stop_event.wait(self._seconds_until_next_work())
        finally:
            self._stop_retention_worker()
            self._close_session()
            for reader in self.readers.values():
                reader.close()
            self.mode = "stopped"
            self._effective_fps = 0.0
            self._publish_state(force=True)
        return 0

    def _seconds_until_next_work(self) -> float:
        """Sleep until the next real recorder deadline instead of polling at 50 Hz."""

        now = time.monotonic()
        # A recording sample can remain deliberately overdue for a few
        # milliseconds while A/B converge on a fresh pair. Do not let a later
        # status/retention deadline hide that overdue sample and turn a 10 ms
        # phase retry into a 100-250 ms sleep.
        if (
            self.recorder is not None
            and self._effective_fps > 0.0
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
        if self.recorder is not None and self._effective_fps > 0.0:
            deadlines.append(self.next_sample_at)
        if self.event_until > now:
            deadlines.append(self.event_until)
        waits = [deadline - now for deadline in deadlines if deadline > now]
        if not waits:
            return 0.01
        # Status polling is the tightest operational deadline (250 ms by
        # default). Cap the sleep so a future policy change cannot make SIGTERM
        # handling or event-mode transitions feel sluggish.
        return max(0.001, min(0.25, min(waits)))

    def _poll_status(self, now: float) -> None:
        status = read_status(ipc_dir=self.ipc_dir, max_age_seconds=2.0)
        self.latest_status = status
        health = self.health_gate.evaluate(status, now=now)
        if bool(self._last_retention.get("storage_pressure")):
            reasons = tuple(dict.fromkeys((*health.reasons, "storage_pressure")))
            health = RecorderHealthDecision(False, 0.0, reasons)
        self._last_health = health
        if status is None:
            return
        incoming_run_id = str(status.get("engine_run_id") or "").strip() or None
        if self.engine_run_id is not None and incoming_run_id != self.engine_run_id:
            closed = self._close_session()
            if closed is not None:
                try:
                    update_recording_metadata(
                        closed,
                        {"ended_reason": "engine_run_changed"},
                    )
                except (OSError, ValueError, TypeError):
                    pass
            self.mode = "idle"
            self.latest_previews.clear()
            self.sequences = {"A": None, "B": None}
            self.event_until = 0.0
            self.event_reasons.clear()
            self._event_group_id = None
            # The independent audit clock belongs to the recorder, not an engine
            # run. Resetting it here would let an engine restart postpone the
            # samples intended to expose engine-correlated failures.
        self.engine_run_id = incoming_run_id
        active, reasons = activity_from_status(status)
        if not self._last_health.allowed:
            return
        if active:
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
            # Explicit in-process deadlines are useful in tests and maintenance.
            # Persist them so the same path still follows restart-safe semantics.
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
            # The durable `recording_eligible` row is already present. Surface
            # failure to append the outcome, but do not destroy valid media.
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
            # Persist a disabled state once so re-enabling later cannot revive
            # a stale deadline and misclassify intentionally disabled time as
            # recorder downtime. Load the prior schedule first so an intentional
            # pause clears only the future deadline, not the accumulated
            # missed/reset history.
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
                # Keep advancing the independent random schedule so entering an
                # allowed window does not create a new outcome-conditioned
                # phase. Out-of-scope deadlines are deliberately absent from
                # the opportunity denominator and missed-audit counters.
                self._advance_validation_audit_schedule(scheduled_at, persist=False)
                schedule_changed = True
                continue
            if self.policy.validation_audit_require_passage_input_usable:
                # Count the independently scheduled opportunity before any
                # health, lateness, signal, or writer decision. The total is
                # therefore an all-clock denominator, not just a count of the
                # opportunities that happened to be convenient to record.
                self.validation_audit_opportunity_count += 1
            if available and not self.validation_audit_schedule_persisted:
                # A marked audit is only useful as independent evidence if its
                # deadline was durable before the sample started. Retry once at
                # the due boundary, not on the recorder hot path.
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
                        # Without the durable opportunity row the conditional
                        # cohort denominator would be incomplete. Fail closed
                        # rather than starting unaccounted media.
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

    def _service_mode(self, now: float) -> None:
        health = self._last_health
        validation_audit_active = self._validation_audit_active(now, available=health.allowed)
        if not health.allowed:
            if self.mode != "suspended":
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
            return

        event_active = now < self.event_until
        target_mode = "event" if event_active else "background"
        if validation_audit_active and self._session_validation_audit and self.mode in {"background", "event"}:
            # A validation audit is a short model-independent holdout window.
            # Do not let model-driven event/background transitions split one
            # scheduled audit into multiple marked recorder sessions. Apply
            # any pending mode transition after the audit boundary instead.
            target_mode = self.mode
        requested = (
            self.policy.event_fps
            if target_mode == "event" or validation_audit_active
            else self.policy.background_fps
        )
        effective_fps = min(requested, health.max_fps)
        if self.recorder is not None and (not self.recorder.active or self.recorder.error):
            self._last_error = self.recorder.error or "recording writer stopped unexpectedly"
            if self.mode == "event":
                self._rotate_event(
                    now,
                    fps=effective_fps,
                    validation_audit=validation_audit_active,
                )
            else:
                self._rotate_background(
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
            # Split at audit boundaries even when the writer FPS is already
            # identical (for example an event overlapping an audit). This
            # makes marker presence describe the entire saved segment exactly.
            if self.mode == "event":
                self._rotate_event(
                    now,
                    fps=effective_fps,
                    validation_audit=validation_audit_active,
                )
            else:
                self._rotate_background(
                    now,
                    fps=effective_fps,
                    validation_audit=validation_audit_active,
                )
        elif self.recorder is not None and abs(self.recorder.fps - effective_fps) > 1e-6:
            # VideoWriter FPS is fixed in the file header. Rotate when health
            # changes the sampling rate so playback timing stays truthful.
            if self.mode == "event":
                self._rotate_event(
                    now,
                    fps=effective_fps,
                    validation_audit=validation_audit_active,
                )
            else:
                self._rotate_background(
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

    def _enter_event(
        self,
        now: float,
        *,
        fps: float | None = None,
        validation_audit: bool = False,
    ) -> None:
        closed = self._close_session()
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
            stale = self._background_history.popleft()
            if not stale.exists():
                continue
            if _review_lease_protected(stale, now_unix=time.time()):
                continue
            try:
                stale_manifest = load_manifest(stale)
                if _retention_class(stale_manifest) == RETENTION_BACKGROUND:
                    shutil.rmtree(stale, ignore_errors=False)
            except (OSError, ValueError, TypeError):
                # Periodic retention will retry. Recording must never stall on
                # best-effort pre-roll cleanup.
                continue

    def _restore_pre_roll_history(self) -> None:
        candidates: list[tuple[str, Path]] = []
        for session_dir, manifest in iter_recordings(self.policy.root):
            if manifest.get("state") == "recording":
                continue
            if _retention_class(manifest) != RETENTION_BACKGROUND:
                continue
            if (session_dir / VALIDATION_AUDIT_MARKER).is_file():
                continue
            if _review_lease_protected(session_dir, now_unix=time.time()):
                continue
            candidates.append((str(manifest.get("started_at") or ""), session_dir))
        candidates.sort(key=lambda item: item[0])
        self._background_history.clear()
        for _started_at, session_dir in candidates[-int(self.policy.pre_roll_chunks):]:
            self._background_history.append(session_dir)

    def _rotate_event(
        self,
        now: float,
        *,
        fps: float | None = None,
        validation_audit: bool = False,
    ) -> None:
        self._close_session()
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
        status = self.latest_status or {}
        if fps is None:
            fps = (
                self.policy.event_fps
                if retention_class == RETENTION_EVENT
                else self.policy.background_fps
            )
        recorder = ValidationAuditRecorder(
            self.policy.root,
            fps=fps,
            queue_size=2,
            source="clean_recording_shared_memory_960x540",
            output_size=(
                (
                    self.policy.validation_audit_output_width,
                    self.policy.validation_audit_output_height,
                )
                if validation_audit and self.policy.validation_audit_output_width > 0
                else None
            ),
        )
        metadata = {
            AUTOMATIC_METADATA_KEY: True,
            "retention_class": retention_class,
            "validation_audit": bool(validation_audit),
            "engine_run_id": self.engine_run_id,
            "pairing_policy": "same_engine_dispatch_when_available",
            "trigger_reasons": sorted(self.event_reasons) if retention_class == RETENTION_EVENT else [],
            "event_group_id": self._event_group_id if retention_class == RETENTION_EVENT else None,
        }
        passage_provenance = self._passage_provenance(status)
        if passage_provenance:
            metadata["passage"] = passage_provenance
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
        self.next_sample_at = 0.0
        self._source_request_token = None
        self._next_source_request_at = 0.0
        print(f"automatic recorder mode={retention_class} session={self.current_session.name}", flush=True)

    def _close_session(self) -> Path | None:
        recorder = self.recorder
        session = self.current_session
        validation_audit = self._session_validation_audit
        self.recorder = None
        self.current_session = None
        self._session_validation_audit = False
        if recorder is None:
            return session
        try:
            completed = recorder.stop()
            if completed is not None:
                try:
                    if _retention_class(load_manifest(completed)) == RETENTION_EVENT:
                        update_recording_metadata(
                            completed,
                            self._event_link_metadata(RETENTION_EVENT),
                        )
                except (OSError, ValueError, TypeError):
                    pass
                if recorder.error is None:
                    # Empty candidate-independent completion provenance for
                    # every healthy automatic-recorder session. This is
                    # written only after the writer thread has drained, the
                    # media handles are closed, and any final event metadata
                    # update above has completed. Blind tooling can therefore
                    # fetch ordinary background/event media without opening
                    # manifest.json or relying on a byte-stability heuristic.
                    (completed / RECORDING_COMPLETE_MARKER).touch(exist_ok=False)
                if validation_audit and recorder.error is None:
                    # This empty, model-independent sentinel is written only
                    # after the writer thread has drained and all session files
                    # are closed. Pre-truth tooling can therefore distinguish a
                    # complete audit from an in-progress one without opening the
                    # manifest or copying the media twice.
                    (completed / VALIDATION_AUDIT_COMPLETE_MARKER).touch(exist_ok=False)
                print(
                    f"automatic recorder closed session={completed.name} "
                    f"pairs={recorder.written_pairs} drops={recorder.dropped_pairs}",
                    flush=True,
                )
            return completed
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            print(f"automatic recorder stop error: {self._last_error}", flush=True)
            return session

    def _event_link_metadata(self, retention_class: str) -> dict[str, Any]:
        return {
            "retention_class": retention_class,
            "trigger_reasons": sorted(self.event_reasons),
            "event_group_id": self._event_group_id,
        }

    def _sample_if_due(self, now: float) -> None:
        recorder = self.recorder
        if recorder is None or self._effective_fps <= 0.0 or now < self.next_sample_at:
            return
        interval = 1.0 / self._effective_fps
        if now >= self._next_source_request_at:
            token = request_recording_pair(self.ipc_dir)
            if self._source_request_token is None:
                self._source_request_token = token
            self._next_source_request_at = now + 1.0 / 30.0
        for slot_id, reader in self.readers.items():
            item = reader.read(after_sequence=self.sequences[slot_id])
            if item is None:
                continue
            self.latest_previews[slot_id] = item
        if not all(slot_id in self.latest_previews for slot_id in ("A", "B")):
            return
        if any(
            int(item.metadata.get("request_token", 0))
            < (self._source_request_token or 0)
            for item in self.latest_previews.values()
        ):
            return
        # Do not burn a cadence slot merely because A and B published a few
        # milliseconds apart.  Both streams must have advanced since the last
        # accepted pair.  Leaving ``next_sample_at`` due makes the main loop
        # retry this same slot shortly; once a pair is accepted the phase clock
        # advances normally and still skips genuinely missed periods instead
        # of emitting catch-up bursts.
        if any(
            self.sequences[slot_id] is not None
            and self.latest_previews[slot_id].sequence == self.sequences[slot_id]
            for slot_id in ("A", "B")
        ):
            return
        if any(self.latest_previews[slot_id].age_seconds > 1.0 for slot_id in ("A", "B")):
            return
        dispatch_ids = {
            slot_id: str(self.latest_previews[slot_id].metadata.get("dispatch_id") or "").strip()
            for slot_id in ("A", "B")
        }
        if all(dispatch_ids.values()) and dispatch_ids["A"] != dispatch_ids["B"]:
            # Production recording streams carry an engine dispatch ID. Wait
            # for both latest-only slots to converge on the same inference
            # batch instead of presenting nearest timestamps as synchronized.
            return
        run_ids = {
            slot_id: str(self.latest_previews[slot_id].metadata.get("engine_run_id") or "").strip()
            for slot_id in ("A", "B")
        }
        if all(run_ids.values()) and run_ids["A"] != run_ids["B"]:
            return
        self._last_source_pair_at = now
        accepted = recorder.submit(
            self.latest_previews["A"],
            self.latest_previews["B"],
            tracks=self._track_metadata(self.latest_status or {}),
        )
        if accepted:
            # Commit source sequences as a pair. Advancing one camera before a
            # pair is accepted can phase-stagger A/B and throw away otherwise
            # usable recording slots when the two 20 Hz publishers are a few
            # milliseconds apart.
            for slot_id in ("A", "B"):
                self.sequences[slot_id] = self.latest_previews[slot_id].sequence
        # A queue-full rejection is a real missed recorder slot, so advance
        # the phase in either submit outcome. Source-phase misses above do not.
        self.next_sample_at = _next_periodic_deadline(self.next_sample_at, now, interval)
        self._source_request_token = None
        self._next_source_request_at = 0.0
        if not accepted and recorder.error:
            self._last_error = recorder.error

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
                    if isinstance(track, Mapping)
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
        if isinstance(passage, Mapping):
            raw_events = passage.get("events")
            events = (
                [
                    self._recording_passage_event(event)
                    for event in raw_events
                    if isinstance(event, Mapping)
                ]
                if isinstance(raw_events, list)
                else []
            )
            if events:
                payload["passage"] = {"events": events}
            else:
                last_event = passage.get("last_event")
                if isinstance(last_event, Mapping):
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
            if key in track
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
            if not isinstance(value, Mapping):
                continue
            compact = {
                key: value[key]
                for key in ("slot_id", "camera_role")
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
            "health_allowed": self._last_health.allowed,
            "health_reasons": list(self._last_health.reasons),
            "session": None if self.current_session is None else self.current_session.name,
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
    return AutomaticRecorder().run()


if __name__ == "__main__":
    raise SystemExit(main())
