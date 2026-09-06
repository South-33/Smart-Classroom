from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import threading
import time
from typing import Any, Mapping
from uuid import uuid4

from .preview_ipc import default_ipc_dir, read_status
from .recording_ipc import RecordingFrame, RecordingStreamReader
from .recorder_status import default_recorder_status_path
from .recording_sessions import (
    DualPreviewRecorder,
    build_recording_review_summary,
    list_recordings,
    load_manifest,
    update_recording_metadata,
)
from .recording_timing import build_timing_summary, load_timing_rows


GIB = 1024**3
MIB = 1024**2
AUTOMATIC_METADATA_KEY = "automatic"
RETENTION_BACKGROUND = "background"
RETENTION_CONTEXT = "context"
RETENTION_EVENT = "event"
RETENTION_CLASSES = (RETENTION_BACKGROUND, RETENTION_CONTEXT, RETENTION_EVENT)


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
    explicit = os.environ.get("SMARTCAMPUS_RECORDING_ROOT", "").strip()
    if explicit:
        return Path(explicit).expanduser()

    second_ssd_mount = Path("/mnt/smartcampus-recordings")
    if (
        second_ssd_mount.is_dir()
        and os.path.ismount(second_ssd_mount)
        and os.access(second_ssd_mount, os.W_OK)
    ):
        return second_ssd_mount / "automatic"

    return Path(__file__).resolve().parents[4] / "output" / "automatic_recordings"

@dataclass(frozen=True, slots=True)
class AutomaticRecordingPolicy:
    root: Path
    background_fps: float = 2.0
    event_fps: float = 15.0
    degraded_event_fps: float = 5.0
    background_chunk_seconds: float = 300.0
    event_chunk_seconds: float = 60.0
    event_post_roll_seconds: float = 10.0
    status_poll_seconds: float = 0.25
    retention_check_seconds: float = 1800.0
    health_suspend_seconds: float = 30.0
    throughput_suspend_fraction: float = 0.90
    throughput_degrade_fraction: float = 0.95
    temperature_degrade_c: float = 65.0
    temperature_suspend_c: float = 70.0
    background_budget_bytes: int = 16 * GIB
    context_budget_bytes: int = 16 * GIB
    event_budget_bytes: int = 48 * GIB
    minimum_free_bytes: int = 48 * GIB
    enabled: bool = True

    @classmethod
    def from_environment(cls) -> "AutomaticRecordingPolicy":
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
                _float_env("SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS", 300.0),
            ),
            event_chunk_seconds=max(
                30.0,
                _float_env("SMARTCAMPUS_RECORDING_EVENT_CHUNK_SECONDS", 60.0),
            ),
            event_post_roll_seconds=max(
                0.0,
                _float_env("SMARTCAMPUS_RECORDING_POST_ROLL_SECONDS", 10.0),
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
            background_budget_bytes=max(
                0,
                _int_env("SMARTCAMPUS_RECORDING_BACKGROUND_GIB", 16) * GIB,
            ),
            context_budget_bytes=max(
                0,
                _int_env("SMARTCAMPUS_RECORDING_CONTEXT_GIB", 16) * GIB,
            ),
            event_budget_bytes=max(
                0,
                _int_env("SMARTCAMPUS_RECORDING_EVENT_GIB", 48) * GIB,
            ),
            minimum_free_bytes=max(
                0,
                _int_env("SMARTCAMPUS_RECORDING_MIN_FREE_GIB", 48) * GIB,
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
        self._low_throughput_samples = 0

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
        processed_rates: list[float] = []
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

            processed = raw_stream.get("processed")
            processed = processed if isinstance(processed, Mapping) else {}
            rate = processed.get("current_2s")
            if isinstance(rate, (int, float)):
                processed_rates.append(float(rate))

        if ring_incremented:
            hard_reasons.append("camera_ring_backpressure")

        target = health.get("target_pair_fps")
        if isinstance(target, (int, float)) and float(target) > 0 and processed_rates:
            minimum_rate = min(processed_rates)
            target_rate = float(target)
            if minimum_rate < target_rate * self.policy.throughput_suspend_fraction:
                self._low_throughput_samples += 1
            else:
                self._low_throughput_samples = 0
            if self._low_throughput_samples >= 3:
                hard_reasons.append("engine_throughput_low")
            elif minimum_rate < target_rate * self.policy.throughput_degrade_fraction:
                degrade_reasons.append("engine_throughput_soft")
        else:
            self._low_throughput_samples = 0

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


def activity_from_status(
    status: Mapping[str, Any],
    *,
    seen_event_ids: set[str] | None = None,
) -> tuple[bool, tuple[str, ...], tuple[str, ...]]:
    """Return current activity and newly observed passage IDs.

    High-FPS recording is driven first by a candidate-independent doorway-near
    signal published per track by the engine.  Passage pending/events only
    extend coverage; they are not required to start source-history capture.
    """
    reasons: list[str] = []
    event_ids: list[str] = []
    streams = status.get("streams") if isinstance(status.get("streams"), Mapping) else {}
    doorway_person = False
    for slot_id, stream in streams.items():
        if not isinstance(stream, Mapping):
            continue
        camera = stream.get("camera")
        camera = camera if isinstance(camera, Mapping) else {}
        role = str(camera.get("role") or "").strip().casefold()
        tracks = [track for track in (stream.get("tracks") or ()) if isinstance(track, Mapping)]
        if any(bool(track.get("doorway_recording_relevant")) for track in tracks):
            doorway_person = True
            break
        # Compatibility for status produced by an older engine during rolling
        # deployment: inside pose was already doorway-gated.  Never infer an
        # outside trigger from pose alone because outside pose is intentionally broad.
        is_inside = role in {"inside", "inside_cam"} or (not role and str(slot_id).upper() == "A")
        if is_inside and any(bool(track.get("pose_keypoints")) for track in tracks):
            doorway_person = True
            break
    if doorway_person:
        reasons.append("doorway_person")

    passage = status.get("passage") if isinstance(status.get("passage"), Mapping) else {}
    if int(passage.get("pending") or 0) > 0:
        reasons.append("passage_pending")

    raw_events = passage.get("events")
    events = (
        [event for event in raw_events if isinstance(event, Mapping)]
        if isinstance(raw_events, list)
        else []
    )
    last_event = passage.get("last_event")
    if not events and isinstance(last_event, Mapping):
        events = [last_event]
    for event in events:
        event_id = str(event.get("event_id") or "").strip()
        event_status = str(event.get("status") or "").strip().lower()
        already_seen = seen_event_ids is not None and event_id in seen_event_ids
        if event_id and event_status in {"confirmed", "expired"} and not already_seen:
            event_ids.append(event_id)
            reason = f"passage_{event_status}"
            if reason not in reasons:
                reasons.append(reason)

    return bool(reasons), tuple(reasons), tuple(event_ids)


def _recording_metadata(manifest: Mapping[str, Any]) -> dict[str, Any]:
    metadata = manifest.get("metadata")
    return dict(metadata) if isinstance(metadata, Mapping) else {}


def _retention_class(manifest: Mapping[str, Any]) -> str | None:
    value = str(_recording_metadata(manifest).get("retention_class") or "")
    return value if value in RETENTION_CLASSES else None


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
        if root.exists():
            for session_dir, manifest in list_recordings(root):
                retention_class = _retention_class(manifest)
                if retention_class is None:
                    continue
                usage[retention_class] += _directory_size(session_dir)
                counts[retention_class] += 1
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
        }

    def enforce(self) -> dict[str, Any]:
        root = self.policy.root
        root.mkdir(parents=True, exist_ok=True)
        all_sessions: list[dict[str, Any]] = []
        for session_dir, manifest in list_recordings(root):
            retention_class = _retention_class(manifest)
            if retention_class is None:
                continue
            cached_bytes = manifest.get("payload_bytes")
            all_sessions.append(
                {
                    "path": session_dir,
                    "class": retention_class,
                    "started_at": str(manifest.get("started_at") or ""),
                    "bytes": (
                        int(cached_bytes)
                        if isinstance(cached_bytes, int) and cached_bytes >= 0
                        else _directory_size(session_dir)
                    ),
                    "active": manifest.get("state") == "recording",
                }
            )
        sessions = [item for item in all_sessions if not item["active"]]
        sessions.sort(key=lambda item: item["started_at"])

        deleted: list[str] = []
        budgets = {
            RETENTION_BACKGROUND: self.policy.background_budget_bytes,
            RETENTION_CONTEXT: self.policy.context_budget_bytes,
            RETENTION_EVENT: self.policy.event_budget_bytes,
        }
        for retention_class in RETENTION_CLASSES:
            class_sessions = [item for item in sessions if item["class"] == retention_class]
            total = sum(int(item["bytes"]) for item in class_sessions)
            while class_sessions and total > budgets[retention_class]:
                victim = class_sessions.pop(0)
                if not Path(victim["path"]).exists():
                    continue
                shutil.rmtree(victim["path"], ignore_errors=False)
                deleted.append(Path(victim["path"]).name)
                total -= int(victim["bytes"])

        remaining = [item for item in sessions if Path(item["path"]).exists()]
        try:
            free_bytes = int(shutil.disk_usage(root).free)
        except OSError:
            free_bytes = 0
        for retention_class in RETENTION_CLASSES:
            if free_bytes >= self.policy.minimum_free_bytes:
                break
            for victim in [item for item in remaining if item["class"] == retention_class]:
                if free_bytes >= self.policy.minimum_free_bytes:
                    break
                path = Path(victim["path"])
                if not path.exists():
                    continue
                shutil.rmtree(path, ignore_errors=False)
                deleted.append(path.name)
                try:
                    free_bytes = int(shutil.disk_usage(root).free)
                except OSError:
                    free_bytes += int(victim["bytes"])

        # ``all_sessions`` already contains the exact byte counts collected for
        # this enforcement pass. Re-walking every surviving recording just to
        # publish status doubles the maintenance I/O and CPU cost on a device
        # with thousands of small recording directories.
        surviving = [item for item in all_sessions if Path(item["path"]).exists()]
        usage = {name: 0 for name in RETENTION_CLASSES}
        counts = {name: 0 for name in RETENTION_CLASSES}
        for item in surviving:
            retention_class = str(item["class"])
            usage[retention_class] += int(item["bytes"])
            counts[retention_class] += 1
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
            "deleted": deleted,
        }


def recover_interrupted_sessions(root: Path) -> int:
    """Make crashed automatic sessions eligible for later retention cleanup."""
    recovered = 0
    if not root.exists():
        return recovered
    for session_dir, manifest in list_recordings(root):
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
        self.next_status_poll_at = 0.0
        self.next_retention_at = 0.0
        self.next_state_publish_at = 0.0
        self.event_until = 0.0
        self.event_reasons: set[str] = set()
        self.event_ids: set[str] = set()
        self.event_details: dict[str, dict[str, Any]] = {}
        self.seen_event_ids: set[str] = set()
        self._seen_event_order: deque[str] = deque(maxlen=100)
        self._background_history: deque[Path] = deque(maxlen=1)
        self._event_group_id: str | None = None
        self._last_health = RecorderHealthDecision(False, 0.0, ("starting",))
        self._effective_fps = 0.0
        self._last_error: str | None = None
        self._last_retention: dict[str, Any] = {}
        self._last_source_pair_at = 0.0
        self.engine_run_id: str | None = None

    def request_stop(self, *_args: Any) -> None:
        self.stop_event.set()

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
        self.policy.root.mkdir(parents=True, exist_ok=True)
        recovered = recover_interrupted_sessions(self.policy.root)
        if recovered:
            print(f"automatic recorder recovered {recovered} interrupted session(s)", flush=True)
        self._last_retention = self.retention.enforce()
        print(
            "automatic recorder started "
            f"root={self.policy.root} background={self.policy.background_fps:g}fps "
            f"event={self.policy.event_fps:g}fps",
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
                if now >= self.next_retention_at:
                    self._last_retention = self.retention.enforce()
                    self.next_retention_at = now + self.policy.retention_check_seconds
                self._publish_state()
                self.stop_event.wait(self._seconds_until_next_work())
        finally:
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
            self.next_retention_at,
            self.next_state_publish_at,
        ]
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
        self._last_health = self.health_gate.evaluate(status, now=now)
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
            self.event_ids.clear()
            self.event_details.clear()
            self._event_group_id = None
        self.engine_run_id = incoming_run_id
        active, reasons, new_event_ids = activity_from_status(
            status,
            seen_event_ids=self.seen_event_ids,
        )
        passage = status.get("passage") if isinstance(status.get("passage"), Mapping) else {}
        raw_events = passage.get("events")
        events = (
            [event for event in raw_events if isinstance(event, Mapping)]
            if isinstance(raw_events, list)
            else []
        )
        last_event = passage.get("last_event")
        if not events and isinstance(last_event, Mapping):
            events = [last_event]
        for event in events:
            event_id = str(event.get("event_id") or "").strip()
            if event_id and (event_id in self.event_ids or event_id in new_event_ids):
                previous = self.event_details.get(event_id)
                previous_revision = int((previous or {}).get("revision") or 0)
                revision = int(event.get("revision") or 1)
                if previous is None or revision >= previous_revision:
                    self.event_details[event_id] = dict(event)
        for event_id in new_event_ids:
            self._remember_event_id(event_id)
        if active:
            self.event_reasons.update(reasons)
            self.event_ids.update(new_event_ids)
            self.event_until = max(
                self.event_until,
                now + self.policy.event_post_roll_seconds,
            )

    def _remember_event_id(self, event_id: str) -> None:
        if event_id in self.seen_event_ids:
            return
        if len(self._seen_event_order) == self._seen_event_order.maxlen:
            oldest = self._seen_event_order.popleft()
            self.seen_event_ids.discard(oldest)
        self._seen_event_order.append(event_id)
        self.seen_event_ids.add(event_id)

    def _service_mode(self, now: float) -> None:
        health = self._last_health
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
        requested = (
            self.policy.event_fps
            if target_mode == "event"
            else self.policy.background_fps
        )
        effective_fps = min(requested, health.max_fps)
        if self.recorder is not None and (not self.recorder.active or self.recorder.error):
            self._last_error = self.recorder.error or "recording writer stopped unexpectedly"
            if self.mode == "event":
                self._rotate_event(now, fps=effective_fps)
            else:
                self._rotate_background(now, fps=effective_fps)
            self._effective_fps = effective_fps
            return
        if self.mode != target_mode:
            if target_mode == "event":
                self._enter_event(now, fps=effective_fps)
            else:
                self._enter_background(now, fps=effective_fps)
        elif self.recorder is not None and abs(self.recorder.fps - effective_fps) > 1e-6:
            # VideoWriter FPS is fixed in the file header. Rotate when health
            # changes the sampling rate so playback timing stays truthful.
            if self.mode == "event":
                self._rotate_event(now, fps=effective_fps)
            else:
                self._rotate_background(now, fps=effective_fps)
        elif self.mode == "background" and now - self.session_started_at >= self.policy.background_chunk_seconds:
            self._rotate_background(now, fps=effective_fps)
        elif self.mode == "event" and now - self.session_started_at >= self.policy.event_chunk_seconds:
            self._rotate_event(now, fps=effective_fps)

        self._effective_fps = effective_fps

    def _enter_event(self, now: float, *, fps: float | None = None) -> None:
        closed = self._close_session()
        if closed is not None and _retention_class(load_manifest(closed)) == RETENTION_BACKGROUND:
            self._background_history.append(closed)
        if self._event_group_id is None:
            self._event_group_id = uuid4().hex
            contexts = [context for context in self._background_history if context.exists()]
            for context in contexts:
                update_recording_metadata(context, self._event_link_metadata(RETENTION_CONTEXT))
            self._background_history.clear()
        self.mode = "event"
        self._start_session(now, RETENTION_EVENT, fps=fps)

    def _enter_background(self, now: float, *, fps: float | None = None) -> None:
        self._close_session()
        self.event_reasons.clear()
        self.event_ids.clear()
        self.event_details.clear()
        self._event_group_id = None
        self.mode = "background"
        self._start_session(now, RETENTION_BACKGROUND, fps=fps)

    def _rotate_background(self, now: float, *, fps: float | None = None) -> None:
        closed = self._close_session()
        if closed is not None:
            self._background_history.append(closed)
        self._start_session(now, RETENTION_BACKGROUND, fps=fps)

    def _rotate_event(self, now: float, *, fps: float | None = None) -> None:
        self._close_session()
        self._start_session(now, RETENTION_EVENT, fps=fps)

    def _start_session(
        self,
        now: float,
        retention_class: str,
        *,
        fps: float | None = None,
    ) -> None:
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
            queue_size=2,
            source="clean_recording_shared_memory_960x540",
        )
        metadata = {
            AUTOMATIC_METADATA_KEY: True,
            "retention_class": retention_class,
            "engine_run_id": self.engine_run_id,
            "pairing_policy": "same_engine_dispatch_when_available",
            "trigger_reasons": sorted(self.event_reasons) if retention_class == RETENTION_EVENT else [],
            "linked_event_ids": sorted(self.event_ids) if retention_class == RETENTION_EVENT else [],
            "linked_events": (
                [self.event_details[event_id] for event_id in sorted(self.event_details)]
                if retention_class == RETENTION_EVENT
                else []
            ),
            "event_group_id": self._event_group_id if retention_class == RETENTION_EVENT else None,
        }
        self.current_session = recorder.start(
            camera_metadata=self._camera_metadata(status),
            metadata=metadata,
        )
        self.recorder = recorder
        self.session_started_at = now
        self.next_sample_at = 0.0
        print(f"automatic recorder mode={retention_class} session={self.current_session.name}", flush=True)

    def _close_session(self) -> Path | None:
        recorder = self.recorder
        session = self.current_session
        self.recorder = None
        self.current_session = None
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
            "linked_event_ids": sorted(self.event_ids),
            "linked_events": [self.event_details[event_id] for event_id in sorted(self.event_details)],
            "trigger_reasons": sorted(self.event_reasons),
            "event_group_id": self._event_group_id,
        }

    def _sample_if_due(self, now: float) -> None:
        recorder = self.recorder
        if recorder is None or self._effective_fps <= 0.0 or now < self.next_sample_at:
            return
        interval = 1.0 / self._effective_fps
        for slot_id, reader in self.readers.items():
            item = reader.read(after_sequence=self.sequences[slot_id])
            if item is None:
                continue
            self.latest_previews[slot_id] = item
        if not all(slot_id in self.latest_previews for slot_id in ("A", "B")):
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
            payload[slot_id] = {
                "matched": preview is not None,
                "frame_index": None if preview is None else preview.frame_index,
                "frame_size": metadata.get("source_frame_size") if preview is not None else None,
                "tracks": list(metadata.get("tracks") or []) if preview is not None else [],
            }
        passage = status.get("passage")
        if isinstance(passage, Mapping):
            raw_events = passage.get("events")
            events = (
                [dict(event) for event in raw_events if isinstance(event, Mapping)]
                if isinstance(raw_events, list)
                else []
            )
            payload["passage"] = {
                "pending": int(passage.get("pending") or 0),
                "run_id": passage.get("run_id"),
                "mode": passage.get("mode"),
                "candidate_id": passage.get("candidate_id"),
                "event_history_total": passage.get("event_history_total"),
                "events": events,
                "last_event": passage.get("last_event"),
            }
        return payload

    def _publish_state(self, *, force: bool = False, mode: str | None = None) -> None:
        now = time.monotonic()
        if not force and now < self.next_state_publish_at:
            return
        self.next_state_publish_at = now + 1.0
        retention = self._last_retention or self.retention.snapshot()
        recorder = self.recorder
        source_age_seconds = (
            None
            if self._last_source_pair_at <= 0.0
            else round(max(0.0, now - self._last_source_pair_at), 3)
        )
        payload = {
            "version": 1,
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
            "writer_pairs": 0 if recorder is None else recorder.written_pairs,
            "writer_drops": 0 if recorder is None else recorder.dropped_pairs,
            "source_age_seconds": source_age_seconds,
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


def main() -> int:
    return AutomaticRecorder().run()


if __name__ == "__main__":
    raise SystemExit(main())
