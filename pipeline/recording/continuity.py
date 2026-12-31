"""Durable, bounded ledger of recording continuity, outages, and gaps.

Every interruption in continuous recording is classified into one durable
append-only JSONL stream (rotated + gzipped) so operators can distinguish:
  - expected infrastructure/ops events: power_outage_or_hard_reboot,
    clean_reboot, intentional_recorder_restart, engine_restart
  - hardware/environment events: camera_disconnect, health_suspension
  - software bugs (must be zero): recorder_unexpected_exit, writer_drop,
    intra_session_gap (when not explained by camera disconnect)
"""
from __future__ import annotations

from datetime import datetime, timezone
import gzip
import json
import logging
import os
from pathlib import Path
import shutil
from typing import Any, Mapping

from pipeline.recording.status import default_recorder_status_path
from pipeline.recording.timing import read_boot_id


logger = logging.getLogger(__name__)

CONTINUITY_SCHEMA_VERSION = 1
DEFAULT_CONTINUITY_MAX_BYTES = 1024 * 1024  # 1 MiB active file
DEFAULT_CONTINUITY_BACKUPS = 4              # 4 gzipped backups (~months of events)
MIN_LOGGED_GAP_SECONDS = 0.25


def default_continuity_log_path(status_path: Path | None = None) -> Path:
    base = (status_path or default_recorder_status_path()).parent
    return base / "continuity.jsonl"


def _utc_iso(ts: datetime | None = None) -> str:
    current = datetime.now(timezone.utc) if ts is None else ts.astimezone(timezone.utc)
    return current.isoformat(timespec="milliseconds")


def _parse_iso(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)


def _rotate_gzip(path: Path, *, max_bytes: int, backup_count: int) -> None:
    try:
        if not path.is_file() or path.stat().st_size < max_bytes:
            return
    except OSError:
        return
    if backup_count <= 0:
        path.unlink(missing_ok=True)
        return
    for index in range(backup_count, 1, -1):
        src = path.with_name(f"{path.name}.{index - 1}.gz")
        dst = path.with_name(f"{path.name}.{index}.gz")
        if src.is_file():
            os.replace(src, dst)
    gz_target = path.with_name(f"{path.name}.1.gz")
    gz_tmp = path.with_name(f".{path.name}.1.gz.{os.getpid()}.tmp")
    try:
        with path.open("rb") as src, gzip.open(gz_tmp, "wb", compresslevel=6) as dst:
            shutil.copyfileobj(src, dst, length=128 * 1024)
        os.replace(gz_tmp, gz_target)
        path.unlink(missing_ok=True)
    except OSError:
        gz_tmp.unlink(missing_ok=True)


class RecordingContinuityLedger:
    """Track why any gap or outage occurred across reboots, restarts, and runtime."""

    def __init__(
        self,
        *,
        log_path: Path | None = None,
        state_path: Path | None = None,
        max_bytes: int = DEFAULT_CONTINUITY_MAX_BYTES,
        backup_count: int = DEFAULT_CONTINUITY_BACKUPS,
        boot_id: str | None = None,
    ) -> None:
        self.log_path = Path(log_path) if log_path is not None else default_continuity_log_path()
        self.state_path = (
            Path(state_path)
            if state_path is not None
            else self.log_path.with_name("continuity_state.json")
        )
        self.max_bytes = max(4096, int(max_bytes))
        self.backup_count = max(0, int(backup_count))
        self.boot_id = read_boot_id() if boot_id is None else boot_id
        self._suspended_at: datetime | None = None
        self._suspended_reasons: tuple[str, ...] = ()
        self._camera_down_since: dict[str, tuple[datetime, str]] = {}
        self._camera_outage_in_session: bool = False
        self._last_heartbeat_write = 0.0

    def _append(self, record: dict[str, Any]) -> None:
        payload = {
            "schema_version": CONTINUITY_SCHEMA_VERSION,
            "recorded_at_utc": _utc_iso(),
            "boot_id": self.boot_id,
            **record,
        }
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            _rotate_gzip(self.log_path, max_bytes=self.max_bytes, backup_count=self.backup_count)
            line = json.dumps(payload, separators=(",", ":")) + "\n"
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
        except OSError as exc:
            logger.warning("continuity ledger write failed: %s", exc)

    def _save_state(
        self,
        *,
        clean_shutdown: bool,
        now: datetime | None = None,
        session_id: str | None = None,
        engine_run_id: str | None = None,
    ) -> None:
        try:
            _atomic_json(
                self.state_path,
                {
                    "boot_id": self.boot_id,
                    "clean_shutdown": bool(clean_shutdown),
                    "last_seen_utc": _utc_iso(now),
                    "last_session_id": session_id,
                    "engine_run_id": engine_run_id,
                },
            )
        except OSError as exc:
            logger.warning("continuity state write failed: %s", exc)

    def record_startup(self, *, now: datetime | None = None) -> dict[str, Any] | None:
        """Classify downtime since the previous recorder heartbeat and arm dirty state."""
        current = datetime.now(timezone.utc) if now is None else now.astimezone(timezone.utc)
        prev: dict[str, Any] | None = None
        if self.state_path.is_file():
            try:
                loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    prev = loaded
            except (OSError, ValueError, TypeError):
                prev = None

        event_record: dict[str, Any] | None = None
        if prev is None:
            event_record = {
                "event": "recorder_started",
                "cause": "initial_start",
                "severity": "info",
            }
        else:
            prev_boot = prev.get("boot_id")
            clean = bool(prev.get("clean_shutdown"))
            prev_ts = _parse_iso(prev.get("last_seen_utc"))
            gap_s = round(max(0.0, (current - prev_ts).total_seconds()), 3) if prev_ts else None
            boot_changed = bool(self.boot_id and prev_boot and self.boot_id != prev_boot)
            if boot_changed and not clean:
                cause, severity = "power_outage_or_hard_reboot", "expected_infra"
            elif boot_changed and clean:
                cause, severity = "clean_reboot", "expected_ops"
            elif clean:
                cause, severity = "intentional_recorder_restart", "expected_ops"
            else:
                cause, severity = "recorder_unexpected_exit", "bug"
            event_record = {
                "event": "recording_gap",
                "cause": cause,
                "severity": severity,
                "gap_start_utc": prev.get("last_seen_utc"),
                "gap_end_utc": _utc_iso(current),
                "duration_seconds": gap_s,
                "previous_boot_id": prev_boot,
                "previous_session_id": prev.get("last_session_id"),
            }
        self._append(event_record)
        self._save_state(clean_shutdown=False, now=current)
        return event_record

    def record_shutdown(
        self,
        *,
        now: datetime | None = None,
        session_id: str | None = None,
        engine_run_id: str | None = None,
    ) -> None:
        current = datetime.now(timezone.utc) if now is None else now.astimezone(timezone.utc)
        self._save_state(
            clean_shutdown=True,
            now=current,
            session_id=session_id,
            engine_run_id=engine_run_id,
        )
        self._append(
            {
                "event": "recorder_stopped",
                "cause": "intentional_shutdown",
                "severity": "info",
                "last_session_id": session_id,
            }
        )

    def heartbeat(
        self,
        *,
        monotonic_now: float,
        session_id: str | None,
        engine_run_id: str | None,
        interval_seconds: float = 15.0,
    ) -> None:
        """Persist a low-frequency liveness anchor so a power cut bounds gap start."""
        if monotonic_now - self._last_heartbeat_write < interval_seconds:
            return
        self._last_heartbeat_write = monotonic_now
        self._save_state(
            clean_shutdown=False,
            session_id=session_id,
            engine_run_id=engine_run_id,
        )

    def observe_cameras(
        self,
        status: Mapping[str, Any] | None,
        *,
        now: datetime | None = None,
    ) -> None:
        if not isinstance(status, Mapping) or str(status.get("state") or "").lower() != "running":
            # Engine shutdown/startup briefly reports scheduler_state=down; never attribute that to camera hardware.
            self._camera_down_since.clear()
            self._camera_outage_in_session = False
            return
        streams = status.get("streams")
        if not isinstance(streams, Mapping):
            return
        current = datetime.now(timezone.utc) if now is None else now.astimezone(timezone.utc)
        for slot_id in ("A", "B"):
            stream = streams.get(slot_id)
            if not isinstance(stream, Mapping):
                continue
            ch = stream.get("capture_health")
            ch = ch if isinstance(ch, Mapping) else {}
            conn = str(ch.get("camera_connection_state") or "connected").lower()
            sched = str(ch.get("scheduler_state") or "healthy").lower()
            unhealthy = conn not in {"connected", "running", "ok", ""} or sched in {"down", "stale", "error"}
            if unhealthy:
                if slot_id not in self._camera_down_since:
                    err = str(ch.get("camera_last_error") or f"{conn}/{sched}")
                    self._camera_down_since[slot_id] = (current, err)
                self._camera_outage_in_session = True
            elif slot_id in self._camera_down_since:
                started, err = self._camera_down_since.pop(slot_id)
                dur = round(max(0.0, (current - started).total_seconds()), 3)
                if dur >= MIN_LOGGED_GAP_SECONDS:
                    self._append(
                        {
                            "event": "camera_outage",
                            "cause": "camera_disconnect",
                            "severity": "hardware",
                            "camera": slot_id,
                            "gap_start_utc": _utc_iso(started),
                            "gap_end_utc": _utc_iso(current),
                            "duration_seconds": dur,
                            "error": err,
                        }
                    )
                    logger.warning(
                        "camera outage camera=%s duration=%ss error=%s",
                        slot_id,
                        dur,
                        err,
                    )

    def observe_health(
        self,
        *,
        allowed: bool,
        reasons: tuple[str, ...],
        now: datetime | None = None,
    ) -> None:
        current = datetime.now(timezone.utc) if now is None else now.astimezone(timezone.utc)
        if not allowed:
            if self._suspended_at is None:
                self._suspended_at = current
                self._suspended_reasons = tuple(reasons)
            else:
                merged = tuple(dict.fromkeys((*self._suspended_reasons, *reasons)))
                self._suspended_reasons = merged
        elif self._suspended_at is not None:
            started = self._suspended_at
            prior_reasons = self._suspended_reasons
            self._suspended_at = None
            self._suspended_reasons = ()
            dur = round(max(0.0, (current - started).total_seconds()), 3)
            if dur >= MIN_LOGGED_GAP_SECONDS:
                reason_set = set(prior_reasons)
                if reason_set & {"engine_not_running", "engine_status_unavailable"}:
                    cause, severity = "engine_unavailable_or_restart", "expected_ops"
                elif reason_set & {"storage_pressure", "storage_unavailable"}:
                    cause, severity = "storage_pressure", "warning"
                elif reason_set & {"temperature_high", "memory_critical"}:
                    cause, severity = "thermal_or_memory_suspend", "warning"
                elif "camera_ring_backpressure" in reason_set:
                    cause, severity = "camera_ring_backpressure", "warning"
                else:
                    cause, severity = "health_suspension", "warning"
                self._append(
                    {
                        "event": "recording_gap",
                        "cause": cause,
                        "severity": severity,
                        "gap_start_utc": _utc_iso(started),
                        "gap_end_utc": _utc_iso(current),
                        "duration_seconds": dur,
                        "reasons": list(prior_reasons),
                    }
                )

    def record_engine_restart(
        self,
        *,
        previous_run_id: str | None,
        new_run_id: str | None,
        closed_session_id: str | None,
    ) -> None:
        self._append(
            {
                "event": "engine_restart",
                "cause": "engine_run_changed",
                "severity": "expected_ops",
                "previous_run_id": previous_run_id,
                "new_run_id": new_run_id,
                "closed_session_id": closed_session_id,
            }
        )

    def record_session_issues(
        self,
        *,
        session_id: str,
        written_pairs: int,
        dropped_pairs: int,
        coverage_gaps: list[Mapping[str, Any]] | None,
        error: str | None = None,
    ) -> None:
        if dropped_pairs > 0 or error:
            self._append(
                {
                    "event": "writer_drop",
                    "cause": "writer_queue_overflow" if dropped_pairs > 0 else "writer_error",
                    "severity": "bug",
                    "session_id": session_id,
                    "written_pairs": int(written_pairs),
                    "dropped_pairs": int(dropped_pairs),
                    "error": error,
                }
            )
        if coverage_gaps:
            total_s = round(sum(float(g.get("duration_seconds") or 0.0) for g in coverage_gaps), 3)
            max_s = round(max((float(g.get("duration_seconds") or 0.0) for g in coverage_gaps), default=0.0), 3)
            if total_s >= MIN_LOGGED_GAP_SECONDS:
                if self._camera_down_since or self._camera_outage_in_session:
                    cause, severity = "camera_disconnect", "hardware"
                elif dropped_pairs > 0:
                    cause, severity = "writer_drop", "bug"
                else:
                    cause, severity = "engine_or_source_stall", "bug"
                self._append(
                    {
                        "event": "intra_session_gap",
                        "cause": cause,
                        "severity": severity,
                        "session_id": session_id,
                        "gap_count": len(coverage_gaps),
                        "total_gap_seconds": total_s,
                        "max_gap_seconds": max_s,
                        "dropped_pairs": int(dropped_pairs),
                    }
                )
                logger.warning(
                    "intra-session recording gap session=%s cause=%s duration=%ss gaps=%d",
                    session_id,
                    cause,
                    total_s,
                    len(coverage_gaps),
                )
        self._camera_outage_in_session = bool(self._camera_down_since)
