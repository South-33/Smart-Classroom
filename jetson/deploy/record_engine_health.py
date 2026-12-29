from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any

from pipeline.runtime.ipc_paths import default_ipc_dir


TELEMETRY_SCHEMA_VERSION = 1
STATUS_SCHEMA_VERSION = 1
DEFAULT_INTERVAL_SECONDS = 10.0
DEFAULT_STALE_AFTER_SECONDS = 3.0
DEFAULT_MAX_BYTES = 8 * 1024 * 1024
DEFAULT_BACKUP_COUNT = 8


def default_status_path() -> Path:
    return default_ipc_dir() / "status.json"


def default_output_path() -> Path:
    return Path.home() / ".local" / "state" / "smartcampus" / "telemetry" / "engine-health.jsonl"


def read_status_document(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, "missing"
    except OSError:
        return None, "read_error"
    except (ValueError, TypeError):
        return None, "invalid_json"
    if not isinstance(payload, dict):
        return None, "invalid_document"
    if payload.get("schema_version") != STATUS_SCHEMA_VERSION:
        return None, "unsupported_schema"
    return payload, None


def _metric_value(payload: Any, key: str) -> Any:
    return payload.get(key) if isinstance(payload, dict) else None


def _stream_record(stream: Any) -> dict[str, Any]:
    stream = stream if isinstance(stream, dict) else {}
    capture_health = stream.get("capture_health")
    capture_health = capture_health if isinstance(capture_health, dict) else {}
    capture = capture_health.get("capture")
    capture = capture if isinstance(capture, dict) else {}
    freshness = capture_health.get("capture_freshness")
    freshness = freshness if isinstance(freshness, dict) else {}
    processed = stream.get("processed")
    processed = processed if isinstance(processed, dict) else {}
    detector_signal = stream.get("detector_signal")
    detector_signal = detector_signal if isinstance(detector_signal, dict) else {}
    exposure = stream.get("exposure")
    exposure = exposure if isinstance(exposure, dict) else {}
    return {
        "source_frame_index": stream.get("frame_index"),
        "processed_fps_2s": processed.get("current_2s"),
        "processed_fps_30s": processed.get("current_30s"),
        "capture_fps_2s": capture.get("current_2s"),
        "capture_fps_30s": capture.get("current_30s"),
        "delivered_fps": freshness.get("current_delivered_fps"),
        "unique_fps": freshness.get("current_unique_fps"),
        "repeat_ratio": freshness.get("repeat_ratio"),
        "max_repeat_run": freshness.get("max_repeat_run"),
        "latest_frame_age_ms": capture_health.get("latest_frame_age_ms"),
        "reader_restarts": capture_health.get("reader_restarts"),
        "camera_reconnects": capture_health.get("camera_reconnects"),
        "ring_no_free_slots": capture_health.get("ring_no_free_slots"),
        "scheduler_state": capture_health.get("scheduler_state"),
        # These are scene-acquisition scalars, not semantic detector output.
        # Keeping them in the long-lived health log lets validation measure
        # how often a camera is physically capable of supporting a passage
        # decision without persisting people, tracks, identities, or events.
        "detector_signal_enabled": detector_signal.get("enabled"),
        "detector_signal_usable": detector_signal.get("usable"),
        "detector_signal_luma": detector_signal.get("luma"),
        "detector_signal_contrast": detector_signal.get("contrast"),
        # Preserve the controller evidence needed to diagnose dawn/dusk after
        # the live snapshot has moved on. Never persist ROIs or image content.
        "exposure": {
            key: exposure.get(f"adaptive_exposure_{key}")
            for key in (
                "enabled", "control_name", "source", "decision", "error",
                "raw_measured_luma", "measured_luma", "target_luma",
                "exposure", "requested_exposure", "min_exposure", "max_exposure",
                "shutter_exposure", "max_shutter_exposure",
                "scene_clipped_fraction", "firmware_low_light_active",
                "firmware_exposure", "firmware_shutter_exposure",
                "write_in_flight", "stale_frames", "measurement_samples", "updates",
            )
        },
    }


def build_health_record(
    status: dict[str, Any] | None,
    *,
    source_error: str | None = None,
    stale_after_seconds: float = DEFAULT_STALE_AFTER_SECONDS,
    wall_time: datetime | None = None,
    monotonic_ns: int | None = None,
    collector_pid: int | None = None,
) -> dict[str, Any]:
    if stale_after_seconds <= 0:
        raise ValueError("stale_after_seconds must be positive")
    recorded_at = wall_time or datetime.now(timezone.utc)
    current_monotonic_ns = time.monotonic_ns() if monotonic_ns is None else monotonic_ns
    record: dict[str, Any] = {
        "schema_version": TELEMETRY_SCHEMA_VERSION,
        "record_type": "engine_health",
        "recorded_at_utc": recorded_at.astimezone(timezone.utc).isoformat(timespec="milliseconds"),
        "collector_pid": os.getpid() if collector_pid is None else collector_pid,
    }
    if status is None:
        record["status"] = {
            "availability": "unavailable",
            "source_error": source_error or "unknown",
            "age_seconds": None,
        }
        return record

    published_at_ns = status.get("published_at_monotonic_ns")
    age_seconds = None
    if isinstance(published_at_ns, int) and published_at_ns > 0:
        age_seconds = max(0.0, (current_monotonic_ns - published_at_ns) / 1_000_000_000.0)
    availability = (
        "fresh"
        if age_seconds is not None and age_seconds <= stale_after_seconds
        else "stale"
    )
    health = status.get("health")
    health = health if isinstance(health, dict) else {}
    stages = health.get("global_stages")
    stages = stages if isinstance(stages, dict) else {}
    yolo = stages.get("yolo_ms")
    yolo = yolo if isinstance(yolo, dict) else {}
    batch_total = stages.get("batch_total_ms")
    batch_total = batch_total if isinstance(batch_total, dict) else {}
    batch_cycle = stages.get("batch_cycle_ms")
    batch_cycle = batch_cycle if isinstance(batch_cycle, dict) else {}
    batch_wait = stages.get("batch_wait_ms")
    batch_wait = batch_wait if isinstance(batch_wait, dict) else {}
    passage_state = status.get("passage")
    passage_state = passage_state if isinstance(passage_state, dict) else {}
    passage_worker = passage_state.get("worker")
    passage_worker = passage_worker if isinstance(passage_worker, dict) else {}
    anti_spoof = health.get("anti_spoof")
    anti_spoof = anti_spoof if isinstance(anti_spoof, dict) else {}
    face_gallery = health.get("face_gallery")
    face_gallery = face_gallery if isinstance(face_gallery, dict) else {}
    streams = status.get("streams")
    streams = streams if isinstance(streams, dict) else {}
    safe_streams = {
        slot_id: _stream_record(streams.get(slot_id))
        for slot_id in ("A", "B")
        if slot_id in streams
    }
    processed_fps_values = [
        value
        for value in (
            _metric_value((streams.get(slot_id) or {}).get("processed"), "current_2s")
            if isinstance(streams.get(slot_id), dict)
            else None
            for slot_id in ("A", "B")
        )
        if isinstance(value, (int, float))
    ]
    combined_processed_fps_2s = (
        None
        if not processed_fps_values
        else round(sum(processed_fps_values), 3)
    )
    record.update(
        {
            "status": {
                "availability": availability,
                "source_error": source_error,
                "age_seconds": None if age_seconds is None else round(age_seconds, 3),
            },
            "engine": {
                "state": status.get("state"),
                "pid": status.get("pid"),
                "run_id": status.get("engine_run_id"),
                "config_sha256": health.get("effective_config_sha256"),
                "published_at_monotonic_ns": published_at_ns,
                "uptime_seconds": health.get("uptime_seconds"),
                "error_present": bool(status.get("error")),
            },
            "pipeline": {
                "combined_processed_fps_2s": combined_processed_fps_2s,
                "batching_ratio": health.get("batching_ratio"),
                "batch_rate_2s": _metric_value(health.get("batch_rate"), "current_2s"),
                "detector_p50_ms_30s": yolo.get("p50_30s"),
                "detector_p95_ms_30s": yolo.get("p95_30s"),
                "batch_total_p50_ms_30s": batch_total.get("p50_30s"),
                "batch_total_p95_ms_30s": batch_total.get("p95_30s"),
                "batch_cycle_max_ms_30s": batch_cycle.get("max_30s"),
                "batch_wait_p50_ms_30s": batch_wait.get("p50_30s"),
                "passage_enabled": passage_state.get("enabled"),
                # Rare multi-second stalls can be invisible at p95. Keep
                # each process high-water mark, even on a quiet sample.
                "publication_max_ms": {
                    label: _metric_value(stages.get(name), "lifetime_max")
                    for label, name in (
                        ("status", "status_ms"),
                        ("attendance", "attendance_flush_ms"),
                        ("gallery", "gallery_flush_ms"),
                    )
                },
                "publication_max_ms_30s": {
                    label: _metric_value(stages.get(name), "max_30s")
                    for label, name in (
                        ("status", "status_ms"),
                        ("attendance", "attendance_flush_ms"),
                        ("gallery", "gallery_flush_ms"),
                    )
                },
                "stages_ms": {
                    label: {
                        key: _metric_value(stages.get(name), key)
                        for key in ("current_2s", "p50_30s", "p95_30s")
                    }
                    for label, name in (
                        ("pose", "pose_decode_ms"),
                        ("tracking", "tracking_ms"),
                        ("face_preparation", "recognition_ms"),
                        ("face_inference", "deferred_adaface_ms"),
                        ("face_matching", "deferred_matching_ms"),
                        ("anti_spoof", "anti_spoof_ms"),
                        ("passage_submission", "passage_ms"),
                    )
                },
                "face_queue": {
                    **{
                        key: anti_spoof.get(key)
                        for key in ("pending", "approved_for_id")
                    },
                    "pad_status_counts": {
                        status: count
                        for status in ("live", "ambiguous", "spoof")
                        if isinstance(
                            count := _metric_value(anti_spoof.get("status_counts"), status),
                            int,
                        )
                    },
                },
                "face_gallery": {
                    "lifecycle_refresh_at": _metric_value(face_gallery.get("lifecycle"), "last_refresh_at"),
                    "lifecycle_refresh_ms": _metric_value(face_gallery.get("lifecycle"), "last_refresh_ms"),
                    **{
                        key: face_gallery.get(key)
                        for key in (
                            "enabled", "pending", "persisted", "encounters", "captured",
                            "skipped_pad", "skipped_quality", "skipped_ambiguous", "skipped_rate",
                            "skipped_encounter_full", "skipped_capacity", "dropped_pending",
                            "replaced", "skipped_inconsistent", "skipped_no_improvement", "skipped_complete",
                        )
                    },
                    "quality_rejections": {
                        slot: {
                            reason: count
                            for reason in (
                                "Quality not measured", "Low light", "Too bright", "Low sharpness",
                                "Small native face", "Uncertain landmarks", "Clipped lighting",
                                "Frame edge", "Old crop contract",
                            )
                            if isinstance(count := _metric_value(
                                _metric_value(face_gallery.get("quality_rejections"), slot), reason,
                            ), int)
                        }
                        for slot in ("A", "B")
                    },
                },
                "passage_worker": {
                    **{
                        key: passage_worker.get(key)
                        for key in ("state", "queue_depth", "dropped_batches", "last_completed_age_seconds")
                    },
                    "fusion_counts": {
                        key: count
                        for key in (
                            "dual_corroborated",
                            "dual_track_solo",
                            "dual_scene_solo",
                            "dual_scene_corroborated",
                            "tri_scene_flow_corroborated",
                            "tri_flow_scene_joint",
                            "tp_dropped",
                            "sc_dropped",
                            "df_dropped",
                        )
                        if isinstance(
                            count := _metric_value(passage_state.get("fusion_counts"), key),
                            int,
                        )
                    },
                    **{
                        name: {
                            key: _metric_value(passage_worker.get(name), key)
                            for key in ("current_2s", "p50_30s", "p95_30s")
                        }
                        for name in ("compute_ms", "lag_ms")
                    },
                },
            },
            "resources": {
                "memory_available_bytes": health.get("memory_available_bytes"),
                "memory_pressure": health.get("memory_pressure"),
                "process_rss_bytes": health.get("process_rss_bytes"),
                "process_rss_anon_bytes": health.get("process_rss_anon_bytes"),
                "process_vm_swap_bytes": health.get("process_vm_swap_bytes"),
                "swap_used_bytes": health.get("swap_used_bytes"),
                "pytorch_cuda_allocated_bytes": health.get("pytorch_cuda_allocated_bytes"),
                "pytorch_cuda_reserved_bytes": health.get("pytorch_cuda_reserved_bytes"),
                "cpu_temp_c": health.get("cpu_temp_c"),
                "gpu_temp_c": health.get("gpu_temp_c"),
                "board_power_w": health.get("board_power_w"),
                "gpu_clock_hz": health.get("gpu_clock_hz"),
                "emc_clock_hz": health.get("emc_clock_hz"),
                "oc3_count": health.get("oc3_count"),
                "performance_profile_active": health.get("performance_profile_active"),
                "performance_oc3_fallback_mhz": health.get("performance_oc3_fallback_mhz"),
                "system_uptime_seconds": health.get("system_uptime_seconds"),
            },
            "streams": safe_streams,
        }
    )
    return record


class RotatingJsonlWriter:
    def __init__(self, path: Path, *, max_bytes: int, backup_count: int) -> None:
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        if backup_count < 0:
            raise ValueError("backup_count cannot be negative")
        self.path = Path(path)
        self.max_bytes = int(max_bytes)
        self.backup_count = int(backup_count)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict[str, Any]) -> None:
        line = (
            json.dumps(record, separators=(",", ":"), sort_keys=True, allow_nan=False)
            + "\n"
        ).encode("utf-8")
        if len(line) > self.max_bytes:
            raise ValueError("one telemetry record exceeds max_bytes")
        current_size = self.path.stat().st_size if self.path.exists() else 0
        if current_size > 0 and current_size + len(line) > self.max_bytes:
            self._rotate()
        descriptor = os.open(
            self.path,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            0o600,
        )
        with os.fdopen(descriptor, "ab", closefd=True) as handle:
            handle.write(line)

    def _rotate(self) -> None:
        # Clean up any legacy uncompressed backups (.1 .. .N) left from older builds.
        for index in range(1, self.backup_count + 1):
            legacy = self.path.with_name(f"{self.path.name}.{index}")
            if legacy.exists():
                legacy.unlink(missing_ok=True)
        if self.backup_count == 0:
            self.path.unlink(missing_ok=True)
            return
        for index in range(self.backup_count, 1, -1):
            source = self.path.with_name(f"{self.path.name}.{index - 1}.gz")
            destination = self.path.with_name(f"{self.path.name}.{index}.gz")
            if source.exists():
                os.replace(source, destination)
        if self.path.exists():
            target = self.path.with_name(f"{self.path.name}.1.gz")
            tmp_target = self.path.with_name(f"{self.path.name}.1.gz.tmp")
            try:
                with self.path.open("rb") as src:
                    descriptor = os.open(
                        tmp_target,
                        os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                        0o600,
                    )
                    with os.fdopen(descriptor, "wb", closefd=True) as raw_dst:
                        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_dst, mtime=0) as gz_dst:
                            while chunk := src.read(65536):
                                gz_dst.write(chunk)
                os.replace(tmp_target, target)
                self.path.unlink(missing_ok=True)
            finally:
                tmp_target.unlink(missing_ok=True)


def collect_forever(
    *,
    status_path: Path,
    output_path: Path,
    interval_seconds: float,
    stale_after_seconds: float,
    max_bytes: int,
    backup_count: int,
    once: bool = False,
    stop_event: threading.Event | None = None,
) -> None:
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")
    writer = RotatingJsonlWriter(
        output_path,
        max_bytes=max_bytes,
        backup_count=backup_count,
    )
    stopping = stop_event or threading.Event()
    last_write_error_at = 0.0
    write_error_active = False
    while not stopping.is_set():
        status, source_error = read_status_document(status_path)
        record = build_health_record(
            status,
            source_error=source_error,
            stale_after_seconds=stale_after_seconds,
        )
        try:
            writer.write(record)
            if write_error_active:
                print("SmartCampus telemetry writes recovered", file=sys.stderr, flush=True)
            write_error_active = False
        except (OSError, ValueError) as exc:
            now = time.monotonic()
            if not write_error_active or now - last_write_error_at >= 300.0:
                print(
                    f"SmartCampus telemetry write failed: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                last_write_error_at = now
            write_error_active = True
        if once:
            return
        stopping.wait(interval_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Persist a bounded, privacy-safe history of SmartCampus engine health"
    )
    parser.add_argument("--status-path", type=Path, default=default_status_path())
    parser.add_argument("--output", type=Path, default=default_output_path())
    parser.add_argument("--interval-seconds", type=float, default=DEFAULT_INTERVAL_SECONDS)
    parser.add_argument("--stale-after-seconds", type=float, default=DEFAULT_STALE_AFTER_SECONDS)
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    parser.add_argument("--backup-count", type=int, default=DEFAULT_BACKUP_COUNT)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    stop_event = threading.Event()

    def request_stop(_signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    collect_forever(
        status_path=args.status_path,
        output_path=args.output,
        interval_seconds=args.interval_seconds,
        stale_after_seconds=args.stale_after_seconds,
        max_bytes=args.max_bytes,
        backup_count=args.backup_count,
        once=args.once,
        stop_event=stop_event,
    )


if __name__ == "__main__":
    main()
