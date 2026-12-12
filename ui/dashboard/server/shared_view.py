from __future__ import annotations

import asyncio
from collections import OrderedDict
import hashlib
import math
import time
from typing import Any, Awaitable, Callable, Hashable, Mapping, TypeVar


_T = TypeVar("_T")


class AsyncTtlLru:
    """Small cache that also coalesces concurrent loads for one key."""

    def __init__(self, max_entries: int) -> None:
        self.max_entries = max(1, int(max_entries))
        self._values: OrderedDict[Hashable, tuple[float, Any]] = OrderedDict()
        self._inflight: dict[Hashable, asyncio.Task[Any]] = {}
        self._lock = asyncio.Lock()

    async def get(
        self,
        key: Hashable,
        *,
        ttl_seconds: float,
        loader: Callable[[], Awaitable[_T]],
    ) -> _T:
        loop = asyncio.get_running_loop()
        now = loop.time()
        async with self._lock:
            cached = self._values.get(key)
            if cached is not None and cached[0] > now:
                self._values.move_to_end(key)
                return cached[1]
            if cached is not None:
                self._values.pop(key, None)
            task = self._inflight.get(key)
            if task is None:
                task = asyncio.create_task(
                    self._load_and_store(key, ttl_seconds=max(0.0, ttl_seconds), loader=loader)
                )
                self._inflight[key] = task
        return await asyncio.shield(task)

    async def _load_and_store(
        self,
        key: Hashable,
        *,
        ttl_seconds: float,
        loader: Callable[[], Awaitable[_T]],
    ) -> _T:
        try:
            value = await loader()
        except BaseException:
            async with self._lock:
                self._inflight.pop(key, None)
            raise
        async with self._lock:
            self._inflight.pop(key, None)
            self._values[key] = (asyncio.get_running_loop().time() + ttl_seconds, value)
            self._values.move_to_end(key)
            while len(self._values) > self.max_entries:
                self._values.popitem(last=False)
        return value


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _finite(value: Any) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


_HEALTH_STAGE_NAMES = (
    "batch_cycle_ms", "batch_total_ms", "yolo_ms", "yolo_preprocess_ms",
    "yolo_inference_ms", "yolo_postprocess_ms", "tracking_ms",
    "recognition_ms", "deferred_adaface_ms", "pose_decode_ms",
    "anti_spoof_ms", "enrollment_ms", "passage_ms",
)
_HEALTH_FIELDS = (
    "target_pair_fps", "uptime_seconds", "cpu_temp_c", "gpu_temp_c",
    "board_power_w", "memory_used_bytes", "memory_total_bytes",
    "memory_available_bytes", "oc3_count",
)
_HEALTH_METRIC_FIELDS = ("current_2s", "p50_30s", "p95_30s", "count_2s")
_SERVICE_NAMES = ("engine", "terminal", "recorder", "media", "remote", "shared", "telemetry")


def _shared_presence(raw: Mapping[str, Any], inside: Mapping[str, Any]) -> dict[str, Any]:
    """Only the engine's current count and minute of last indoor activity."""
    presence = _mapping(raw.get("presence"))
    total = presence.get("total")
    published = raw.get("published_at_monotonic_ns")
    captured = inside.get("captured_at_ns")
    last = inside.get("last_person_detected_at_ns")
    now = time.monotonic_ns()
    # The status document can be fresh while the inside camera is stalled.
    timed = (
        _mapping(inside.get("camera")).get("role") == "inside_cam"
        and type(published) is int and type(captured) is int
        and 0 < captured <= published <= now
    )
    stale = timed and now - captured > 3_000_000_000
    signal = _mapping(inside.get("detector_signal"))
    fps = _finite(_mapping(inside.get("processed")).get("current_2s"))
    available = (
        raw.get("state") == "running" and timed and not stale
        and fps is not None and fps > 0
        and not (signal.get("enabled") is True and signal.get("usable") is False)
        and presence.get("source") == "inside_tracks"
        and presence.get("available") is True
        and type(total) is int and 0 <= total < 2**53
    )
    # Convert on the Jetson; neither its monotonic clock nor individual tracks
    # belong in the viewer. A previous detection is not a current headcount.
    detected_at = None
    if timed and type(last) is int and 0 < last <= captured:
        detected_at = (time.time_ns() - (now - last)) // 60_000_000_000 * 60
    return {
        "available": available,
        "total": total if available else None,
        "stale": stale,
        "last_detected_at": detected_at,
    }


def shared_status(
    raw: Mapping[str, Any], *, resources: Mapping[str, Any] | None = None,
    recorder: Mapping[str, Any] | None = None,
    transport: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    streams = _mapping(raw.get("streams"))
    projected_streams: dict[str, Any] = {}
    for slot in ("A", "B"):
        stream = _mapping(streams.get(slot))
        camera = _mapping(stream.get("camera"))
        signal = _mapping(stream.get("detector_signal"))
        exposure = _mapping(stream.get("exposure"))
        processed = _mapping(stream.get("processed"))
        projected_streams[slot] = {
            "camera": {
                "role": str(camera.get("role") or ("Inside" if slot == "A" else "Outside")),
            },
            "detector_signal": {
                "enabled": signal.get("enabled") is True,
                "usable": signal.get("usable") is not False,
            },
            "exposure": {
                "adaptive_exposure_firmware_low_light_active": (
                    exposure.get("adaptive_exposure_firmware_low_light_active") is True
                ),
            },
            "processed": {
                "current_2s": _finite(processed.get("current_2s")),
            },
        }

    enrollment = _mapping(raw.get("enrollment"))
    identity_states = []
    for value in enrollment.get("identity_states") or []:
        state = _mapping(value)
        label = str(state.get("label") or "").strip()
        if not label:
            continue
        roles = state.get("roles")
        if not isinstance(roles, list):
            roles = [state.get("role")] if state.get("role") else []
        identity_states.append(
            {
                "label": label,
                "roles": [str(role) for role in roles if str(role).strip()],
                "enabled": state.get("enabled") is not False,
            }
        )

    health = _mapping(raw.get("health"))
    stages = _mapping(health.get("global_stages"))
    host = _mapping(resources)
    cpu = _mapping(host.get("cpu"))
    gpu = _mapping(host.get("gpu"))
    units = _mapping(host.get("services"))
    saved = _mapping(recorder)
    retention = _mapping(saved.get("retention"))
    media = _mapping(transport)
    media_fps = _mapping(media.get("output_fps"))
    presence = _shared_presence(raw, _mapping(streams.get("A")))
    if presence["stale"]:
        projected_streams["A"]["processed"]["current_2s"] = None

    return {
        "state": str(raw.get("state") or "unknown"),
        "streams": projected_streams,
        "presence": presence,
        "health": {
            **{name: _finite(health.get(name)) for name in _HEALTH_FIELDS},
            "global_stages": {
                name: {
                    field: _finite(_mapping(stages.get(name)).get(field))
                    for field in _HEALTH_METRIC_FIELDS
                    if field in _mapping(stages.get(name))
                }
                for name in _HEALTH_STAGE_NAMES
                if name in stages
            },
            # Shared viewers receive the common presentation overlays, never
            # operator diagnostics/debug overlays.
            "preview_overlays": {
                "boxes": True,
                "pose": False,
                "labels": True,
                "diagnostics": False,
            }
        },
        "host_resources": {
            "cpu": {
                "overall_percent": _finite(cpu.get("overall_percent")),
                "cores": [{} for _ in range(min(32, len(cpu.get("cores")) if isinstance(cpu.get("cores"), list) else 0))],
            },
            "gpu": {
                "util_percent": _finite(gpu.get("util_percent")),
                "clock_mhz": _finite(gpu.get("clock_mhz")),
            },
            "services": {
                name: {
                    "active": _mapping(units.get(name)).get("active")
                    if isinstance(_mapping(units.get(name)).get("active"), bool) else None,
                    "cpu_percent": _finite(_mapping(units.get(name)).get("cpu_percent")),
                    "memory_mib": _finite(_mapping(units.get(name)).get("memory_mib")),
                }
                for name in _SERVICE_NAMES
            },
        },
        "recorder": {
            "mode": saved.get("mode") if saved.get("mode") in ("background", "event", "idle") else "unknown",
            "effective_fps": _finite(saved.get("effective_fps")),
            "writer_drops": _finite(saved.get("writer_drops")),
            "health_allowed": saved.get("health_allowed") is not False,
            # Errors may contain private paths; do not forward their text.
            "last_error": "Recording error" if saved.get("last_error") else None,
            "retention": {
                "disk_free_bytes": _finite(retention.get("disk_free_bytes")),
                "reserve_bytes": _finite(retention.get("reserve_bytes")),
                "storage_pressure": retention.get("storage_pressure") is True,
            },
        },
        "remote_transport": {
            "active": media.get("active") is True,
            "codec": "h264",
            "video_bitrate_kbps": _finite(media.get("video_bitrate_kbps")),
            "output_fps": {
                slot: {"current_2s": _finite(_mapping(media_fps.get(slot)).get("current_2s"))}
                for slot in ("A", "B")
            },
        },
        "enrollment": {"identity_states": identity_states},
    }


def _safe_event_id(value: Any, *, fallback: str) -> str:
    source = str(value or fallback).encode("utf-8", errors="replace")
    return "view-" + hashlib.sha256(source).hexdigest()[:16]


def shared_attendance(payload: Mapping[str, Any]) -> dict[str, Any]:
    events: list[dict[str, Any]] = []
    for index, raw in enumerate(payload.get("events") or []):
        event = _mapping(raw)
        label = str(event.get("identity_label") or "").strip()
        if not label or label.casefold().startswith("unknown"):
            continue
        occurred_at = _finite(event.get("occurred_at"))
        if occurred_at is None:
            continue
        kind = str(event.get("kind") or "").strip()
        events.append(
            {
                "event_id": _safe_event_id(
                    event.get("event_id"),
                    fallback=f"{label}:{kind}:{occurred_at}:{index}",
                ),
                "occurred_at": occurred_at,
                "kind": kind,
                "subject_id": f"known:{label}",
                "identity_label": label,
                "camera_role": str(event.get("camera_role") or "") or None,
                "confidence": _finite(event.get("confidence")),
                "certainty": str(event.get("certainty") or "") or None,
                "detail": str(event.get("detail") or "") or None,
                "recording_session_id": (
                    str(event.get("recording_session_id") or "") or None
                ),
                "recording_at_seconds": _finite(event.get("recording_at_seconds")),
                "recording_timing_quality": (
                    str(event.get("recording_timing_quality") or "") or None
                ),
            }
        )

    review_events = []
    for index, raw in enumerate(payload.get("review_events") or []):
        event = _mapping(raw)
        occurred_at = _finite(event.get("occurred_at"))
        if occurred_at is None:
            continue
        review_events.append(
            {
                "event_id": _safe_event_id(
                    event.get("event_id"),
                    fallback=f"review:{occurred_at}:{index}",
                ),
                "occurred_at": occurred_at,
                "direction": str(event.get("direction") or ""),
                "status": str(event.get("status") or ""),
                "confidence": _finite(event.get("confidence")),
                "reason": str(event.get("reason") or "") or None,
                "session_id": str(event.get("session_id") or ""),
                "at_seconds": _finite(event.get("at_seconds")),
            }
        )

    movement = _mapping(payload.get("movement_summary"))
    journal_available = bool(payload.get("journal_available", payload.get("available")))
    journal_complete = bool(payload.get("journal_complete", payload.get("complete", True)))
    recording_available = bool(payload.get("recording_available", False))
    return {
        "available": bool(payload.get("available")),
        "date": str(payload.get("date") or ""),
        "journal_available": journal_available,
        "journal_complete": journal_complete,
        "recording_available": recording_available,
        "events": events,
        "movement_summary": {
            "entries": int(_finite(movement.get("entries")) or 0),
            "exits": int(_finite(movement.get("exits")) or 0),
            "needs_review": int(_finite(movement.get("needs_review")) or 0),
        } if movement else {},
        "review_events": review_events,
        **({"error": str(payload.get("error"))} if payload.get("error") else {}),
    }


def shared_recordings(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only the fields consumed by the common recording viewer."""
    keep = {
        "session_id",
        "started_at",
        "duration_seconds",
        "target_fps",
        "coverage_intervals",
        "retention_class",
        "event_group_id",
        "ended_reason",
        "health_reasons",
        "passage_events",
        "videos",
        "playable",
    }
    recordings = []
    for raw in payload.get("recordings") or []:
        item = _mapping(raw)
        projected = {key: item.get(key) for key in keep if key in item}
        passages = []
        for index, raw_event in enumerate(projected.get("passage_events") or []):
            event = _mapping(raw_event)
            passages.append(
                {
                    "event_id": _safe_event_id(
                        event.get("event_id"),
                        fallback=f"{projected.get('session_id')}:{index}",
                    ),
                    "direction": str(event.get("direction") or ""),
                    "status": str(event.get("status") or ""),
                    "identity_label": (
                        str(event.get("identity_label") or "") or None
                    ),
                    "confidence": _finite(event.get("confidence")),
                    "reason": str(event.get("reason") or ""),
                    "source_camera": str(event.get("source_camera") or "") or None,
                    "source_role": str(event.get("source_role") or "") or None,
                    "arrival_camera": str(event.get("arrival_camera") or "") or None,
                    "arrival_role": str(event.get("arrival_role") or "") or None,
                    "sample_index": event.get("sample_index"),
                    "at_seconds": _finite(event.get("at_seconds")),
                }
            )
        projected["passage_events"] = passages
        recordings.append(projected)
    return {
        "available": bool(payload.get("available")),
        "date": str(payload.get("date") or ""),
        "revision": str(payload.get("revision") or "") or None,
        "unchanged": bool(payload.get("unchanged")),
        "recordings": recordings,
        "next_before": (
            str(payload.get("next_before"))
            if payload.get("next_before") not in (None, "")
            else None
        ),
        **({"error": str(payload.get("error"))} if payload.get("error") else {}),
    }
