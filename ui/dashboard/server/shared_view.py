from __future__ import annotations

import asyncio
from collections import OrderedDict
import hashlib
import math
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


def shared_status(raw: Mapping[str, Any]) -> dict[str, Any]:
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

    return {
        "state": str(raw.get("state") or "unknown"),
        "streams": projected_streams,
        "health": {
            # Shared viewers receive the common presentation overlays, never
            # operator diagnostics/debug overlays.
            "preview_overlays": {
                "boxes": True,
                "pose": False,
                "labels": True,
                "diagnostics": False,
            }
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
        },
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
