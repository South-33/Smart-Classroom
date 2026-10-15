from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping
import uuid


STATUS_VERSION = 2
CONTROL_VERSION = 1
MAX_CONTROL_MESSAGE_BYTES = 64 * 1024

CONTROL_ACTIONS = frozenset(
    {
        "camera.controls.get",
        "camera.controls.set",
        "camera.exposure.set_enabled",
        "camera.profile.save",
        "preview.overlay.set",
        "enrollment.retry",
        "face_gallery.promote",
        "identity.rename",
        "identity.delete",
        "identity.set_enabled",
        "identity.set_role",
        "identity.set_roles",
    }
)


def _required_text(payload: Mapping[str, Any], key: str) -> str:
    value = str(payload.get(key) or "").strip()
    if not value:
        raise ValueError(f"{key} is required")
    return value


@dataclass(frozen=True, slots=True)
class ControlRequest:
    request_id: str
    action: str
    params: dict[str, Any]

    @classmethod
    def create(cls, action: str, params: Mapping[str, Any] | None = None) -> "ControlRequest":
        return cls(
            request_id=uuid.uuid4().hex,
            action=action,
            params=dict(params or {}),
        ).validated()

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "ControlRequest":
        version = int(payload.get("version") or 0)
        if version != CONTROL_VERSION:
            raise ValueError(f"Unsupported control version: {version}")
        params = payload.get("params") or {}
        if not isinstance(params, Mapping):
            raise ValueError("params must be an object")
        return cls(
            request_id=_required_text(payload, "request_id"),
            action=_required_text(payload, "action"),
            params=dict(params),
        ).validated()

    def validated(self) -> "ControlRequest":
        if self.action not in CONTROL_ACTIONS:
            raise ValueError(f"Unsupported control action: {self.action}")
        if len(self.request_id) > 128:
            raise ValueError("request_id is too long")
        return self

    def payload(self) -> dict[str, Any]:
        return {
            "version": CONTROL_VERSION,
            "request_id": self.request_id,
            "action": self.action,
            "params": self.params,
        }


@dataclass(frozen=True, slots=True)
class ControlResponse:
    request_id: str
    ok: bool
    result: dict[str, Any] | None = None
    error: str | None = None

    @classmethod
    def success(cls, request_id: str, result: Mapping[str, Any] | None = None) -> "ControlResponse":
        return cls(request_id=request_id, ok=True, result=dict(result or {}))

    @classmethod
    def failure(cls, request_id: str, error: str) -> "ControlResponse":
        return cls(request_id=request_id, ok=False, error=str(error))

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "ControlResponse":
        version = int(payload.get("version") or 0)
        if version != CONTROL_VERSION:
            raise ValueError(f"Unsupported control version: {version}")
        request_id = _required_text(payload, "request_id")
        ok = bool(payload.get("ok"))
        result = payload.get("result")
        if result is not None and not isinstance(result, Mapping):
            raise ValueError("result must be an object")
        error = None if payload.get("error") is None else str(payload["error"])
        if ok and error:
            raise ValueError("Successful control response cannot contain an error")
        if not ok and not error:
            raise ValueError("Failed control response must contain an error")
        return cls(
            request_id=request_id,
            ok=ok,
            result=None if result is None else dict(result),
            error=error,
        )

    def payload(self) -> dict[str, Any]:
        return {
            "version": CONTROL_VERSION,
            "request_id": self.request_id,
            "ok": self.ok,
            "result": self.result,
            "error": self.error,
        }


def status_document(
    *,
    state: str,
    pid: int,
    started_at: float,
    streams: Mapping[str, Any],
    health: Mapping[str, Any],
    enrollment: Mapping[str, Any],
    presence: Mapping[str, Any] | None = None,
    passage: Mapping[str, Any] | None = None,
    engine_run_id: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    return {
        "version": STATUS_VERSION,
        "state": str(state),
        "pid": int(pid),
        "started_at": float(started_at),
        "streams": dict(streams),
        "health": dict(health),
        "enrollment": dict(enrollment),
        "presence": {} if presence is None else dict(presence),
        "passage": {} if passage is None else dict(passage),
        "engine_run_id": engine_run_id,
        "error": error,
    }
