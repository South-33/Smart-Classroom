"""Door access policy driven by fresh production status snapshots."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Protocol

from pipeline.recognition.identity import IDENTITY_ROLES


FRONTMOST_MARGIN = 1.10
POSE_CONFIDENCE = 0.45
DEFAULT_DOOR_GPIO_PIN = 7
logger = logging.getLogger(__name__)


class DoorActuator(Protocol):
    configured: bool

    def set_unlocked(self, unlocked: bool) -> None: ...


class LogicalDoorActuator:
    """Hold desired state until a GPIO actuator is installed."""

    configured = False

    def __init__(self) -> None:
        self.unlocked = False

    def set_unlocked(self, unlocked: bool) -> None:
        self.unlocked = bool(unlocked)

    def close(self) -> None:
        return None


class JetsonGpioDoorActuator:
    """Drive a relay-controlled door lock through a Jetson 40-pin BOARD GPIO."""

    configured = True

    def __init__(
        self,
        *,
        pin: int = DEFAULT_DOOR_GPIO_PIN,
        active_high: bool = True,
        gpio_module: Any | None = None,
    ) -> None:
        if gpio_module is None:
            import Jetson.GPIO as gpio_module  # type: ignore[import-not-found]
        self._gpio = gpio_module
        self.pin = int(pin)
        self.active_high = bool(active_high)
        self._closed = False
        self._gpio.setwarnings(False)
        self._gpio.setmode(self._gpio.BOARD)
        self._gpio.setup(self.pin, self._gpio.OUT, initial=self._level(False))

    def _level(self, unlocked: bool) -> int:
        return self._gpio.HIGH if bool(unlocked) == self.active_high else self._gpio.LOW

    def set_unlocked(self, unlocked: bool) -> None:
        if self._closed:
            raise RuntimeError("door GPIO actuator is closed")
        self._gpio.output(self.pin, self._level(unlocked))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._gpio.output(self.pin, self._level(False))
        finally:
            self._gpio.cleanup(self.pin)


def default_door_actuator() -> DoorActuator:
    raw_pin = os.environ.get("SMARTCAMPUS_DOOR_GPIO_PIN", str(DEFAULT_DOOR_GPIO_PIN)).strip().lower()
    if raw_pin in {"", "0", "none", "off", "false"}:
        return LogicalDoorActuator()
    if not Path("/dev/gpiochip0").exists():
        return LogicalDoorActuator()
    active_high_raw = os.environ.get("SMARTCAMPUS_DOOR_ACTIVE_HIGH", "1").strip().lower()
    active_high = active_high_raw not in {"0", "false", "no", "low"}
    try:
        return JetsonGpioDoorActuator(pin=int(raw_pin), active_high=active_high)
    except Exception as exc:
        logger.warning("Door GPIO unavailable on pin %s; falling back to logical actuator: %s", raw_pin, exc)
        return LogicalDoorActuator()


@dataclass(frozen=True, slots=True)
class DoorPolicy:
    enabled: bool = False
    allowed_roles: tuple[str, ...] = ()
    relock_seconds: int = 30


class DoorAccess:
    def __init__(
        self,
        actuator: DoorActuator,
        *,
        status_reader: Callable[[], dict[str, Any] | None],
        config_path: Path,
        poll_seconds: float = 0.5,
    ) -> None:
        self.actuator = actuator
        self.status_reader = status_reader
        self.config_path = config_path.expanduser()
        self.poll_seconds = max(0.2, float(poll_seconds))
        self.policy = self._load_policy()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="door-access", daemon=True)
        self._unlocked = False
        self._last_qualified_at: float | None = None
        self._reason = "disabled" if not self.policy.enabled else "locked"
        self._error = ""

    def start(self) -> None:
        if not self._thread.is_alive():
            self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread.ident is not None:
            self._thread.join(timeout=self.poll_seconds + 1.0)
        closer = getattr(self.actuator, "close", None)
        if callable(closer):
            try:
                closer()
            except Exception as exc:
                logger.warning("Failed to close door actuator: %s", exc)

    def snapshot(self, *, now: float | None = None) -> dict[str, Any]:
        current_time = time.monotonic() if now is None else float(now)
        with self._lock:
            remaining = 0
            if self._unlocked and self._last_qualified_at is not None:
                remaining = max(
                    0,
                    int(self.policy.relock_seconds - (current_time - self._last_qualified_at)),
                )
            return {
                "policy": {
                    **asdict(self.policy),
                    "allowed_roles": list(self.policy.allowed_roles),
                },
                "unlocked": self._unlocked,
                "hardware_configured": bool(self.actuator.configured),
                "relock_seconds_remaining": remaining,
                "reason": self._reason,
                "error": self._error,
            }

    def update_policy(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            policy = _validated_policy({**asdict(self.policy), **payload})
            self.policy = policy
            self._save_policy(policy)
            if not policy.enabled:
                self._last_qualified_at = None
                self._set_unlocked_locked(False, "disabled")
            elif not policy.allowed_roles:
                self._last_qualified_at = None
                self._set_unlocked_locked(True, "open for everyone")
        return self.snapshot()

    def set_manual_state(self, unlocked: bool | None, *, now: float | None = None) -> dict[str, Any]:
        current_time = time.monotonic() if now is None else float(now)
        with self._lock:
            if unlocked is None:
                if not self.policy.enabled:
                    self._last_qualified_at = None
                    self._set_unlocked_locked(False, "disabled")
            elif bool(unlocked):
                if self.policy.enabled and self.policy.allowed_roles:
                    self._last_qualified_at = current_time
                else:
                    self._last_qualified_at = None
                self._set_unlocked_locked(True, "manual unlock")
            else:
                self._last_qualified_at = None
                self._set_unlocked_locked(False, "manual lock")
        return self.snapshot(now=current_time)

    def tick(self, *, now: float | None = None) -> None:
        current_time = time.monotonic() if now is None else float(now)
        status = self.status_reader()
        with self._lock:
            if not self.policy.enabled:
                return

            if not self.policy.allowed_roles:
                self._last_qualified_at = None
                self._set_unlocked_locked(True, "open for everyone")
                return

            reason = _qualification_reason(status, self.policy.allowed_roles)
            if reason is not None:
                self._last_qualified_at = current_time
                self._set_unlocked_locked(True, reason)
                return

            if (
                self._unlocked
                and self._last_qualified_at is not None
                and current_time - self._last_qualified_at < self.policy.relock_seconds
            ):
                self._reason = "relock countdown"
                return

            self._last_qualified_at = None
            locked_reason = "camera unavailable" if status is None else "no authorized presence"
            self._set_unlocked_locked(False, locked_reason)

    def _set_unlocked_locked(self, unlocked: bool, reason: str) -> None:
        if self._unlocked != unlocked:
            try:
                self.actuator.set_unlocked(unlocked)
                self._unlocked = unlocked
                self._error = ""
            except Exception as exc:
                self._error = str(exc)
                self._reason = "actuator error"
                return
        self._reason = reason

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception as exc:
                with self._lock:
                    self._error = str(exc)
                    self._reason = "door check failed"
            self._stop.wait(self.poll_seconds)

    def _load_policy(self) -> DoorPolicy:
        try:
            return _validated_policy(json.loads(self.config_path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            return DoorPolicy()
        except Exception:
            return DoorPolicy()

    def _save_policy(self, policy: DoorPolicy) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.config_path.with_suffix(self.config_path.suffix + f".{os.getpid()}.tmp")
        payload = {**asdict(policy), "allowed_roles": list(policy.allowed_roles)}
        try:
            temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            temporary.replace(self.config_path)
        finally:
            temporary.unlink(missing_ok=True)


def _validated_policy(payload: dict[str, Any]) -> DoorPolicy:
    allowed = payload.get("allowed_roles", ())
    if not isinstance(allowed, (list, tuple)):
        raise ValueError("allowed_roles must be a list")
    roles = tuple(dict.fromkeys(str(role).strip().lower() for role in allowed))
    invalid = sorted(set(roles) - IDENTITY_ROLES)
    if invalid:
        raise ValueError(f"Unknown identity role: {', '.join(invalid)}")
    relock_seconds = int(payload.get("relock_seconds", 30))
    if not 1 <= relock_seconds <= 600:
        raise ValueError("relock_seconds must be between 1 and 600")
    return DoorPolicy(
        enabled=payload.get("enabled") is True,
        allowed_roles=roles,
        relock_seconds=relock_seconds,
    )


def _qualification_reason(
    status: dict[str, Any] | None,
    allowed_roles: tuple[str, ...],
) -> str | None:
    if not isinstance(status, dict):
        return None
    presence = status.get("presence")
    if isinstance(presence, dict) and presence.get("available") is True:
        try:
            if int(presence.get("total") or 0) > 0:
                return "inside presence"
        except (TypeError, ValueError):
            return None
    streams = status.get("streams")
    if not isinstance(streams, dict):
        return None

    role_by_label, enabled_by_label = _identity_metadata(status)
    outside: list[dict[str, Any]] = []
    for stream in streams.values():
        if not isinstance(stream, dict):
            continue
        camera = stream.get("camera") if isinstance(stream.get("camera"), dict) else {}
        camera_role = str(camera.get("role") or "").strip().lower()
        tracks = stream.get("tracks") if isinstance(stream.get("tracks"), list) else []
        posed = [track for track in tracks if _has_pose(track)]
        if camera_role in {"outside", "outside_cam"}:
            outside.extend(posed)

    if not outside:
        return None
    candidates = [
        _outside_candidate(track, role_by_label, enabled_by_label, allowed_roles)
        for track in outside
    ]
    if any(candidate is None for candidate in candidates):
        return None
    rows = [candidate for candidate in candidates if candidate is not None]
    metric = "eye_distance" if all(row["eye_distance"] is not None for row in rows) else "box_height"
    allowed = [row for row in rows if row["allowed"]]
    blocked = [row for row in rows if not row["allowed"]]
    if not allowed:
        return None
    nearest_allowed = max(allowed, key=lambda row: float(row[metric]))
    if blocked:
        nearest_blocked = max(blocked, key=lambda row: float(row[metric]))
        if float(nearest_allowed[metric]) < float(nearest_blocked[metric]) * FRONTMOST_MARGIN:
            return None
    return f"authorized {nearest_allowed['role']} outside"


def _identity_metadata(status: dict[str, Any]) -> tuple[dict[str, tuple[str, ...]], dict[str, bool]]:
    enrollment = status.get("enrollment")
    states = enrollment.get("identity_states", []) if isinstance(enrollment, dict) else []
    roles_by_label: dict[str, tuple[str, ...]] = {}
    enabled_by_label: dict[str, bool] = {}
    for item in states if isinstance(states, list) else []:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or "").strip()
        raw_roles = item.get("roles")
        if isinstance(raw_roles, list):
            roles = tuple(dict.fromkeys(
                str(role).strip().lower()
                for role in raw_roles
                if str(role).strip().lower() in IDENTITY_ROLES
            ))
        else:
            role = str(item.get("role") or "").strip().lower()
            roles = (role,) if role in IDENTITY_ROLES else ()
        if label:
            enabled_by_label[label] = item.get("enabled") is not False
            if roles:
                roles_by_label[label] = roles
    return roles_by_label, enabled_by_label


def _has_pose(track: object) -> bool:
    return isinstance(track, dict) and isinstance(track.get("pose_keypoints"), (list, tuple)) and bool(track["pose_keypoints"])


def _outside_candidate(
    track: dict[str, Any],
    role_by_label: dict[str, tuple[str, ...]],
    enabled_by_label: dict[str, bool],
    allowed_roles: tuple[str, ...],
) -> dict[str, Any] | None:
    bbox = track.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    box_height = max(0.0, float(bbox[3]) - float(bbox[1]))
    if box_height <= 0.0:
        return None
    accepted = track.get("is_known") is True and track.get("decision_status") == "accepted"
    label = str(track.get("decision_label") or "").strip() if accepted else ""
    roles = role_by_label.get(label, ())
    matched_role = next((role for role in roles if role in allowed_roles), None)
    allowed = bool(label and enabled_by_label.get(label, False) and matched_role is not None)
    return {
        "allowed": allowed,
        "role": matched_role or (roles[0] if roles else None),
        "box_height": box_height,
        "eye_distance": _eye_distance(track["pose_keypoints"]),
    }


def _eye_distance(keypoints: object) -> float | None:
    if not isinstance(keypoints, (list, tuple)) or len(keypoints) < 3:
        return None
    left, right = keypoints[1], keypoints[2]
    if not all(isinstance(point, (list, tuple)) and len(point) >= 3 for point in (left, right)):
        return None
    if float(left[2]) < POSE_CONFIDENCE or float(right[2]) < POSE_CONFIDENCE:
        return None
    distance = abs(float(left[0]) - float(right[0]))
    return distance if distance > 0.0 else None
