"""Persistent room energy automation driven by production status snapshots."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable


ARRIVAL_TRIGGERS = {"presence", "known"}
ARRIVAL_ACTIONS = {"none", "lights", "lights_ac", "restore"}
PRESENCE_DEBOUNCE_SECONDS = 3.0


@dataclass(slots=True)
class AutomationPolicy:
    enabled: bool = False
    shutdown_when_empty: bool = True
    empty_minutes: int = 15
    arrival_trigger: str = "presence"
    arrival_action: str = "none"


@dataclass(frozen=True, slots=True)
class InsideObservation:
    occupied: bool
    known_inside: bool
    latest_entry_id: str | None
    latest_known_entry_key: str | None


class RoomAutomation:
    def __init__(
        self,
        controller: Any,
        *,
        status_reader: Callable[[], dict[str, Any] | None],
        config_path: Path,
        poll_seconds: float = 0.5,
    ) -> None:
        self.controller = controller
        self.status_reader = status_reader
        self.config_path = config_path.expanduser()
        self.poll_seconds = max(0.2, float(poll_seconds))
        self.policy = self._load_policy()
        self.state_path = self.config_path.with_name("room-last-state.json")
        self._saved_room_state = self._load_room_state()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="room-automation", daemon=True)
        self._empty_since: float | None = None
        self._last_presence_at: float | None = None
        self._presence_armed = False
        self._known_presence_armed = False
        self._known_absent_since: float | None = None
        self._last_event_id: str | None = None
        self._last_known_entry_key: str | None = None
        self._pending_entry = False
        self._pending_known_entry = False
        self._baseline_needed = True
        self._empty_action_done = False
        self._state = "disabled" if not self.policy.enabled else "starting"
        self._last_action = ""
        self._last_error = ""

    def start(self) -> None:
        if not self._thread.is_alive():
            self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread.ident is not None:
            self._thread.join(timeout=self.poll_seconds + 1.0)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            remaining = None
            if self._empty_since is not None and self.policy.shutdown_when_empty:
                remaining = max(
                    0,
                    int(_empty_timeout_seconds(self.policy) - (now - self._empty_since)),
                )
            return {
                "policy": asdict(self.policy),
                "state": self._state,
                "empty_seconds_remaining": remaining,
                "last_action": self._last_action,
                "error": self._last_error,
                "has_saved_room_state": self._saved_room_state is not None,
            }

    def update_policy(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            current = asdict(self.policy)
            for name in current:
                if name in payload:
                    current[name] = payload[name]
            policy = _validated_policy(current)
            self.policy = policy
            self._baseline_needed = True
            self._empty_since = None
            self._empty_action_done = False
            self._pending_entry = False
            self._pending_known_entry = False
            self._state = "starting" if policy.enabled else "disabled"
            self._last_error = ""
            self._save_policy(policy)
        return self.snapshot()

    def tick(self, *, now: float | None = None) -> None:
        current_time = time.monotonic() if now is None else float(now)
        status = self.status_reader()
        actions: list[dict[str, Any]] = []
        action_reason = ""
        capture_before_shutdown = False
        with self._lock:
            if not self.policy.enabled:
                self._state = "disabled"
                return
            observation = _inside_observation(status)
            if observation is None:
                self._state = "camera unavailable — automation paused"
                return
            occupied = observation.occupied
            known_inside = observation.known_inside
            latest_entry_id = observation.latest_entry_id
            latest_known_entry_key = observation.latest_known_entry_key
            if self._baseline_needed:
                self._baseline_needed = False
                self._last_event_id = latest_entry_id
                self._last_known_entry_key = latest_known_entry_key
                self._pending_entry = False
                self._pending_known_entry = False
                self._presence_armed = not occupied
                self._known_presence_armed = not known_inside
                if occupied:
                    self._last_presence_at = current_time
                else:
                    self._empty_since = current_time
                if not known_inside:
                    self._known_absent_since = current_time

            entry_arrived = (
                latest_entry_id is not None
                and latest_entry_id != self._last_event_id
            )
            if entry_arrived:
                self._pending_entry = True
            self._last_event_id = latest_entry_id
            known_entry_arrived = (
                latest_known_entry_key is not None
                and latest_known_entry_key != self._last_known_entry_key
            )
            if known_entry_arrived:
                self._pending_known_entry = True
            self._last_known_entry_key = latest_known_entry_key

            presence_arrived = False
            if occupied:
                presence_arrived = self._presence_armed
                self._last_presence_at = current_time
                self._empty_since = None
                self._empty_action_done = False
                self._presence_armed = False
                self._state = "occupied"
            else:
                if self._empty_since is None:
                    self._empty_since = current_time
                # Continuous absence rearms arrival. This
                # prevents one missed detector tick from repeatedly turning
                # devices on.
                if current_time - self._empty_since >= PRESENCE_DEBOUNCE_SECONDS:
                    self._presence_armed = True
                self._state = "empty countdown"

            known_presence_arrived = False
            if known_inside:
                known_presence_arrived = self._known_presence_armed
                self._known_presence_armed = False
                self._known_absent_since = None
            else:
                if self._known_absent_since is None:
                    self._known_absent_since = current_time
                if current_time - self._known_absent_since >= PRESENCE_DEBOUNCE_SECONDS:
                    self._known_presence_armed = True

            trigger = (
                presence_arrived or self._pending_entry
                if self.policy.arrival_trigger == "presence"
                else known_presence_arrived or self._pending_known_entry
            )
            if trigger:
                actions.extend(
                    _arrival_actions(self.policy.arrival_action, self._saved_room_state)
                )
                action_reason = "arrival"
                self._pending_entry = False
                self._pending_known_entry = False
                self._empty_action_done = False
                # A confirmed entry can precede the first inside-camera track.
                # Restart the empty countdown instead of immediately undoing
                # the arrival action when that happens.
                if not occupied:
                    self._empty_since = current_time
                    self._state = "known entry detected"

            if not occupied and not trigger:
                assert self._empty_since is not None
                elapsed = current_time - self._empty_since
                if (
                    self.policy.shutdown_when_empty
                    and not self._empty_action_done
                    and elapsed >= _empty_timeout_seconds(self.policy)
                ):
                    actions.extend(_shutdown_actions())
                    capture_before_shutdown = True
                    action_reason = "shutdown"
                    self._empty_action_done = True
                    self._state = "empty — room switched off"

        if capture_before_shutdown:
            try:
                captured = _validated_room_state(self.controller.status())
                with self._lock:
                    self._saved_room_state = captured
                    self._save_room_state(captured)
                    actions = _shutdown_actions(captured)
            except Exception as exc:
                with self._lock:
                    self._last_error = f"Could not remember room setup: {exc}"
        if actions:
            try:
                if hasattr(self.controller, "control_many"):
                    self.controller.control_many(actions)
                else:
                    for action in actions:
                        self.controller.control(action)
                with self._lock:
                    self._last_action = (
                        "last room setup restored"
                        if action_reason == "arrival" and self.policy.arrival_action == "restore"
                        else "arrival preset applied"
                        if action_reason == "arrival"
                        else "empty-room shutdown applied"
                    )
                    self._last_error = ""
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)
                    self._state = "automation command failed"
                    if actions and actions[0].get("state") is False:
                        self._empty_action_done = False

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)
                    self._state = "automation check failed"
            self._stop.wait(self.poll_seconds)

    def _load_policy(self) -> AutomationPolicy:
        try:
            payload = json.loads(self.config_path.read_text(encoding="utf-8"))
            return _validated_policy(payload)
        except FileNotFoundError:
            return AutomationPolicy()
        except Exception:
            # A broken local policy must never silently enable automation.
            return AutomationPolicy()

    def _save_policy(self, policy: AutomationPolicy) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.config_path.with_suffix(self.config_path.suffix + ".tmp")
        temporary.write_text(json.dumps(asdict(policy), indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.config_path)

    def _load_room_state(self) -> dict[str, Any] | None:
        try:
            return _validated_room_state(
                json.loads(self.state_path.read_text(encoding="utf-8"))
            )
        except (FileNotFoundError, ValueError, TypeError, json.JSONDecodeError):
            return None

    def _save_room_state(self, state: dict[str, Any]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.state_path)


def _validated_policy(payload: dict[str, Any]) -> AutomationPolicy:
    enabled = payload.get("enabled", False)
    shutdown = payload.get("shutdown_when_empty", True)
    minutes = payload.get("empty_minutes", 15)
    trigger = str(payload.get("arrival_trigger", "presence")).strip().lower()
    # The old UI exposed entry-only as a separate option. Anyone entering is
    # one way for the room to become occupied, so preserve old saved policies
    # by migrating them to the combined anyone-inside-or-entered rule.
    if trigger == "entry":
        trigger = "presence"
    action = str(payload.get("arrival_action", "none")).strip().lower()
    if type(enabled) is not bool or type(shutdown) is not bool:
        raise ValueError("automation switches must be booleans")
    if type(minutes) is not int or minutes not in range(0, 241):
        raise ValueError("empty timeout must be 0 to 240 minutes")
    if trigger not in ARRIVAL_TRIGGERS:
        raise ValueError("arrival trigger must be 'presence' or 'known'")
    if action not in ARRIVAL_ACTIONS:
        raise ValueError(
            "arrival action must be 'none', 'lights', 'lights_ac', or 'restore'"
        )
    return AutomationPolicy(enabled, shutdown, minutes, trigger, action)


def _empty_timeout_seconds(policy: AutomationPolicy) -> float:
    # Zero is an intentional quick-test mode, but a single 2 Hz status sample
    # without a track must not black out an occupied room. Require the same
    # continuous absence used to rearm presence arrivals.
    return (
        PRESENCE_DEBOUNCE_SECONDS
        if policy.empty_minutes == 0
        else float(policy.empty_minutes * 60)
    )


def _inside_observation(
    status: dict[str, Any] | None,
) -> InsideObservation | None:
    if not status or status.get("state") not in {"starting", "running"}:
        return None
    inside = next(
        (
            stream
            for stream in (status.get("streams") or {}).values()
            if (stream.get("camera") or {}).get("role") == "inside_cam"
        ),
        None,
    )
    if inside is None or inside.get("frame_index") is None:
        return None
    tracks = inside.get("tracks") or []
    live_occupied = bool(tracks)
    live_known_inside = any(
        bool(track.get("is_known")) and bool(str(track.get("label") or "").strip())
        for track in tracks
    )

    passage = status.get("passage") or {}
    ledger_available = bool(passage.get("enabled")) and not bool(
        passage.get("shadow_only", True)
    )
    occupancy = passage.get("occupancy") or {}
    ledger_total = max(0, int(occupancy.get("total") or 0)) if ledger_available else 0
    ledger_named = {
        str(label).strip()
        for label in (occupancy.get("named") or [])
        if str(label).strip()
    }

    latest = next(
        (
            event
            for event in reversed(passage.get("events") or [])
            if event.get("direction") == "entry"
            and event.get("status") == "confirmed"
            and str(event.get("event_id") or "").strip()
        ),
        None,
    ) or {}
    entry_id = str(latest.get("event_id") or "").strip()
    identity_label = str(latest.get("identity_label") or "").strip()
    known_entry_key = f"{entry_id}:{identity_label}" if entry_id and identity_label else ""
    return InsideObservation(
        occupied=live_occupied or ledger_total > 0,
        known_inside=live_known_inside or bool(ledger_named),
        latest_entry_id=entry_id or None,
        latest_known_entry_key=known_entry_key or None,
    )


def _arrival_actions(
    action: str,
    saved_state: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    if action == "none":
        return []
    if action == "restore":
        if saved_state is None:
            return []
        lights = saved_state["lights"]
        ac = saved_state["ac"]
        return [
            {"target": "light", "load": "front", "state": lights["front"]},
            {"target": "light", "load": "back", "state": lights["back"]},
            {
                "target": "ac",
                "power": ac["power"],
                "temperature": ac["temperature"],
                "mode": ac["mode"],
                "fan": ac["fan"],
            },
        ]
    actions = [
        {"target": "light", "load": "front", "state": True},
        {"target": "light", "load": "back", "state": True},
    ]
    if action == "lights_ac":
        actions.append({"target": "ac", "power": True})
    return actions


def _shutdown_actions(
    room_state: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    ac_action: dict[str, Any] = {"target": "ac", "power": False}
    if room_state is not None:
        ac = room_state["ac"]
        ac_action.update(
            {
                "temperature": ac["temperature"],
                "mode": ac["mode"],
                "fan": ac["fan"],
            }
        )
    return [
        {"target": "light", "load": "front", "state": False},
        {"target": "light", "load": "back", "state": False},
        ac_action,
    ]


def _validated_room_state(payload: dict[str, Any]) -> dict[str, Any]:
    lights = payload.get("lights") or {}
    ac = payload.get("ac") or {}
    front = lights.get("front")
    back = lights.get("back")
    power = ac.get("power")
    temperature = ac.get("temperature")
    mode = str(ac.get("mode") or "")
    fan = str(ac.get("fan") or "")
    if type(front) is not bool or type(back) is not bool or type(power) is not bool:
        raise ValueError("room state contains invalid power values")
    if type(temperature) is not int or temperature not in range(16, 31):
        raise ValueError("room state contains an invalid AC temperature")
    if mode not in {"cool", "heat", "auto", "fan", "dry"}:
        raise ValueError("room state contains an invalid AC mode")
    if fan not in {"auto", "low", "medium", "high"}:
        raise ValueError("room state contains an invalid AC fan setting")
    return {
        "lights": {"front": front, "back": back},
        "ac": {
            "power": power,
            "temperature": temperature,
            "mode": mode,
            "fan": fan,
        },
    }
