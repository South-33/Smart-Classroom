"""Persistent room energy automation driven by production status snapshots."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable


ACCESS_MODES = {"open", "recognized_only", "hosted_guests"}
ARRIVAL_ACTIONS = {"restore", "preset", "nothing"}
PRESENCE_DEBOUNCE_SECONDS = 3.0
COMMAND_RETRY_SECONDS = 5.0


@dataclass(slots=True)
class ArrivalSetup:
    front_light: bool = True
    back_light: bool = True
    ac_power: bool = True
    ac_temperature: int = 23
    ac_mode: str = "cool"
    ac_fan: str = "auto"


@dataclass(slots=True)
class AutomationPolicy:
    enabled: bool = False
    empty_minutes: int = 15
    ac_empty_minutes: int = 15
    access_mode: str = "open"
    arrival_action: str = "restore"
    arrival_setup: ArrivalSetup = field(default_factory=ArrivalSetup)


@dataclass(frozen=True, slots=True)
class InsideObservation:
    occupied: bool
    known_inside: bool
    total: int
    named: tuple[str, ...]
    anonymous: int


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
        self.session_path = self.config_path.with_name("room-session-state.json")
        self._saved_room_state = self._load_room_state()
        self._lock = threading.Lock()
        # Policy updates and automatic actions are linearized. This prevents a
        # command chosen under an old policy from being sent after a user saves
        # a new policy while the automation thread is mid-tick.
        self._operation_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="room-automation", daemon=True)
        self._empty_since: float | None = None
        self._last_eligible: bool | None = None
        self._hosted_session_active = self._load_hosted_session_state()
        self._last_observation: InsideObservation | None = None
        self._baseline_needed = True
        self._light_shutdown_done = False
        self._ac_shutdown_done = False
        self._state = "disabled" if not self.policy.enabled else "starting"
        self._last_action = ""
        self._last_error = ""
        self._pending_actions: list[dict[str, Any]] = []
        self._pending_reason = ""
        self._next_retry_at = 0.0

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
            light_remaining = None
            ac_remaining = None
            if self._empty_since is not None:
                elapsed = now - self._empty_since
                light_remaining = max(
                    0,
                    int(_empty_timeout_seconds(self.policy.empty_minutes) - elapsed),
                )
                ac_remaining = max(
                    0,
                    int(_empty_timeout_seconds(self.policy.ac_empty_minutes) - elapsed),
                )
            return {
                "policy": asdict(self.policy),
                "state": self._state,
                # Keep the old field as a compatibility alias for light clients.
                "empty_seconds_remaining": light_remaining,
                "light_empty_seconds_remaining": light_remaining,
                "ac_empty_seconds_remaining": ac_remaining,
                "last_action": self._last_action,
                "error": self._last_error,
                "has_saved_room_state": self._saved_room_state is not None,
                "eligible": self._last_eligible,
                "hosted_session_active": self._hosted_session_active,
                "inside": (
                    None
                    if self._last_observation is None
                    else {
                        "total": self._last_observation.total,
                        "named": list(self._last_observation.named),
                        "anonymous": self._last_observation.anonymous,
                    }
                ),
            }

    def update_policy(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._operation_lock:
            with self._lock:
                current = asdict(self.policy)
                for name in current:
                    if name in payload:
                        if name == "arrival_setup" and isinstance(payload[name], dict):
                            current[name] = {**current[name], **payload[name]}
                        else:
                            current[name] = payload[name]
                policy = _validated_policy(current)
                was_enabled = self.policy.enabled
                preserve_hosted_session = (
                    self._hosted_session_active
                    and self.policy.access_mode == "hosted_guests"
                    and policy.access_mode == "hosted_guests"
                )
                self.policy = policy
                self._hosted_session_active = preserve_hosted_session
                self._save_hosted_session_state(preserve_hosted_session)
                self._pending_actions.clear()
                self._pending_reason = ""
                self._last_error = ""

                if not policy.enabled:
                    self._baseline_needed = True
                    self._empty_since = None
                    self._light_shutdown_done = False
                    self._ac_shutdown_done = False
                    self._last_eligible = None
                    self._state = "disabled"
                elif not was_enabled:
                    # Enabling automation converges once against current room
                    # occupancy. Ordinary edits while already enabled do not
                    # replay arrival actions just because the policy was saved.
                    self._baseline_needed = True
                    self._empty_since = None
                    self._light_shutdown_done = False
                    self._ac_shutdown_done = False
                    self._last_eligible = None
                    self._state = "starting"
                else:
                    # Keep the current occupancy timeline. If a policy edit
                    # changes who is eligible, the next tick becomes a normal
                    # transition. Preserve both an already-completed shutdown
                    # and any startup baseline that has not run yet.
                    pass
                self._save_policy(policy)
        return self.snapshot()

    def control_manual(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run one manual command after any in-flight automatic action.

        Manual light commands are also the source of truth for restore state.
        Tuya readback can lag a successful relay command, so remembering the
        accepted command directly avoids restoring an older light state later.
        """
        with self._operation_lock:
            result = self.controller.control(payload)
            self._forget_pending_manual_target(payload)
            self._remember_manual_light(payload, result)
            return result

    def _remember_manual_light(self, payload: dict[str, Any], result: Any) -> None:
        if not isinstance(result, dict) or result.get("accepted") is not True:
            return
        if str(payload.get("target") or "").strip().lower() != "light":
            return
        load = str(payload.get("load") or "").strip().lower()
        state = payload.get("state")
        if load not in {"front", "back"} or type(state) is not bool:
            return
        with self._lock:
            # Once automation has shut the room down, OFF is automation's state,
            # not the configuration that should be restored on the next arrival.
            if not self.policy.enabled or self._light_shutdown_done:
                return
            lights = dict((self._saved_room_state or {}).get("lights") or {})
            lights[load] = state
            if set(lights) != {"front", "back"}:
                return
            self._saved_room_state = {"lights": lights}
            self._save_room_state(self._saved_room_state)

    def _forget_pending_manual_target(self, payload: dict[str, Any]) -> None:
        target = str(payload.get("target") or "").strip().lower()
        load = str(payload.get("load") or "").strip().lower() if target == "light" else ""
        if target not in {"light", "ac"}:
            return
        with self._lock:
            self._pending_actions = [
                action
                for action in self._pending_actions
                if not (
                    action.get("target") == target
                    and (target != "light" or action.get("load") == load)
                )
            ]
            if not self._pending_actions:
                self._pending_reason = ""
                self._last_error = ""

    def tick(self, *, now: float | None = None) -> None:
        with self._operation_lock:
            self._tick_once(now=now)

    def _tick_once(self, *, now: float | None = None) -> None:
        current_time = time.monotonic() if now is None else float(now)
        status = self.status_reader()
        actions: list[dict[str, Any]] = []
        action_reason = ""

        with self._lock:
            if not self.policy.enabled:
                self._state = "disabled"
                self._pending_actions.clear()
                self._pending_reason = ""
                return

            observation = _inside_observation(status)
            if observation is None:
                self._state = "camera unavailable — automation paused"
                return
            self._last_observation = observation

            previous_hosted_session = self._hosted_session_active
            if not observation.occupied:
                self._hosted_session_active = False
            elif observation.known_inside:
                self._hosted_session_active = True
            if self._hosted_session_active != previous_hosted_session:
                self._save_hosted_session_state(self._hosted_session_active)

            eligible = (
                observation.occupied
                if self.policy.access_mode == "open"
                else observation.known_inside
                if self.policy.access_mode == "recognized_only"
                else self._hosted_session_active
            )

            if self._baseline_needed:
                self._baseline_needed = False
                self._last_eligible = eligible
                if eligible:
                    # Automation is desired-state based. After a service restart,
                    # an occupied room should immediately converge to its configured
                    # arrival behavior instead of waiting for another exit/entry.
                    actions = _arrival_actions(self.policy, self._saved_room_state)
                    action_reason = self.policy.arrival_action
                    self._state = "access active"
                else:
                    self._empty_since = current_time
                    self._state = _inactive_state(observation)

            became_eligible = eligible and self._last_eligible is False
            self._last_eligible = eligible

            if became_eligible:
                self._pending_actions.clear()
                self._pending_reason = ""
                actions = _arrival_actions(self.policy, self._saved_room_state)
                action_reason = self.policy.arrival_action
                self._light_shutdown_done = False
                self._ac_shutdown_done = False

            if eligible:
                self._empty_since = None
                self._light_shutdown_done = False
                self._ac_shutdown_done = False
                self._state = "access active"
                if self._pending_reason == "shutdown":
                    self._pending_actions.clear()
                    self._pending_reason = ""
            else:
                if self._pending_reason in {"restore", "preset"}:
                    self._pending_actions.clear()
                    self._pending_reason = ""
                if self._empty_since is None:
                    self._empty_since = current_time
                assert self._empty_since is not None
                elapsed = current_time - self._empty_since
                if (
                    not self._light_shutdown_done
                    and elapsed >= _empty_timeout_seconds(self.policy.empty_minutes)
                ):
                    actions.extend(_light_shutdown_actions())
                    self._light_shutdown_done = True
                if (
                    not self._ac_shutdown_done
                    and elapsed >= _empty_timeout_seconds(self.policy.ac_empty_minutes)
                ):
                    actions.extend(_ac_shutdown_actions())
                    self._ac_shutdown_done = True
                if actions:
                    # A newly due shutdown is also a useful opportunity to retry
                    # an earlier failed shutdown path without delaying this one.
                    actions = _merge_actions(self._pending_actions, actions)
                    action_reason = "shutdown"
                if self._light_shutdown_done and self._ac_shutdown_done:
                    self._state = "access inactive — room switched off"
                elif self._light_shutdown_done:
                    self._state = "access inactive — lights off, AC countdown"
                elif self._ac_shutdown_done:
                    self._state = "access inactive — AC off, lights countdown"
                else:
                    self._state = _inactive_state(observation)

            if not actions and self._pending_actions and current_time >= self._next_retry_at:
                actions = [dict(action) for action in self._pending_actions]
                action_reason = self._pending_reason

        # Seed restore state only when there has never been a remembered light
        # configuration. Once we have one, accepted light commands keep it
        # current; do not overwrite it with potentially lagging Tuya readback.
        if action_reason == "shutdown" and self._saved_room_state is None:
            try:
                light_state = self.controller.light_status()
                captured = _validated_room_state(
                    {
                        "lights_online": light_state.get("online"),
                        "lights": light_state.get("lights"),
                    }
                )
                with self._lock:
                    self._saved_room_state = captured
                    self._save_room_state(captured)
            except Exception as exc:
                with self._lock:
                    self._last_error = f"Could not remember light setup: {exc}"

        if not actions:
            return

        try:
            if hasattr(self.controller, "control_many"):
                results = self.controller.control_many(actions)
            else:
                results = []
                for action in actions:
                    result = self.controller.control(action)
                    row = dict(result) if isinstance(result, dict) else {"accepted": True}
                    row.setdefault("target", action.get("target"))
                    if action.get("target") == "light":
                        row.setdefault("load", action.get("load"))
                    results.append(row)
            failed, errors = _failed_actions(actions, results)
            with self._lock:
                if failed:
                    self._pending_actions = [dict(action) for action in failed]
                    self._pending_reason = action_reason
                    self._next_retry_at = current_time + COMMAND_RETRY_SECONDS
                    self._last_error = "; ".join(errors)
                else:
                    self._pending_actions.clear()
                    self._pending_reason = ""
                    self._last_action = (
                        "last light setup restored"
                        if action_reason == "restore"
                        else "arrival setup applied"
                        if action_reason == "preset"
                        else "empty-room shutdown applied"
                    )
                    self._last_error = ""
        except Exception as exc:
            with self._lock:
                self._pending_actions = [dict(action) for action in actions]
                self._pending_reason = action_reason
                self._next_retry_at = current_time + COMMAND_RETRY_SECONDS
                self._last_error = str(exc)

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

    def _load_hosted_session_state(self) -> bool:
        if self.policy.access_mode != "hosted_guests":
            return False
        try:
            payload = json.loads(self.session_path.read_text(encoding="utf-8"))
            return payload.get("active") is True
        except (FileNotFoundError, TypeError, json.JSONDecodeError):
            return False

    def _save_hosted_session_state(self, active: bool) -> None:
        self.session_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.session_path.with_suffix(self.session_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps({"active": bool(active)}, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.session_path)


def _validated_policy(payload: dict[str, Any]) -> AutomationPolicy:
    enabled = payload.get("enabled", False)
    minutes = payload.get("empty_minutes", 15)
    ac_minutes = payload.get("ac_empty_minutes", 15)
    mode = str(payload.get("access_mode") or "").strip().lower()
    arrival_action = str(payload.get("arrival_action") or "restore").strip().lower()
    if not mode:
        # Migrate the former arrival policy. The old known-person trigger maps
        # to strict recognized occupancy; both anyone triggers map to open.
        mode = (
            "recognized_only"
            if str(payload.get("arrival_trigger") or "").strip().lower() == "known"
            else "open"
        )
    if type(enabled) is not bool:
        raise ValueError("automation enabled must be a boolean")
    if type(minutes) is not int or minutes not in range(0, 241):
        raise ValueError("light empty timeout must be 0 to 240 minutes")
    if type(ac_minutes) is not int or ac_minutes not in range(0, 241):
        raise ValueError("AC empty timeout must be 0 to 240 minutes")
    if mode not in ACCESS_MODES:
        raise ValueError(
            "access mode must be 'open', 'recognized_only', or 'hosted_guests'"
        )
    if arrival_action not in ARRIVAL_ACTIONS:
        raise ValueError("arrival action must be 'restore', 'preset', or 'nothing'")
    setup = _validated_arrival_setup(payload.get("arrival_setup"))
    return AutomationPolicy(enabled, minutes, ac_minutes, mode, arrival_action, setup)


def _validated_arrival_setup(payload: Any) -> ArrivalSetup:
    values = payload if isinstance(payload, dict) else {}
    front = values.get("front_light", True)
    back = values.get("back_light", True)
    ac_power = values.get("ac_power", True)
    temperature = values.get("ac_temperature", 23)
    mode = str(values.get("ac_mode") or "cool").strip().lower()
    fan = str(values.get("ac_fan") or "auto").strip().lower()
    if type(front) is not bool or type(back) is not bool or type(ac_power) is not bool:
        raise ValueError("arrival setup contains invalid power values")
    if type(temperature) is not int or temperature not in range(16, 31):
        raise ValueError("arrival AC temperature must be 16 to 30 C")
    if mode not in {"cool", "heat", "auto", "fan", "dry"}:
        raise ValueError("arrival AC mode is invalid")
    if fan not in {"auto", "low", "medium", "high"}:
        raise ValueError("arrival AC fan is invalid")
    return ArrivalSetup(front, back, ac_power, temperature, mode, fan)


def _empty_timeout_seconds(minutes: int) -> float:
    # Zero is an intentional quick-test mode, but one bad 2 Hz observation
    # must not black out a permitted room. Require continuous ineligibility.
    return (
        PRESENCE_DEBOUNCE_SECONDS
        if minutes == 0
        else float(minutes * 60)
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
    detector_signal = inside.get("detector_signal")
    if (
        isinstance(detector_signal, dict)
        and detector_signal.get("enabled") is True
        and detector_signal.get("usable") is False
    ):
        return None
    tracks = inside.get("tracks") or []
    live_named = {
        str(track.get("label") or "").strip()
        for track in tracks
        if bool(track.get("is_known")) and str(track.get("label") or "").strip()
    }

    passage = status.get("passage") or {}
    occupancy = passage.get("occupancy") or {}
    ledger_named = {
        str(label).strip()
        for label in (occupancy.get("named") or [])
        if str(label).strip()
    }

    # The inside camera owns the physical empty/non-empty decision. A durable
    # passage name may explain a currently visible anonymous person after a
    # tracker/identity loss, but it must never manufacture a person when the
    # camera currently sees nobody.
    named = tuple(sorted(live_named))
    live_anonymous = sum(
        1
        for track in tracks
        if not (
            bool(track.get("is_known"))
            and str(track.get("label") or "").strip() in live_named
        )
    )
    total = len(tracks)
    return InsideObservation(
        occupied=total > 0,
        known_inside=total > 0 and bool(live_named | ledger_named),
        total=total,
        named=named,
        anonymous=live_anonymous,
    )


def _inactive_state(observation: InsideObservation) -> str:
    return "access inactive countdown" if observation.occupied else "empty countdown"


def _restore_actions(
    saved_state: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    if saved_state is None:
        return []
    lights = saved_state["lights"]
    return [
        {"target": "light", "load": "front", "state": lights["front"]},
        {"target": "light", "load": "back", "state": lights["back"]},
    ]


def _arrival_actions(
    policy: AutomationPolicy,
    saved_state: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    if policy.arrival_action == "nothing":
        return []
    if policy.arrival_action == "restore":
        # Restore is intentionally lights-only because these relays have real
        # readback. The Panasonic units are controlled by one-way IR.
        return _restore_actions(saved_state)
    setup = policy.arrival_setup
    return [
        {"target": "light", "load": "front", "state": setup.front_light},
        {"target": "light", "load": "back", "state": setup.back_light},
        {
            "target": "ac",
            "power": setup.ac_power,
            "temperature": setup.ac_temperature,
            "mode": setup.ac_mode,
            "fan": setup.ac_fan,
        },
    ]


def _light_shutdown_actions() -> list[dict[str, Any]]:
    return [
        {"target": "light", "load": "front", "state": False},
        {"target": "light", "load": "back", "state": False},
    ]


def _ac_shutdown_actions() -> list[dict[str, Any]]:
    return [{"target": "ac", "power": False}]


def _merge_actions(
    first: list[dict[str, Any]],
    second: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for action in [*first, *second]:
        key = (str(action.get("target") or ""), str(action.get("load") or ""))
        merged[key] = dict(action)
    return list(merged.values())


def _failed_actions(
    actions: list[dict[str, Any]],
    results: Any,
) -> tuple[list[dict[str, Any]], list[str]]:
    rows = results if isinstance(results, list) else []
    failed: list[dict[str, Any]] = []
    errors: list[str] = []
    for action in actions:
        target = action.get("target")
        load = action.get("load") if target == "light" else None
        match = next(
            (
                row
                for row in rows
                if isinstance(row, dict)
                and row.get("target") == target
                and (target != "light" or row.get("load") == load)
            ),
            None,
        )
        if match is None or match.get("accepted") is not True:
            failed.append(action)
            label = f"light {load}" if target == "light" else str(target)
            detail = str((match or {}).get("error") or "command was not accepted")
            errors.append(f"{label}: {detail}")
    return failed, errors


def _validated_room_state(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("lights_online") is False:
        raise ValueError("light gateway is offline")
    lights = payload.get("lights") or {}
    front = lights.get("front")
    back = lights.get("back")
    if type(front) is not bool or type(back) is not bool:
        raise ValueError("room state contains invalid light values")
    return {"lights": {"front": front, "back": back}}
