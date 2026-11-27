#!/usr/bin/env python3
"""Validated classroom light and AC controls backed by the Tuya cloud API."""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Any

from classroom.tuya.ac import (
    DEFAULT_ENV_FILE,
    FAN_CODES,
    MODE_CODES,
    TuyaClient,
    TuyaError,
    get_status as get_ac_status,
    load_env_file,
    require_env,
    send_state as send_ac_state,
)
from classroom.tuya.panel import (
    LOAD_CODES,
    get_relay_snapshot,
    set_relay,
    set_relays,
)


MODE_NAMES = {value: name for name, value in MODE_CODES.items()}
FAN_NAMES = {value: name for name, value in FAN_CODES.items()}


class RoomController:
    """Keep credentials and Tuya protocol details on the Jetson."""

    def __init__(
        self,
        client: TuyaClient,
        *,
        infrared_id: str,
        remote_id: str,
        panel_id: str,
    ) -> None:
        self.client = client
        self.infrared_id = infrared_id
        self.remote_id = remote_id
        self.panel_id = panel_id
        # The light gateway and AC IR hub are independent devices. Separate
        # locks prevent a slow cloud read on one path from blocking control of
        # the other while still serializing commands to each physical device.
        self._light_lock = threading.Lock()
        self._ac_lock = threading.Lock()

    @classmethod
    def from_env(cls, env_file: Path = DEFAULT_ENV_FILE) -> "RoomController":
        load_env_file(env_file.expanduser())
        return cls(
            TuyaClient(
                require_env("TUYA_ENDPOINT"),
                require_env("TUYA_CLIENT_ID"),
                require_env("TUYA_CLIENT_SECRET"),
            ),
            infrared_id=require_env("TUYA_IR_DEVICE_ID"),
            remote_id=require_env("TUYA_AC_REMOTE_ID"),
            panel_id=require_env("TUYA_PANEL_DEVICE_ID"),
        )

    def status(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "available": True,
            "updated_at": time.time(),
            "ac_online": None,
            "ac": {},
            "lights": {},
            "lights_online": False,
        }
        with self._ac_lock:
            try:
                self.client.ensure_authenticated()
                infrared = self.client.request(
                    "GET",
                    f"/v1.0/devices/{self.infrared_id}",
                    timeout=4.0,
                )
                ac = get_ac_status(self.client, self.infrared_id, self.remote_id)
            except TuyaError as exc:
                payload["ac_error"] = str(exc)
            else:
                payload["ac_online"] = bool(infrared.get("online"))
                payload["ac"] = _public_ac_state(ac)
        with self._light_lock:
            try:
                self.client.ensure_authenticated()
                relays, lights_online = get_relay_snapshot(self.client, self.panel_id)
            except TuyaError as exc:
                payload["lights_error"] = str(exc)
            else:
                payload["lights"] = {
                    load: bool(relays.get(code, False))
                    for load, code in LOAD_CODES.items()
                }
                payload["lights_online"] = lights_online
        if payload.get("ac_error") and payload.get("lights_error"):
            payload["available"] = False
        return payload

    def control(self, payload: dict[str, Any]) -> dict[str, Any]:
        target = str(payload.get("target") or "").strip().lower()
        if target == "light":
            return self._set_light(payload)
        if target == "ac":
            return self._set_ac(payload)
        raise ValueError("target must be 'light' or 'ac'")

    def control_many(self, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        light_states: dict[str, bool] = {}
        ac_payloads: list[dict[str, Any]] = []
        for payload in payloads:
            target = str(payload.get("target") or "").strip().lower()
            if target == "light":
                load = str(payload.get("load") or "").strip().lower()
                state = payload.get("state")
                if load not in LOAD_CODES:
                    raise ValueError("light load must be 'front' or 'back'")
                if type(state) is not bool:
                    raise ValueError("light state must be a boolean")
                light_states[load] = state
            elif target == "ac":
                ac_payloads.append(payload)
            else:
                raise ValueError("target must be 'light' or 'ac'")
        if len(ac_payloads) > 1:
            raise ValueError("a room batch may contain only one AC command")

        # AC and lights are physically independent. Send IR first so a dead or
        # rebooting GW006 can never delay the AC shutdown by a Tuya timeout.
        results: list[dict[str, Any]] = []
        if ac_payloads:
            with self._ac_lock:
                try:
                    self.client.ensure_authenticated()
                    state = self._ac_state_for_payload(ac_payloads[0])
                    send_ac_state(self.client, self.infrared_id, self.remote_id, state)
                except Exception as exc:
                    results.append(
                        {"accepted": False, "target": "ac", "error": str(exc)}
                    )
                else:
                    results.append(
                        {"accepted": True, "target": "ac", "ac": _public_ac_state(state)}
                    )

        if light_states:
            with self._light_lock:
                try:
                    self.client.ensure_authenticated()
                    set_relays(self.client, self.panel_id, light_states)
                except Exception as exc:
                    results.extend(
                        {
                            "accepted": False,
                            "target": "light",
                            "load": load,
                            "state": state,
                            "error": str(exc),
                        }
                        for load, state in light_states.items()
                    )
                else:
                    results.extend(
                        {
                            "accepted": True,
                            "target": "light",
                            "load": load,
                            "state": state,
                        }
                        for load, state in light_states.items()
                    )
        return results

    def light_status(self) -> dict[str, Any]:
        """Read only confirmed GW006-backed light state."""
        with self._light_lock:
            self.client.ensure_authenticated()
            relays, online = get_relay_snapshot(self.client, self.panel_id)
        return {
            "online": online,
            "lights": {
                load: bool(relays.get(code, False))
                for load, code in LOAD_CODES.items()
            },
        }

    def _set_light(self, payload: dict[str, Any]) -> dict[str, Any]:
        load = str(payload.get("load") or "").strip().lower()
        if load not in LOAD_CODES:
            raise ValueError("light load must be 'front' or 'back'")
        state = payload.get("state")
        if type(state) is not bool:
            raise ValueError("light state must be a boolean")
        with self._light_lock:
            self.client.ensure_authenticated()
            set_relay(self.client, self.panel_id, load, state)
        # Tuya's reported relay state trails a successful command by about
        # three seconds, so return the accepted target for optimistic UI.
        return {"accepted": True, "target": "light", "load": load, "state": state}

    def _set_ac(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._ac_lock:
            self.client.ensure_authenticated()
            state = self._ac_state_for_payload(payload)
            send_ac_state(self.client, self.infrared_id, self.remote_id, state)
        return {"accepted": True, "target": "ac", "ac": _public_ac_state(state)}

    def _ac_state_for_payload(self, payload: dict[str, Any]) -> dict[str, int]:
        complete = {"power", "mode", "temperature", "fan"} <= payload.keys()
        power_off_only = payload.get("power") is False and not any(
            name in payload for name in ("mode", "temperature", "fan")
        )
        # For shutdown we do not need a stale virtual-state GET. The physical AC
        # cannot report its current config anyway, and power=off is the only
        # physical behavior automation relies on.
        state = (
            {
                "power": 0,
                "mode": MODE_CODES["cool"],
                "temp": 23,
                "wind": FAN_CODES["auto"],
            }
            if power_off_only
            else {}
            if complete
            else get_ac_status(self.client, self.infrared_id, self.remote_id)
        )
        if "power" in payload:
            if type(payload["power"]) is not bool:
                raise ValueError("AC power must be a boolean")
            state["power"] = int(payload["power"])
        if "mode" in payload:
            mode = str(payload["mode"]).strip().lower()
            if mode not in MODE_CODES:
                raise ValueError(f"unsupported AC mode: {mode}")
            state["mode"] = MODE_CODES[mode]
        if "temperature" in payload:
            temperature = payload["temperature"]
            if type(temperature) is not int or temperature not in range(16, 31):
                raise ValueError("AC temperature must be an integer from 16 to 30")
            state["temp"] = temperature
        if "fan" in payload:
            fan = str(payload["fan"]).strip().lower()
            if fan not in FAN_CODES:
                raise ValueError(f"unsupported AC fan setting: {fan}")
            state["wind"] = FAN_CODES[fan]
        return state


def _public_ac_state(state: dict[str, int]) -> dict[str, Any]:
    mode = int(state.get("mode", MODE_CODES["cool"]))
    fan = int(state.get("wind", FAN_CODES["auto"]))
    return {
        "power": bool(int(state.get("power", 0))),
        "mode": MODE_NAMES.get(mode, f"unknown-{mode}"),
        "temperature": int(state.get("temp", 23)),
        "fan": FAN_NAMES.get(fan, f"unknown-{fan}"),
    }
