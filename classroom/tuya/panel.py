#!/usr/bin/env python3
"""Read and control the four F3 Pro relay channels through Tuya cloud."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from classroom.tuya.ac import (
    DEFAULT_ENV_FILE,
    TuyaClient,
    TuyaError,
    load_env_file,
    require_env,
)


LOAD_CODES = {"front": "switch_1", "back": "switch_2"}
TUYA_LIGHT_TIMEOUT_SECONDS = 4.0


def load_code(load: str) -> str:
    try:
        return LOAD_CODES[load]
    except KeyError as error:
        raise ValueError(f"Unknown classroom light load: {load}") from error


def get_relays(client: TuyaClient, panel_id: str) -> dict[str, bool]:
    relays, _online = get_relay_snapshot(client, panel_id)
    return relays


def get_relay_snapshot(client: TuyaClient, panel_id: str) -> tuple[dict[str, bool], bool]:
    device = client.request("GET", f"/v1.0/devices/{panel_id}", timeout=TUYA_LIGHT_TIMEOUT_SECONDS)
    status = device.get("status") or []
    return {
        item["code"]: bool(item["value"])
        for item in status
        if item["code"] in {"switch_1", "switch_2", "switch_3", "switch_4"}
    }, bool(device.get("online"))


def set_relay(client: TuyaClient, panel_id: str, load: str, state: bool) -> None:
    set_relays(client, panel_id, {load: state})


def set_relays(client: TuyaClient, panel_id: str, states: dict[str, bool]) -> None:
    if not states:
        return
    payload = {
        "commands": [
            {"code": load_code(load), "value": state}
            for load, state in states.items()
        ]
    }
    # The iot-03 endpoint has been observed returning ``true`` while the relay
    # state never changes. Always replay the same desired state through Tuya's
    # standard device endpoint. The command is idempotent, and the second path
    # both improves delivery and exposes useful gateway-offline errors instead
    # of treating the first acknowledgement as proof of a physical change.
    primary_error: TuyaError | None = None
    try:
        client.request(
            "POST",
            f"/v1.0/iot-03/devices/{panel_id}/commands",
            payload,
            timeout=TUYA_LIGHT_TIMEOUT_SECONDS,
        )
    except TuyaError as error:
        primary_error = error

    try:
        fallback = client.request(
            "POST",
            f"/v1.0/devices/{panel_id}/commands",
            payload,
            timeout=TUYA_LIGHT_TIMEOUT_SECONDS,
        )
    except TuyaError as error:
        if "device is offline" in str(error).casefold():
            raise TuyaError(
                "Classroom light gateway is offline. Check GW006 power/network connection."
            ) from error
        raise
    if fallback is True:
        return
    if primary_error is not None:
        raise primary_error
    raise TuyaError(f"Tuya did not confirm the relay command: {fallback!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    subparsers = parser.add_subparsers(dest="action", required=True)
    subparsers.add_parser("status", help="Read all four relay states")
    set_parser = subparsers.add_parser("set", help="Set one confirmed light circuit")
    set_parser.add_argument("--load", choices=tuple(LOAD_CODES), required=True)
    set_parser.add_argument("--state", choices=("on", "off"), required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    load_env_file(args.env_file.expanduser())
    client = TuyaClient(
        require_env("TUYA_ENDPOINT"),
        require_env("TUYA_CLIENT_ID"),
        require_env("TUYA_CLIENT_SECRET"),
    )
    panel_id = require_env("TUYA_PANEL_DEVICE_ID")
    client.authenticate()
    if args.action == "set":
        set_relay(client, panel_id, args.load, args.state == "on")
    print(json.dumps(get_relays(client, panel_id), sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except TuyaError as error:
        raise SystemExit(str(error)) from error
