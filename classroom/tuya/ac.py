#!/usr/bin/env python3
"""Small, dependency-free Tuya IR air-conditioner controller for the Jetson."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
from pathlib import Path
import time
import threading
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_ENV_FILE = Path("~/.config/smartcampus/tuya.env").expanduser()
EMPTY_BODY_SHA256 = hashlib.sha256(b"").hexdigest()
MODE_CODES = {"cool": 0, "heat": 1, "auto": 2, "fan": 3, "dry": 4}
FAN_CODES = {"auto": 0, "low": 1, "medium": 2, "high": 3}


class TuyaError(RuntimeError):
    pass


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip())


def require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise TuyaError(f"Missing required setting: {name}")
    return value


class TuyaClient:
    def __init__(self, endpoint: str, client_id: str, client_secret: str) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.client_id = client_id
        self.client_secret = client_secret
        self.access_token = ""
        self.access_token_expires_at = 0.0
        self._auth_lock = threading.RLock()

    def _signature(
        self,
        method: str,
        path: str,
        body: bytes,
        timestamp: str,
        *,
        access_token: str | None = None,
    ) -> str:
        body_hash = hashlib.sha256(body).hexdigest() if body else EMPTY_BODY_SHA256
        string_to_sign = f"{method}\n{body_hash}\n\n{path}"
        token = self.access_token if access_token is None else access_token
        payload = f"{self.client_id}{token}{timestamp}{string_to_sign}"
        return hmac.new(
            self.client_secret.encode(), payload.encode(), hashlib.sha256
        ).hexdigest().upper()

    def request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        use_access_token: bool = True,
        timeout: float = 10.0,
    ) -> Any:
        if use_access_token:
            self.ensure_authenticated(timeout=timeout)
        token_before = self.access_token if use_access_token else ""
        try:
            return self._request_once(
                method,
                path,
                body,
                use_access_token=use_access_token,
                timeout=timeout,
            )
        except TuyaError as error:
            # Tuya can invalidate a token before its advertised lifetime ends.
            # Refresh once and replay only requests that were rejected for an
            # authentication-token error. Normal requests may run concurrently;
            # the refresh lock prevents a stale request from replacing a token
            # another request has already refreshed.
            if not use_access_token or "token" not in str(error).casefold():
                raise
            with self._auth_lock:
                if self.access_token == token_before:
                    self.access_token = ""
                    self.access_token_expires_at = 0.0
                    self._authenticate_locked(timeout=timeout)
            return self._request_once(
                method,
                path,
                body,
                use_access_token=True,
                timeout=timeout,
            )

    def _request_once(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        use_access_token: bool,
        timeout: float = 10.0,
    ) -> Any:
        encoded_body = b"" if body is None else json.dumps(body, separators=(",", ":")).encode()
        timestamp = str(int(time.time() * 1000))
        access_token = self.access_token if use_access_token else ""
        headers = {
            "client_id": self.client_id,
            "sign": self._signature(
                method,
                path,
                encoded_body,
                timestamp,
                access_token=access_token,
            ),
            "sign_method": "HMAC-SHA256",
            "t": timestamp,
            "lang": "en",
        }
        if access_token:
            headers["access_token"] = access_token
        if encoded_body:
            headers["Content-Type"] = "application/json"
        request = Request(
            f"{self.endpoint}{path}",
            data=encoded_body or None,
            headers=headers,
            method=method,
        )
        try:
            with urlopen(request, timeout=timeout) as response:
                payload = json.load(response)
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise TuyaError(f"Tuya HTTP {error.code}: {detail}") from error
        except (URLError, TimeoutError, OSError) as error:
            raise TuyaError(f"Tuya request failed: {error}") from error
        if not payload.get("success"):
            raise TuyaError(
                f"Tuya API error {payload.get('code', 'unknown')}: "
                f"{payload.get('msg', 'unknown error')}"
            )
        return payload.get("result")

    def authenticate(self, *, timeout: float = 10.0) -> None:
        with self._auth_lock:
            self._authenticate_locked(timeout=timeout)

    def _authenticate_locked(self, *, timeout: float = 10.0) -> None:
        result = self.request(
            "GET",
            "/v1.0/token?grant_type=1",
            use_access_token=False,
            timeout=timeout,
        )
        self.access_token = result["access_token"]
        lifetime = max(60, int(result.get("expire_time", 7200)))
        self.access_token_expires_at = time.monotonic() + lifetime - 30

    def ensure_authenticated(self, *, timeout: float = 10.0) -> None:
        if self.access_token and time.monotonic() < self.access_token_expires_at:
            return
        with self._auth_lock:
            if self.access_token and time.monotonic() < self.access_token_expires_at:
                return
            self._authenticate_locked(timeout=timeout)


def get_status(client: TuyaClient, infrared_id: str, remote_id: str) -> dict[str, int]:
    result = client.request(
        "GET", f"/v2.0/infrareds/{infrared_id}/remotes/{remote_id}/ac/status"
    )
    return {name: int(value) for name, value in result.items()}


def send_state(
    client: TuyaClient, infrared_id: str, remote_id: str, state: dict[str, int]
) -> None:
    result = client.request(
        "POST",
        f"/v2.0/infrareds/{infrared_id}/air-conditioners/{remote_id}/scenes/command",
        state,
    )
    if result is not True:
        raise TuyaError(f"Tuya did not confirm the IR command: {result!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    subparsers = parser.add_subparsers(dest="action", required=True)
    subparsers.add_parser("status", help="Read Tuya's current virtual AC state")
    set_parser = subparsers.add_parser("set", help="Transmit a complete AC state over IR")
    set_parser.add_argument("--power", choices=("on", "off"))
    set_parser.add_argument("--mode", choices=tuple(MODE_CODES))
    set_parser.add_argument("--temperature", type=int, choices=range(16, 31), metavar="16..30")
    set_parser.add_argument("--fan", choices=tuple(FAN_CODES))
    return parser


def main() -> int:
    args = build_parser().parse_args()
    load_env_file(args.env_file.expanduser())
    client = TuyaClient(
        require_env("TUYA_ENDPOINT"),
        require_env("TUYA_CLIENT_ID"),
        require_env("TUYA_CLIENT_SECRET"),
    )
    infrared_id = require_env("TUYA_IR_DEVICE_ID")
    remote_id = require_env("TUYA_AC_REMOTE_ID")
    client.authenticate()
    state = get_status(client, infrared_id, remote_id)

    if args.action == "status":
        print(json.dumps(state, sort_keys=True))
        return 0

    if args.power is not None:
        state["power"] = int(args.power == "on")
    if args.mode is not None:
        state["mode"] = MODE_CODES[args.mode]
    if args.temperature is not None:
        state["temp"] = args.temperature
    if args.fan is not None:
        state["wind"] = FAN_CODES[args.fan]
    send_state(client, infrared_id, remote_id, state)
    print(json.dumps(state, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except TuyaError as error:
        raise SystemExit(str(error)) from error
