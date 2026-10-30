from __future__ import annotations

import argparse
from collections import defaultdict, deque
import getpass
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import threading
import time
from typing import Any


VERSION = 1
PIN_VERSION = 2
COOKIE_NAME = "smartcampus_share"
DEFAULT_ACCESS_PATH = Path("~/.config/smartcampus/shared-access.json")
PIN_ATTEMPT_LIMIT = 5
PIN_ATTEMPT_WINDOW_SECONDS = 5 * 60
PIN_GLOBAL_ATTEMPT_LIMIT = 60
VIEWER_SESSION_SECONDS = 12 * 60 * 60


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class SharedAccess:
    """Revocable shared viewing: legacy secret link or rate-limited PIN unlock."""

    def __init__(self, path: Path = DEFAULT_ACCESS_PATH) -> None:
        self.path = Path(path).expanduser()
        self._attempt_lock = threading.Lock()
        self._failed_by_client: dict[str, deque[float]] = defaultdict(deque)
        self._failed_global: deque[float] = deque()

    def _load(self) -> dict[str, Any]:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, TypeError):
            return {}
        return payload if isinstance(payload, dict) and payload.get("version") in (VERSION, PIN_VERSION) else {}

    def configured(self) -> bool:
        payload = self._load()
        if payload.get("version") == PIN_VERSION:
            return all(isinstance(payload.get(field), str) for field in ("pin_salt", "pin_digest", "session_key"))
        value = payload.get("token_sha256")
        return isinstance(value, str) and len(value) == 64

    def _save(self, payload: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
        try:
            os.chmod(temporary, 0o600)
        except OSError:
            pass
        temporary.replace(self.path)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    @staticmethod
    def _pin_digest(pin: str, salt: bytes) -> str:
        return hashlib.scrypt(pin.encode("utf-8"), salt=salt, n=16384, r=8, p=1).hex()

    def set_pin(self, pin: str) -> None:
        """Install a four-digit PIN; rotating it invalidates all prior sessions."""
        if len(pin) != 4 or not pin.isascii() or not pin.isdigit():
            raise ValueError("viewing PIN must be exactly four ASCII digits")
        salt = secrets.token_bytes(16)
        self._save({
            "version": PIN_VERSION,
            "pin_salt": salt.hex(),
            "pin_digest": self._pin_digest(pin, salt),
            "session_key": secrets.token_hex(32),
            "issued_at": int(time.time()),
        })
        with self._attempt_lock:
            self._failed_by_client.clear()
            self._failed_global.clear()

    def unlock(self, code: str, client: str = "local") -> tuple[str | None, int]:
        """Return a signed viewer cookie and status (200, 401, or 429)."""
        with self._attempt_lock:
            now = time.monotonic()
            while self._failed_global and now - self._failed_global[0] >= PIN_ATTEMPT_WINDOW_SECONDS:
                self._failed_global.popleft()
            for key in list(self._failed_by_client):
                failures = self._failed_by_client[key]
                while failures and now - failures[0] >= PIN_ATTEMPT_WINDOW_SECONDS:
                    failures.popleft()
                if not failures:
                    del self._failed_by_client[key]
            key = str(client)[:128] or "unknown"
            failures = self._failed_by_client[key]
            if len(failures) >= PIN_ATTEMPT_LIMIT or len(self._failed_global) >= PIN_GLOBAL_ATTEMPT_LIMIT:
                return None, 429
            payload = self._load()
            valid = False
            if payload.get("version") == PIN_VERSION and len(code) == 4 and code.isascii() and code.isdigit():
                try:
                    expected = payload["pin_digest"]
                    actual = self._pin_digest(code, bytes.fromhex(payload["pin_salt"]))
                    valid = hmac.compare_digest(actual, expected)
                except (KeyError, ValueError, TypeError):
                    pass
            elif payload.get("version") == VERSION:
                valid = self.validate(code)
            if not valid:
                failures.append(now)
                self._failed_global.append(now)
                return None, 401
            self._failed_by_client.pop(key, None)
            if payload.get("version") == VERSION:
                return code.strip(), 200
            issued_at = int(time.time())
            message = f"{issued_at}.{secrets.token_hex(16)}"
            signature = hmac.new(bytes.fromhex(payload["session_key"]), message.encode(), hashlib.sha256).hexdigest()
            return f"{message}.{signature}", 200

    def validate(self, token: str) -> bool:
        candidate = str(token or "").strip()
        payload = self._load()
        if payload.get("version") == PIN_VERSION:
            try:
                timestamp, nonce, signature = candidate.split(".")
                if not (len(nonce) == 32 and len(signature) == 64 and timestamp.isascii() and timestamp.isdigit()):
                    return False
                age = int(time.time()) - int(timestamp)
                if age < -60 or age > VIEWER_SESSION_SECONDS:
                    return False
                message = f"{timestamp}.{nonce}"
                expected = hmac.new(
                    bytes.fromhex(payload["session_key"]), message.encode(), hashlib.sha256,
                ).hexdigest()
                return hmac.compare_digest(signature, expected)
            except (ValueError, KeyError, TypeError):
                return False
        expected = str(payload.get("token_sha256") or "")
        return bool(candidate and expected) and hmac.compare_digest(_digest(candidate), expected)

    def issue(self) -> str:
        token = secrets.token_urlsafe(32)
        payload = {
            "version": VERSION,
            "token_sha256": _digest(token),
            "issued_at": int(time.time()),
        }
        self._save(payload)
        return token

    def revoke(self) -> None:
        for attempt in range(5):
            try:
                self.path.unlink()
                return
            except FileNotFoundError:
                return
            except PermissionError:
                # Windows tests can race against a concurrent cookie check.
                # Jetson's filesystem does not require this retry.
                if attempt == 4:
                    raise
                time.sleep(0.01)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Manage the SmartCampus shared-view link.")
    parser.add_argument("action", choices=("issue", "revoke", "status", "set-pin"))
    parser.add_argument("--path", type=Path, default=DEFAULT_ACCESS_PATH)
    parser.add_argument("--stdin", action="store_true", help="read the PIN from stdin instead of the terminal")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    access = SharedAccess(args.path)
    if args.action == "issue":
        print(access.issue())
        return 0
    if args.action == "revoke":
        access.revoke()
        print("revoked")
        return 0
    if args.action == "set-pin":
        pin = input().strip() if args.stdin else getpass.getpass("Four-digit viewing PIN: ")
        access.set_pin(pin)
        print("PIN configured; previous viewing links and sessions revoked")
        return 0
    print("configured" if access.configured() else "not configured")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
