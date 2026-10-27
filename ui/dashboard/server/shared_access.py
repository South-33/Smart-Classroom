from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import time
from typing import Any


VERSION = 1
COOKIE_NAME = "smartcampus_share"
DEFAULT_ACCESS_PATH = Path("~/.config/smartcampus/shared-access.json")


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class SharedAccess:
    """One revocable high-entropy viewer secret; only its digest is persisted."""

    def __init__(self, path: Path = DEFAULT_ACCESS_PATH) -> None:
        self.path = Path(path).expanduser()

    def _load(self) -> dict[str, Any]:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, TypeError):
            return {}
        return payload if isinstance(payload, dict) and payload.get("version") == VERSION else {}

    def configured(self) -> bool:
        value = self._load().get("token_sha256")
        return isinstance(value, str) and len(value) == 64

    def validate(self, token: str) -> bool:
        candidate = str(token or "").strip()
        expected = str(self._load().get("token_sha256") or "")
        return bool(candidate and expected) and hmac.compare_digest(_digest(candidate), expected)

    def issue(self) -> str:
        token = secrets.token_urlsafe(32)
        payload = {
            "version": VERSION,
            "token_sha256": _digest(token),
            "issued_at": int(time.time()),
        }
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
        return token

    def revoke(self) -> None:
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Manage the SmartCampus shared-view link.")
    parser.add_argument("action", choices=("issue", "revoke", "status"))
    parser.add_argument("--path", type=Path, default=DEFAULT_ACCESS_PATH)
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
    print("configured" if access.configured() else "not configured")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
