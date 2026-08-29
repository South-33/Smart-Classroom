import io
import json
from pathlib import Path

import pytest

import jetson.services.tuya_ac as tuya_ac
from jetson.services.tuya_ac import FAN_CODES, MODE_CODES, TuyaClient, load_env_file


def test_signature_matches_tuya_request_shape() -> None:
    client = TuyaClient("https://example.invalid", "client", "secret")
    signature = client._signature(
        "GET", "/v1.0/token?grant_type=1", b"", "1700000000000"
    )

    assert signature == "AF2D781BBC570A91B529BBFF7CFE5C2BBA595904016B31D6BD47EEB5ED2CB62B"


def test_token_refresh_does_not_sign_with_expired_access_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = TuyaClient("https://example.invalid", "client", "secret")
    client.access_token = "expired-token"
    captured_request = None

    class Response(io.BytesIO):
        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *_args: object) -> None:
            self.close()

    def fake_urlopen(request: object, timeout: int) -> Response:
        nonlocal captured_request
        captured_request = request
        assert timeout == 10
        payload = {
            "success": True,
            "result": {"access_token": "fresh-token", "expire_time": 7200},
        }
        return Response(json.dumps(payload).encode())

    monkeypatch.setattr(tuya_ac.time, "time", lambda: 1_700_000_000.0)
    monkeypatch.setattr(tuya_ac, "urlopen", fake_urlopen)

    client.authenticate()

    assert captured_request is not None
    assert captured_request.get_header("Access_token") is None
    assert captured_request.get_header("Sign") == client._signature(
        "GET",
        "/v1.0/token?grant_type=1",
        b"",
        "1700000000000",
        access_token="",
    )
    assert client.access_token == "fresh-token"


def test_request_refreshes_server_rejected_token_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = TuyaClient("https://example.invalid", "client", "secret")
    client.access_token = "stale-token"
    client.access_token_expires_at = float("inf")
    seen_tokens: list[str | None] = []

    class Response(io.BytesIO):
        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *_args: object) -> None:
            self.close()

    def fake_urlopen(request: object, timeout: int) -> Response:
        assert timeout == 10
        token = request.get_header("Access_token")
        seen_tokens.append(token)
        if token == "stale-token":
            payload = {"success": False, "code": 1010, "msg": "token invalid"}
        elif token is None:
            payload = {
                "success": True,
                "result": {"access_token": "fresh-token", "expire_time": 7200},
            }
        else:
            payload = {"success": True, "result": [{"code": "switch_1", "value": True}]}
        return Response(json.dumps(payload).encode())

    monkeypatch.setattr(tuya_ac, "urlopen", fake_urlopen)

    result = client.request("GET", "/v1.0/devices/panel/status")

    assert seen_tokens == ["stale-token", None, "fresh-token"]
    assert result == [{"code": "switch_1", "value": True}]


def test_request_does_not_retry_non_token_api_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = TuyaClient("https://example.invalid", "client", "secret")
    client.access_token = "valid-token"
    client.access_token_expires_at = float("inf")
    calls = 0

    class Response(io.BytesIO):
        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *_args: object) -> None:
            self.close()

    def fake_urlopen(_request: object, timeout: int) -> Response:
        nonlocal calls
        calls += 1
        assert timeout == 10
        return Response(json.dumps({"success": False, "code": 1106, "msg": "permission deny"}).encode())

    monkeypatch.setattr(tuya_ac, "urlopen", fake_urlopen)

    with pytest.raises(tuya_ac.TuyaError, match="permission deny"):
        client.request("GET", "/v1.0/devices/panel/status")
    assert calls == 1


def test_load_env_file_preserves_existing_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / "tuya.env"
    env_file.write_text("TUYA_ENDPOINT=https://file.example\nIGNORED=value\n", encoding="utf-8")
    monkeypatch.setenv("TUYA_ENDPOINT", "https://process.example")

    load_env_file(env_file)

    assert __import__("os").environ["TUYA_ENDPOINT"] == "https://process.example"


def test_human_names_map_to_documented_ir_codes() -> None:
    assert MODE_CODES == {"cool": 0, "heat": 1, "auto": 2, "fan": 3, "dry": 4}
    assert FAN_CODES == {"auto": 0, "low": 1, "medium": 2, "high": 3}


def test_request_uses_custom_timeout_for_auth_and_command(monkeypatch: pytest.MonkeyPatch) -> None:
    client = TuyaClient("https://example.invalid", "client", "secret")
    seen_timeouts: list[float] = []

    class Response(io.BytesIO):
        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *_args: object) -> None:
            self.close()

    def fake_urlopen(request: object, timeout: float) -> Response:
        seen_timeouts.append(timeout)
        if request.get_header("Access_token") is None:
            payload = {
                "success": True,
                "result": {"access_token": "token", "expire_time": 7200},
            }
        else:
            payload = {"success": True, "result": True}
        return Response(json.dumps(payload).encode())

    monkeypatch.setattr(tuya_ac, "urlopen", fake_urlopen)

    assert client.request("POST", "/v1.0/devices/panel/commands", {}, timeout=4.0) is True
    assert seen_timeouts == [4.0, 4.0]
