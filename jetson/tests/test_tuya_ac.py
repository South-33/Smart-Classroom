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
