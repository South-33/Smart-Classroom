from pathlib import Path

import pytest

from jetson.services.tuya_ac import FAN_CODES, MODE_CODES, TuyaClient, load_env_file


def test_signature_matches_tuya_request_shape() -> None:
    client = TuyaClient("https://example.invalid", "client", "secret")
    signature = client._signature(
        "GET", "/v1.0/token?grant_type=1", b"", "1700000000000"
    )

    assert signature == "AF2D781BBC570A91B529BBFF7CFE5C2BBA595904016B31D6BD47EEB5ED2CB62B"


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
