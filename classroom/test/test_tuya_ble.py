from __future__ import annotations

import asyncio
import hashlib

import pytest
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from classroom.tuya.ble import (
    DP_BOOL,
    DP_IR_SEND,
    DP_STRING,
    WRITE_DPS,
    TuyaBleClient,
    TuyaBleCredentials,
    TuyaBleError,
    _Frame,
    _advertised_uuid,
    _crc16,
    _decode_dp_records,
    _decode_frame,
    _encode_frame,
    _pack_varint,
    _unpack_varint,
)


def test_crc16_matches_modbus_reference_vector() -> None:
    assert _crc16(b"123456789") == 0x4B37


@pytest.mark.parametrize("value", [0, 1, 127, 128, 255, 16384, 0x0FFFFFFF])
def test_varint_round_trip(value: int) -> None:
    encoded = _pack_varint(value)
    decoded, end = _unpack_varint(encoded)
    assert decoded == value
    assert end == len(encoded)


def test_decode_dp_records_handles_string_and_boolean() -> None:
    raw = bytes((201, DP_STRING, 5)) + b"hello" + bytes((1, DP_BOOL, 1, 1))
    assert _decode_dp_records(raw) == {201: "hello", 1: True}


def test_frame_round_trip_across_gatt_fragments() -> None:
    login_key = hashlib.md5(b"secret").digest()
    frame = _Frame(7, 0, WRITE_DPS, b"payload")
    packets = _encode_frame(
        frame,
        key=login_key,
        security_flag=4,
        protocol_version=3,
    )

    payload = bytearray()
    expected_length = None
    for number, packet in enumerate(packets):
        packet_number, pos = _unpack_varint(packet)
        assert packet_number == number
        if number == 0:
            expected_length, pos = _unpack_varint(packet, pos)
            assert packet[pos] == 0x30
            pos += 1
        payload += packet[pos:]

    assert expected_length == len(payload)
    decoded = _decode_frame(bytes(payload), login_key=login_key, session_key=None)
    assert decoded == frame


def test_string_dp_uses_protocol_v3_framing(monkeypatch) -> None:
    client = TuyaBleClient(
        "00:11:22:33:44:55",
        TuyaBleCredentials("device", "uuid", "1234567890abcdef"),
    )
    sent: list[tuple[int, bytes]] = []

    async def fake_request(code: int, data: bytes, **_kwargs) -> _Frame:
        sent.append((code, data))
        return _Frame(1, 0, code, b"\x00")

    monkeypatch.setattr(client, "_request", fake_request)
    asyncio.run(client.write_string_dp(201, "hello"))

    assert len(sent) == 1
    code, data = sent[0]
    assert code == WRITE_DPS
    assert data == bytes((201, DP_STRING, 5)) + b"hello"


def test_string_dp_rejects_payload_larger_than_protocol_v3_limit() -> None:
    client = TuyaBleClient(
        "00:11:22:33:44:55",
        TuyaBleCredentials("device", "uuid", "1234567890abcdef"),
    )
    with pytest.raises(ValueError, match="maximum is 255"):
        asyncio.run(client.write_string_dp(201, "x" * 256))


def test_bound_advertisement_uuid_can_identify_device_without_mac() -> None:
    uuid = "8d1632d5example"
    product_record = b"bound-product-key"
    key = hashlib.md5(product_record).digest()
    encryptor = Cipher(algorithms.AES(key), modes.CBC(key)).encryptor()
    encrypted = (
        encryptor.update(uuid.encode().ljust(16, b"\x00"))
        + encryptor.finalize()
    )
    assert _advertised_uuid(
        b"\x01" + product_record,
        b"\x81\x03\x00\x00\x0c\x00" + encrypted,
    ) == uuid


def test_credentials_from_env_requires_all_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "TUYA_IR_DEVICE_ID",
        "TUYA_IR_BLE_UUID",
        "TUYA_IR_BLE_LOCAL_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(TuyaBleError, match="TUYA_IR_BLE_UUID"):
        TuyaBleCredentials.from_env()


def test_credentials_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TUYA_IR_DEVICE_ID", "device")
    monkeypatch.setenv("TUYA_IR_BLE_UUID", "uuid")
    monkeypatch.setenv("TUYA_IR_BLE_LOCAL_KEY", "local-key")
    assert TuyaBleCredentials.from_env() == TuyaBleCredentials(
        "device", "uuid", "local-key"
    )


def test_ir_control_writes_compact_dp201(monkeypatch: pytest.MonkeyPatch) -> None:
    client = TuyaBleClient(
        "00:11:22:33:44:55",
        TuyaBleCredentials("device", "uuid", "1234567890abcdef"),
    )
    sent: list[tuple[int, str]] = []

    async def fake_write(dp_id: int, value: str) -> None:
        sent.append((dp_id, value))

    monkeypatch.setattr(client, "write_string_dp", fake_write)
    asyncio.run(client.write_ir_control({"control": "study_exit"}))
    assert sent == [(DP_IR_SEND, '{"control":"study_exit"}')]


def test_ir_control_rejects_missing_control() -> None:
    client = TuyaBleClient(
        "00:11:22:33:44:55",
        TuyaBleCredentials("device", "uuid", "1234567890abcdef"),
    )
    with pytest.raises(ValueError, match="control"):
        asyncio.run(client.write_ir_control({"head": "x"}))


def test_learn_ir_exits_study_mode_after_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    client = TuyaBleClient(
        "00:11:22:33:44:55",
        TuyaBleCredentials("device", "uuid", "1234567890abcdef"),
    )
    calls: list[str] = []

    async def start() -> None:
        calls.append("start")

    async def wait(_dp_id: int, *, timeout: float) -> str:
        calls.append(f"wait:{timeout:g}")
        return "learned-code"

    async def stop() -> None:
        calls.append("stop")

    monkeypatch.setattr(client, "study_start", start)
    monkeypatch.setattr(client, "wait_for_datapoint", wait)
    monkeypatch.setattr(client, "study_exit", stop)
    assert asyncio.run(client.learn_ir(timeout=12)) == "learned-code"
    assert calls == ["start", "wait:12", "stop"]


def test_learn_ir_exits_study_mode_after_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    client = TuyaBleClient(
        "00:11:22:33:44:55",
        TuyaBleCredentials("device", "uuid", "1234567890abcdef"),
    )
    calls: list[str] = []

    async def start() -> None:
        calls.append("start")

    async def wait(_dp_id: int, *, timeout: float) -> str:
        calls.append(f"wait:{timeout:g}")
        raise TuyaBleError("capture timed out")

    async def stop() -> None:
        calls.append("stop")

    monkeypatch.setattr(client, "study_start", start)
    monkeypatch.setattr(client, "wait_for_datapoint", wait)
    monkeypatch.setattr(client, "study_exit", stop)
    with pytest.raises(TuyaBleError, match="capture timed out"):
        asyncio.run(client.learn_ir(timeout=5))
    assert calls == ["start", "wait:5", "stop"]
