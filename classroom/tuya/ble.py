"""Minimal Tuya BLE client for the classroom IR hub.

The wire framing and handshake are adapted from ``tuya-ble-sdk`` 0.1.4
(MIT, Copyright (c) 2026 Rodrigo Roque @roquerodrigo). SmartCampus keeps only
the operations it needs: pair, status, and the protocol-v3 string DP write
verified against IR 5.

MIT permission notice for the adapted portions:
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions: the above copyright
notice and this permission notice shall be included in all copies or
substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS",
WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import hashlib
import json
import os
import secrets
from struct import pack, unpack
import time
from typing import Any

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes


SERVICE_UUID = "0000a201-0000-1000-8000-00805f9b34fb"
NOTIFY_UUID = "00002b10-0000-1000-8000-00805f9b34fb"
WRITE_UUID = "00002b11-0000-1000-8000-00805f9b34fb"
MANUFACTURER_DATA_ID = 0x07D0
GATT_MTU = 20

DEVICE_INFO = 0x0000
PAIR = 0x0001
WRITE_DPS = 0x0002
DEVICE_STATUS = 0x0003
RECEIVE_DP = 0x8001
RECEIVE_TIME_DP = 0x8003
RECEIVE_TIME1_REQ = 0x8011
RECEIVE_TIME2_REQ = 0x8012

DP_RAW = 0
DP_BOOL = 1
DP_VALUE = 2
DP_STRING = 3
DP_ENUM = 4
DP_BITMAP = 5
DP_IR_SEND = 201
DP_IR_LEARNED = 202

LOGIN_SECURITY = 0x04
SESSION_SECURITY = 0x05


class TuyaBleError(RuntimeError):
    """Raised when the local Tuya BLE path cannot complete safely."""


@dataclass(frozen=True)
class TuyaBleCredentials:
    device_id: str
    uuid: str
    local_key: str

    @classmethod
    def from_env(cls) -> "TuyaBleCredentials":
        names = {
            "device_id": "TUYA_IR_DEVICE_ID",
            "uuid": "TUYA_IR_BLE_UUID",
            "local_key": "TUYA_IR_BLE_LOCAL_KEY",
        }
        values: dict[str, str] = {}
        missing: list[str] = []
        for field, name in names.items():
            value = os.environ.get(name, "").strip()
            if value:
                values[field] = value
            else:
                missing.append(name)
        if missing:
            raise TuyaBleError(
                "missing local Tuya BLE configuration: " + ", ".join(missing)
            )
        return cls(**values)


@dataclass(frozen=True)
class _Frame:
    sequence: int
    response_to: int
    code: int
    data: bytes


def _crc16(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            carry = crc & 1
            crc >>= 1
            if carry:
                crc ^= 0xA001
    return crc


def _pack_varint(value: int) -> bytes:
    if value < 0:
        raise ValueError("Tuya BLE varint cannot be negative")
    out = bytearray()
    while True:
        current = value & 0x7F
        value >>= 7
        if value:
            current |= 0x80
        out.append(current)
        if not value:
            return bytes(out)


def _unpack_varint(data: bytes, start: int = 0) -> tuple[int, int]:
    value = 0
    for offset in range(5):
        pos = start + offset
        if pos >= len(data):
            raise TuyaBleError("truncated Tuya BLE varint")
        current = data[pos]
        value |= (current & 0x7F) << (offset * 7)
        if not current & 0x80:
            return value, pos + 1
    raise TuyaBleError("invalid Tuya BLE varint")


def _encode_frame(
    frame: _Frame,
    *,
    key: bytes,
    security_flag: int,
    protocol_version: int,
) -> list[bytes]:
    raw = bytearray(pack(">IIHH", frame.sequence, frame.response_to, frame.code, len(frame.data)))
    raw += frame.data
    raw += pack(">H", _crc16(raw))
    while len(raw) % 16:
        raw.append(0)

    iv = secrets.token_bytes(16)
    encryptor = Cipher(algorithms.AES(key), modes.CBC(iv)).encryptor()
    encrypted = (
        bytes((security_flag,))
        + iv
        + encryptor.update(bytes(raw))
        + encryptor.finalize()
    )

    packets: list[bytes] = []
    position = 0
    packet_number = 0
    while position < len(encrypted):
        prefix = bytearray(_pack_varint(packet_number))
        if packet_number == 0:
            prefix += _pack_varint(len(encrypted))
            prefix.append(protocol_version << 4)
        chunk_size = GATT_MTU - len(prefix)
        prefix += encrypted[position : position + chunk_size]
        packets.append(bytes(prefix))
        position += chunk_size
        packet_number += 1
    return packets


def _decode_frame(payload: bytes, *, login_key: bytes, session_key: bytes | None) -> _Frame:
    if len(payload) < 33:
        raise TuyaBleError("short Tuya BLE encrypted frame")
    security_flag = payload[0]
    if security_flag == LOGIN_SECURITY:
        key = login_key
    elif security_flag == SESSION_SECURITY and session_key is not None:
        key = session_key
    else:
        raise TuyaBleError(f"unsupported Tuya BLE security flag {security_flag}")
    iv = payload[1:17]
    encrypted = payload[17:]
    if len(encrypted) % 16:
        raise TuyaBleError("misaligned Tuya BLE ciphertext")
    decryptor = Cipher(algorithms.AES(key), modes.CBC(iv)).decryptor()
    raw = decryptor.update(encrypted) + decryptor.finalize()
    if len(raw) < 14:
        raise TuyaBleError("short Tuya BLE plaintext frame")
    sequence, response_to, code, length = unpack(">IIHH", raw[:12])
    data_end = 12 + length
    if data_end + 2 > len(raw):
        raise TuyaBleError("truncated Tuya BLE plaintext frame")
    expected_crc = unpack(">H", raw[data_end : data_end + 2])[0]
    if _crc16(raw[:data_end]) != expected_crc:
        raise TuyaBleError("Tuya BLE frame CRC mismatch")
    return _Frame(sequence, response_to, code, bytes(raw[12:data_end]))


def _decode_dp_records(data: bytes) -> dict[int, Any]:
    result: dict[int, Any] = {}
    pos = 0
    while len(data) - pos >= 3:
        dp_id, dp_type, length = data[pos], data[pos + 1], data[pos + 2]
        pos += 3
        end = pos + length
        if end > len(data):
            raise TuyaBleError("truncated Tuya BLE datapoint report")
        raw = data[pos:end]
        pos = end
        if dp_type in (DP_RAW, DP_BITMAP):
            value: Any = bytes(raw)
        elif dp_type == DP_BOOL:
            value = bool(int.from_bytes(raw, "big"))
        elif dp_type in (DP_VALUE, DP_ENUM):
            value = int.from_bytes(raw, "big", signed=True)
        elif dp_type == DP_STRING:
            value = raw.decode("utf-8")
        else:
            raise TuyaBleError(f"unknown Tuya BLE datapoint type {dp_type}")
        result[dp_id] = value
    return result


class TuyaBleClient:
    """Short-lived BLE session for one already-bound Tuya device."""

    def __init__(
        self,
        address: str | None,
        credentials: TuyaBleCredentials,
        *,
        scan_timeout: float = 10.0,
        response_timeout: float = 10.0,
    ) -> None:
        local_key = credentials.local_key.encode("utf-8")
        if len(local_key) < 6:
            raise ValueError("Tuya local key must contain at least 6 bytes")
        self.address = str(address or "").strip() or None
        self.credentials = credentials
        self.scan_timeout = scan_timeout
        self.response_timeout = response_timeout
        self._local_key = local_key[:6]
        self._login_key = hashlib.md5(self._local_key).digest()
        self._session_key: bytes | None = None
        self._protocol_version = 2
        self._sequence = 1
        self._pending: dict[int, asyncio.Future[_Frame]] = {}
        self._reports: dict[int, Any] = {}
        self._client: Any = None
        self._input = bytearray()
        self._expected_packet = 0
        self._expected_length = 0
        self._reply_tasks: set[asyncio.Task[None]] = set()

    async def __aenter__(self) -> "TuyaBleClient":
        await self.connect()
        return self

    async def __aexit__(self, _type, _value, _traceback) -> None:
        await self.disconnect()

    async def connect(self) -> None:
        try:
            from bleak import BleakClient, BleakScanner
        except ImportError as exc:  # pragma: no cover - environment guard
            raise TuyaBleError("Bleak is required for local Tuya BLE control") from exc

        if self.address:
            device = await BleakScanner.find_device_by_address(
                self.address,
                timeout=self.scan_timeout,
            )
        else:
            device = await _find_device_by_uuid(
                BleakScanner,
                self.credentials.uuid,
                timeout=self.scan_timeout,
            )
        if device is None:
            raise TuyaBleError("classroom IR hub was not found over Bluetooth")
        client = BleakClient(device)
        try:
            await asyncio.wait_for(client.connect(), timeout=self.scan_timeout)
            await client.start_notify(NOTIFY_UUID, self._notification)
        except Exception as exc:
            try:
                await client.disconnect()
            except Exception:
                pass
            raise TuyaBleError(f"failed to connect to classroom IR hub over Bluetooth: {exc}") from exc
        self._client = client
        try:
            info = await self._request(DEVICE_INFO, b"", login=True)
            if len(info.data) < 46:
                raise TuyaBleError("Tuya BLE device-info response is too short")
            self._protocol_version = info.data[2]
            srand = info.data[6:12]
            self._session_key = hashlib.md5(self._local_key + srand).digest()
            pairing = bytearray()
            pairing += self.credentials.uuid.encode("utf-8")
            pairing += self._local_key
            pairing += self.credentials.device_id.encode("utf-8")
            if len(pairing) > 44:
                raise TuyaBleError("Tuya BLE pairing identity exceeds 44 bytes")
            pairing += bytes(44 - len(pairing))
            reply = await self._request(PAIR, bytes(pairing))
            if reply.data and reply.data[0] not in (0, 2):
                raise TuyaBleError(f"Tuya BLE pairing failed with code {reply.data[0]}")
        except Exception:
            await self.disconnect()
            raise

    async def disconnect(self) -> None:
        for task in tuple(self._reply_tasks):
            task.cancel()
        self._reply_tasks.clear()
        for pending in self._pending.values():
            pending.cancel()
        self._pending.clear()
        client, self._client = self._client, None
        self._session_key = None
        self._sequence = 1
        self._reset_input()
        if client is not None:
            try:
                await asyncio.wait_for(client.disconnect(), timeout=5.0)
            except Exception:
                pass

    async def read_status(self, *, settle_seconds: float = 1.0) -> dict[int, Any]:
        self._reports = {}
        reply = await self._request(DEVICE_STATUS, b"")
        if reply.data and reply.data[0] != 0:
            raise TuyaBleError(f"Tuya BLE status request failed with code {reply.data[0]}")
        await asyncio.sleep(settle_seconds)
        return dict(self._reports)

    async def write_string_dp(self, dp_id: int, value: str) -> None:
        """Write one protocol-v3 string datapoint and require its acknowledgement."""
        raw = value.encode("utf-8")
        if not 0 <= dp_id <= 0xFF:
            raise ValueError("Tuya BLE datapoint id must fit in one byte")
        if len(raw) > 0xFF:
            raise ValueError(
                f"Tuya BLE protocol-v3 datapoint is {len(raw)} bytes; maximum is 255"
            )
        data = bytes((dp_id, DP_STRING, len(raw))) + raw
        reply = await self._request(WRITE_DPS, data)
        if reply.data and reply.data[0] != 0:
            raise TuyaBleError(
                f"Tuya BLE datapoint {dp_id} write failed with code {reply.data[0]}"
            )

    async def write_ir_control(self, payload: dict[str, object]) -> None:
        """Write one IR-hub control object to DP201 without interpreting IR data."""
        control = payload.get("control")
        if not isinstance(control, str) or not control:
            raise ValueError("IR control payload requires a non-empty control field")
        await self.write_string_dp(
            DP_IR_SEND,
            json.dumps(payload, separators=(",", ":")),
        )

    async def study_start(self) -> None:
        """Put the IR hub into receive/learn mode; this does not emit IR."""
        await self.write_ir_control({"control": "study"})

    async def study_exit(self) -> None:
        """Leave IR learn mode; this does not emit IR."""
        await self.write_ir_control({"control": "study_exit"})

    async def wait_for_datapoint(self, dp_id: int, *, timeout: float = 30.0) -> Any:
        """Wait for one unsolicited datapoint report on an open BLE session."""
        if timeout <= 0:
            raise ValueError("datapoint wait timeout must be positive")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            if dp_id in self._reports:
                return self._reports[dp_id]
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TuyaBleError(
                    f"Tuya BLE datapoint {dp_id} was not reported within {timeout:g}s"
                )
            await asyncio.sleep(min(0.05, remaining))

    async def learn_ir(self, *, timeout: float = 30.0) -> str:
        """Capture one learned IR code from DP202, always leaving study mode."""
        self._reports.pop(DP_IR_LEARNED, None)
        await self.study_start()
        try:
            value = await self.wait_for_datapoint(DP_IR_LEARNED, timeout=timeout)
        finally:
            await self.study_exit()
        if not isinstance(value, str) or not value:
            raise TuyaBleError("IR hub reported an invalid learned DP202 value")
        return value

    async def _request(self, code: int, data: bytes, *, login: bool = False) -> _Frame:
        sequence = self._next_sequence()
        future = asyncio.get_running_loop().create_future()
        self._pending[sequence] = future
        try:
            await self._send_frame(code, data, sequence=sequence, login=login)
            return await asyncio.wait_for(future, timeout=self.response_timeout)
        except asyncio.TimeoutError as exc:
            raise TuyaBleError(f"Tuya BLE command 0x{code:04x} was not answered") from exc
        finally:
            self._pending.pop(sequence, None)

    async def _send_frame(
        self,
        code: int,
        data: bytes,
        *,
        sequence: int | None = None,
        response_to: int = 0,
        login: bool = False,
    ) -> None:
        client = self._client
        if client is None:
            raise TuyaBleError("Tuya BLE connection is closed")
        if sequence is None:
            sequence = self._next_sequence()
        key = self._login_key if login else self._session_key
        if key is None:
            raise TuyaBleError("Tuya BLE handshake has not established a session key")
        packets = _encode_frame(
            _Frame(sequence, response_to, code, data),
            key=key,
            security_flag=LOGIN_SECURITY if login else SESSION_SECURITY,
            protocol_version=self._protocol_version,
        )
        try:
            for packet in packets:
                await client.write_gatt_char(WRITE_UUID, packet, response=False)
        except Exception as exc:
            raise TuyaBleError(f"Tuya BLE write failed: {exc}") from exc

    def _next_sequence(self) -> int:
        sequence = self._sequence
        self._sequence += 1
        return sequence

    def _notification(self, _sender: Any, data: bytearray) -> None:
        try:
            packet_number, pos = _unpack_varint(bytes(data), 0)
            if packet_number != self._expected_packet:
                self._reset_input()
                if packet_number != 0:
                    return
            if packet_number == 0:
                self._expected_length, pos = _unpack_varint(bytes(data), pos)
                pos += 1  # protocol version nibble
            self._input += data[pos:]
            self._expected_packet += 1
            if len(self._input) > self._expected_length:
                self._reset_input()
                return
            if len(self._input) == self._expected_length:
                payload = bytes(self._input)
                self._reset_input()
                self._dispatch(_decode_frame(payload, login_key=self._login_key, session_key=self._session_key))
        except Exception:
            self._reset_input()

    def _reset_input(self) -> None:
        self._input = bytearray()
        self._expected_packet = 0
        self._expected_length = 0

    def _dispatch(self, frame: _Frame) -> None:
        pending = self._pending.get(frame.response_to)
        if pending is not None and not pending.done():
            pending.set_result(frame)
            return
        if frame.code == RECEIVE_DP:
            self._reports.update(_decode_dp_records(frame.data))
            self._schedule_reply(frame, b"")
        elif frame.code == RECEIVE_TIME_DP:
            self._schedule_reply(frame, b"")
        elif frame.code == RECEIVE_TIME1_REQ:
            timezone = -int(time.timezone / 36)
            payload = str(int(time.time() * 1000)).encode("ascii") + pack(">h", timezone)
            self._schedule_reply(frame, payload)
        elif frame.code == RECEIVE_TIME2_REQ:
            now = time.localtime()
            timezone = -int(time.timezone / 36)
            self._schedule_reply(
                frame,
                pack(
                    ">BBBBBBBh",
                    now.tm_year % 100,
                    now.tm_mon,
                    now.tm_mday,
                    now.tm_hour,
                    now.tm_min,
                    now.tm_sec,
                    now.tm_wday,
                    timezone,
                ),
            )

    def _schedule_reply(self, frame: _Frame, data: bytes) -> None:
        task = asyncio.create_task(
            self._send_frame(frame.code, data, response_to=frame.sequence)
        )
        self._reply_tasks.add(task)
        task.add_done_callback(self._reply_tasks.discard)


def _advertised_uuid(service_data: bytes, manufacturer_data: bytes) -> str | None:
    """Decrypt the UUID carried by one bound Tuya BLE advertisement."""
    if len(service_data) <= 1 or len(manufacturer_data) <= 6:
        return None
    encrypted = bytes(manufacturer_data[6:])
    if len(encrypted) % 16:
        return None
    key = hashlib.md5(bytes(service_data[1:])).digest()
    try:
        decryptor = Cipher(algorithms.AES(key), modes.CBC(key)).decryptor()
        raw = decryptor.update(encrypted) + decryptor.finalize()
        return raw.rstrip(b"\x00").decode("utf-8")
    except (UnicodeDecodeError, ValueError):
        return None


async def _find_device_by_uuid(scanner_type: Any, uuid: str, *, timeout: float) -> Any | None:
    found: list[Any] = []
    event = asyncio.Event()

    def detect(device: Any, advertisement: Any) -> None:
        service_data = (getattr(advertisement, "service_data", None) or {}).get(SERVICE_UUID)
        manufacturer_data = (getattr(advertisement, "manufacturer_data", None) or {}).get(
            MANUFACTURER_DATA_ID
        )
        if not service_data or not manufacturer_data:
            return
        if _advertised_uuid(bytes(service_data), bytes(manufacturer_data)) == uuid:
            found.append(device)
            event.set()

    scanner = scanner_type(detection_callback=detect, service_uuids=[SERVICE_UUID])
    async with scanner:
        try:
            await asyncio.wait_for(event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            pass
    return found[0] if found else None
