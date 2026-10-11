from __future__ import annotations

import math
import json

import msgpack
import numpy as np

from pipeline.production.recording.ipc import (
    LEGACY_JSON_VERSION,
    VERSION,
    RecordingStreamReader,
    RecordingStreamWriter,
    _decode_metadata,
    _encode_metadata,
)


def test_recording_ipc_keeps_frame_and_metadata_atomic(tmp_path):
    writer = RecordingStreamWriter(
        "A",
        ipc_dir=tmp_path,
        max_width=32,
        max_height=24,
    )
    reader = RecordingStreamReader("A", ipc_dir=tmp_path)
    try:
        first = np.full((24, 32, 3), 11, dtype=np.uint8)
        writer.publish(
            first,
            frame_index=101,
            captured_at_ns=1_000,
            metadata={"source_frame_size": [1920, 1080], "tracks": [{"track_id": 7}]},
        )
        item = reader.read()
        assert item is not None
        assert item.frame_index == 101
        assert item.captured_at_ns == 1_000
        assert item.metadata["tracks"][0]["track_id"] == 7
        assert np.array_equal(item.frame, first)

        assert reader.read(after_sequence=item.sequence) is None

        second = np.full((24, 32, 3), 23, dtype=np.uint8)
        writer.publish(
            second,
            frame_index=102,
            captured_at_ns=2_000,
            metadata={"source_frame_size": [1920, 1080], "tracks": [{"track_id": 8}]},
        )
        updated = reader.read(after_sequence=item.sequence)
        assert updated is not None
        assert updated.frame_index == 102
        assert updated.metadata["tracks"][0]["track_id"] == 8
        assert np.array_equal(updated.frame, second)
        # The shared slots may be reused while the recorder still owns a frame.
        writer.publish(second + 1, frame_index=103, captured_at_ns=3_000, metadata={})
        writer.publish(second + 2, frame_index=104, captured_at_ns=4_000, metadata={})
        assert np.array_equal(item.frame, first)
        assert np.array_equal(updated.frame, second)
        assert not item.frame.flags.writeable
    finally:
        reader.close()
        writer.close()


def test_recording_ipc_rejects_metadata_overflow(tmp_path):
    writer = RecordingStreamWriter(
        "B",
        ipc_dir=tmp_path,
        max_width=8,
        max_height=8,
        max_metadata_bytes=32,
    )
    try:
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        try:
            writer.publish(
                frame,
                frame_index=1,
                captured_at_ns=1,
                metadata={"oversized": "x" * 100},
            )
        except ValueError as exc:
            assert "metadata" in str(exc).lower()
        else:
            raise AssertionError("Expected oversized recording metadata to fail closed")
    finally:
        writer.close()


def test_recording_ipc_msgpack_keeps_nested_unicode_and_numeric_values(tmp_path):
    writer = RecordingStreamWriter("A", ipc_dir=tmp_path, max_width=8, max_height=8)
    reader = RecordingStreamReader("A", ipc_dir=tmp_path)
    metadata = {
        "label": "សាលា",
        "track": {
            "score": 0.1234567890123456,
            "visible": True,
            "reason": None,
            "points": [[1.25, 2.5], [3.75, 4.0]],
        },
    }
    try:
        writer.publish(
            np.zeros((8, 8, 3), dtype=np.uint8),
            frame_index=1,
            captured_at_ns=1,
            metadata=metadata,
        )
        item = reader.read()
        assert item is not None
        assert item.metadata == metadata
    finally:
        reader.close()
        writer.close()


def test_recording_ipc_msgpack_preserves_nonfinite_floats(tmp_path):
    writer = RecordingStreamWriter("A", ipc_dir=tmp_path, max_width=8, max_height=8)
    reader = RecordingStreamReader("A", ipc_dir=tmp_path)
    try:
        writer.publish(
            np.zeros((8, 8, 3), dtype=np.uint8),
            frame_index=1,
            captured_at_ns=1,
            metadata={"nan": float("nan"), "positive_infinity": float("inf")},
        )
        item = reader.read()
        assert item is not None
        assert math.isnan(item.metadata["nan"])
        assert math.isinf(item.metadata["positive_infinity"])
        assert item.metadata["positive_infinity"] > 0
    finally:
        reader.close()
        writer.close()


def test_recording_ipc_v2_metadata_roundtrip_preserves_python_scalars() -> None:
    metadata = {
        "unicode": "សាលា",
        "none": None,
        "bool": True,
        "int": 7,
        "float": 0.1234567890123456,
        "tuple": (1.0, 2.0),
        "nan": float("nan"),
        "positive_infinity": float("inf"),
        "negative_infinity": float("-inf"),
    }
    decoded = _decode_metadata(VERSION, _encode_metadata(metadata))
    assert decoded["unicode"] == metadata["unicode"]
    assert decoded["none"] is None
    assert decoded["bool"] is True
    assert decoded["int"] == 7
    assert decoded["float"] == metadata["float"]
    assert decoded["tuple"] == [1.0, 2.0]
    assert math.isnan(decoded["nan"])
    assert decoded["positive_infinity"] == float("inf")
    assert decoded["negative_infinity"] == float("-inf")


def test_recording_ipc_reader_keeps_v1_json_metadata_compatibility() -> None:
    metadata = {"label": "legacy", "nan": float("nan"), "points": [1.0, 2.0]}
    payload = json.dumps(metadata, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    decoded = _decode_metadata(LEGACY_JSON_VERSION, payload)
    assert decoded["label"] == "legacy"
    assert math.isnan(decoded["nan"])
    assert decoded["points"] == [1.0, 2.0]


def test_recording_ipc_msgpack_payload_is_regular_messagepack() -> None:
    payload = _encode_metadata({"tracks": [{"track_id": 7}]})
    assert msgpack.unpackb(payload, raw=False) == {"tracks": [{"track_id": 7}]}
