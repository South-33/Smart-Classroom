from __future__ import annotations

import math

import msgpack
import numpy as np

from pipeline.recording.ipc import (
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
    decoded = _decode_metadata(_encode_metadata(metadata))
    assert decoded["unicode"] == metadata["unicode"]
    assert decoded["none"] is None
    assert decoded["bool"] is True
    assert decoded["int"] == 7
    assert decoded["float"] == metadata["float"]
    assert decoded["tuple"] == [1.0, 2.0]
    assert math.isnan(decoded["nan"])
    assert decoded["positive_infinity"] == float("inf")
    assert decoded["negative_infinity"] == float("-inf")


def test_recording_ipc_msgpack_payload_is_regular_messagepack() -> None:
    payload = _encode_metadata({"tracks": [{"track_id": 7}]})
    assert msgpack.unpackb(payload, raw=False) == {"tracks": [{"track_id": 7}]}


def test_lookback_expands_the_original_evidence_after_both_ipc_slots_wrap(tmp_path):
    writer = RecordingStreamWriter("B", ipc_dir=tmp_path, max_width=8, max_height=8)
    reader = RecordingStreamReader("B", ipc_dir=tmp_path)
    try:
        pixels = np.full((8, 8, 3), 42, dtype=np.uint8)
        controls = {
            "engine_run_id": "one", "dispatch_id": "one:1",
            "request_token": 2**54 + 1, "recording_available": False,
        }
        metadata = {
            "tracks": [{"track_id": i, "pose_keypoints": [[i, 8.5, 0.75]] * 17} for i in range(12)],
            "subframes": [{"frame_index": 3, "tracks": [{"track_id": 9}]}],
            **controls,
            "future_field": {"label": "sample", "valid": None},
        }
        writer.publish(pixels, frame_index=4, captured_at_ns=100, metadata=metadata)
        item = reader.read(allocate_reusable=True, for_lookback=True)
        assert item is not None and item.metadata == controls
        for i in (5, 6):
            writer.publish(pixels + i, frame_index=i, captured_at_ns=200, metadata={})
        expanded = item.for_writer()
        assert expanded.metadata == metadata
        assert expanded.frame is item.frame and np.array_equal(expanded.frame, pixels)
        assert expanded.frame_index == 4 and expanded.captured_at_ns == 100
        assert expanded.for_writer() is expanded
    finally:
        reader.close()
        writer.close()


def test_lookback_rejects_truncated_or_trailing_metadata(tmp_path, monkeypatch):
    from pipeline.recording import ipc

    writer = RecordingStreamWriter("B", ipc_dir=tmp_path, max_width=8, max_height=8)
    reader = RecordingStreamReader("B", ipc_dir=tmp_path)
    try:
        valid = _encode_metadata({"tracks": [{"label": "x" * 1500}], "dispatch_id": "d"})
        for payload in (valid[:-1], valid + b"extra"):
            monkeypatch.setattr(ipc, "_encode_metadata", lambda _: payload)
            writer.publish(np.zeros((8, 8, 3), dtype=np.uint8), frame_index=1, captured_at_ns=1, metadata={})
            assert reader.read(for_lookback=True) is None
    finally:
        reader.close()
        writer.close()
