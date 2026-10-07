from __future__ import annotations

import struct


STREAM_MAGIC = b"SCJF"
STREAM_VERSION = 2
# magic, version, sequence, frame index, captured ns, published ns,
# source age at server send time, jpeg bytes
STREAM_HEADER = struct.Struct("!4sB3xQQQQQI")


def read_exact(response, size: int) -> bytes:
    """Read one complete header or frame from a streamed response."""
    payload = bytearray()
    while len(payload) < size:
        chunk = response.read(size - len(payload))
        if not chunk:
            raise EOFError("preview stream closed")
        payload.extend(chunk)
    return bytes(payload)
