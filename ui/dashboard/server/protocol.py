from __future__ import annotations

import struct


STREAM_MAGIC = b"SCJF"
STREAM_VERSION = 2
# magic, version, sequence, frame index, captured ns, published ns,
# source age at server send time, jpeg bytes
STREAM_HEADER = struct.Struct("!4sB3xQQQQQI")

VIDEO_STREAM_MAGIC = b"SCVF"
VIDEO_STREAM_VERSION = 1
VIDEO_PACKET_INIT = 0
VIDEO_PACKET_FRAGMENT = 1
# magic, version, packet kind, fragment sequence, last frame index,
# last captured ns, source age at server send time, frame count, payload bytes
VIDEO_STREAM_HEADER = struct.Struct("!4sBB2xQQQQII")
VIDEO_MIME = 'video/mp4; codecs="avc1.42C01F"'


def read_exact(response, size: int) -> bytes:
    """Read one complete header or frame from a streamed response."""
    payload = bytearray()
    while len(payload) < size:
        chunk = response.read(size - len(payload))
        if not chunk:
            raise EOFError("preview stream closed")
        payload.extend(chunk)
    return bytes(payload)
