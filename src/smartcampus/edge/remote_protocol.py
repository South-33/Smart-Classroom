from __future__ import annotations

import struct


STREAM_MAGIC = b"SCJF"
STREAM_VERSION = 1
# magic, version, sequence, frame index, captured ns, published ns, jpeg bytes
STREAM_HEADER = struct.Struct("!4sB3xQQQQI")
