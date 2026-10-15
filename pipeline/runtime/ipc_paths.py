"""Lightweight ownership for the production shared-memory directory."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile


def default_ipc_dir() -> Path:
    """Return the shared directory used by production IPC publishers/readers."""
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK):
        return shm / "smartcampus"
    return Path(tempfile.gettempdir()) / "smartcampus-ipc"
