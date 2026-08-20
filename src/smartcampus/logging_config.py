from __future__ import annotations

from contextlib import contextmanager, redirect_stdout
import ctypes
import importlib
import io
import logging
import os
import sys
import tempfile
from typing import Iterator


_ORT_DRM_WARNING_MARKERS = (
    "device_discovery.cc",
    "/sys/class/drm/card",
    "/device/vendor",
)
_INSIGHTFACE_STARTUP_PREFIXES = (
    "Applied providers:",
    "find model:",
    "model ignore:",
    "set det-size:",
)


def configure_application_logging() -> None:
    """Install one concise, operator-oriented logging format for desktop runs."""
    level_name = os.environ.get("SMARTCAMPUS_LOG_LEVEL", "INFO").strip().upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _flush_native_stderr() -> None:
    try:
        ctypes.CDLL(None).fflush(None)
    except Exception:
        pass
    try:
        sys.stderr.flush()
    except Exception:
        pass


@contextmanager
def _capture_native_stderr() -> Iterator[object | None]:
    """Temporarily capture fd 2 so native-library startup diagnostics can be classified."""
    if os.name != "posix":
        yield None
        return
    saved_fd = os.dup(2)
    with tempfile.TemporaryFile(mode="w+b") as captured:
        try:
            _flush_native_stderr()
            os.dup2(captured.fileno(), 2)
            yield captured
        finally:
            _flush_native_stderr()
            os.dup2(saved_fd, 2)
            os.close(saved_fd)


def preload_onnxruntime() -> object:
    """Import ORT once and demote its known harmless Jetson DRM probe warning.

    Some Jetson images expose a DRM card without the PCI-style ``vendor`` file
    ONNX Runtime probes. GPU providers remain usable, but ORT writes a warning
    directly to native stderr before Python logging exists. Unknown diagnostics
    are replayed unchanged.
    """
    output = ""
    with _capture_native_stderr() as captured:
        module = importlib.import_module("onnxruntime")
        # The import-time DRM probe is captured above. Keep later provider
        # discovery from printing the same known Jetson warning again while
        # preserving errors; provider fallback is checked explicitly where
        # the SCRFD session is created.
        set_severity = getattr(module, "set_default_logger_severity", None)
        if callable(set_severity):
            set_severity(3)
        if captured is not None:
            _flush_native_stderr()
            captured.seek(0)
            output = captured.read().decode("utf-8", errors="replace")
    for line in output.splitlines():
        if all(marker in line for marker in _ORT_DRM_WARNING_MARKERS):
            logging.getLogger(__name__).debug(
                "ONNX Runtime ignored a non-PCI DRM node during GPU discovery"
            )
        else:
            print(line, file=sys.stderr)
    return module


@contextmanager
def concise_insightface_startup() -> Iterator[None]:
    """Hide InsightFace's provider-option dump while preserving unknown output."""
    captured = io.StringIO()
    with redirect_stdout(captured):
        yield
    for line in captured.getvalue().splitlines():
        if line.startswith(_INSIGHTFACE_STARTUP_PREFIXES):
            logging.getLogger(__name__).debug("InsightFace startup: %s", line)
        else:
            print(line)
