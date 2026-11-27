"""Small restartable display client for the physical Jetson LCD."""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "."
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ui.terminal.layout import TERMINAL_HEIGHT, TERMINAL_WIDTH  # noqa: E402
from ui.terminal.view import OpenGLTerminalView, TerminalView  # noqa: E402
from ui.terminal.power import DisplayPower  # noqa: E402
from pipeline.runtime.logging_config import configure_application_logging  # noqa: E402
from pipeline.preview.ipc import PreviewStreamReader, default_ipc_dir, read_status


logger = logging.getLogger("smartcampus.terminal")
WINDOW_NAME = "SmartCampus Terminal"
# Status publication is deliberately off the inference thread and can pause
# briefly while it flushes durable attendance/gallery work. The camera preview
# keeps flowing during those pauses, so a short telemetry delay must not make
# the physical terminal tear down its readers and flash PIPELINE OFFLINE.
# Production health uses a separate, stricter freshness check; this grace is
# only for the local display's offline transition.
ENGINE_STALE_SECONDS = 10.0
FRAME_STALE_SECONDS = 2.0
STATUS_POLL_SECONDS = 0.5


class _TerminalWindow(QWidget):
    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 - Qt API
        if event.key() == Qt.Key_Escape or event.text().lower() == "q":
            app = QApplication.instance()
            if app is not None:
                app.quit()
            return
        super().keyPressEvent(event)


def _fullscreen_size(
    app: QApplication,
    fallback_width: int,
    fallback_height: int,
) -> tuple[int, int]:
    """Use the active X11 screen for the physical fullscreen terminal.

    The panel is rotated by xrandr, so its logical Qt geometry is not the
    unrotated mode stored in terminal.env. Falling back keeps headless and
    unusual window-manager sessions usable.
    """
    screen = app.primaryScreen()
    if screen is None:
        return fallback_width, fallback_height
    geometry = screen.geometry()
    if geometry.width() <= 0 or geometry.height() <= 0:
        return fallback_width, fallback_height
    return geometry.width(), geometry.height()


def run_terminal(
    *,
    ipc_dir: Path,
    fullscreen: bool,
    width: int,
    height: int,
    refresh_fps: float,
    renderer: str = "raster",
) -> None:
    readers = {
        slot_id: PreviewStreamReader(slot_id, ipc_dir=ipc_dir)
        for slot_id in ("A", "B")
    }
    latest_sequences = {"A": -1, "B": -1}
    app = QApplication.instance() or QApplication(sys.argv)
    power = DisplayPower() if fullscreen and app.platformName() == "xcb" else None
    window = _TerminalWindow()
    window.setWindowTitle(WINDOW_NAME)
    window.setStyleSheet("background: black;")
    window.setFocusPolicy(Qt.StrongFocus)
    if fullscreen:
        # The physical display is a dedicated appliance surface. A desktop
        # helper that somehow survives the session lockdown must not be able to
        # cover the terminal with an ordinary application window.
        window.setWindowFlag(Qt.FramelessWindowHint, True)
        window.setWindowFlag(Qt.WindowStaysOnTopHint, True)

    requested_width, requested_height = width, height
    if fullscreen:
        width, height = _fullscreen_size(app, width, height)

    layout = QVBoxLayout(window)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    view = (
        OpenGLTerminalView(width=width, height=height)
        if renderer == "gl"
        else TerminalView(width=width, height=height)
    )
    layout.addWidget(view)

    window.resize(width, height)
    if fullscreen:
        window.showFullScreen()
    else:
        window.show()
    window.raise_()
    window.activateWindow()
    window.setFocus()
    if isinstance(view, OpenGLTerminalView):
        app.processEvents()
        if not view.opengl_available():
            logger.error("OpenGL terminal surface unavailable; falling back to raster renderer")
            layout.removeWidget(view)
            view.deleteLater()
            view = TerminalView(width=width, height=height)
            layout.addWidget(view)
            app.processEvents()
    if power is not None:
        # Restore after mapping/activating the window, which can wake X11.
        app.processEvents()
        try:
            power.restore()
        except (OSError, ValueError, RuntimeError):
            logger.exception("Could not restore saved screen power")
    active_renderer = "gl" if isinstance(view, OpenGLTerminalView) else "raster"
    logger.info(
        "Terminal attached to %s at %dx%d (requested %dx%d), renderer=%s; "
        "Esc or q closes only this client",
        ipc_dir,
        width,
        height,
        requested_width,
        requested_height,
        active_renderer,
    )

    refresh_interval_ms = max(16, round(1000.0 / max(1.0, min(60.0, refresh_fps))))
    last_status_check: float | None = None
    status: dict[str, Any] | None = None
    engine_pid: int | None = None
    engine_running = False

    def reset_preview_state() -> None:
        nonlocal latest_sequences
        for reader in readers.values():
            reader.close()
        latest_sequences = {"A": -1, "B": -1}

    def refresh() -> None:
        nonlocal last_status_check, status, engine_pid, engine_running

        now = time.monotonic()
        if power is not None:
            interval_ms = power.refresh_interval_ms(refresh_interval_ms)
            if timer.interval() != interval_ms:
                timer.setInterval(interval_ms)
        if last_status_check is None or now - last_status_check >= STATUS_POLL_SECONDS:
            status = read_status(
                ipc_dir=ipc_dir,
                max_age_seconds=ENGINE_STALE_SECONDS,
            )
            last_status_check = now
            current_pid = (
                int(status["pid"])
                if status is not None and status.get("pid") is not None
                else None
            )
            if current_pid != engine_pid:
                engine_pid = current_pid
                reset_preview_state()
            current_running = status is not None and status.get("state") in {
                "starting",
                "running",
            }
            if current_running != engine_running:
                engine_running = current_running
                if not engine_running:
                    reset_preview_state()
                    message = (
                        "PIPELINE STARTING"
                        if status and status.get("state") == "starting"
                        else "PIPELINE OFFLINE"
                    )
                    view.set_camera_message(message)
                else:
                    view.set_camera_message("WAITING FOR CAMERA FRAMES")
            view.set_status(status)
            if power is not None:
                try:
                    power.follow_activity(status)
                except (OSError, ValueError, RuntimeError):
                    logger.exception("Could not update activity-based screen power")

        if engine_running:
            for slot_id, reader in readers.items():
                payload = reader.read(after_sequence=latest_sequences[slot_id])
                if (
                    payload is None
                    or payload.age_seconds > FRAME_STALE_SECONDS
                    or payload.sequence == latest_sequences[slot_id]
                ):
                    continue
                latest_sequences[slot_id] = payload.sequence
                view.set_camera_frame(slot_id, payload.frame)

    timer = QTimer(window)
    timer.timeout.connect(refresh)
    timer.start(refresh_interval_ms)
    refresh()
    try:
        app.exec()
    finally:
        timer.stop()
        for reader in readers.values():
            reader.close()
        window.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the SmartCampus physical terminal UI"
    )
    parser.add_argument("--ipc-dir", type=Path, default=default_ipc_dir())
    parser.add_argument("--no-fullscreen", action="store_true")
    parser.add_argument("--width", type=int, default=TERMINAL_WIDTH)
    parser.add_argument("--height", type=int, default=TERMINAL_HEIGHT)
    parser.add_argument("--refresh-fps", type=float, default=30.0)
    parser.add_argument(
        "--renderer",
        choices=("raster", "gl"),
        default=os.environ.get("SMARTCAMPUS_TERMINAL_RENDERER", "raster"),
        help="Camera presentation backend. Raster is selected for display stability; GL is an explicit diagnostic override.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_application_logging()
    if min(args.width, args.height) <= 0:
        raise SystemExit("Terminal width and height must be positive")
    run_terminal(
        ipc_dir=args.ipc_dir.expanduser().resolve(),
        fullscreen=not args.no_fullscreen,
        width=args.width,
        height=args.height,
        refresh_fps=args.refresh_fps,
        renderer=args.renderer,
    )


if __name__ == "__main__":
    main()
