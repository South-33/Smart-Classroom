"""Small restartable display client for the physical Jetson LCD."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
import time
from typing import Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "pipeline" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.edge.kiosk_layout import KIOSK_HEIGHT, KIOSK_WIDTH  # noqa: E402
from smartcampus.edge.kiosk_view import KioskView  # noqa: E402
from smartcampus.logging_config import configure_application_logging  # noqa: E402
from smartcampus.preview_ipc import (  # noqa: E402
    PreviewStreamReader,
    default_ipc_dir,
    read_status,
)


logger = logging.getLogger("smartcampus.kiosk")
WINDOW_NAME = "SmartCampus Kiosk"
ENGINE_STALE_SECONDS = 2.0
FRAME_STALE_SECONDS = 2.0
STATUS_POLL_SECONDS = 0.5


class _KioskWindow(QWidget):
    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 - Qt API
        if event.key() == Qt.Key_Escape or event.text().lower() == "q":
            app = QApplication.instance()
            if app is not None:
                app.quit()
            return
        super().keyPressEvent(event)


def run_kiosk(
    *,
    ipc_dir: Path,
    fullscreen: bool,
    width: int,
    height: int,
    refresh_fps: float,
) -> None:
    readers = {
        slot_id: PreviewStreamReader(slot_id, ipc_dir=ipc_dir)
        for slot_id in ("A", "B")
    }
    latest_sequences = {"A": -1, "B": -1}
    app = QApplication.instance() or QApplication(sys.argv)
    window = _KioskWindow()
    window.setWindowTitle(WINDOW_NAME)
    window.setStyleSheet("background: black;")
    window.setFocusPolicy(Qt.StrongFocus)

    layout = QVBoxLayout(window)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    view = KioskView(width=width, height=height)
    layout.addWidget(view)

    window.resize(width, height)
    if fullscreen:
        window.showFullScreen()
    else:
        window.show()
    window.raise_()
    window.activateWindow()
    window.setFocus()
    logger.info(
        "Kiosk attached to %s at %dx%d; Esc or q closes only this client",
        ipc_dir,
        width,
        height,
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

        view.set_status(status)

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
        description="Display the detached SmartCampus engine on the physical LCD"
    )
    parser.add_argument("--ipc-dir", type=Path, default=default_ipc_dir())
    parser.add_argument("--no-fullscreen", action="store_true")
    parser.add_argument("--width", type=int, default=KIOSK_WIDTH)
    parser.add_argument("--height", type=int, default=KIOSK_HEIGHT)
    parser.add_argument("--refresh-fps", type=float, default=24.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_application_logging()
    if min(args.width, args.height) <= 0:
        raise SystemExit("Kiosk width and height must be positive")
    run_kiosk(
        ipc_dir=args.ipc_dir.expanduser().resolve(),
        fullscreen=not args.no_fullscreen,
        width=args.width,
        height=args.height,
        refresh_fps=args.refresh_fps,
    )


if __name__ == "__main__":
    main()
