"""Small restartable display client for the physical Jetson LCD."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QKeyEvent, QPixmap
from PySide6.QtWidgets import QApplication, QLabel

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "pipeline" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.edge.kiosk_layout import (  # noqa: E402
    attendance_canvas,
    attendance_labels,
    KIOSK_HEIGHT,
    KIOSK_WIDTH,
    attendance_signature,
    fit_on_canvas,
    portrait_attendance_height,
    portrait_canvas,
    rotate_canvas,
    status_canvas,
)
from smartcampus.edge.profile_images import (  # noqa: E402
    load_profile_images,
    profile_image_directory_signature,
)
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


class _KioskWindow(QLabel):
    """Tiny Qt presenter; rendering remains in the shared kiosk_layout module."""

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 - Qt API
        if event.key() == Qt.Key_Escape or event.text().lower() == "q":
            app = QApplication.instance()
            if app is not None:
                app.quit()
            return
        super().keyPressEvent(event)


def _pixmap(frame: np.ndarray) -> QPixmap:
    height, width = frame.shape[:2]
    image = QImage(
        frame.data,
        width,
        height,
        int(frame.strides[0]),
        QImage.Format_BGR888,
    )
    return QPixmap.fromImage(image)


def run_kiosk(
    *,
    ipc_dir: Path,
    fullscreen: bool,
    width: int,
    height: int,
    rotation: int,
    refresh_fps: float,
) -> None:
    readers = {
        slot_id: PreviewStreamReader(slot_id, ipc_dir=ipc_dir)
        for slot_id in ("A", "B")
    }
    latest_frames: dict[str, np.ndarray | None] = {"A": None, "B": None}
    latest_sequences = {"A": -1, "B": -1}
    app = QApplication.instance() or QApplication(sys.argv)
    window = _KioskWindow()
    window.setWindowTitle(WINDOW_NAME)
    window.setAlignment(Qt.AlignCenter)
    window.setStyleSheet("background: black;")
    window.setFocusPolicy(Qt.StrongFocus)
    if fullscreen:
        window.showFullScreen()
    else:
        window.resize(width, height)
        window.show()
    window.raise_()
    window.activateWindow()
    window.setFocus()
    logger.info(
        "Kiosk attached to %s at %dx%d rotation=%d; Esc or q closes only this client",
        ipc_dir,
        width,
        height,
        rotation,
    )
    refresh_interval_ms = max(16, round(1000.0 / max(1.0, min(60.0, refresh_fps))))
    previous_render_signature: tuple[Any, ...] | None = None
    attendance_cache_signature: tuple[Any, ...] | None = None
    attendance_cache: np.ndarray | None = None
    profile_images: dict[str, np.ndarray | None] = {}
    profile_directory_signature = 0
    last_status_check: float | None = None
    status: dict[str, Any] | None = None
    engine_pid: int | None = None
    canvas = status_canvas(width, height, "PIPELINE OFFLINE")

    def reset_preview_state() -> None:
        nonlocal latest_frames, latest_sequences
        for reader in readers.values():
            reader.close()
        latest_frames = {"A": None, "B": None}
        latest_sequences = {"A": -1, "B": -1}

    def refresh() -> None:
        nonlocal previous_render_signature
        nonlocal attendance_cache_signature, attendance_cache, profile_images
        nonlocal profile_directory_signature, last_status_check, status, engine_pid, canvas

        now = time.monotonic()
        if last_status_check is None or now - last_status_check >= STATUS_POLL_SECONDS:
            status = read_status(
                ipc_dir=ipc_dir,
                max_age_seconds=ENGINE_STALE_SECONDS,
            )
            profile_directory_signature = profile_image_directory_signature()
            last_status_check = now
            current_pid = (
                int(status["pid"])
                if status is not None and status.get("pid") is not None
                else None
            )
            if current_pid != engine_pid:
                engine_pid = current_pid
                reset_preview_state()

        engine_running = status is not None and status.get("state") in {
            "starting",
            "running",
        }
        engine_state = str((status or {}).get("state") or "offline")
        if engine_running:
            for slot_id, reader in readers.items():
                payload = reader.read(after_sequence=latest_sequences[slot_id])
                if (
                    payload is not None
                    and payload.age_seconds <= FRAME_STALE_SECONDS
                    and payload.sequence != latest_sequences[slot_id]
                ):
                    latest_frames[slot_id] = payload.frame
                    latest_sequences[slot_id] = payload.sequence
        else:
            reset_preview_state()

        render_signature = (
            engine_state,
            latest_sequences["A"],
            latest_sequences["B"],
            profile_directory_signature,
            attendance_signature(status),
        )
        canvas_dirty = render_signature != previous_render_signature
        previous_render_signature = render_signature
        if not canvas_dirty:
            return

        if not engine_running:
            message = (
                "PIPELINE STARTING"
                if status and status.get("state") == "starting"
                else "PIPELINE OFFLINE"
            )
            canvas = status_canvas(width, height, message)
        elif all(frame is None for frame in latest_frames.values()):
            canvas = status_canvas(width, height, "WAITING FOR CAMERA FRAMES")
        elif height >= width:
            current_attendance_signature = attendance_signature(status)
            current_attendance_cache_signature = (
                current_attendance_signature,
                profile_directory_signature,
            )
            if (
                attendance_cache is None
                or attendance_cache_signature != current_attendance_cache_signature
            ):
                profile_images = load_profile_images(attendance_labels(status))
                attendance_cache = attendance_canvas(
                    width,
                    portrait_attendance_height(height),
                    status,
                    profile_images=profile_images,
                )
                attendance_cache_signature = current_attendance_cache_signature
            canvas = portrait_canvas(
                latest_frames,
                width,
                height,
                status,
                attendance_frame=attendance_cache,
                profile_images=profile_images,
            )
        else:
            first_width = width // 2
            panes = [
                status_canvas(first_width, height, f"CAMERA {slot_id} WAITING")
                if latest_frames[slot_id] is None
                else fit_on_canvas(latest_frames[slot_id], first_width, height)
                for slot_id in ("A", "B")
            ]
            canvas = np.hstack(panes)

        output = rotate_canvas(canvas, rotation)
        pixmap = _pixmap(output)
        if pixmap.size() != window.size():
            pixmap = pixmap.scaled(
                window.size(),
                Qt.IgnoreAspectRatio,
                Qt.FastTransformation,
            )
        window.setPixmap(pixmap)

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
    parser.add_argument(
        "--width",
        type=int,
        default=KIOSK_WIDTH,
        help="Logical canvas width after output rotation",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=KIOSK_HEIGHT,
        help="Logical canvas height after output rotation",
    )
    parser.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=0)
    parser.add_argument("--refresh-fps", type=float, default=15.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_application_logging()
    # This client must never compete with capture/decode for a pool of OpenCV
    # worker threads. One low-priority core is ample for a 600x1024 display.
    cv2.setNumThreads(1)
    if min(args.width, args.height) <= 0:
        raise SystemExit("Kiosk width and height must be positive")
    run_kiosk(
        ipc_dir=args.ipc_dir.expanduser().resolve(),
        fullscreen=not args.no_fullscreen,
        width=args.width,
        height=args.height,
        rotation=args.rotate,
        refresh_fps=args.refresh_fps,
    )


if __name__ == "__main__":
    main()
