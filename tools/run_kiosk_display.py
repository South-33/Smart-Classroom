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

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.logging_config import configure_application_logging  # noqa: E402
from smartcampus.preview_ipc import PreviewStreamReader, default_ipc_dir, read_status  # noqa: E402


logger = logging.getLogger("smartcampus.kiosk")
WINDOW_NAME = "SmartCampus Kiosk"
ENGINE_STALE_SECONDS = 2.0
FRAME_STALE_SECONDS = 2.0


def _fit_on_canvas(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    source_height, source_width = frame.shape[:2]
    scale = min(width / max(1, source_width), height / max(1, source_height))
    target_width = max(1, round(source_width * scale))
    target_height = max(1, round(source_height * scale))
    # The engine already publishes a downscaled preview.  Nearest-neighbour
    # keeps this client cheap on the Jetson while preserving the complete view;
    # the operator UI remains the place for high-quality inspection.
    resized = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_NEAREST)
    x = (width - target_width) // 2
    y = (height - target_height) // 2
    canvas[y : y + target_height, x : x + target_width] = resized
    return canvas


def _status_canvas(width: int, height: int, message: str) -> np.ndarray:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    font_scale = max(0.45, min(width, height) / 900.0)
    size, _baseline = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
    origin = (max(12, (width - size[0]) // 2), max(size[1] + 12, (height + size[1]) // 2))
    cv2.putText(
        canvas,
        message,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (0, 175, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _rotate(canvas: np.ndarray, degrees: int) -> np.ndarray:
    if degrees == 90:
        return cv2.rotate(canvas, cv2.ROTATE_90_CLOCKWISE)
    if degrees == 180:
        return cv2.rotate(canvas, cv2.ROTATE_180)
    if degrees == 270:
        return cv2.rotate(canvas, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return canvas


def _attendance_signature(status: dict[str, Any] | None) -> tuple[Any, ...]:
    """Return only the status fields that can change the kiosk attendance panel."""
    passage = (status or {}).get("passage") or {}
    occupancy = passage.get("occupancy") or {}
    details = occupancy.get("named_details") or ()
    named_details = tuple(
        (
            str(item.get("label") or ""),
            round(float(item.get("confidence") or 0.0), 3),
        )
        for item in details
        if isinstance(item, dict) and item.get("label")
    )
    if not named_details:
        named_details = tuple(str(label) for label in (occupancy.get("named") or ()))
    last_event = passage.get("last_event") or {}
    return (
        int(occupancy.get("total") or 0),
        named_details,
        int(occupancy.get("anonymous") or 0),
        tuple(
            str(last_event.get(name) or "")
            for name in ("direction", "identity_label", "status")
        ),
    )


def _attendance_canvas(
    width: int,
    height: int,
    status: dict[str, Any] | None,
) -> np.ndarray:
    """Render a low-rate, read-only attendance panel for the physical LCD."""
    canvas = np.full((height, width, 3), (12, 22, 28), dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (width - 1, height - 1), (40, 76, 88), 2)
    passage = (status or {}).get("passage") or {}
    occupancy = passage.get("occupancy") or {}
    total = int(occupancy.get("total") or 0)
    anonymous = int(occupancy.get("anonymous") or 0)
    raw_details = occupancy.get("named_details") or ()
    details = [
        item
        for item in raw_details
        if isinstance(item, dict) and str(item.get("label") or "").strip()
    ]
    if not details:
        details = [{"label": str(label), "confidence": None} for label in occupancy.get("named", ())]

    scale = max(0.42, min(width, height) / 700.0)
    thickness = 1 if width < 500 else 2

    def put(text: str, x: int, y: int, color: tuple[int, int, int], size: float = scale) -> None:
        cv2.putText(
            canvas,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            size,
            color,
            thickness,
            cv2.LINE_AA,
        )

    put("INSIDE CLASSROOM", 18, max(30, round(34 * scale / 0.5)), (100, 220, 190), scale)
    put(f"{total} INSIDE", 18, max(66, round(72 * scale / 0.5)), (238, 245, 245), scale * 1.15)
    y = max(104, round(112 * scale / 0.5))
    line_height = max(28, round(32 * scale / 0.5))
    if details:
        for detail in details[: max(1, (height - y - 36) // line_height)]:
            label = str(detail.get("label") or "Unknown")[:24]
            confidence = detail.get("confidence")
            suffix = (
                ""
                if confidence is None
                else f"  {min(1.0, max(0.0, float(confidence))) * 100:.0f}%"
            )
            put(f"• {label}{suffix}", 22, y, (215, 235, 235), scale * 0.9)
            y += line_height
        if len(details) > max(1, (height - y - 36) // line_height):
            put(f"+ {len(details) - 1} more", 22, y, (160, 185, 190), scale * 0.82)
            y += line_height
    elif total == 0:
        put("No identified occupants", 22, y, (155, 175, 180), scale * 0.88)
        y += line_height
    if anonymous:
        put(f"+ {anonymous} unconfirmed", 22, y, (255, 190, 90), scale * 0.82)

    last_event = passage.get("last_event") or {}
    direction = str(last_event.get("direction") or "").upper()
    identity = str(last_event.get("identity_label") or "").strip()
    if direction:
        event_text = f"LATEST: {direction}"
        if identity:
            event_text += f" · {identity[:18]}"
        put(event_text, 18, height - 16, (130, 190, 255), scale * 0.76)
    return canvas


def _portrait_canvas(
    latest_frames: dict[str, np.ndarray | None],
    width: int,
    height: int,
    status: dict[str, Any] | None,
) -> np.ndarray:
    """Stack complete camera panes above the attendance panel."""
    attendance_height = max(190, min(300, round(height * 0.27)))
    video_height = max(2, height - attendance_height)
    first_height = video_height // 2
    panes = [
        _status_canvas(width, first_height, f"CAMERA {slot_id} WAITING")
        if latest_frames[slot_id] is None
        else _fit_on_canvas(latest_frames[slot_id], width, first_height)
        for slot_id in ("A", "B")
    ]
    return np.vstack((panes[0], panes[1], _attendance_canvas(width, height - 2 * first_height, status)))


def run_kiosk(
    *,
    ipc_dir: Path,
    fullscreen: bool,
    width: int,
    height: int,
    rotation: int,
    refresh_fps: float,
) -> None:
    readers = {slot_id: PreviewStreamReader(slot_id, ipc_dir=ipc_dir) for slot_id in ("A", "B")}
    latest_frames: dict[str, np.ndarray | None] = {"A": None, "B": None}
    latest_sequences = {"A": -1, "B": -1}
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    if fullscreen:
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    else:
        cv2.resizeWindow(WINDOW_NAME, width, height)
    logger.info(
        "Kiosk attached to %s at %dx%d rotation=%d; Esc or q closes only this client",
        ipc_dir,
        width,
        height,
        rotation,
    )
    interval = 1.0 / max(1.0, min(60.0, refresh_fps))
    previous_render_signature: tuple[Any, ...] | None = None
    last_status_check = 0.0
    status: dict[str, Any] | None = None
    try:
        while True:
            started = time.monotonic()
            if started - last_status_check >= 0.5 or status is None:
                status = read_status(ipc_dir=ipc_dir, max_age_seconds=ENGINE_STALE_SECONDS)
                last_status_check = started
            engine_running = status is not None and status.get("state") in {"starting", "running"}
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
            render_signature = (
                engine_state,
                latest_sequences["A"],
                latest_sequences["B"],
                _attendance_signature(status),
            )
            canvas_dirty = render_signature != previous_render_signature
            previous_render_signature = render_signature

            if canvas_dirty and not engine_running:
                message = "PIPELINE STARTING" if status and status.get("state") == "starting" else "PIPELINE OFFLINE"
                canvas = _status_canvas(width, height, message)
            elif canvas_dirty and all(frame is None for frame in latest_frames.values()):
                canvas = _status_canvas(width, height, "WAITING FOR CAMERA FRAMES")
            elif canvas_dirty:
                portrait = height >= width
                if portrait:
                    canvas = _portrait_canvas(latest_frames, width, height, status)
                else:
                    first_width = width // 2
                    panes = [
                        _status_canvas(first_width, height, f"CAMERA {slot_id} WAITING")
                        if latest_frames[slot_id] is None
                        else _fit_on_canvas(latest_frames[slot_id], first_width, height)
                        for slot_id in ("A", "B")
                    ]
                    canvas = np.hstack(panes)
            if canvas_dirty:
                cv2.imshow(WINDOW_NAME, _rotate(canvas, rotation))
            elapsed = time.monotonic() - started
            wait_ms = max(1, round(max(0.0, interval - elapsed) * 1000.0))
            key = cv2.waitKey(wait_ms) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Display the detached SmartCampus engine on the physical LCD")
    parser.add_argument("--ipc-dir", type=Path, default=default_ipc_dir())
    parser.add_argument("--no-fullscreen", action="store_true")
    parser.add_argument("--width", type=int, default=600, help="Logical canvas width after output rotation")
    parser.add_argument("--height", type=int, default=1024, help="Logical canvas height after output rotation")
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
