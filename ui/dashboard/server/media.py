from __future__ import annotations

import argparse
from io import BytesIO
import logging
import os
from pathlib import Path
import signal
import threading
import time
from uuid import uuid4

from PIL import Image, ImageGrab

from pipeline.preview.ipc import default_ipc_dir
from pipeline.runtime.config import PRODUCTION_CONFIG_PATH, PreviewPolicy, load_production_config
from pipeline.runtime.runtime_metrics import MetricSet, RollingRate
from ui.dashboard.server.media_ipc import (
    EncodedPreview,
    EncodedPreviewStreamWriter,
    media_demand_active,
    write_media_status,
)
from ui.dashboard.server.video_encoder import CameraVideoEncoder, VIDEO_SEGMENT_SECONDS
from ui.terminal.power import REMOTE_DISPLAY_PREVIEW_FPS


DEFAULT_PREVIEW_FPS = PreviewPolicy().fps
DEFAULT_VIDEO_BITRATE_KBPS = PreviewPolicy().video_bitrate_kbps
LCD_MAX_WIDTH = 1080
LCD_JPEG_QUALITY = 85
logger = logging.getLogger(__name__)


class RemotePreviewEncoder:
    """Demand-driven owner for the one browser-ready preview representation."""

    def __init__(
        self,
        *,
        ipc_dir: Path,
        slot_ids: tuple[str, ...] = ("A", "B"),
        fps: float = DEFAULT_PREVIEW_FPS,
        video_bitrate_kbps: int = DEFAULT_VIDEO_BITRATE_KBPS,
    ) -> None:
        self.ipc_dir = Path(ipc_dir)
        self.slot_ids = tuple(str(slot).upper() for slot in slot_ids)
        self.fps = max(1.0, min(30.0, float(fps)))
        self.video_bitrate_kbps = max(256, min(4_000, int(video_bitrate_kbps)))
        self._cpu_timing = os.environ.get("SMARTCAMPUS_BENCHMARK_REMOTE_CPU_TIMING") == "1"
        self._terminal_writer = EncodedPreviewStreamWriter("TERMINAL", ipc_dir=self.ipc_dir)
        self._instance_id = uuid4().hex
        self._terminal_sequence = 0
        self._terminal_error: str | None = None
        self._terminal_source_size: tuple[int, int] | None = None
        self._status_wake = threading.Event()
        self._display = os.environ.get("DISPLAY", ":0")
        self._metrics = MetricSet(
            tuple(
                [
                    name
                    for slot_id in self.slot_ids
                    for name in (f"work_{slot_id}_cpu_ms", f"fragment_{slot_id}_kib")
                ]
                + [
                    "encode_TERMINAL_ms",
                    "encode_TERMINAL_cpu_ms",
                    "work_TERMINAL_cpu_ms",
                    "jpeg_TERMINAL_kib",
                ]
            )
        )
        self._output_rates = {
            slot_id: RollingRate() for slot_id in (*self.slot_ids, "TERMINAL")
        }
        self._stop = threading.Event()
        self._video_encoders = {
            slot_id: CameraVideoEncoder(
                slot_id=slot_id,
                ipc_dir=self.ipc_dir,
                fps=self.fps,
                bitrate_kbps=self.video_bitrate_kbps,
                metrics=self._metrics,
                output_rate=self._output_rates[slot_id],
                stop_event=self._stop,
                cpu_timing=self._cpu_timing,
            )
            for slot_id in self.slot_ids
        }
        self._video_threads = {
            slot_id: threading.Thread(
                target=encoder.run,
                name=f"remote-video-encoder-{slot_id}",
                daemon=True,
            )
            for slot_id, encoder in self._video_encoders.items()
        }
        self._terminal_thread = threading.Thread(
            target=self._terminal_run,
            name="remote-terminal-grabber",
            daemon=True,
        )
        self._status_thread = threading.Thread(
            target=self._status_run,
            name="remote-preview-status",
            daemon=True,
        )

    def start(self) -> None:
        for thread in self._video_threads.values():
            if not thread.is_alive():
                thread.start()
        if not self._terminal_thread.is_alive():
            self._terminal_thread.start()
        if not self._status_thread.is_alive():
            self._status_thread.start()

    def close(self) -> None:
        self._stop.set()
        self._status_wake.set()
        for thread in (*self._video_threads.values(), self._terminal_thread, self._status_thread):
            if thread.ident is not None:
                thread.join(timeout=6.0)
        for encoder in self._video_encoders.values():
            encoder.close()
        self._terminal_writer.close()

    def metrics_snapshot(self) -> dict[str, object]:
        now = time.monotonic()
        return {
            "target_fps": self.fps,
            "codec": "h264",
            "video_bitrate_kbps": self.video_bitrate_kbps,
            "segment_seconds": VIDEO_SEGMENT_SECONDS,
            "active": any(
                media_demand_active(self.ipc_dir, f"camera-{slot_id.lower()}")
                for slot_id in self.slot_ids
            ),
            "camera_errors": {
                slot_id: encoder.error
                for slot_id, encoder in self._video_encoders.items()
                if encoder.error
            },
            "terminal": {
                "active": media_demand_active(self.ipc_dir, "terminal"),
                "target_fps": REMOTE_DISPLAY_PREVIEW_FPS,
                "max_width": LCD_MAX_WIDTH,
                "jpeg_quality": LCD_JPEG_QUALITY,
                "error": self._terminal_error,
                "source_size": self._terminal_source_size,
            },
            "metrics": self._metrics.snapshot(now=now),
            "output_fps": {
                slot_id: rate.snapshot(now=now)
                for slot_id, rate in self._output_rates.items()
            },
        }

    def _terminal_run(self) -> None:
        interval = 1.0 / REMOTE_DISPLAY_PREVIEW_FPS
        while not self._stop.is_set():
            if not media_demand_active(self.ipc_dir, "terminal"):
                self._stop.wait(0.25)
                continue
            started = time.monotonic()
            work_cpu_started = time.thread_time() if self._cpu_timing else None
            captured_at_ns = time.monotonic_ns()
            try:
                frame = ImageGrab.grab(xdisplay=self._display)
                source_size = frame.size
                frame.thumbnail(
                    (LCD_MAX_WIDTH, round(LCD_MAX_WIDTH * frame.height / frame.width)),
                    Image.Resampling.BILINEAR,
                )
                encode_cpu_started = time.thread_time() if self._cpu_timing else None
                with BytesIO() as buffer:
                    frame.save(buffer, format="JPEG", quality=LCD_JPEG_QUALITY)
                    jpeg = buffer.getvalue()
            except Exception as exc:
                error = str(exc) or type(exc).__name__
                if error != self._terminal_error:
                    logger.warning("LCD capture unavailable: %s", error)
                self._terminal_error = error
                self._status_wake.set()
                self._stop.wait(1.0)
                continue

            elapsed = time.monotonic() - started
            self._metrics.add("encode_TERMINAL_ms", elapsed * 1000.0)
            if encode_cpu_started is not None:
                self._metrics.add(
                    "encode_TERMINAL_cpu_ms",
                    (time.thread_time() - encode_cpu_started) * 1000.0,
                )
            if work_cpu_started is not None:
                self._metrics.add(
                    "work_TERMINAL_cpu_ms",
                    (time.thread_time() - work_cpu_started) * 1000.0,
                )
            self._metrics.add("jpeg_TERMINAL_kib", len(jpeg) / 1024.0)
            self._output_rates["TERMINAL"].mark()
            self._terminal_sequence += 1
            if self._terminal_error is not None:
                self._terminal_error = None
                self._status_wake.set()
            self._terminal_source_size = source_size
            self._terminal_writer.publish(
                EncodedPreview(
                    slot_id="TERMINAL",
                    generation_key=f"{self._instance_id}{0:016x}",
                    sequence=self._terminal_sequence,
                    frame_index=self._terminal_sequence,
                    captured_at_ns=captured_at_ns,
                    published_at_ns=time.monotonic_ns(),
                    jpeg=jpeg,
                )
            )
            self._stop.wait(max(0.0, interval - elapsed))

    def _status_run(self) -> None:
        while not self._stop.is_set():
            try:
                write_media_status(self.ipc_dir, self.metrics_snapshot())
            except OSError:
                logger.exception("Could not publish media status")
            self._status_wake.wait(1.0)
            self._status_wake.clear()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Own SmartCampus browser preview encoding for all dashboard listeners."
    )
    parser.add_argument("--ipc-dir", type=Path, default=default_ipc_dir())
    parser.add_argument("--config", type=Path, default=PRODUCTION_CONFIG_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    preview = load_production_config(args.config).preview
    encoder = RemotePreviewEncoder(
        ipc_dir=args.ipc_dir.expanduser().resolve(),
        fps=preview.fps,
        video_bitrate_kbps=preview.video_bitrate_kbps,
    )
    encoder.start()
    print(
        f"SmartCampus media owner ready ({preview.fps:g} fps, H.264 {preview.video_bitrate_kbps} kbps/camera)",
        flush=True,
    )
    stop_event = threading.Event()

    def _handle_stop(_signum: int, _frame: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)
    try:
        while not stop_event.is_set():
            stop_event.wait(3600)
    except KeyboardInterrupt:
        pass
    finally:
        encoder.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
