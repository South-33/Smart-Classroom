from __future__ import annotations

import argparse
from io import BytesIO
import logging
import os
from pathlib import Path
import threading
import time
from uuid import uuid4

import cv2
from PIL import Image, ImageGrab

from pipeline.preview.ipc import PreviewStreamReader, default_ipc_dir
from pipeline.runtime.config import PRODUCTION_CONFIG_PATH, PreviewPolicy, load_production_config
from pipeline.runtime.runtime_metrics import MetricSet, RollingRate
from ui.dashboard.server.media_ipc import (
    EncodedPreview,
    EncodedPreviewStreamWriter,
    media_demand_active,
    write_media_status,
)
from ui.dashboard.terminal.power import REMOTE_DISPLAY_PREVIEW_FPS


DEFAULT_PREVIEW_FPS = PreviewPolicy().fps
DEFAULT_JPEG_QUALITY = PreviewPolicy().jpeg_quality
LCD_MAX_WIDTH = 540
LCD_JPEG_QUALITY = 75
logger = logging.getLogger(__name__)


class RemotePreviewEncoder:
    """Demand-driven owner for the one browser-ready preview representation."""

    def __init__(
        self,
        *,
        ipc_dir: Path,
        slot_ids: tuple[str, ...] = ("A", "B"),
        fps: float = DEFAULT_PREVIEW_FPS,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    ) -> None:
        self.ipc_dir = Path(ipc_dir)
        self.slot_ids = tuple(str(slot).upper() for slot in slot_ids)
        self.fps = max(1.0, min(30.0, float(fps)))
        self.jpeg_quality = max(35, min(90, int(jpeg_quality)))
        self._cpu_timing = os.environ.get("SMARTCAMPUS_BENCHMARK_REMOTE_CPU_TIMING") == "1"
        self.readers = {
            slot_id: PreviewStreamReader(slot_id, ipc_dir=self.ipc_dir)
            for slot_id in self.slot_ids
        }
        self.writers = {
            slot_id: EncodedPreviewStreamWriter(slot_id, ipc_dir=self.ipc_dir)
            for slot_id in (*self.slot_ids, "TERMINAL")
        }
        self._last_sequences: dict[str, int | None] = {slot_id: None for slot_id in self.slot_ids}
        self._last_published_ns: dict[str, int | None] = {slot_id: None for slot_id in self.slot_ids}
        self._stream_generations: dict[str, int] = {slot_id: 0 for slot_id in self.slot_ids}
        self._instance_id = uuid4().hex
        self._latest: dict[str, EncodedPreview] = {}
        self._terminal_sequence = 0
        self._terminal_error: str | None = None
        self._terminal_source_size: tuple[int, int] | None = None
        self._display = os.environ.get("DISPLAY", ":0")
        self._metrics = MetricSet(
            tuple(
                name
                for slot_id in (*self.slot_ids, "TERMINAL")
                for name in (
                    f"encode_{slot_id}_ms",
                    f"encode_{slot_id}_cpu_ms",
                    f"work_{slot_id}_cpu_ms",
                    f"jpeg_{slot_id}_kib",
                )
            )
        )
        self._output_rates = {
            slot_id: RollingRate() for slot_id in (*self.slot_ids, "TERMINAL")
        }
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="remote-preview-encoder",
            daemon=True,
        )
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
        if not self._thread.is_alive():
            self._thread.start()
        if not self._terminal_thread.is_alive():
            self._terminal_thread.start()
        if not self._status_thread.is_alive():
            self._status_thread.start()

    def close(self) -> None:
        self._stop.set()
        for thread in (self._thread, self._terminal_thread, self._status_thread):
            if thread.ident is not None:
                thread.join(timeout=2.0)
        for reader in self.readers.values():
            reader.close()
        for writer in self.writers.values():
            writer.close()

    def metrics_snapshot(self) -> dict[str, object]:
        now = time.monotonic()
        return {
            "target_fps": self.fps,
            "jpeg_quality": self.jpeg_quality,
            "active": media_demand_active(self.ipc_dir, "camera"),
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

    def _publish(self, item: EncodedPreview) -> None:
        self._latest[item.slot_id] = item
        self.writers[item.slot_id].publish(item)

    def _run(self) -> None:
        interval = 1.0 / self.fps
        poll_seconds = min(0.005, interval / 4.0)
        next_encode = {slot_id: time.monotonic() for slot_id in self.slot_ids}
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]

        while not self._stop.is_set():
            if not media_demand_active(self.ipc_dir, "camera"):
                self._stop.wait(0.25)
                now = time.monotonic()
                next_encode = {slot_id: now for slot_id in self.slot_ids}
                continue
            now = time.monotonic()
            encoded_any = False
            for slot_id, reader in self.readers.items():
                if now < next_encode[slot_id]:
                    continue
                work_cpu_started = time.thread_time() if self._cpu_timing else None
                previous_sequence = self._last_sequences[slot_id]
                previous_published_ns = self._last_published_ns[slot_id]
                frame = reader.read(
                    after_sequence=previous_sequence,
                    after_published_at_ns=previous_published_ns,
                )
                if frame is None:
                    continue
                scheduled_at = next_encode[slot_id]
                if previous_sequence is not None and frame.sequence <= previous_sequence:
                    self._stream_generations[slot_id] += 1
                self._last_sequences[slot_id] = frame.sequence
                self._last_published_ns[slot_id] = frame.published_at_ns
                encode_started = time.perf_counter()
                encode_cpu_started = time.thread_time() if self._cpu_timing else None
                ok, encoded = cv2.imencode(".jpg", frame.frame, encode_params)
                encode_ms = (time.perf_counter() - encode_started) * 1000.0
                if not ok:
                    continue
                encoded_any = True
                self._metrics.add(f"encode_{slot_id}_ms", encode_ms)
                if encode_cpu_started is not None:
                    self._metrics.add(
                        f"encode_{slot_id}_cpu_ms",
                        (time.thread_time() - encode_cpu_started) * 1000.0,
                    )
                self._metrics.add(f"jpeg_{slot_id}_kib", encoded.nbytes / 1024.0)
                self._output_rates[slot_id].mark()
                next_encode[slot_id] = max(scheduled_at + interval, time.monotonic())
                self._publish(
                    EncodedPreview(
                        slot_id=slot_id,
                        generation_key=(
                            f"{self._instance_id}{self._stream_generations[slot_id]:016x}"
                        ),
                        sequence=frame.sequence,
                        frame_index=frame.frame_index,
                        captured_at_ns=frame.captured_at_ns,
                        published_at_ns=frame.published_at_ns,
                        jpeg=encoded.tobytes(),
                    )
                )
                if work_cpu_started is not None:
                    self._metrics.add(
                        f"work_{slot_id}_cpu_ms",
                        (time.thread_time() - work_cpu_started) * 1000.0,
                    )
            self._stop.wait(poll_seconds if not encoded_any else min(0.002, poll_seconds))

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
            self._terminal_error = None
            self._terminal_source_size = source_size
            self._publish(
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
            self._stop.wait(1.0)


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
        jpeg_quality=preview.jpeg_quality,
    )
    encoder.start()
    print(
        f"SmartCampus media owner ready ({preview.fps:g} fps, JPEG {preview.jpeg_quality})",
        flush=True,
    )
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        encoder.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
