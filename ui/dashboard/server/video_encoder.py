from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from uuid import uuid4

import cv2
import numpy as np

from pipeline.preview.ipc import PreviewStreamReader
from pipeline.runtime.runtime_metrics import MetricSet, RollingRate
from ui.dashboard.server.media_ipc import (
    EncodedVideoFragment,
    EncodedVideoStreamWriter,
    media_demand_active,
)


logger = logging.getLogger(__name__)
VIDEO_SEGMENT_SECONDS = 0.5
_MAX_MP4_BOX_BYTES = 4 * 1024 * 1024


def _ffmpeg_executable() -> str:
    """Prefer the pinned Jetson runtime without making it an import-time dependency."""
    try:
        import imageio_ffmpeg

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except ImportError:
        executable = shutil.which("ffmpeg")
        if executable:
            return executable
        raise RuntimeError("FFmpeg is required for live H.264 preview") from None


@dataclass(frozen=True, slots=True)
class _FrameMeta:
    frame_index: int
    captured_at_ns: int
    published_at_ns: int


def _iter_boxes(payload: bytes, *, start: int = 0):
    offset = int(start)
    total = len(payload)
    while offset + 8 <= total:
        size = int.from_bytes(payload[offset : offset + 4], "big")
        header_size = 8
        if size == 1:
            if offset + 16 > total:
                return
            size = int.from_bytes(payload[offset + 8 : offset + 16], "big")
            header_size = 16
        elif size == 0:
            size = total - offset
        if size < header_size or offset + size > total:
            return
        yield payload[offset + 4 : offset + 8], payload[offset : offset + size], header_size
        offset += size


def mp4_fragment_sample_count(fragment: bytes) -> int:
    count = 0
    for kind, moof, moof_header in _iter_boxes(fragment):
        if kind != b"moof":
            continue
        for child_kind, traf, traf_header in _iter_boxes(moof, start=moof_header):
            if child_kind != b"traf":
                continue
            for grand_kind, trun, trun_header in _iter_boxes(traf, start=traf_header):
                if grand_kind != b"trun" or len(trun) < trun_header + 8:
                    continue
                count += int.from_bytes(trun[trun_header + 4 : trun_header + 8], "big")
    return count


def _read_mp4_boxes(stream):
    buffer = bytearray()
    while True:
        chunk = stream.read1(64 * 1024) if hasattr(stream, "read1") else stream.read(64 * 1024)
        if not chunk:
            break
        buffer.extend(chunk)
        while len(buffer) >= 8:
            size = int.from_bytes(buffer[:4], "big")
            header_size = 8
            if size == 1:
                if len(buffer) < 16:
                    break
                size = int.from_bytes(buffer[8:16], "big")
                header_size = 16
            elif size == 0:
                raise RuntimeError("streaming MP4 emitted an unbounded box")
            if size < header_size or size > _MAX_MP4_BOX_BYTES:
                raise RuntimeError(f"streaming MP4 emitted invalid box size {size}")
            if len(buffer) < size:
                break
            box = bytes(buffer[:size])
            del buffer[:size]
            yield box[4:8], box
    if buffer:
        raise RuntimeError("streaming MP4 ended with a partial box")


def _quiet_shadows(i420: np.ndarray, height: int) -> None:
    """Suppress sensor grain only in the encoder's private I420 scratch frame."""
    if height < 2 or i420.shape[0] < height or i420.shape[1] < 2:
        return
    y = i420[:height]
    # Cheap spatial samples, independent of camera firmware and exposure mode.
    # Limited-range video black is 16. Skip daylight and clean dark scenes.
    sample = y[:-1:8]
    if cv2.mean(sample)[0] >= 68 or cv2.mean(cv2.absdiff(sample, y[1::8]))[0] < 5:
        return
    # Protect sharp edges and overlay strokes. Never mix neighboring frames.
    filtered = cv2.medianBlur(y, 3)
    grain = cv2.inRange(cv2.absdiff(y, filtered), 0, 26)
    cv2.copyTo(filtered, grain, y)
    # I420 packs two independent half-resolution chroma planes after Y.
    if height % 2 == 0 and y.shape[1] % 2 == 0 and i420.flags.c_contiguous and i420.shape[0] >= height + height // 2:
        for plane in i420[height : height + height // 2].reshape(2, height // 2, y.shape[1] // 2):
            cv2.blur(plane, (3, 3), dst=plane)


class CameraVideoEncoder:
    """Demand-driven one-process H.264/fMP4 owner for one camera slot."""

    def __init__(
        self,
        *,
        slot_id: str,
        ipc_dir: Path,
        fps: float,
        bitrate_kbps: int,
        metrics: MetricSet,
        output_rate: RollingRate,
        stop_event: threading.Event,
        cpu_timing: bool,
    ) -> None:
        self.slot_id = str(slot_id).upper()
        self._demand_kind = f"camera-{self.slot_id.lower()}"
        self.ipc_dir = Path(ipc_dir)
        self.fps = max(1.0, min(30.0, float(fps)))
        self.bitrate_kbps = max(256, min(4_000, int(bitrate_kbps)))
        self.metrics = metrics
        self.output_rate = output_rate
        self.stop_event = stop_event
        self.cpu_timing = bool(cpu_timing)
        self.reader = PreviewStreamReader(self.slot_id, ipc_dir=self.ipc_dir)
        self.writer = EncodedVideoStreamWriter(self.slot_id, ipc_dir=self.ipc_dir)
        self.instance_id = uuid4().hex
        self.generation = 0
        self.error: str | None = None
        self._last_sequence: int | None = None
        self._last_published_ns: int | None = None

    def close(self) -> None:
        self.reader.close()
        self.writer.close()

    def _command(self, width: int, height: int) -> list[str]:
        gop = max(1, round(self.fps * VIDEO_SEGMENT_SECONDS))
        bitrate = f"{self.bitrate_kbps}k"
        return [
            _ffmpeg_executable(),
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-s:v",
            f"{width}x{height}",
            "-r",
            f"{self.fps:g}",
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-tune",
            "zerolatency",
            "-profile:v",
            "baseline",
            "-level:v",
            "3.0",
            "-threads",
            "1",
            "-b:v",
            bitrate,
            "-maxrate",
            bitrate,
            "-bufsize",
            bitrate,
            "-g",
            str(gop),
            "-keyint_min",
            str(gop),
            "-sc_threshold",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+frag_keyframe+empty_moov+default_base_moof",
            "-flush_packets",
            "1",
            "-f",
            "mp4",
            "pipe:1",
        ]

    def _wait_first_frame(self):
        while not self.stop_event.is_set() and media_demand_active(self.ipc_dir, self._demand_kind):
            item = self.reader.read(
                after_sequence=self._last_sequence,
                after_published_at_ns=self._last_published_ns,
            )
            if item is not None:
                if (
                    self._last_sequence is not None
                    and item.sequence <= self._last_sequence
                ):
                    self._last_sequence = None
                    self._last_published_ns = None
                return item
            self.stop_event.wait(0.01)
        return None

    def _consume_output(
        self,
        process: subprocess.Popen[bytes],
        generation_key: str,
        metadata: queue.Queue[_FrameMeta],
        failures: list[str],
    ) -> None:
        assert process.stdout is not None
        init_parts: list[bytes] = []
        fragment_parts: list[bytes] = []
        initialized = False
        fragment_sequence = 0
        try:
            for kind, box in _read_mp4_boxes(process.stdout):
                if not initialized:
                    if kind != b"moof":
                        init_parts.append(box)
                        continue
                    init = b"".join(init_parts)
                    if not init:
                        raise RuntimeError("streaming MP4 did not emit an init segment")
                    self.writer.begin_generation(generation_key, init)
                    initialized = True
                    fragment_parts = [box]
                    continue
                if kind == b"moof":
                    if fragment_parts:
                        raise RuntimeError("streaming MP4 started a fragment before mdat")
                    fragment_parts = [box]
                    continue
                if not fragment_parts:
                    continue
                fragment_parts.append(box)
                if kind != b"mdat":
                    continue
                fragment = b"".join(fragment_parts)
                fragment_parts = []
                frame_count = mp4_fragment_sample_count(fragment)
                if frame_count <= 0:
                    raise RuntimeError("streaming MP4 fragment has no video samples")
                frames: list[_FrameMeta] = []
                for _ in range(frame_count):
                    try:
                        frames.append(metadata.get(timeout=2.0))
                    except queue.Empty as exc:
                        raise RuntimeError("streaming MP4 outran frame metadata") from exc
                last = frames[-1]
                fragment_sequence += 1
                published_at_ns = time.monotonic_ns()
                self.writer.publish(
                    EncodedVideoFragment(
                        slot_id=self.slot_id,
                        generation_key=generation_key,
                        sequence=fragment_sequence,
                        frame_index=last.frame_index,
                        captured_at_ns=last.captured_at_ns,
                        published_at_ns=published_at_ns,
                        frame_count=frame_count,
                        init_segment=b"",
                        fragment=fragment,
                    )
                )
                self.metrics.add(f"fragment_{self.slot_id}_kib", len(fragment) / 1024.0)
                for _ in range(frame_count):
                    self.output_rate.mark()
        except Exception as exc:
            failures.append(str(exc) or type(exc).__name__)

    def _run_session(self) -> None:
        first = self._wait_first_frame()
        if first is None:
            return
        height, width = first.frame.shape[:2]
        self.generation += 1
        generation_key = f"{self.instance_id}{self.generation:016x}"
        metadata: queue.Queue[_FrameMeta] = queue.Queue(maxsize=max(60, round(self.fps * 3)))
        failures: list[str] = []
        stderr_file = tempfile.TemporaryFile()
        try:
            process = subprocess.Popen(
                self._command(width, height),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr_file,
            )
        except BaseException:
            stderr_file.close()
            raise
        output_thread = threading.Thread(
            target=self._consume_output,
            args=(process, generation_key, metadata, failures),
            name=f"preview-video-output-{self.slot_id}",
            daemon=True,
        )
        output_thread.start()
        interval = 1.0 / self.fps
        next_feed = time.monotonic()
        demand_checked_at = next_feed
        demand_active = True
        yuv_buffer = np.empty((height * 3 // 2, width), dtype=np.uint8)
        pending = first
        try:
            while not self.stop_event.is_set() and demand_active:
                now = time.monotonic()
                if now - demand_checked_at >= 0.25:
                    demand_active = media_demand_active(self.ipc_dir, self._demand_kind)
                    demand_checked_at = now
                    if not demand_active:
                        break
                if now < next_feed:
                    self.stop_event.wait(min(0.025, next_feed - now))
                    continue
                frame = pending
                pending = None
                if frame is None:
                    frame = self.reader.read(
                        after_sequence=self._last_sequence,
                        after_published_at_ns=self._last_published_ns,
                    )
                if frame is None:
                    self.stop_event.wait(0.004)
                    continue
                if self._last_sequence is not None and frame.sequence <= self._last_sequence:
                    break
                if frame.frame.shape[:2] != (height, width):
                    break
                self._last_sequence = frame.sequence
                self._last_published_ns = frame.published_at_ns
                work_cpu_started = time.thread_time() if self.cpu_timing else None
                metadata.put(
                    _FrameMeta(
                        frame_index=frame.frame_index,
                        captured_at_ns=frame.captured_at_ns,
                        published_at_ns=frame.published_at_ns,
                    ),
                    timeout=1.0,
                )
                if process.stdin is None:
                    raise RuntimeError("H.264 encoder stdin is unavailable")
                encoded_input = cv2.cvtColor(frame.frame, cv2.COLOR_BGR2YUV_I420, dst=yuv_buffer)
                _quiet_shadows(encoded_input, height)
                process.stdin.write(memoryview(encoded_input).cast("B"))
                if work_cpu_started is not None:
                    self.metrics.add(
                        f"work_{self.slot_id}_cpu_ms",
                        (time.thread_time() - work_cpu_started) * 1000.0,
                    )
                next_feed = max(next_feed + interval, time.monotonic())
        except (BrokenPipeError, OSError, queue.Full) as exc:
            failures.append(str(exc) or type(exc).__name__)
        finally:
            if process.stdin is not None:
                try:
                    process.stdin.close()
                except OSError:
                    pass
            output_thread.join(timeout=5.0)
            if output_thread.is_alive():
                process.kill()
                output_thread.join(timeout=1.0)
            try:
                return_code = process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                process.kill()
                return_code = process.wait(timeout=2.0)
            if process.stdout is not None:
                try:
                    process.stdout.close()
                except OSError:
                    pass
            stderr = b""
            try:
                stderr_file.seek(0)
                stderr = stderr_file.read()[-1000:]
            except OSError:
                pass
            finally:
                stderr_file.close()
            if return_code and not self.stop_event.is_set():
                failures.append(stderr.decode(errors="replace").strip() or f"ffmpeg exit {return_code}")
        self.error = failures[-1] if failures else None
        if self.error:
            logger.warning("Camera %s video encoder unavailable: %s", self.slot_id, self.error)

    def run(self) -> None:
        while not self.stop_event.is_set():
            if not media_demand_active(self.ipc_dir, self._demand_kind):
                self.stop_event.wait(0.25)
                continue
            self._run_session()
            if not self.stop_event.is_set() and media_demand_active(self.ipc_dir, self._demand_kind):
                self.stop_event.wait(0.25)
