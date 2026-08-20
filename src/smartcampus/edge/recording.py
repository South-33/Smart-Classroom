from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import shutil
import threading
import time
from typing import Any
from uuid import uuid4

import cv2

from ..preview_ipc import PreviewFrame
from .recording_ipc import RecordingFrame


SCHEMA_VERSION = 1
DEFAULT_RECORDING_FPS = 10.0
RecordableFrame = PreviewFrame | RecordingFrame


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_manifest(session_dir: Path) -> dict[str, Any]:
    return json.loads((Path(session_dir) / "manifest.json").read_text(encoding="utf-8"))


def list_recordings(root: Path) -> list[tuple[Path, dict[str, Any]]]:
    root = Path(root)
    if not root.exists():
        return []
    recordings: list[tuple[Path, dict[str, Any]]] = []
    for manifest_path in root.glob("*/manifest.json"):
        try:
            recordings.append((manifest_path.parent, load_manifest(manifest_path.parent)))
        except (OSError, ValueError, TypeError):
            continue
    recordings.sort(key=lambda item: str(item[1].get("started_at") or ""), reverse=True)
    return recordings


def update_recording_label(
    session_dir: Path,
    *,
    classification: str,
    subject: str = "",
    notes: str = "",
) -> dict[str, Any]:
    manifest = load_manifest(session_dir)
    manifest["label"] = {
        "classification": classification.strip(),
        "subject": subject.strip(),
        "notes": notes.strip(),
        "updated_at": _utc_now(),
    }
    _write_json(Path(session_dir) / "manifest.json", manifest)
    return manifest


def update_recording_metadata(
    session_dir: Path,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Merge non-label recording metadata without rewriting captured samples."""
    manifest = load_manifest(session_dir)
    existing = manifest.get("metadata")
    merged = dict(existing) if isinstance(existing, dict) else {}
    merged.update(metadata)
    manifest["metadata"] = merged
    _write_json(Path(session_dir) / "manifest.json", manifest)
    return manifest


def delete_recording(root: Path, session_dir: Path) -> None:
    root = Path(root).resolve()
    session_dir = Path(session_dir).resolve()
    if session_dir.parent != root or not (session_dir / "manifest.json").is_file():
        raise ValueError("Recording path is outside the recording library")
    shutil.rmtree(session_dir)


class DualPreviewRecorder:
    """Bounded paired writer for lightweight shared-memory video streams."""

    def __init__(
        self,
        root: Path,
        *,
        fps: float = DEFAULT_RECORDING_FPS,
        queue_size: int = 4,
        source: str = "shared_memory_recording",
    ) -> None:
        self.root = Path(root)
        self.fps = float(fps)
        self.source = str(source)
        self._queue_size = max(1, int(queue_size))
        self._queue: queue.Queue[
            tuple[RecordableFrame, RecordableFrame, dict[str, Any]] | None
        ] | None = None
        self._thread: threading.Thread | None = None
        self._session_dir: Path | None = None
        self._manifest: dict[str, Any] | None = None
        self._started_monotonic = 0.0
        self._last_sequences: tuple[int, int] | None = None
        self._written_pairs = 0
        self._dropped_pairs = 0
        self._error: str | None = None
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def session_dir(self) -> Path | None:
        return self._session_dir

    @property
    def elapsed_seconds(self) -> float:
        if not self.active:
            return 0.0
        return max(0.0, time.monotonic() - self._started_monotonic)

    @property
    def written_pairs(self) -> int:
        with self._lock:
            return self._written_pairs

    @property
    def dropped_pairs(self) -> int:
        with self._lock:
            return self._dropped_pairs

    @property
    def error(self) -> str | None:
        with self._lock:
            return self._error

    def start(
        self,
        *,
        camera_metadata: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        if self.active:
            raise RuntimeError("A recording is already active")
        self.root.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_id = f"{timestamp}_{uuid4().hex[:8]}"
        session_dir = self.root / session_id
        session_dir.mkdir()
        self._session_dir = session_dir
        self._manifest = {
            "schema_version": SCHEMA_VERSION,
            "session_id": session_id,
            "state": "recording",
            "started_at": _utc_now(),
            "finished_at": None,
            "duration_seconds": 0.0,
            "source": self.source,
            "target_fps": self.fps,
            "paired_samples": 0,
            "dropped_pairs": 0,
            "payload_bytes": 0,
            "cameras": camera_metadata or {},
            "metadata": dict(metadata or {}),
            "videos": {},
            "samples_file": "samples.jsonl",
            "label": {
                "classification": "",
                "subject": "",
                "notes": "",
                "updated_at": None,
            },
        }
        _write_json(session_dir / "manifest.json", self._manifest)
        self._queue = queue.Queue(maxsize=self._queue_size)
        self._started_monotonic = time.monotonic()
        self._last_sequences = None
        self._written_pairs = 0
        self._dropped_pairs = 0
        self._error = None
        self._thread = threading.Thread(
            target=self._write_loop,
            name="dataset-recorder",
            daemon=True,
        )
        self._thread.start()
        return session_dir

    def submit(
        self,
        camera_a: RecordableFrame,
        camera_b: RecordableFrame,
        *,
        tracks: dict[str, Any] | None = None,
    ) -> bool:
        """Queue one preview pair plus matching engine observations.

        The videos are for human review. ``tracks`` is the exact live
        detector/tracker/pose payload for this preview frame when available,
        which makes later event evaluation independent of a second detector
        run over rendered overlays.
        """
        work_queue = self._queue
        if not self.active or work_queue is None:
            return False
        sequences = (camera_a.sequence, camera_b.sequence)
        if self._last_sequences is not None:
            if (
                sequences[0] < self._last_sequences[0]
                or sequences[1] < self._last_sequences[1]
            ):
                self._last_sequences = None
            elif (
                sequences[0] <= self._last_sequences[0]
                or sequences[1] <= self._last_sequences[1]
            ):
                return False
        try:
            work_queue.put_nowait((camera_a, camera_b, dict(tracks or {})))
        except queue.Full:
            with self._lock:
                self._dropped_pairs += 1
            return False
        self._last_sequences = sequences
        return True

    def stop(self) -> Path | None:
        thread = self._thread
        work_queue = self._queue
        if thread is None or work_queue is None:
            return self._session_dir
        if thread.is_alive():
            try:
                work_queue.put(None, timeout=2.0)
            except queue.Full:
                with self._lock:
                    self._error = self._error or "Recording queue did not drain"
        thread.join(timeout=5.0)
        if thread.is_alive():
            raise RuntimeError("Recording writer did not stop cleanly")
        self._thread = None
        self._queue = None
        self._finish_manifest()
        return self._session_dir

    def _write_loop(self) -> None:
        assert self._queue is not None
        assert self._session_dir is not None
        writers: dict[str, cv2.VideoWriter] = {}
        video_paths: dict[str, Path] = {}
        try:
            with (self._session_dir / "samples.jsonl").open("w", encoding="utf-8") as samples:
                while True:
                    pair = self._queue.get()
                    if pair is None:
                        break
                    camera_a, camera_b, tracks = pair
                    frames = (camera_a, camera_b)
                    if not writers:
                        for item in frames:
                            writer, path = self._open_writer(item)
                            writers[item.slot_id] = writer
                            video_paths[item.slot_id] = path
                    sample_index = self.written_pairs
                    for item in frames:
                        writers[item.slot_id].write(item.frame)
                    samples.write(
                        json.dumps(
                            {
                                "sample_index": sample_index,
                                "recorded_at_monotonic_ns": time.monotonic_ns(),
                                "A": self._frame_metadata(camera_a),
                                "B": self._frame_metadata(camera_b),
                                "capture_skew_ms": abs(
                                    camera_a.captured_at_ns - camera_b.captured_at_ns
                                )
                                / 1_000_000.0,
                                "tracks": tracks,
                            },
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
                    with self._lock:
                        self._written_pairs += 1
        except Exception as exc:
            with self._lock:
                self._error = str(exc)
        finally:
            for writer in writers.values():
                writer.release()
            if self._manifest is not None:
                self._manifest["videos"] = {
                    slot_id: path.name for slot_id, path in video_paths.items()
                }

    def _open_writer(self, item: RecordableFrame) -> tuple[cv2.VideoWriter, Path]:
        assert self._session_dir is not None
        height, width = item.frame.shape[:2]
        candidates = (("mp4v", ".mp4"), ("MJPG", ".avi"))
        for codec, suffix in candidates:
            path = self._session_dir / f"camera_{item.slot_id.lower()}{suffix}"
            writer = cv2.VideoWriter(
                str(path),
                cv2.VideoWriter_fourcc(*codec),
                self.fps,
                (width, height),
            )
            if writer.isOpened():
                return writer, path
            writer.release()
            path.unlink(missing_ok=True)
        raise RuntimeError("No supported MP4 or MJPEG video encoder is available")

    @staticmethod
    def _frame_metadata(item: RecordableFrame) -> dict[str, int]:
        return {
            "sequence": item.sequence,
            "frame_index": item.frame_index,
            "captured_at_ns": item.captured_at_ns,
            "published_at_ns": item.published_at_ns,
        }

    def _finish_manifest(self) -> None:
        if self._manifest is None or self._session_dir is None:
            return
        payload_bytes = sum(
            child.stat().st_size
            for child in self._session_dir.iterdir()
            if child.is_file() and child.name != "manifest.json"
        )
        self._manifest.update(
            {
                "state": "complete" if self.error is None else "failed",
                "finished_at": _utc_now(),
                "duration_seconds": round(
                    max(0.0, time.monotonic() - self._started_monotonic),
                    3,
                ),
                "paired_samples": self.written_pairs,
                "dropped_pairs": self.dropped_pairs,
                "payload_bytes": payload_bytes,
                "error": self.error,
            }
        )
        _write_json(self._session_dir / "manifest.json", self._manifest)
