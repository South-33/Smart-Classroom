from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
from pathlib import Path
import re
import threading
from typing import Any, Mapping

import cv2

from .automatic_recording import default_automatic_recordings_dir
from .recorder_status import read_recorder_status
from .recording_sessions import load_manifest


DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
MAX_THUMBNAIL_WIDTH = 640
JPEG_QUALITY = 70
MAX_FOCUS_SAMPLES = 1_200
FOCUS_CACHE_SIZE = 64


@dataclass(frozen=True, slots=True)
class RecordingFrame:
    jpeg: bytes
    at_seconds: float
    duration_seconds: float
    source_fps: float
    width: int
    height: int


class RecordingLibrary:
    """Read-only recording catalog and one bounded on-demand decoder.

    The library never opens a camera and never scans video payloads to build the
    catalog. Only the currently selected clip is decoded, one requested frame at
    a time, and changing clips closes the previous decoder immediately.
    """

    def __init__(
        self,
        *,
        root: Path | None = None,
        recorder_status_path: Path | None = None,
    ) -> None:
        self._explicit_root = None if root is None else Path(root)
        self.recorder_status_path = recorder_status_path
        self._decoder_lock = threading.Lock()
        self._capture: cv2.VideoCapture | None = None
        self._capture_key: tuple[str, str] | None = None
        self._next_frame_index = 0
        self._capture_fps = 0.0
        self._capture_frames = 0
        self._focus_lock = threading.Lock()
        self._focus_cache: OrderedDict[tuple[str, int, int, int, int], dict[str, Any]] = OrderedDict()

    def close(self) -> None:
        with self._decoder_lock:
            self._close_capture()
        with self._focus_lock:
            self._focus_cache.clear()

    def root(self) -> Path:
        if self._explicit_root is not None:
            return self._explicit_root.expanduser().resolve()
        status = read_recorder_status(
            path=self.recorder_status_path,
            max_age_seconds=None,
        )
        if status is not None:
            value = str(status.get("root") or "").strip()
            if value:
                return Path(value).expanduser().resolve()
        return default_automatic_recordings_dir().expanduser().resolve()

    def list_days(self, *, limit: int = 120) -> list[str]:
        root = self.root()
        if not root.is_dir():
            return []
        days: set[str] = set()
        try:
            entries = root.iterdir()
            for child in entries:
                name = child.name
                stamp = name[:8]
                if len(name) >= 9 and name[8] == "_" and stamp.isdigit():
                    days.add(f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}")
        except OSError:
            return []
        return sorted(days, reverse=True)[: max(1, int(limit))]

    def list_day(self, day: str) -> dict[str, Any]:
        normalized_day = self._validate_day(day)
        root = self.root()
        prefix = normalized_day.replace("-", "")
        recordings: list[dict[str, Any]] = []
        if root.is_dir():
            for manifest_path in root.glob(f"{prefix}_*/manifest.json"):
                try:
                    manifest = load_manifest(manifest_path.parent)
                    recordings.append(self._catalog_item(manifest_path.parent, manifest))
                except (OSError, ValueError, TypeError):
                    continue
        recordings.sort(key=lambda item: str(item.get("started_at") or ""), reverse=True)
        return {
            "available": True,
            "date": normalized_day,
            "days": self.list_days(),
            "recordings": recordings,
        }

    def frame(self, session_id: str, slot_id: str, *, at_seconds: float) -> RecordingFrame:
        slot = str(slot_id).upper()
        if slot not in {"A", "B"}:
            raise ValueError("recording camera must be A or B")
        session_dir, manifest = self._session(session_id)
        video_path = self._video_path(session_dir, manifest, slot)
        requested = max(0.0, float(at_seconds))

        with self._decoder_lock:
            key = (str(video_path), slot)
            if self._capture is None or self._capture_key != key:
                self._open_capture(video_path, key)
            assert self._capture is not None
            fps = self._capture_fps
            frame_count = self._capture_frames
            target_index = 0 if fps <= 0.0 else int(round(requested * fps))
            if frame_count > 0:
                target_index = min(target_index, frame_count - 1)

            # Normal playback asks for nearby increasing frames. Read forward
            # instead of issuing a codec seek for every UI tick. Large jumps and
            # backwards seeks still use CAP_PROP_POS_FRAMES.
            forward_limit = max(4, int(max(1.0, fps) * 2.0))
            if target_index < self._next_frame_index or target_index - self._next_frame_index > forward_limit:
                self._capture.set(cv2.CAP_PROP_POS_FRAMES, float(target_index))
                self._next_frame_index = target_index

            frame = None
            while self._next_frame_index <= target_index:
                ok, decoded = self._capture.read()
                if not ok or decoded is None:
                    raise RuntimeError("recording frame could not be decoded")
                frame = decoded
                self._next_frame_index += 1
            if frame is None:
                raise RuntimeError("recording frame was not available")

            height, width = frame.shape[:2]
            if width > MAX_THUMBNAIL_WIDTH:
                target_height = max(1, round(height * MAX_THUMBNAIL_WIDTH / width))
                frame = cv2.resize(
                    frame,
                    (MAX_THUMBNAIL_WIDTH, target_height),
                    interpolation=cv2.INTER_AREA,
                )
                height, width = frame.shape[:2]
            ok, encoded = cv2.imencode(
                ".jpg",
                frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
            )
            if not ok:
                raise RuntimeError("recording preview could not be encoded")

            manifest_duration = _number(manifest.get("duration_seconds"), 0.0)
            measured_duration = frame_count / fps if fps > 0.0 and frame_count > 0 else 0.0
            duration = max(manifest_duration, measured_duration)
            actual_at = target_index / fps if fps > 0.0 else requested
            return RecordingFrame(
                jpeg=encoded.tobytes(),
                at_seconds=max(0.0, actual_at),
                duration_seconds=max(0.0, duration),
                source_fps=max(0.0, fps),
                width=int(width),
                height=int(height),
            )

    def focus(self, session_id: str) -> dict[str, Any]:
        """Return the most useful camera/time for one selected recording.

        This is deliberately lazy. The day catalog only reads manifests; the
        exact per-sample metadata is inspected only after a user selects one
        event/context clip. No video is decoded to make this choice.
        """
        session_dir, manifest = self._session(session_id)
        videos = manifest.get("videos")
        videos = videos if isinstance(videos, Mapping) else {}
        available: list[str] = []
        for slot in ("A", "B"):
            try:
                self._video_path(session_dir, manifest, slot)
            except FileNotFoundError:
                continue
            available.append(slot)
        default_slot = available[0] if available else "A"

        metadata = manifest.get("metadata")
        metadata = metadata if isinstance(metadata, Mapping) else {}
        retention_class = str(metadata.get("retention_class") or "background")
        if retention_class not in {"event", "context"}:
            return {
                "primary_camera": default_slot,
                "at_seconds": 0.0,
                "reason": "default",
            }

        samples_name = str(manifest.get("samples_file") or "samples.jsonl").strip()
        if not samples_name or Path(samples_name).name != samples_name:
            return {
                "primary_camera": default_slot,
                "at_seconds": 0.0,
                "reason": "default",
            }
        samples_path = (session_dir / samples_name).resolve()
        if samples_path.parent != session_dir or not samples_path.is_file():
            return {
                "primary_camera": default_slot,
                "at_seconds": 0.0,
                "reason": "default",
            }

        try:
            manifest_stat = (session_dir / "manifest.json").stat()
            samples_stat = samples_path.stat()
            cache_key = (
                session_dir.name,
                int(manifest_stat.st_mtime_ns),
                int(manifest_stat.st_size),
                int(samples_stat.st_mtime_ns),
                int(samples_stat.st_size),
            )
        except OSError:
            cache_key = (session_dir.name, 0, 0, 0, 0)
        with self._focus_lock:
            cached = self._focus_cache.get(cache_key)
            if cached is not None:
                self._focus_cache.move_to_end(cache_key)
                return dict(cached)

        linked_event_ids = {
            str(value)
            for value in (metadata.get("linked_event_ids") or [])
            if str(value).strip()
        }
        source_fps = max(0.0, _number(manifest.get("target_fps"), 0.0))
        scores = {"A": 0.0, "B": 0.0}
        strongest_sample = {"A": (0.0, 0), "B": (0.0, 0)}
        passage_choice: tuple[int, int, str, str] | None = None

        try:
            with samples_path.open("r", encoding="utf-8") as samples:
                for line_index, line in enumerate(samples):
                    if line_index >= MAX_FOCUS_SAMPLES:
                        break
                    try:
                        sample = json.loads(line)
                    except (json.JSONDecodeError, TypeError):
                        continue
                    if not isinstance(sample, Mapping):
                        continue
                    try:
                        sample_index = int(sample.get("sample_index") or line_index)
                    except (TypeError, ValueError):
                        continue
                    tracks = sample.get("tracks")
                    tracks = tracks if isinstance(tracks, Mapping) else {}

                    passage = tracks.get("passage")
                    passage = passage if isinstance(passage, Mapping) else {}
                    last_event = passage.get("last_event")
                    if isinstance(last_event, Mapping):
                        event_id = str(last_event.get("event_id") or "").strip()
                        event_matches = bool(linked_event_ids) and event_id in linked_event_ids
                        if event_matches:
                            arrival = last_event.get("arrival")
                            arrival = arrival if isinstance(arrival, Mapping) else {}
                            source = last_event.get("source")
                            source = source if isinstance(source, Mapping) else {}
                            arrival_slot = str(arrival.get("slot_id") or "").upper()
                            source_slot = str(source.get("slot_id") or "").upper()
                            candidate_slot = arrival_slot if arrival_slot in available else source_slot
                            if candidate_slot in available:
                                priority = 2 if arrival_slot == candidate_slot else 1
                                candidate = (
                                    priority,
                                    -sample_index,
                                    candidate_slot,
                                    "passage_arrival" if priority == 2 else "passage_source",
                                )
                                if passage_choice is None or candidate > passage_choice:
                                    passage_choice = candidate
                                if priority == 2:
                                    break

                    for slot in ("A", "B"):
                        slot_payload = tracks.get(slot)
                        slot_payload = slot_payload if isinstance(slot_payload, Mapping) else {}
                        slot_tracks = slot_payload.get("tracks")
                        slot_tracks = slot_tracks if isinstance(slot_tracks, list) else []
                        sample_score = 0.0
                        for track in slot_tracks:
                            if not isinstance(track, Mapping):
                                continue
                            sample_score += 1.0
                            if track.get("pose_keypoints"):
                                sample_score += 3.0
                            if str(track.get("decision_status") or "") == "accepted":
                                sample_score += 0.5
                            bbox = track.get("bbox")
                            if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                                try:
                                    width = max(0.0, float(bbox[2]) - float(bbox[0]))
                                    height = max(0.0, float(bbox[3]) - float(bbox[1]))
                                    sample_score += min(2.0, width * height / 100_000.0)
                                except (TypeError, ValueError):
                                    pass
                        scores[slot] += sample_score
                        if sample_score > strongest_sample[slot][0]:
                            strongest_sample[slot] = (sample_score, sample_index)
        except OSError:
            pass

        if passage_choice is not None:
            _, negative_index, primary_slot, reason = passage_choice
            sample_index = -negative_index
        else:
            primary_slot = max(
                available or [default_slot],
                key=lambda value: (scores.get(value, 0.0), value == default_slot),
            )
            sample_index = strongest_sample.get(primary_slot, (0.0, 0))[1]
            reason = "activity" if scores.get(primary_slot, 0.0) > 0.0 else "default"

        result = {
            "primary_camera": primary_slot,
            "at_seconds": round(sample_index / source_fps, 3) if source_fps > 0.0 else 0.0,
            "reason": reason,
        }
        with self._focus_lock:
            self._focus_cache[cache_key] = dict(result)
            self._focus_cache.move_to_end(cache_key)
            while len(self._focus_cache) > FOCUS_CACHE_SIZE:
                self._focus_cache.popitem(last=False)
        return result

    def _open_capture(self, path: Path, key: tuple[str, str]) -> None:
        self._close_capture()
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError("recording video could not be opened")
        self._capture = capture
        self._capture_key = key
        self._capture_fps = max(0.0, float(capture.get(cv2.CAP_PROP_FPS) or 0.0))
        self._capture_frames = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        self._next_frame_index = 0

    def _close_capture(self) -> None:
        capture = self._capture
        self._capture = None
        self._capture_key = None
        self._next_frame_index = 0
        self._capture_fps = 0.0
        self._capture_frames = 0
        if capture is not None:
            capture.release()

    def _session(self, session_id: str) -> tuple[Path, dict[str, Any]]:
        value = str(session_id).strip()
        if not SESSION_RE.fullmatch(value) or value in {".", ".."}:
            raise ValueError("invalid recording session")
        root = self.root()
        session_dir = (root / value).resolve()
        if session_dir.parent != root or not (session_dir / "manifest.json").is_file():
            raise FileNotFoundError("recording session not found")
        try:
            return session_dir, load_manifest(session_dir)
        except (OSError, ValueError, TypeError) as exc:
            raise FileNotFoundError("recording manifest is unavailable") from exc

    @staticmethod
    def _video_path(session_dir: Path, manifest: Mapping[str, Any], slot: str) -> Path:
        videos = manifest.get("videos")
        videos = videos if isinstance(videos, Mapping) else {}
        name = str(videos.get(slot) or "").strip()
        if not name or Path(name).name != name:
            raise FileNotFoundError("recording camera is not available yet")
        path = (session_dir / name).resolve()
        if path.parent != session_dir or not path.is_file():
            raise FileNotFoundError("recording camera file is missing")
        return path

    @staticmethod
    def _validate_day(day: str) -> str:
        value = str(day).strip()
        if not DATE_RE.fullmatch(value):
            raise ValueError("recording date must use YYYY-MM-DD")
        return value

    @staticmethod
    def _catalog_item(session_dir: Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
        metadata = manifest.get("metadata")
        metadata = metadata if isinstance(metadata, Mapping) else {}
        videos = manifest.get("videos")
        videos = videos if isinstance(videos, Mapping) else {}
        cameras = manifest.get("cameras")
        cameras = cameras if isinstance(cameras, Mapping) else {}
        available_videos = {
            slot: bool(
                isinstance(videos.get(slot), str)
                and Path(str(videos[slot])).name == str(videos[slot])
                and (session_dir / str(videos[slot])).is_file()
            )
            for slot in ("A", "B")
        }
        camera_summary: dict[str, dict[str, Any]] = {}
        for slot in ("A", "B"):
            camera = cameras.get(slot)
            camera = camera if isinstance(camera, Mapping) else {}
            camera_summary[slot] = {
                "name": camera.get("name"),
                "role": camera.get("role"),
            }
        return {
            "session_id": session_dir.name,
            "state": manifest.get("state"),
            "started_at": manifest.get("started_at"),
            "finished_at": manifest.get("finished_at"),
            "duration_seconds": _number(manifest.get("duration_seconds"), 0.0),
            "target_fps": _number(manifest.get("target_fps"), 0.0),
            "payload_bytes": int(manifest.get("payload_bytes") or 0),
            "paired_samples": int(manifest.get("paired_samples") or 0),
            "dropped_pairs": int(manifest.get("dropped_pairs") or 0),
            "retention_class": str(metadata.get("retention_class") or "background"),
            "event_group_id": metadata.get("event_group_id"),
            "trigger_reasons": list(metadata.get("trigger_reasons") or []),
            "linked_event_ids": list(metadata.get("linked_event_ids") or []),
            "cameras": camera_summary,
            "videos": available_videos,
            "playable": any(available_videos.values()),
            "error": manifest.get("error"),
        }


def _number(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)
