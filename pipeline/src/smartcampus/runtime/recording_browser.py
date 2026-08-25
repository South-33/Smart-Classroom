from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
from pathlib import Path
import re
import threading
from typing import Any, BinaryIO, Mapping

import cv2

from ..person.body_pose import COCO_SKELETON
from .automatic_recording import default_automatic_recordings_dir
from .recorder_status import read_recorder_status
from .recording_sessions import load_manifest


DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
MAX_THUMBNAIL_WIDTH = 640
JPEG_QUALITY = 70
MAX_FOCUS_SAMPLES = 1_200
FOCUS_CACHE_SIZE = 64
MAX_SAMPLE_OFFSETS = 20_000


@dataclass(frozen=True, slots=True)
class RecordingFrame:
    jpeg: bytes
    at_seconds: float
    duration_seconds: float
    source_fps: float
    width: int
    height: int
    track_count: int


@dataclass(slots=True)
class _DecoderState:
    capture: cv2.VideoCapture
    key: tuple[str, str]
    next_frame_index: int
    fps: float
    frame_count: int


class RecordingLibrary:
    """Read-only recording catalog and bounded on-demand saved-video decoders.

    The library never opens a camera and never scans video payloads to build the
    catalog. At most one decoder per recorded camera is kept for the currently
    selected clip, and frame work is serialized so review cannot become a bursty
    parallel decode workload.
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
        self._captures: dict[str, _DecoderState] = {}
        self._focus_lock = threading.Lock()
        self._focus_cache: OrderedDict[tuple[str, int, int, int, int], dict[str, Any]] = OrderedDict()
        self._sample_stream: BinaryIO | None = None
        self._sample_key: tuple[str, int, int] | None = None
        self._sample_offsets: list[int] = []

    def close(self) -> None:
        with self._decoder_lock:
            self._close_captures()
            self._close_samples()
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
        self._enrich_event_groups(recordings)
        recordings.sort(key=lambda item: str(item.get("started_at") or ""), reverse=True)
        return {
            "available": True,
            "date": normalized_day,
            "days": self.list_days(),
            "recordings": recordings,
        }

    def frame(
        self,
        session_id: str,
        slot_id: str,
        *,
        at_seconds: float,
        show_boxes: bool = False,
        show_pose: bool = False,
        show_labels: bool = False,
    ) -> RecordingFrame:
        slot = str(slot_id).upper()
        if slot not in {"A", "B"}:
            raise ValueError("recording camera must be A or B")
        session_dir, manifest = self._session(session_id)
        video_path = self._video_path(session_dir, manifest, slot)
        requested = max(0.0, float(at_seconds))

        with self._decoder_lock:
            key = (str(video_path), slot)
            state = self._captures.get(slot)
            if state is None or state.key != key:
                state = self._open_capture(slot, video_path, key)
            fps = state.fps
            frame_count = state.frame_count
            target_index = 0 if fps <= 0.0 else int(round(requested * fps))
            if frame_count > 0:
                target_index = min(target_index, frame_count - 1)

            # Normal playback asks for nearby increasing frames. Read forward
            # instead of issuing a codec seek for every UI tick. Large jumps and
            # backwards seeks still use CAP_PROP_POS_FRAMES.
            forward_limit = max(4, int(max(1.0, fps) * 2.0))
            if target_index < state.next_frame_index or target_index - state.next_frame_index > forward_limit:
                state.capture.set(cv2.CAP_PROP_POS_FRAMES, float(target_index))
                state.next_frame_index = target_index

            frame = None
            while state.next_frame_index <= target_index:
                ok, decoded = state.capture.read()
                if not ok or decoded is None:
                    raise RuntimeError("recording frame could not be decoded")
                frame = decoded
                state.next_frame_index += 1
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

            track_count = 0
            if show_boxes or show_pose or show_labels:
                tracks, source_size = self._sample_tracks(
                    session_dir,
                    manifest,
                    slot,
                    target_index,
                )
                track_count = len(tracks)
                if tracks:
                    self._annotate_tracks(
                        frame,
                        tracks,
                        source_size=source_size,
                        show_boxes=show_boxes,
                        show_pose=show_pose,
                        show_labels=show_labels,
                    )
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
                track_count=track_count,
            )

    def _sample_tracks(
        self,
        session_dir: Path,
        manifest: Mapping[str, Any],
        slot: str,
        sample_index: int,
    ) -> tuple[list[Mapping[str, Any]], tuple[float, float]]:
        samples_name = str(manifest.get("samples_file") or "samples.jsonl").strip()
        if not samples_name or Path(samples_name).name != samples_name:
            return [], self._manifest_source_size(manifest, slot)
        samples_path = (session_dir / samples_name).resolve()
        if samples_path.parent != session_dir or not samples_path.is_file():
            return [], self._manifest_source_size(manifest, slot)

        try:
            stat = samples_path.stat()
            key = (str(samples_path), int(stat.st_mtime_ns), int(stat.st_size))
        except OSError:
            return [], self._manifest_source_size(manifest, slot)

        if self._sample_stream is None or self._sample_key != key:
            self._open_samples(samples_path, key)
        if self._sample_stream is None or not self._sample_offsets:
            return [], self._manifest_source_size(manifest, slot)

        index = min(max(0, int(sample_index)), len(self._sample_offsets) - 1)
        try:
            self._sample_stream.seek(self._sample_offsets[index])
            payload = json.loads(self._sample_stream.readline().decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
            return [], self._manifest_source_size(manifest, slot)
        if not isinstance(payload, Mapping):
            return [], self._manifest_source_size(manifest, slot)
        saved_tracks = payload.get("tracks")
        saved_tracks = saved_tracks if isinstance(saved_tracks, Mapping) else {}
        slot_payload = saved_tracks.get(slot)
        slot_payload = slot_payload if isinstance(slot_payload, Mapping) else {}
        raw_tracks = slot_payload.get("tracks")
        raw_tracks = raw_tracks if isinstance(raw_tracks, list) else []
        tracks = [item for item in raw_tracks if isinstance(item, Mapping)]
        frame_size = slot_payload.get("frame_size")
        if isinstance(frame_size, (list, tuple)) and len(frame_size) == 2:
            try:
                source_width = float(frame_size[0])
                source_height = float(frame_size[1])
                if source_width > 0.0 and source_height > 0.0:
                    return tracks, (source_width, source_height)
            except (TypeError, ValueError):
                pass
        return tracks, self._manifest_source_size(manifest, slot)

    def _open_samples(self, path: Path, key: tuple[str, int, int]) -> None:
        self._close_samples()
        try:
            stream = path.open("rb", buffering=0)
            offsets: list[int] = []
            while len(offsets) < MAX_SAMPLE_OFFSETS:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                offsets.append(offset)
            self._sample_stream = stream
            self._sample_key = key
            self._sample_offsets = offsets
        except OSError:
            self._close_samples()

    def _close_samples(self) -> None:
        stream = self._sample_stream
        self._sample_stream = None
        self._sample_key = None
        self._sample_offsets = []
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass

    @staticmethod
    def _manifest_source_size(
        manifest: Mapping[str, Any],
        slot: str,
    ) -> tuple[float, float]:
        cameras = manifest.get("cameras")
        cameras = cameras if isinstance(cameras, Mapping) else {}
        camera = cameras.get(slot)
        camera = camera if isinstance(camera, Mapping) else {}
        return (
            max(1.0, _number(camera.get("source_width"), 1.0)),
            max(1.0, _number(camera.get("source_height"), 1.0)),
        )

    @staticmethod
    def _annotate_tracks(
        frame: Any,
        tracks: list[Mapping[str, Any]],
        *,
        source_size: tuple[float, float],
        show_boxes: bool,
        show_pose: bool,
        show_labels: bool,
    ) -> None:
        frame_height, frame_width = frame.shape[:2]
        source_width, source_height = source_size
        scale_x = frame_width / max(1.0, source_width)
        scale_y = frame_height / max(1.0, source_height)

        for track in tracks:
            is_known = bool(track.get("is_known"))
            is_spoof = str(track.get("pad_status") or "").casefold() == "spoof"
            color = (40, 40, 235) if is_spoof else ((70, 220, 120) if is_known else (0, 190, 255))

            bbox = track.get("bbox")
            scaled_bbox: tuple[int, int, int, int] | None = None
            if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                try:
                    x1 = min(frame_width - 1, max(0, int(round(float(bbox[0]) * scale_x))))
                    y1 = min(frame_height - 1, max(0, int(round(float(bbox[1]) * scale_y))))
                    x2 = min(frame_width - 1, max(0, int(round(float(bbox[2]) * scale_x))))
                    y2 = min(frame_height - 1, max(0, int(round(float(bbox[3]) * scale_y))))
                    if x2 > x1 and y2 > y1:
                        scaled_bbox = (x1, y1, x2, y2)
                        if show_boxes:
                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
                except (TypeError, ValueError):
                    pass

            keypoints = track.get("pose_keypoints")
            if show_pose and isinstance(keypoints, (list, tuple)):
                points: list[tuple[int, int, float]] = []
                for point in keypoints:
                    if not isinstance(point, (list, tuple)) or len(point) < 3:
                        points.append((0, 0, 0.0))
                        continue
                    try:
                        points.append(
                            (
                                int(round(float(point[0]) * scale_x)),
                                int(round(float(point[1]) * scale_y)),
                                float(point[2]),
                            )
                        )
                    except (TypeError, ValueError):
                        points.append((0, 0, 0.0))
                for first, second in COCO_SKELETON:
                    if (
                        first >= len(points)
                        or second >= len(points)
                        or points[first][2] < 0.35
                        or points[second][2] < 0.35
                    ):
                        continue
                    cv2.line(frame, points[first][:2], points[second][:2], (255, 170, 40), 1, cv2.LINE_AA)
                for x, y, confidence in points:
                    if confidence >= 0.35:
                        cv2.circle(frame, (x, y), 2, (255, 210, 80), -1, cv2.LINE_AA)

            if not show_labels or not is_known or scaled_bbox is None:
                continue
            label = str(track.get("label") or "").strip()
            if not label:
                continue
            x1, y1, _x2, _y2 = scaled_bbox
            font_scale = 0.45
            thickness = 1
            (text_width, text_height), baseline = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                thickness,
            )
            badge_y1 = max(0, y1 - text_height - baseline - 6)
            badge_y2 = min(frame_height - 1, badge_y1 + text_height + baseline + 6)
            badge_x2 = min(frame_width - 1, x1 + text_width + 8)
            cv2.rectangle(frame, (x1, badge_y1), (badge_x2, badge_y2), (10, 16, 24), -1)
            cv2.rectangle(frame, (x1, badge_y1), (badge_x2, badge_y2), color, 1)
            cv2.putText(
                frame,
                label,
                (x1 + 4, badge_y2 - baseline - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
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

    def _open_capture(self, slot: str, path: Path, key: tuple[str, str]) -> _DecoderState:
        self._close_capture(slot)
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError("recording video could not be opened")
        state = _DecoderState(
            capture=capture,
            key=key,
            next_frame_index=0,
            fps=max(0.0, float(capture.get(cv2.CAP_PROP_FPS) or 0.0)),
            frame_count=max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)),
        )
        self._captures[slot] = state
        return state

    def _close_capture(self, slot: str) -> None:
        state = self._captures.pop(slot, None)
        if state is not None:
            state.capture.release()

    def _close_captures(self) -> None:
        for slot in tuple(self._captures):
            self._close_capture(slot)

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
        review = manifest.get("review_summary")
        review = review if isinstance(review, Mapping) else {}
        review_cameras = review.get("cameras")
        review_cameras = review_cameras if isinstance(review_cameras, Mapping) else {}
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
            activity = review_cameras.get(slot)
            activity = activity if isinstance(activity, Mapping) else {}
            camera_summary[slot] = {
                "name": camera.get("name"),
                "role": camera.get("role"),
                "unique_tracks": int(activity.get("unique_tracks") or 0),
                "peak_people": int(activity.get("peak_people") or 0),
                "known_labels": [str(value) for value in (activity.get("known_labels") or [])],
                "first_person_at_seconds": activity.get("first_person_at_seconds"),
                "last_person_at_seconds": activity.get("last_person_at_seconds"),
            }
        linked_event_ids = [str(value) for value in (metadata.get("linked_event_ids") or []) if str(value).strip()]
        linked_event_set = set(linked_event_ids)
        passage_by_id: dict[str, dict[str, Any]] = {}
        raw_passages = review.get("passage_events")
        raw_passages = raw_passages if isinstance(raw_passages, list) else []
        for event in raw_passages:
            normalized = RecordingLibrary._normalize_passage_event(event)
            if normalized is None:
                continue
            event_id = str(normalized.get("event_id") or "").strip()
            if linked_event_set and event_id not in linked_event_set:
                continue
            passage_by_id[event_id] = normalized
        linked_events = metadata.get("linked_events")
        linked_events = linked_events if isinstance(linked_events, list) else []
        for event in linked_events:
            normalized = RecordingLibrary._normalize_passage_event(event)
            if normalized is None:
                continue
            event_id = str(normalized.get("event_id") or "").strip()
            if linked_event_set and event_id not in linked_event_set:
                continue
            # Recorder-finalized passage metadata is preferred over the first
            # per-frame copy because identity may resolve later in the event.
            passage_by_id[event_id] = normalized
        passage_events = list(passage_by_id.values())
        confirmed = [event for event in passage_events if str(event.get("status") or "").casefold() == "confirmed"]
        entries = sum(1 for event in confirmed if str(event.get("direction") or "").casefold() == "entry")
        exits = sum(1 for event in confirmed if str(event.get("direction") or "").casefold() == "exit")
        unconfirmed = sum(1 for event in passage_events if str(event.get("status") or "").casefold() != "confirmed")
        known_labels = sorted(
            {
                str(value)
                for value in (review.get("known_labels") or [])
                if str(value).strip()
            }
            | {
                str(event.get("identity_label"))
                for event in passage_events
                if event.get("identity_label") not in (None, "")
            }
        )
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
            "linked_event_ids": linked_event_ids,
            "known_labels": known_labels,
            "known_count": len(known_labels),
            "unknown_track_count": int(review.get("unknown_track_count") or 0),
            "peak_people": int(review.get("peak_people") or 0),
            "has_people": bool(review.get("has_people")),
            "first_person_at_seconds": review.get("first_person_at_seconds"),
            "last_person_at_seconds": review.get("last_person_at_seconds"),
            "passage_events": passage_events,
            "entries": entries,
            "exits": exits,
            "unconfirmed_passages": unconfirmed,
            "cameras": camera_summary,
            "videos": available_videos,
            "playable": any(available_videos.values()),
            "error": manifest.get("error"),
        }

    @staticmethod
    def _normalize_passage_event(event: Any) -> dict[str, Any] | None:
        if not isinstance(event, Mapping):
            return None
        event_id = str(event.get("event_id") or "").strip()
        if not event_id:
            return None
        source = event.get("source")
        source = source if isinstance(source, Mapping) else {}
        arrival = event.get("arrival")
        arrival = arrival if isinstance(arrival, Mapping) else {}
        return {
            "event_id": event_id,
            "direction": str(event.get("direction") or ""),
            "status": str(event.get("status") or ""),
            "identity_label": (
                None if event.get("identity_label") in (None, "") else str(event.get("identity_label"))
            ),
            "confidence": (
                None if event.get("confidence") in (None, "") else _number(event.get("confidence"), 0.0)
            ),
            "reason": str(event.get("reason") or ""),
            "source_camera": (
                str(event.get("source_camera") or source.get("slot_id") or "").upper() or None
            ),
            "source_role": str(event.get("source_role") or source.get("camera_role") or "") or None,
            "arrival_camera": (
                str(event.get("arrival_camera") or arrival.get("slot_id") or "").upper() or None
            ),
            "arrival_role": str(event.get("arrival_role") or arrival.get("camera_role") or "") or None,
            "sample_index": event.get("sample_index"),
            "at_seconds": event.get("at_seconds"),
        }

    @staticmethod
    def _enrich_event_groups(recordings: list[dict[str, Any]]) -> None:
        groups: dict[str, dict[str, Any]] = {}
        for item in recordings:
            group_id = str(item.get("event_group_id") or "").strip()
            if not group_id:
                continue
            group = groups.setdefault(
                group_id,
                {
                    "known_labels": set(),
                    "passage_events": {},
                    "entries": 0,
                    "exits": 0,
                    "unconfirmed_passages": 0,
                },
            )
            group["known_labels"].update(str(value) for value in (item.get("known_labels") or []) if str(value).strip())
            for event in item.get("passage_events") or []:
                if not isinstance(event, Mapping):
                    continue
                event_id = str(event.get("event_id") or "").strip()
                if event_id:
                    group["passage_events"][event_id] = dict(event)

        for group in groups.values():
            events = list(group["passage_events"].values())
            confirmed = [event for event in events if str(event.get("status") or "").casefold() == "confirmed"]
            group["entries"] = sum(
                1 for event in confirmed if str(event.get("direction") or "").casefold() == "entry"
            )
            group["exits"] = sum(
                1 for event in confirmed if str(event.get("direction") or "").casefold() == "exit"
            )
            group["unconfirmed_passages"] = sum(
                1 for event in events if str(event.get("status") or "").casefold() != "confirmed"
            )

        for item in recordings:
            group_id = str(item.get("event_group_id") or "").strip()
            group = groups.get(group_id)
            if group is None:
                item["related_known_labels"] = []
                continue
            own_labels = {str(value) for value in (item.get("known_labels") or []) if str(value).strip()}
            item["related_known_labels"] = sorted(set(group["known_labels"]) - own_labels)
            if item.get("retention_class") == "context" and not item.get("passage_events"):
                item["passage_events"] = list(group["passage_events"].values())
                item["entries"] = int(group["entries"])
                item["exits"] = int(group["exits"])
                item["unconfirmed_passages"] = int(group["unconfirmed_passages"])


def _number(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)
