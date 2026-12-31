from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from concurrent.futures import Future, ThreadPoolExecutor
from bisect import bisect_left, bisect_right
import json
import math
import os
from pathlib import Path
import platform
import queue
import threading
import subprocess
import sys
import time
from typing import Any, Callable, Iterator, Mapping
from uuid import uuid4

import cv2

from pipeline.runtime.doorway import PASSAGE_BOTTOM_CONTACT_RATIO, PASSAGE_CONTACT_PAIR_SECONDS
from pipeline.preview.ipc import PreviewFrame
from pipeline.recording.ipc import RecordingFrame
from pipeline.recording.sidecars import SAMPLES_JSONL, TRACKS_30FPS_JSONL, open_jsonl_text
from pipeline.recording.timing import (
    TIMING_INDEX_FILENAME,
    build_timing_summary,
    capture_clock_anchor,
    sample_capture_ns,
    TimingIndex,
    timing_row,
)
from pipeline.runtime.site_time import SITE_TIME_ZONE


SCHEMA_VERSION = 2
ATTENDANCE_INDEX_DIRNAME = ".attendance-sessions"
ATTENDANCE_INDEX_COMPLETE_MARKER = ".complete"
DEFAULT_RECORDING_FPS = 10.0
REVIEW_SUMMARY_VERSION = 9
RECORDER_THREAD_STOP_TIMEOUT_SECONDS = 7.0
ENCODER_STOP_TIMEOUT_SECONDS = 5.0
DURABILITY_SYNC_INTERVAL_SECONDS = 5.0
RECORDING_COMPLETE_MARKER = "recording.complete"
VALIDATION_AUDIT_MARKER = "validation_audit.marker"
VALIDATION_AUDIT_COMPLETE_MARKER = "validation_audit.complete"
REVIEW_LEASE_MARKER = ".review_lease.json"
RecordableFrame = PreviewFrame | RecordingFrame


def _ffmpeg_executable() -> str:
    """Use the qualified recorder-local FFmpeg on Jetson, system FFmpeg elsewhere."""

    if sys.platform.startswith("linux") and platform.machine().lower() in {"aarch64", "arm64"}:
        try:
            import imageio_ffmpeg
        except ImportError:
            return "ffmpeg"
        return str(imageio_ffmpeg.get_ffmpeg_exe())
    return "ffmpeg"


def _compact_sample_tracks(
    tracks: Any,
    *,
    sample_at_seconds: float,
    captured_at_ns: int,
    emitted_passages: dict[str, dict[str, Any]],
    stale_passages: set[str] | None = None,
) -> Any:
    """Strip redundant passage ring history and null track fields before writing samples.jsonl.

    The engine's status passage ring retains historical events across sessions.
    Repeating the full ring on every frame bloated samples.jsonl by >50% and
    added unnecessary JSON serialization and random-seek work. Each session
    writes only in-session passage events when they first appear or change.
    """
    if not isinstance(tracks, Mapping):
        return tracks
    compact: dict[str, Any] = {}
    for key, value in tracks.items():
        if key in ("A", "B") and isinstance(value, Mapping):
            raw_tracks = value.get("tracks")
            if isinstance(raw_tracks, list):
                slot_copy = dict(value)
                slot_copy["tracks"] = [
                    {tk: tv for tk, tv in item.items() if tv is not None}
                    if isinstance(item, Mapping)
                    else item
                    for item in raw_tracks
                ]
                compact[key] = slot_copy
            else:
                compact[key] = value
        elif key == "passage" and isinstance(value, Mapping):
            raw_events = value.get("events")
            events = (
                [ev for ev in raw_events if isinstance(ev, Mapping)]
                if isinstance(raw_events, list)
                else []
            )
            from_last_event = False
            if not events:
                last_event = value.get("last_event")
                if isinstance(last_event, Mapping):
                    events = [last_event]
                    from_last_event = True
            fresh_events: list[dict[str, Any]] = []
            for event in events:
                event_id = str(event.get("event_id") or "").strip()
                if not event_id:
                    fresh_events.append(dict(event))
                    continue
                if stale_passages is not None and event_id in stale_passages:
                    continue
                previous = emitted_passages.get(event_id)
                if previous is None:
                    raw_ts = event.get("timestamp_ms")
                    event_timestamp_ms: float | None = None
                    if not isinstance(raw_ts, bool) and raw_ts is not None:
                        try:
                            val = float(raw_ts)
                            if math.isfinite(val):
                                event_timestamp_ms = val
                        except (TypeError, ValueError):
                            pass
                    if event_timestamp_ms is not None:
                        at_seconds = sample_at_seconds + (
                            event_timestamp_ms - (captured_at_ns / 1_000_000.0)
                        ) / 1000.0
                        if at_seconds < -0.5 or at_seconds > sample_at_seconds + 0.5:
                            if stale_passages is not None and at_seconds < -0.5:
                                stale_passages.add(event_id)
                            continue
                event_dict = dict(event)
                if previous == event_dict:
                    continue
                emitted_passages[event_id] = event_dict
                fresh_events.append(event_dict)
            if fresh_events:
                if from_last_event and len(fresh_events) == 1:
                    compact["passage"] = {"last_event": fresh_events[0]}
                else:
                    compact["passage"] = {"events": fresh_events}
        else:
            compact[key] = value
    return compact


def _compact_tracks_30fps_list(tracks: Any) -> list[dict[str, Any]]:
    if not isinstance(tracks, list):
        return []
    out: list[dict[str, Any]] = []
    for tr in tracks:
        if not isinstance(tr, Mapping):
            continue
        bbox = tr.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        entry: dict[str, Any] = {
            "track_id": tr.get("track_id"),
            "bbox": [round(float(v), 1) for v in bbox],
            "confidence": round(float(tr.get("confidence") or 0.0), 4),
        }
        if tr.get("pose_keypoints") is not None:
            entry["pose_keypoints"] = tr["pose_keypoints"]
        if tr.get("pose_direction") is not None:
            entry["pose_direction"] = tr["pose_direction"]
        if tr.get("appearance") is not None:
            entry["appearance"] = tr["appearance"]
        out.append(entry)
    return out


def _pair_subframes(
    camera_a: RecordableFrame,
    camera_b: RecordableFrame,
) -> list[tuple[dict[str, Any] | None, dict[str, Any] | None]]:
    meta_a = getattr(camera_a, "metadata", None)
    meta_b = getattr(camera_b, "metadata", None)
    raw_a = list(meta_a.get("subframes") or ()) if isinstance(meta_a, Mapping) else []
    raw_b = list(meta_b.get("subframes") or ()) if isinstance(meta_b, Mapping) else []
    sub_a = [item for item in raw_a if isinstance(item, Mapping)]
    sub_b = [item for item in raw_b if isinstance(item, Mapping)]
    if not sub_a and not sub_b:
        return []
    used_b: set[int] = set()
    pairs: list[tuple[int, dict[str, Any] | None, dict[str, Any] | None]] = []
    for item_a in sub_a:
        da = item_a.get("dispatch_id")
        matched_idx: int | None = None
        if da:
            for idx_b, item_b in enumerate(sub_b):
                if idx_b not in used_b and item_b.get("dispatch_id") == da:
                    matched_idx = idx_b
                    break
        if matched_idx is not None:
            used_b.add(matched_idx)
            item_b = sub_b[matched_idx]
            ts = max(int(item_a.get("captured_at_ns") or 0), int(item_b.get("captured_at_ns") or 0))
            pairs.append((ts, dict(item_a), dict(item_b)))
        else:
            pairs.append((int(item_a.get("captured_at_ns") or 0), dict(item_a), None))
    for idx_b, item_b in enumerate(sub_b):
        if idx_b not in used_b:
            pairs.append((int(item_b.get("captured_at_ns") or 0), None, dict(item_b)))
    pairs.sort(key=lambda row: row[0])
    return [(a, b) for _, a, b in pairs]


_Pair = tuple[RecordableFrame, RecordableFrame, dict[str, Any]]


class _PairQueue:
    """Close wakes the writer immediately, even when all pair slots are in use."""

    def __init__(self, maxsize: int) -> None:
        self._pairs: deque[_Pair] = deque()
        self._capacity = maxsize
        self._changed = threading.Condition()
        self._closed = False
        self.peak = 0

    def put(self, pair: _Pair, *, timeout: float) -> bool:
        with self._changed:
            if not self._changed.wait_for(
                lambda: self._closed or len(self._pairs) < self._capacity, timeout
            ):
                raise queue.Full
            if self._closed:
                return False
            self._pairs.append(pair)
            self.peak = max(self.peak, len(self._pairs))
            self._changed.notify_all()
            return True

    def get(self) -> _Pair | None:
        with self._changed:
            self._changed.wait_for(lambda: self._closed or self._pairs)
            if not self._pairs:
                return None
            pair = self._pairs.popleft()
            self._changed.notify_all()
            return pair

    def close(self) -> None:
        with self._changed:
            self._closed = True
            self._changed.notify_all()


class _DurabilitySyncWorker:
    """Keep at most one recording durability checkpoint off the drain thread."""

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="RecordingDurability",
        )
        self._pending: Future[None] | None = None
        self._closed = False

    @staticmethod
    def _sync(fds: tuple[int, ...], paths: tuple[Path, ...]) -> None:
        fadvise = getattr(os, "posix_fadvise", None)
        dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
        for fd in fds:
            os.fsync(fd)
            if fadvise is not None and dontneed is not None:
                try:
                    fadvise(fd, 0, 0, dontneed)
                except OSError:
                    pass
        for path in paths:
            if path.is_file():
                with path.open("r+b") as media:
                    media_fd = media.fileno()
                    os.fsync(media_fd)
                    if fadvise is not None and dontneed is not None:
                        try:
                            fadvise(media_fd, 0, 0, dontneed)
                        except OSError:
                            pass

    def _await_pending(self) -> None:
        pending = self._pending
        if pending is None:
            return
        self._pending = None
        try:
            pending.result()
        except BaseException as exc:
            raise RuntimeError(f"recording durability sync failed: {exc}") from exc

    def check(self) -> None:
        pending = self._pending
        if pending is not None and pending.done():
            self._await_pending()

    def request(self, fds: tuple[int, ...], paths: tuple[Path, ...]) -> None:
        if self._pending is not None:
            if not self._pending.done():
                # Coalesce overlapping checkpoints instead of blocking the writer thread
                # during slow idle-class NVMe fsyncs. Final finish() always awaits.
                return
            self._await_pending()
        if self._closed:
            raise RuntimeError("recording durability worker is closed")
        self._pending = self._executor.submit(self._sync, tuple(fds), tuple(paths))

    def finish(self) -> None:
        if self._closed:
            return
        try:
            self._await_pending()
        finally:
            self._executor.shutdown(wait=True, cancel_futures=False)
            self._closed = True


class FragmentedVideoWriter:
    """Append compressed one-second MP4 fragments without a final-file dependency."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int]) -> None:
        width, height = size
        self.path = path
        target_kbps = max(400, round(float(fps) * 300.0))
        maxrate_kbps = max(550, round(float(fps) * 400.0))
        bufsize_kbps = maxrate_kbps * 2
        self._process = subprocess.Popen([
            _ffmpeg_executable(), "-hide_banner", "-loglevel", "error", "-y",
            "-filter_threads", "1", "-f", "rawvideo", "-pixel_format", "bgr24",
            "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "pipe:0",
            "-an", "-c:v", "mpeg4", "-threads", "1",
            "-b:v", f"{target_kbps}k", "-maxrate", f"{maxrate_kbps}k",
            "-bufsize", f"{bufsize_kbps}k", "-qmin", "3",
            "-pix_fmt", "yuv420p", "-g", str(max(1, round(fps))),
            "-movflags", "+empty_moov+default_base_moof", "-frag_duration", "1000000",
            "-flush_packets", "1", str(path),
        ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self._input_closed_at: float | None = None

    def write(self, frame: Any) -> None:
        if self._process.poll() is not None:
            raise RuntimeError(self._process.stderr.read().decode(errors="replace"))
        self._process.stdin.write(memoryview(frame).cast("B"))

    def close_input(self) -> None:
        """Send EOF without waiting so paired encoders can finalize together."""
        if self._process.stdin is not None and not self._process.stdin.closed:
            try:
                self._process.stdin.close()
            except OSError:
                pass
            self._input_closed_at = time.monotonic()

    def release(self) -> None:
        self.close_input()
        closed_at = self._input_closed_at
        if closed_at is None:
            closed_at = time.monotonic()
            self._input_closed_at = closed_at
        remaining = max(
            0.0,
            ENCODER_STOP_TIMEOUT_SECONDS - (time.monotonic() - closed_at),
        )
        try:
            try:
                code = self._process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
                raise RuntimeError("recording encoder did not finish")
            error = self._process.stderr.read().decode(errors="replace")
        finally:
            if self._process.stderr is not None:
                self._process.stderr.close()
        if code:
            raise RuntimeError(f"recording encoder failed: {error}")


class RecordingReviewSummary:
    """Small searchable index derived from metadata already written per frame.

    The exact detector/tracker/pose payload remains in the sample sidecar. This
    class only keeps compact facts that the recordings UI needs for filtering
    and browsing, so new recordings do not need a later metadata scan.
    """

    def __init__(self, fps: float) -> None:
        self.fps = max(0.0, float(fps))
        self._camera_track_ids = {"A": set(), "B": set()}
        self._camera_known_labels = {"A": set(), "B": set()}
        self._camera_peak_people = {"A": 0, "B": 0}
        self._camera_person_samples = {"A": 0, "B": 0}
        self._camera_bottom_contact_samples = {"A": 0, "B": 0}
        self._camera_bottom_intervals: dict[str, list[list[int]]] = {"A": [], "B": []}
        self._track_bottom_intervals: dict[str, dict[int, list[list[int]]]] = {"A": {}, "B": {}}
        self._contact_positions: dict[str, dict[int, tuple[float, ...]]] = {"A": {}, "B": {}}
        self._contact_motion: dict[str, set[int]] = {"A": set(), "B": set()}
        self._camera_max_bottom_ratio = {"A": 0.0, "B": 0.0}
        self._camera_first_person_sample: dict[str, int | None] = {"A": None, "B": None}
        self._camera_last_person_sample: dict[str, int | None] = {"A": None, "B": None}
        self._camera_first_bottom_contact_sample: dict[str, int | None] = {"A": None, "B": None}
        self._camera_last_bottom_contact_sample: dict[str, int | None] = {"A": None, "B": None}
        self._known_labels: set[str] = set()
        self._known_presence: dict[tuple[str, str], dict[str, Any]] = {}
        self._passage_events: dict[str, dict[str, Any]] = {}
        self._stale_event_ids: set[str] = set()
        self._first_person_sample: int | None = None
        self._last_person_sample: int | None = None
        self._peak_people_total = 0
        self._sample_times: dict[int, float] = {}

    def observe(
        self,
        sample_index: int,
        tracks: Mapping[str, Any] | None,
        *,
        captured_at_ns: int | float | None = None,
        at_seconds: float | None = None,
    ) -> None:
        idx = int(sample_index)
        sample_sec = max(0.0, float(at_seconds)) if at_seconds is not None else idx / max(self.fps, 1)
        self._sample_times[idx] = sample_sec
        current_at_seconds = round(sample_sec, 3)
        payload = tracks if (type(tracks) is dict or isinstance(tracks, Mapping)) else {}
        total_people = 0
        for slot in ("A", "B"):
            slot_payload = payload.get(slot)
            slot_payload = slot_payload if (type(slot_payload) is dict or isinstance(slot_payload, Mapping)) else {}
            raw_tracks = slot_payload.get("tracks")
            if type(raw_tracks) is list:
                people = [track for track in raw_tracks if type(track) is dict or isinstance(track, Mapping)]
            else:
                people = []
            count = len(people)
            total_people += count
            self._camera_peak_people[slot] = max(self._camera_peak_people[slot], count)
            if count:
                self._camera_person_samples[slot] += 1
                if self._camera_first_person_sample[slot] is None:
                    self._camera_first_person_sample[slot] = idx
                self._camera_last_person_sample[slot] = idx
            frame_size = slot_payload.get("frame_size")
            frame_height = None
            if isinstance(frame_size, (list, tuple)) and len(frame_size) == 2:
                try:
                    frame_height = float(frame_size[1])
                except (TypeError, ValueError):
                    frame_height = None
            sample_bottom_contact = False
            for track in people:
                bottom_ratio = _track_bottom_ratio(track, frame_height=frame_height)
                if bottom_ratio is not None:
                    self._camera_max_bottom_ratio[slot] = max(
                        self._camera_max_bottom_ratio[slot], bottom_ratio
                    )
                    if bottom_ratio >= PASSAGE_BOTTOM_CONTACT_RATIO:
                        sample_bottom_contact = True
                try:
                    track_id = int(track.get("track_id"))
                except (TypeError, ValueError):
                    track_id = -1
                if bottom_ratio is not None and bottom_ratio >= PASSAGE_BOTTOM_CONTACT_RATIO:
                    intervals = self._track_bottom_intervals[slot].setdefault(track_id, [])
                    if intervals and current_at_seconds - self._seconds(intervals[-1][1]) <= 1.0:
                        intervals[-1][1] = idx
                    else:
                        intervals.append([idx, idx])
                    bbox = track.get("bbox")
                    if frame_height and isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                        position = tuple(float(value) / frame_height for value in bbox)
                        previous = self._contact_positions[slot].get(track_id)
                        if previous is None or max(abs(a - b) for a, b in zip(previous, position)) >= 0.05:
                            self._contact_motion[slot].add(idx)
                            self._contact_positions[slot][track_id] = position
                if track_id >= 0:
                    self._camera_track_ids[slot].add(track_id)
                label = str(track.get("label") or "").strip()
                known = bool(track.get("is_known")) and bool(label) and not label.casefold().startswith("unknown")
                if known:
                    self._known_labels.add(label)
                    self._camera_known_labels[slot].add(label)

                decision_status = str(track.get("decision_status") or "").casefold()
                accepted_label = str(track.get("decision_label") or label or "").strip()
                accepted = bool(track.get("is_known")) and bool(accepted_label) and (
                    decision_status == "accepted" or (not decision_status and known)
                )
                if accepted and not accepted_label.casefold().startswith("unknown"):
                    confidence = _safe_float(
                        track.get("decision_score")
                        if track.get("decision_score") is not None
                        else track.get("confidence")
                    )
                    key = (accepted_label, slot)
                    presence = self._known_presence.get(key)
                    if presence is None:
                        self._known_presence[key] = {
                            "identity_label": accepted_label,
                            "camera": slot,
                            "first_sample_index": idx,
                            "last_sample_index": idx,
                            "first_confidence": confidence,
                            "last_confidence": confidence,
                            "samples": 1,
                        }
                    else:
                        presence["last_sample_index"] = idx
                        presence["last_confidence"] = confidence
                        presence["samples"] = int(presence.get("samples") or 0) + 1
            if sample_bottom_contact:
                intervals = self._camera_bottom_intervals[slot]
                if (intervals and idx - intervals[-1][1] <= max(1, int(self.fps))
                        and current_at_seconds - self._seconds(intervals[-1][1]) <= 1.0):
                    intervals[-1][1] = idx
                else:
                    intervals.append([idx, idx])
                self._camera_bottom_contact_samples[slot] += 1
                if self._camera_first_bottom_contact_sample[slot] is None:
                    self._camera_first_bottom_contact_sample[slot] = idx
                self._camera_last_bottom_contact_sample[slot] = idx
        if total_people:
            self._peak_people_total = max(self._peak_people_total, total_people)
            if self._first_person_sample is None:
                self._first_person_sample = idx
            self._last_person_sample = idx

        passage = payload.get("passage")
        passage = passage if (type(passage) is dict or isinstance(passage, Mapping)) else {}
        raw_events = passage.get("events")
        if type(raw_events) is list:
            events = [event for event in raw_events if type(event) is dict or isinstance(event, Mapping)]
        else:
            events = []
        if not events:
            last_event = passage.get("last_event")
            if type(last_event) is dict or isinstance(last_event, Mapping):
                events = [last_event]
        sample_timestamp_ms: float | None = None
        if events and captured_at_ns is not None:
            sample_timestamp_ns = _safe_float(captured_at_ns)
            if sample_timestamp_ns is not None:
                sample_timestamp_ms = sample_timestamp_ns / 1_000_000.0
        for event in events:
            raw_event_id = event.get("event_id")
            if not raw_event_id:
                continue
            event_id = raw_event_id.strip() if type(raw_event_id) is str else str(raw_event_id).strip()
            if not event_id or event_id in self._stale_event_ids:
                continue
            previous = self._passage_events.get(event_id)
            if previous is None:
                event_at_seconds = current_at_seconds
                event_timestamp_ms = _safe_float(event.get("timestamp_ms"))
                if event_timestamp_ms is not None and sample_timestamp_ms is not None:
                    event_at_seconds += (event_timestamp_ms - sample_timestamp_ms) / 1000.0
                # Ignore stale entries from the recent-event ring so they do not pollute later recordings.
                if event_at_seconds < -0.5:
                    self._stale_event_ids.add(event_id)
                    continue
                if event_at_seconds > current_at_seconds + 0.5:
                    continue
                first_sample_index = idx
                first_at_seconds = round(event_at_seconds, 3)
            else:
                raw_label = event.get("identity_label")
                norm_label = None if raw_label in (None, "") else str(raw_label)
                if (
                    previous["identity_label"] == norm_label
                    and previous["status"] == str(event.get("status") or "")
                ):
                    raw_src = event.get("identity_source")
                    if previous["identity_source"] == (None if raw_src in (None, "") else str(raw_src)):
                        continue
                first_sample_index = int(previous.get("sample_index") or 0)
                first_at_seconds = _safe_float(previous.get("at_seconds"))
                if first_at_seconds is None:
                    first_at_seconds = self._seconds(first_sample_index)
            source = event.get("source")
            source = source if (type(source) is dict or isinstance(source, Mapping)) else {}
            arrival = event.get("arrival")
            arrival = arrival if (type(arrival) is dict or isinstance(arrival, Mapping)) else {}
            self._passage_events[event_id] = {
                "event_id": event_id,
                "direction": str(event.get("direction") or ""),
                "status": str(event.get("status") or ""),
                "identity_label": (
                    None
                    if event.get("identity_label") in (None, "")
                    else str(event.get("identity_label"))
                ),
                "identity_source": (
                    None
                    if event.get("identity_source") in (None, "")
                    else str(event.get("identity_source"))
                ),
                "identity_confidence": _safe_float(event.get("identity_confidence")),
                "confidence": _safe_float(event.get("confidence")),
                "reason": str(event.get("reason") or ""),
                "source_camera": str(source.get("slot_id") or "").upper() or None,
                "source_role": str(source.get("camera_role") or "") or None,
                "source_track_id": (
                    None if source.get("track_id") is None else int(source.get("track_id"))
                ),
                "source_evidence_timestamp_ms": _safe_float(
                    source.get("evidence_timestamp_ms")
                ),
                "arrival_camera": str(arrival.get("slot_id") or "").upper() or None,
                "arrival_role": str(arrival.get("camera_role") or "") or None,
                "arrival_track_id": (
                    None if arrival.get("track_id") is None else int(arrival.get("track_id"))
                ),
                "arrival_evidence_timestamp_ms": _safe_float(
                    arrival.get("evidence_timestamp_ms")
                ),
                "sample_index": first_sample_index,
                "at_seconds": first_at_seconds,
            }

    def payload(self) -> dict[str, Any]:
        cameras: dict[str, Any] = {}
        for slot in ("A", "B"):
            cameras[slot] = {
                "unique_tracks": len(self._camera_track_ids[slot]),
                "peak_people": self._camera_peak_people[slot],
                "samples_with_people": self._camera_person_samples[slot],
                "known_labels": sorted(self._camera_known_labels[slot]),
                "first_person_at_seconds": self._seconds_optional(self._camera_first_person_sample[slot]),
                "last_person_at_seconds": self._seconds_optional(self._camera_last_person_sample[slot]),
                "bottom_contact_intervals": [
                    {"first_sample_index": first, "last_sample_index": last,
                     "start_seconds": self._seconds(first), "end_seconds": self._seconds(last)}
                    for first, last in self._camera_bottom_intervals[slot]
                ],
                "bottom_contact_ratio_threshold": PASSAGE_BOTTOM_CONTACT_RATIO,
                "samples_with_bottom_contact": self._camera_bottom_contact_samples[slot],
                "has_bottom_contact": self._camera_bottom_contact_samples[slot] > 0,
                "max_bottom_ratio": round(self._camera_max_bottom_ratio[slot], 6),
                "first_bottom_contact_at_seconds": self._seconds_optional(
                    self._camera_first_bottom_contact_sample[slot]
                ),
                "last_bottom_contact_at_seconds": self._seconds_optional(
                    self._camera_last_bottom_contact_sample[slot]
                ),
            }
        known_presence = []
        for presence in self._known_presence.values():
            first_sample = int(presence["first_sample_index"])
            last_sample = int(presence["last_sample_index"])
            known_presence.append(
                {
                    "identity_label": str(presence["identity_label"]),
                    "camera": str(presence["camera"]),
                    "first_at_seconds": self._seconds(first_sample),
                    "last_at_seconds": self._seconds(last_sample),
                    "first_confidence": presence.get("first_confidence"),
                    "last_confidence": presence.get("last_confidence"),
                    "samples": int(presence.get("samples") or 0),
                }
            )
        known_presence.sort(key=lambda item: (item["identity_label"], item["camera"]))
        return {
            "version": REVIEW_SUMMARY_VERSION,
            "passage_neighborhoods": self._passage_neighborhoods(),
            "boundary_context_required": bool(self._boundary_neighborhoods()),
            "known_labels": sorted(self._known_labels),
            "known_count": len(self._known_labels),
            "known_presence": known_presence,
            "peak_people": self._peak_people_total,
            "has_people": self._first_person_sample is not None,
            "first_person_at_seconds": self._seconds_optional(self._first_person_sample),
            "last_person_at_seconds": self._seconds_optional(self._last_person_sample),
            "cameras": cameras,
            "passage_events": list(self._passage_events.values()),
        }

    def _passage_neighborhoods(self) -> list[dict[str, int]]:
        """Pair contact episode boundaries, never whole stationary occupancy spans."""
        boundaries = {
            slot: sorted({index for intervals in self._track_bottom_intervals[slot].values()
                          for first, last in intervals for index in (first, last)} | self._contact_motion[slot])
            for slot in ("A", "B")
        }
        samples = sorted(self._sample_times)
        if not samples:
            samples = list(range(max(boundaries["A"] + boundaries["B"], default=-1) + 1))
        times = [self._seconds(index) for index in samples]
        outside_times = [self._seconds(index) for index in boundaries["B"]]
        windows = []
        for inside_index in boundaries["A"]:
            at = self._seconds(inside_index)
            for outside_index in boundaries["B"][bisect_left(outside_times, at - PASSAGE_CONTACT_PAIR_SECONDS):bisect_right(outside_times, at + PASSAGE_CONTACT_PAIR_SECONDS)]:
                other = self._seconds(outside_index)
                left = max(0, bisect_left(times, min(at, other) - 2))
                right = min(len(samples) - 1, bisect_right(times, max(at, other) + 2) - 1)
                if right >= left:
                    windows.append((samples[left], samples[right]))
        windows.extend(self._boundary_neighborhoods())
        merged = []
        for first, last in sorted(windows):
            if merged and first <= merged[-1]["last_sample_index"] + 1:
                merged[-1]["last_sample_index"] = max(last, merged[-1]["last_sample_index"])
            else:
                merged.append({"first_sample_index": first, "last_sample_index": last})
        return merged

    def _boundary_neighborhoods(self) -> list[tuple[int, int]]:
        """Keep one-sided contact at file edges; its other view may be adjacent."""
        samples = sorted(self._sample_times)
        if not samples:
            return []
        times = [self._seconds(index) for index in samples]
        boundaries = {slot: sorted({index for intervals in self._track_bottom_intervals[slot].values()
                                    for first, last in intervals for index in (first, last)} | self._contact_motion[slot])
                      for slot in ("A", "B")}
        windows = []
        for slot, other in (("A", "B"), ("B", "A")):
            other_times = [self._seconds(index) for index in boundaries[other]]
            for index in boundaries[slot]:
                at = self._seconds(index)
                if bisect_right(other_times, at + PASSAGE_CONTACT_PAIR_SECONDS) > bisect_left(other_times, at - PASSAGE_CONTACT_PAIR_SECONDS):
                    continue
                if at - times[0] <= PASSAGE_CONTACT_PAIR_SECONDS:
                    windows.append((samples[0], samples[min(len(samples) - 1, bisect_right(times, at + 2) - 1)]))
                if times[-1] - at <= PASSAGE_CONTACT_PAIR_SECONDS:
                    windows.append((samples[max(0, bisect_left(times, at - 2))], samples[-1]))
        return windows

    def _seconds(self, sample_index: int) -> float:
        actual = self._sample_times.get(int(sample_index))
        if actual is not None:
            return round(actual, 3)
        return round(sample_index / self.fps, 3) if self.fps > 0.0 else 0.0

    def _seconds_optional(self, sample_index: int | None) -> float | None:
        return None if sample_index is None else self._seconds(sample_index)


def passage_review_windows(
    summary: Mapping[str, Any], *, fps: float, duration_seconds: float,
    crossing_seconds: float = PASSAGE_CONTACT_PAIR_SECONDS, context_seconds: float = 2.0,
) -> list[dict[str, float]] | None:
    """Find paired doorway neighborhoods from the recorder's compact index.

    Source time decides proximity; saved sample indices select video frames.
    None means the interval index is unavailable, never reviewed absence.
    """
    cameras = summary.get("cameras") or {}
    if fps <= 0 or set(cameras) != {"A", "B"}:
        return None
    if any("bottom_contact_intervals" not in cameras[slot] for slot in ("A", "B")):
        return None
    if "passage_neighborhoods" in summary:
        return [{"start_seconds": max(0, int(row["first_sample_index"])) / fps,
                 "end_seconds": min(duration_seconds, (int(row["last_sample_index"]) + 1) / fps)}
                for row in summary["passage_neighborhoods"]]
    windows: list[tuple[float, float]] = []
    padding_frames = math.ceil(context_seconds * fps)
    for inside in cameras["A"]["bottom_contact_intervals"]:
        for outside in cameras["B"]["bottom_contact_intervals"]:
            gap = max(float(inside["start_seconds"]), float(outside["start_seconds"])) - min(
                float(inside["end_seconds"]), float(outside["end_seconds"])
            )
            if gap > crossing_seconds:
                continue
            first = min(int(inside["first_sample_index"]), int(outside["first_sample_index"]))
            last = max(int(inside["last_sample_index"]), int(outside["last_sample_index"]))
            windows.append((max(0, first - padding_frames) / fps,
                            min(round(duration_seconds * fps), last + 1 + padding_frames) / fps))
    merged: list[dict[str, float]] = []
    for start, end in sorted(windows):
        if end <= start:
            continue
        if merged and start <= merged[-1]["end_seconds"]:
            merged[-1]["end_seconds"] = max(merged[-1]["end_seconds"], end)
        else:
            merged.append({"start_seconds": start, "end_seconds": end})
    return merged


def _track_bottom_ratio(track: Mapping[str, Any], *, frame_height: float | None) -> float | None:
    """Bounding-box bottom in source-frame coordinates; pose is irrelevant here."""
    if frame_height is None or frame_height <= 0:
        return None
    bbox = track.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        y2 = _safe_float(bbox[3])
        if y2 is not None:
            return max(0.0, min(2.0, y2 / frame_height))
    return None


def _safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_recording_review_summary(session_dir: Path) -> dict[str, Any]:
    """Backfill the compact review index for an existing recording."""
    session_dir = Path(session_dir)
    manifest = load_manifest(session_dir)
    samples_name = str(manifest.get("samples_file") or "samples.jsonl").strip()
    if not samples_name or Path(samples_name).name != samples_name:
        return RecordingReviewSummary(_safe_float(manifest.get("target_fps")) or 0.0).payload()
    samples_path = session_dir / samples_name
    summary = RecordingReviewSummary(_safe_float(manifest.get("target_fps")) or 0.0)
    timing_index = TimingIndex.load(session_dir, manifest)
    if samples_path.is_file():
        with open_jsonl_text(samples_path) as samples:
            for line_index, line in enumerate(samples):
                try:
                    sample = json.loads(line)
                except (json.JSONDecodeError, TypeError):
                    continue
                if not isinstance(sample, Mapping):
                    continue
                try:
                    sample_index = int(sample.get("sample_index", line_index))
                except (TypeError, ValueError):
                    sample_index = line_index
                tracks = sample.get("tracks")
                captured_at_ns = sample_capture_ns(sample)
                summary.observe(
                    sample_index,
                    tracks if isinstance(tracks, Mapping) else {},
                    captured_at_ns=captured_at_ns,
                    at_seconds=timing_index.sample_time_seconds(sample_index),
                )
    payload = summary.payload()
    manifest["review_summary"] = payload
    _write_json(session_dir / "manifest.json", manifest)
    return payload


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def manifest_has_attendance_evidence(manifest: Mapping[str, Any]) -> bool:
    """Return whether one recording can contribute recovered attendance."""

    metadata = manifest.get("metadata")
    metadata = metadata if isinstance(metadata, Mapping) else {}
    if any(isinstance(event, Mapping) for event in metadata.get("linked_events") or ()):
        return True
    if any(str(value).strip() for value in metadata.get("linked_event_ids") or ()):
        return True
    review = manifest.get("review_summary")
    review = review if isinstance(review, Mapping) else {}
    return bool(
        review.get("known_labels")
        or review.get("known_presence")
        or review.get("passage_events")
    )


def _sync_attendance_marker(session_dir: Path, manifest: Mapping[str, Any]) -> None:
    index_dir = Path(session_dir).parent / ATTENDANCE_INDEX_DIRNAME
    marker = index_dir / Path(session_dir).name
    try:
        if manifest_has_attendance_evidence(manifest):
            index_dir.mkdir(parents=True, exist_ok=True)
            marker.touch(exist_ok=True)
        elif index_dir.is_dir():
            marker.unlink(missing_ok=True)
    except OSError:
        pass


def publish_recording_attendance_index(root: Path, session_ids: set[str]) -> bool:
    """Mark a complete sparse index after retention has scanned the archive."""

    root = Path(root)
    index_dir = root / ATTENDANCE_INDEX_DIRNAME
    complete = index_dir / ATTENDANCE_INDEX_COMPLETE_MARKER
    try:
        index_dir.mkdir(parents=True, exist_ok=True)
        complete.unlink(missing_ok=True)
        with os.scandir(index_dir) as entries:
            for entry in entries:
                if entry.name == ATTENDANCE_INDEX_COMPLETE_MARKER:
                    continue
                if not (root / entry.name / "manifest.json").is_file():
                    Path(entry.path).unlink(missing_ok=True)
        for session_id in session_ids:
            if Path(session_id).name == session_id:
                (index_dir / session_id).touch(exist_ok=True)
        complete.touch(exist_ok=True)
        return True
    except OSError:
        complete.unlink(missing_ok=True)
        return False


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    if path.name == "manifest.json":
        _sync_attendance_marker(path.parent, payload)


def load_manifest(session_dir: Path) -> dict[str, Any]:
    return json.loads((Path(session_dir) / "manifest.json").read_text(encoding="utf-8"))


def recover_fragmented_recording(session: Path, manifest: dict[str, Any]) -> None:
    """Keep only the decodable paired prefix and its exact matching sidecars."""
    counts = []
    paths = [session / f"camera_{slot}.mp4" for slot in ("a", "b")]
    for path in paths:
        capture = cv2.VideoCapture(str(path))
        count = 0
        while capture.isOpened():
            ok, _ = capture.read()
            if not ok:
                break
            count += 1
        capture.release()
        counts.append(count)
    sidecars = [session / SAMPLES_JSONL, session / TIMING_INDEX_FILENAME]
    for path in sidecars:
        count = 0
        if path.is_file():
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    try:
                        row = json.loads(line)
                        if int(row["sample_index"]) != count:
                            break
                    except (ValueError, KeyError, TypeError):
                        break
                    count += 1
        counts.append(count)
    paired = min(counts)
    if paired:
        for path in paths:
            temporary = path.with_name(path.stem + ".recovered.mp4")
            completed = subprocess.run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(path),
                "-frames:v", str(paired), "-an", "-c:v", "copy",
                "-movflags", "+empty_moov+default_base_moof", "-frag_duration", "1000000", str(temporary),
            ], capture_output=True, text=True)
            if completed.returncode:
                raise RuntimeError(f"could not recover recording prefix: {completed.stderr}")
            temporary.replace(path)
    for path in sidecars:
        if not path.is_file():
            continue
        temporary = path.with_suffix(".recovered.jsonl")
        with path.open(encoding="utf-8") as source, temporary.open("w", encoding="utf-8") as target:
            for index, line in enumerate(source):
                if index >= paired:
                    break
                target.write(line)
        temporary.replace(path)
    manifest["paired_samples"] = paired
    manifest["videos"] = {slot.upper(): f"camera_{slot}.mp4" for slot in ("a", "b")}


def iter_recordings(root: Path) -> Iterator[tuple[Path, dict[str, Any]]]:
    """Yield recording manifests without retaining the whole archive in memory."""
    root = Path(root)
    if not root.exists():
        return
    for manifest_path in root.glob("*/manifest.json"):
        try:
            yield manifest_path.parent, load_manifest(manifest_path.parent)
        except (OSError, ValueError, TypeError):
            continue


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


class DualPreviewRecorder:
    """Bounded paired writer for lightweight shared-memory video streams."""

    def __init__(
        self,
        root: Path,
        *,
        fps: float = DEFAULT_RECORDING_FPS,
        queue_size: int = 32,
        source: str = "shared_memory_recording",
        output_size: tuple[int, int] | None = None,
        on_pair_done: Callable[[RecordableFrame, RecordableFrame], None] | None = None,
    ) -> None:
        self.root = Path(root)
        self.fps = float(fps)
        self.source = str(source)
        if output_size is not None:
            width, height = (int(output_size[0]), int(output_size[1]))
            if width <= 0 or height <= 0:
                raise ValueError("output_size dimensions must be positive")
            self.output_size: tuple[int, int] | None = (width, height)
        else:
            self.output_size = None
        self._queue_size = max(1, int(queue_size))
        self._on_pair_done = on_pair_done
        self._queue: _PairQueue | None = None
        self._thread: threading.Thread | None = None
        self._session_dir: Path | None = None
        self._manifest: dict[str, Any] | None = None
        self._started_monotonic = 0.0
        self._last_sequences: tuple[int, int] | None = None
        self._written_pairs = 0
        self._dropped_pairs = 0
        self._queue_high_watermark = 0
        self._queue_full_events = 0
        self._error: str | None = None
        self._lock = threading.Lock()
        self._review_summary = RecordingReviewSummary(self.fps)
        self._clock_anchor: dict[str, Any] | None = None
        self._timing_rows: list[dict[str, Any]] = []

    @property
    def active(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def session_dir(self) -> Path | None:
        return self._session_dir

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

    @property
    def queue_pressure(self) -> dict[str, int]:
        with self._lock:
            queue_peak = 0 if self._queue is None else self._queue.peak
            return {"capacity": self._queue_size,
                    "high_watermark": max(self._queue_high_watermark, queue_peak),
                    "full_events": self._queue_full_events}

    def start(
        self,
        *,
        camera_metadata: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        if self.active:
            raise RuntimeError("A recording is already active")
        self.root.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(SITE_TIME_ZONE).strftime("%Y%m%d_%H%M%S")
        session_id = f"{timestamp}_{uuid4().hex[:8]}"
        session_dir = self.root / session_id
        session_dir.mkdir()
        self._session_dir = session_dir
        self._clock_anchor = capture_clock_anchor()
        self._manifest = {
            "schema_version": SCHEMA_VERSION,
            "session_id": session_id,
            "state": "recording",
            "started_at": _utc_now(),
            "finished_at": None,
            "duration_seconds": 0.0,
            "source": self.source,
            "target_fps": self.fps,
            "saved_video_size": (
                None if self.output_size is None else list(self.output_size)
            ),
            "sample_coordinate_space": "source_frame_pixels",
            "source_frame_sizes": {},
            "paired_samples": 0,
            "dropped_pairs": 0,
            "payload_bytes": 0,
            "cameras": camera_metadata or {},
            "metadata": dict(metadata or {}),
            "videos": {},
            "samples_file": SAMPLES_JSONL,
            "timing": {
                "version": 1,
                "index_file": TIMING_INDEX_FILENAME,
                "quality": "recording",
                "anchor": dict(self._clock_anchor),
            },
            "label": {
                "classification": "",
                "subject": "",
                "notes": "",
                "updated_at": None,
            },
        }
        _write_json(session_dir / "manifest.json", self._manifest)
        self._queue = _PairQueue(maxsize=self._queue_size)
        self._started_monotonic = time.monotonic()
        self._last_sequences = None
        self._written_pairs = 0
        self._dropped_pairs = 0
        self._queue_high_watermark = 0
        self._queue_full_events = 0
        self._error = None
        self._review_summary = RecordingReviewSummary(self.fps)
        self._timing_rows = []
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
        timeout: float = 0.0,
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
            if not work_queue.put((camera_a, camera_b, dict(tracks or {})), timeout=max(0.0, timeout)):
                return False
        except queue.Full:
            with self._lock:
                self._dropped_pairs += 1
                self._queue_full_events += 1
            return False
        self._last_sequences = sequences
        return True

    def stop(self) -> Path | None:
        thread = self._thread
        work_queue = self._queue
        if thread is None or work_queue is None:
            return self._session_dir
        work_queue.close()
        thread.join(timeout=RECORDER_THREAD_STOP_TIMEOUT_SECONDS)
        if thread.is_alive():
            raise RuntimeError("Recording writer did not stop cleanly")
        self._thread = None
        with self._lock:
            self._queue_high_watermark = work_queue.peak
            self._queue = None
        self._finish_manifest()
        return self._session_dir

    def _write_loop(self) -> None:
        assert self._queue is not None
        assert self._session_dir is not None
        writers: dict[str, FragmentedVideoWriter] = {}
        video_paths: dict[str, Path] = {}
        timing_origin_ms: float | None = None
        last_flush = time.monotonic()
        durability = _DurabilitySyncWorker()
        emitted_passages: dict[str, dict[str, Any]] = {}
        stale_passages: set[str] = set()
        write_tracks_30fps = self.fps >= 10.0
        tracks_30fps_handle = None
        tracks_30fps_rows = 0
        tracks_30fps_path = self._session_dir / TRACKS_30FPS_JSONL
        try:
            with (
                (self._session_dir / SAMPLES_JSONL).open("w", encoding="utf-8") as samples,
                (self._session_dir / TIMING_INDEX_FILENAME).open("w", encoding="utf-8") as timing,
            ):
                if write_tracks_30fps:
                    tracks_30fps_handle = tracks_30fps_path.open("w", encoding="utf-8")
                while (pair := self._queue.get()) is not None:
                    camera_a, camera_b, tracks = pair
                    try:
                        durability.check()
                        frames = (camera_a, camera_b)
                        if not writers:
                            for item in frames:
                                writer, path = self._open_writer(item)
                                writers[item.slot_id] = writer
                                video_paths[item.slot_id] = path
                                if self._manifest is not None:
                                    self._manifest["source_frame_sizes"][item.slot_id] = list(
                                        self._source_frame_size(item)
                                    )
                            self._manifest["videos"] = {slot: path.name for slot, path in video_paths.items()}
                            self._manifest["video_encoding"] = "fragmented_mp4"
                            _write_json(self._session_dir / "manifest.json", self._manifest)
                        sample_index = self.written_pairs
                        captured_at_ns = max(camera_a.captured_at_ns, camera_b.captured_at_ns)
                        recorded_at_monotonic_ns = time.monotonic_ns()
                        recorded_at_wall_ns = time.time_ns()
                        if self._clock_anchor is None:
                            raise RuntimeError("recording timing anchor is missing")
                        saved_timing = timing_row(
                            sample_index=sample_index,
                            video_index=sample_index,
                            fps=self.fps,
                            anchor=self._clock_anchor,
                            recorded_wall_ns=recorded_at_wall_ns,
                            recorded_monotonic_ns=recorded_at_monotonic_ns,
                            camera_a=camera_a,
                            camera_b=camera_b,
                        )
                        source_offset_ms = float(saved_timing["pair_source_offset_ms"])
                        if timing_origin_ms is None:
                            timing_origin_ms = source_offset_ms
                        sample_at_seconds = max(0.0, (source_offset_ms - timing_origin_ms) / 1000.0)
                        saved_tracks = _compact_sample_tracks(
                            tracks,
                            sample_at_seconds=sample_at_seconds,
                            captured_at_ns=captured_at_ns,
                            emitted_passages=emitted_passages,
                            stale_passages=stale_passages,
                        )
                        self._review_summary.observe(
                            sample_index,
                            saved_tracks,
                            captured_at_ns=captured_at_ns,
                            at_seconds=sample_at_seconds,
                        )
                        for item in frames:
                            writers[item.slot_id].write(self._saved_video_frame(item.frame))
                        samples.write(
                            json.dumps(
                                {
                                    "sample_index": sample_index,
                                    "recorded_at_monotonic_ns": recorded_at_monotonic_ns,
                                    "A": self._frame_metadata(camera_a),
                                    "B": self._frame_metadata(camera_b),
                                    "capture_skew_ms": abs(
                                        camera_a.captured_at_ns - camera_b.captured_at_ns
                                    )
                                    / 1_000_000.0,
                                    "tracks": saved_tracks,
                                },
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
                        timing.write(json.dumps(saved_timing, separators=(",", ":")) + "\n")
                        if tracks_30fps_handle is not None:
                            for sub_a, sub_b in _pair_subframes(camera_a, camera_b):
                                sub_ns = max(
                                    int((sub_a or {}).get("captured_at_ns") or 0),
                                    int((sub_b or {}).get("captured_at_ns") or 0),
                                )
                                sub_at = (
                                    round(max(0.0, sample_at_seconds + (sub_ns - captured_at_ns) / 1_000_000_000.0), 4)
                                    if sub_ns > 0 and captured_at_ns > 0
                                    else round(sample_at_seconds, 4)
                                )
                                tracks_30fps_handle.write(
                                    json.dumps(
                                        {
                                            "sample_index": sample_index,
                                            "subframe": True,
                                            "captured_at_ns": sub_ns,
                                            "at_seconds": sub_at,
                                            "A": sub_a,
                                            "B": sub_b,
                                        },
                                        separators=(",", ":"),
                                    )
                                    + "\n"
                                )
                                tracks_30fps_rows += 1
                            main_a_tracks = _compact_tracks_30fps_list(
                                (saved_tracks.get("A") or {}).get("tracks") if isinstance(saved_tracks, Mapping) else []
                            )
                            main_b_tracks = _compact_tracks_30fps_list(
                                (saved_tracks.get("B") or {}).get("tracks") if isinstance(saved_tracks, Mapping) else []
                            )
                            tracks_30fps_handle.write(
                                json.dumps(
                                    {
                                        "sample_index": sample_index,
                                        "subframe": False,
                                        "captured_at_ns": captured_at_ns,
                                        "at_seconds": round(sample_at_seconds, 4),
                                        "A": {
                                            "frame_index": camera_a.frame_index,
                                            "captured_at_ns": camera_a.captured_at_ns,
                                            "tracks": main_a_tracks,
                                        },
                                        "B": {
                                            "frame_index": camera_b.frame_index,
                                            "captured_at_ns": camera_b.captured_at_ns,
                                            "tracks": main_b_tracks,
                                        },
                                    },
                                    separators=(",", ":"),
                                )
                                + "\n"
                            )
                            tracks_30fps_rows += 1
                        if time.monotonic() - last_flush >= DURABILITY_SYNC_INTERVAL_SECONDS:
                            flush_handles = [samples, timing]
                            if tracks_30fps_handle is not None:
                                flush_handles.append(tracks_30fps_handle)
                            for handle in flush_handles:
                                handle.flush()
                            durability.request(
                                tuple(handle.fileno() for handle in flush_handles),
                                tuple(video_paths.values()),
                            )
                            last_flush = time.monotonic()
                        self._timing_rows.append(saved_timing)
                        with self._lock:
                            self._written_pairs += 1
                    finally:
                        if self._on_pair_done is not None:
                            self._on_pair_done(camera_a, camera_b)
                durability.finish()
        except Exception as exc:
            with self._lock:
                self._error = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                durability.finish()
            except Exception as exc:
                with self._lock:
                    self._error = self._error or f"{type(exc).__name__}: {exc}"
            self._queue.close()
            if self._on_pair_done is not None:
                while (pair := self._queue.get()) is not None:
                    rem_a, rem_b, _ = pair
                    self._on_pair_done(rem_a, rem_b)
            if tracks_30fps_handle is not None:
                try:
                    tracks_30fps_handle.close()
                except OSError:
                    pass
                if tracks_30fps_rows == 0:
                    tracks_30fps_path.unlink(missing_ok=True)
                elif self._manifest is not None:
                    self._manifest["tracks_30fps_file"] = TRACKS_30FPS_JSONL
            # Close both pipes first so both FFmpeg processes flush concurrently.
            for writer in writers.values():
                close_input = getattr(writer, "close_input", None)
                if close_input is None:
                    continue
                try:
                    close_input()
                except Exception as exc:
                    with self._lock:
                        self._error = self._error or str(exc)
            for writer in writers.values():
                try:
                    writer.release()
                except Exception as exc:
                    with self._lock:
                        self._error = self._error or str(exc)
            if self._manifest is not None:
                self._manifest["videos"] = {
                    slot_id: path.name for slot_id, path in video_paths.items()
                }
                self._manifest["review_summary"] = self._review_summary.payload()

    def _open_writer(self, item: RecordableFrame) -> tuple[FragmentedVideoWriter, Path]:
        assert self._session_dir is not None
        source_height, source_width = item.frame.shape[:2]
        width, height = self.output_size or (source_width, source_height)
        path = self._session_dir / f"camera_{item.slot_id.lower()}.mp4"
        return FragmentedVideoWriter(path, self.fps, (width, height)), path

    def _saved_video_frame(self, frame: Any) -> Any:
        if self.output_size is None:
            return frame
        width, height = self.output_size
        if frame.shape[1] == width and frame.shape[0] == height:
            return frame
        return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _source_frame_size(item: RecordableFrame) -> tuple[int, int]:
        metadata = getattr(item, "metadata", None)
        if isinstance(metadata, Mapping):
            source_size = metadata.get("source_frame_size")
            if isinstance(source_size, (list, tuple)) and len(source_size) == 2:
                try:
                    width, height = (int(value) for value in source_size)
                except (TypeError, ValueError):
                    pass
                else:
                    if width > 0 and height > 0:
                        return width, height
        return int(item.frame.shape[1]), int(item.frame.shape[0])

    @staticmethod
    def _frame_metadata(item: RecordableFrame) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "sequence": item.sequence,
            "frame_index": item.frame_index,
            "captured_at_ns": item.captured_at_ns,
            "published_at_ns": item.published_at_ns,
        }
        metadata = getattr(item, "metadata", None)
        if not isinstance(metadata, Mapping):
            return payload

        source_size = metadata.get("source_frame_size")
        if isinstance(source_size, (list, tuple)) and len(source_size) == 2:
            try:
                width, height = (int(value) for value in source_size)
            except (TypeError, ValueError):
                pass
            else:
                if width > 0 and height > 0:
                    payload["source_frame_size"] = [width, height]

        for key in ("engine_run_id", "frame_key", "dispatch_id"):
            value = metadata.get(key)
            if value not in (None, ""):
                payload[key] = str(value)

        if "recording_available" in metadata:
            payload["recording_available"] = bool(metadata["recording_available"])
        reason = metadata.get("recording_unavailable_reason")
        if reason not in (None, ""):
            payload["recording_unavailable_reason"] = str(reason)
        detector_signal = metadata.get("detector_signal")
        if isinstance(detector_signal, Mapping):
            payload["detector_signal"] = dict(detector_signal)
        tracker_lifecycle = metadata.get("tracker_lifecycle")
        if isinstance(tracker_lifecycle, Mapping):
            payload["tracker_lifecycle"] = {
                "active_track_ids": [
                    int(value)
                    for value in tracker_lifecycle.get("active_track_ids", ())
                    if isinstance(value, int)
                ],
                "lost_track_ids": [
                    int(value)
                    for value in tracker_lifecycle.get("lost_track_ids", ())
                    if isinstance(value, int)
                ],
            }
        exposure = metadata.get("exposure")
        if isinstance(exposure, Mapping):
            compact_exposure: dict[str, Any] = {}
            for key in ("gain", "shutter"):
                value = exposure.get(key)
                if isinstance(value, (int, float)):
                    compact_exposure[key] = int(value)
            low_light = exposure.get("firmware_low_light")
            if isinstance(low_light, bool):
                compact_exposure["firmware_low_light"] = low_light
            for key in ("metered_luma", "clipped_fraction"):
                value = exposure.get(key)
                if isinstance(value, (int, float)):
                    compact_exposure[key] = round(float(value), 4)
            if compact_exposure:
                payload["exposure"] = compact_exposure
        detections = metadata.get("detections")
        if isinstance(detections, list):
            # Native pixels; rows are [x1, y1, x2, y2, confidence, class_id].
            payload["detections"] = detections
        return payload

    def _finish_manifest(self) -> None:
        if self._manifest is None or self._session_dir is None:
            return
        payload_bytes = sum(
            child.stat().st_size
            for child in self._session_dir.iterdir()
            if child.is_file() and child.name != "manifest.json"
        )
        recorder_elapsed_seconds = round(
            max(0.0, time.monotonic() - self._started_monotonic),
            3,
        )
        timing_summary = build_timing_summary(
            self._timing_rows,
            anchor=self._clock_anchor or {},
            fps=self.fps,
        )
        timing_summary["anchor"] = dict(self._clock_anchor or {})
        self._manifest.update(
            {
                "state": "complete" if self.error is None else "failed",
                "finished_at": _utc_now(),
                "duration_seconds": recorder_elapsed_seconds,
                "recorder_elapsed_seconds": recorder_elapsed_seconds,
                "paired_samples": self.written_pairs,
                "dropped_pairs": self.dropped_pairs,
                "writer_queue_pressure": self.queue_pressure,
                "payload_bytes": payload_bytes,
                "error": self.error,
                "timing": timing_summary,
            }
        )
        _write_json(self._session_dir / "manifest.json", self._manifest)
