from __future__ import annotations

from bisect import bisect_right
from calendar import monthrange
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, BinaryIO, Iterable, Mapping, Sequence

import cv2

from pipeline.preview.overlay_style import draw_person_box, draw_pose, person_box_color
from pipeline.runtime.site_time import SITE_TIME_ZONE
from pipeline.recording.policy import default_automatic_recordings_dir
from pipeline.recording.status import read_recorder_status
from pipeline.recording.writer import (
    ATTENDANCE_INDEX_COMPLETE_MARKER,
    ATTENDANCE_INDEX_DIRNAME,
    REVIEW_SUMMARY_VERSION,
    load_manifest,
)
from pipeline.recording.sidecars import open_jsonl_binary, open_jsonl_text
from pipeline.recording.timing import TimingIndex


DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MONTH_RE = re.compile(r"^\d{4}-\d{2}$")
SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
MAX_THUMBNAIL_WIDTH = 640
JPEG_QUALITY = 70
MAX_SAMPLE_OFFSETS = 20_000
CATALOG_CACHE_SIZE = 2
ATTENDANCE_CACHE_SIZE = 14
DAY_SNAPSHOT_CACHE_SIZE = 1
TIMING_CACHE_SIZE = 8
SESSION_CACHE_SIZE = 256
CATALOG_SEMANTICS_VERSION = 4


@dataclass(frozen=True, slots=True)
class RecordingFrame:
    jpeg: bytes
    at_seconds: float
    duration_seconds: float
    source_fps: float
    width: int
    height: int
    track_count: int
    sample_index: int
    encoded_at_seconds: float
    camera_at_seconds: float | None
    pair_skew_ms: float | None
    timing_quality: str


@dataclass(slots=True)
class _DecoderState:
    capture: cv2.VideoCapture
    key: tuple[str, str]
    next_frame_index: int
    fps: float
    frame_count: int
    last_frame_index: int | None = None
    last_frame: Any | None = None


@dataclass(frozen=True, slots=True)
class _DaySnapshot:
    generation: str
    revision: str
    root_available: bool
    manifests: tuple[tuple[Path, dict[str, Any]], ...]
    signatures: tuple[tuple[str, tuple[int, int]], ...]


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
        attendance_path: Path | None = None,
    ) -> None:
        self._explicit_root = None if root is None else Path(root)
        self.recorder_status_path = recorder_status_path
        self.attendance_path = None if attendance_path is None else Path(attendance_path)
        self._slot_locks: dict[str, threading.Lock] = {
            "A": threading.Lock(),
            "B": threading.Lock(),
        }
        self._samples_lock = threading.Lock()
        self._frame_cache_lock = threading.Lock()
        self._frame_cache: OrderedDict[tuple[Any, ...], RecordingFrame] = OrderedDict()
        self._captures: dict[str, _DecoderState] = {}
        self._metadata_generation = 0
        self._sample_stream: BinaryIO | None = None
        self._sample_key: tuple[str, int, int] | None = None
        self._sample_offsets: list[int] = []
        self._sample_payload_key: tuple[tuple[str, int, int], int] | None = None
        self._sample_payload: Mapping[str, Any] | None = None
        self._timing_lock = threading.Lock()
        self._timing_cache: OrderedDict[tuple[str, int, int], TimingIndex] = OrderedDict()
        self._session_lock = threading.Lock()
        self._session_cache: OrderedDict[
            str,
            tuple[tuple[int, int], Path, dict[str, Any]],
        ] = OrderedDict()
        self._attendance_lock = threading.Lock()
        self._attendance_cache: OrderedDict[str, tuple[str, dict[str, Any]]] = OrderedDict()
        self._catalog_lock = threading.Lock()
        self._catalog_cache: OrderedDict[str, tuple[str, dict[str, Any]]] = OrderedDict()
        self._page_cache: OrderedDict[
            tuple[str, str, int, str],
            tuple[str, dict[str, Any]],
        ] = OrderedDict()
        self._day_lock = threading.Lock()
        self._day_cache: OrderedDict[str, _DaySnapshot] = OrderedDict()
        self._day_summary_lock = threading.Lock()
        self._day_summary_cache: tuple[str, list[dict[str, Any]]] | None = None
        self._day_summary_disk_loaded_root: Path | None = None
        self._day_summary_sessions: dict[
            str,
            tuple[
                tuple[int, int],
                tuple[tuple[str, float, float], ...],
            ],
        ] = {}

    def close(self) -> None:
        with self._slot_locks["A"], self._slot_locks["B"]:
            self._close_captures()
        with self._samples_lock:
            self._close_samples()
        with self._frame_cache_lock:
            self._frame_cache.clear()
        with self._timing_lock:
            self._timing_cache.clear()
        with self._session_lock:
            self._session_cache.clear()
        with self._attendance_lock:
            self._attendance_cache.clear()
        with self._catalog_lock:
            self._catalog_cache.clear()
            self._page_cache.clear()
        with self._day_lock:
            self._day_cache.clear()
        with self._day_summary_lock:
            self._day_summary_cache = None
            self._day_summary_sessions.clear()
            self._day_summary_disk_loaded_root = None

    @staticmethod
    def _day_summary_cache_file(root: Path) -> Path:
        root_key = hashlib.sha256(str(root).encode("utf-8")).hexdigest()[:16]
        return Path.home() / ".cache" / "smartcampus" / "recording-calendar" / f"{root_key}.json"

    def _load_day_summary_disk_cache(self, root: Path) -> None:
        if self._day_summary_disk_loaded_root == root:
            return
        self._day_summary_disk_loaded_root = root
        try:
            stored = json.loads(self._day_summary_cache_file(root).read_text(encoding="utf-8"))
            if stored.get("version") != CATALOG_SEMANTICS_VERSION:
                return
            sessions = stored.get("sessions")
            if not isinstance(sessions, dict):
                return
            for name, raw in sessions.items():
                if not isinstance(raw, list) or len(raw) != 3:
                    continue
                sig = (int(raw[0]), int(raw[1]))
                segs = tuple(
                    (str(s[0]), float(s[1]), float(s[2]))
                    for s in raw[2]
                    if isinstance(s, list) and len(s) == 3
                )
                self._day_summary_sessions[str(name)] = (sig, segs)
        except (OSError, ValueError, TypeError, KeyError):
            pass

    def _save_day_summary_disk_cache(self, root: Path) -> None:
        tmp: Path | None = None
        try:
            cache_file = self._day_summary_cache_file(root)
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            serialized = {
                name: [sig[0], sig[1], [[d, s, e] for d, s, e in segs]]
                for name, (sig, segs) in self._day_summary_sessions.items()
            }
            tmp = cache_file.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(
                json.dumps(
                    {"version": CATALOG_SEMANTICS_VERSION, "sessions": serialized},
                    separators=(",", ":"),
                ),
                encoding="utf-8",
            )
            tmp.replace(cache_file)
        except OSError:
            pass
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    def root(self) -> Path:
        if self._explicit_root is not None:
            return self._explicit_root.expanduser().resolve()
        status = read_recorder_status(
            path=self.recorder_status_path,
            max_age_seconds=5.0,
        )
        if status is not None:
            value = str(status.get("root") or "").strip()
            if value:
                return Path(value).expanduser().resolve()
        return default_automatic_recordings_dir().expanduser().resolve()

    def day_summaries_payload(
        self,
        *,
        limit: int = 120,
        requested_revision: str = "",
    ) -> dict[str, Any]:
        root = self.root()
        retained = self._retention_day_summaries(root, limit=limit)
        if retained is not None:
            revision, days = retained
            if requested_revision and requested_revision == revision:
                return {
                    "available": root.is_dir(),
                    "revision": revision,
                    "unchanged": True,
                }
            return {
                "available": root.is_dir(),
                "revision": revision,
                "days": days,
            }
        revision = self._store_generation(root)
        if requested_revision and requested_revision == revision:
            return {
                "available": root.is_dir(),
                "revision": revision,
                "unchanged": True,
            }
        return {
            "available": root.is_dir(),
            "revision": revision,
            "days": self.list_day_summaries(limit=limit),
        }

    def list_day_summaries(self, *, limit: int = 120) -> list[dict[str, Any]]:
        root = self.root()
        retained = self._retention_day_summaries(root, limit=limit)
        if retained is not None:
            return retained[1]
        generation = self._store_generation(root)
        with self._day_summary_lock:
            cached = self._day_summary_cache
            if cached is not None and cached[0] == generation:
                return [dict(item) for item in cached[1][: max(1, int(limit))]]
            if not root.is_dir():
                return []
            self._load_day_summary_disk_cache(root)
            days: set[str] = set()
            segments: list[tuple[str, float, float]] = []
            seen: set[str] = set()
            dirty = False
            try:
                with os.scandir(root) as sessions:
                    names = [session.name for session in sessions]
                for name in names:
                    stamp = name[:8]
                    if len(name) < 9 or name[8] != "_" or not stamp.isdigit():
                        continue
                    seen.add(name)
                    days.add(f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}")
                    manifest_path = root / name / "manifest.json"
                    try:
                        stat = manifest_path.stat()
                        signature = (int(stat.st_mtime_ns), int(stat.st_size))
                    except OSError:
                        continue
                    compact = self._day_summary_sessions.get(name)
                    if compact is None or compact[0] != signature:
                        try:
                            _session_dir, manifest = self._cached_manifest(
                                manifest_path,
                                signature=signature,
                            )
                        except (OSError, ValueError, TypeError):
                            continue
                        compact = (signature, self._manifest_day_segments(manifest))
                        self._day_summary_sessions[name] = compact
                        dirty = True
                    segments.extend(compact[1])
            except OSError:
                return []
            prev_count = len(self._day_summary_sessions)
            self._day_summary_sessions = {
                name: compact
                for name, compact in self._day_summary_sessions.items()
                if name in seen
            }
            if dirty or len(self._day_summary_sessions) != prev_count:
                self._save_day_summary_disk_cache(root)
            summaries = self._summarize_day_segments(
                segments,
                days=days,
                limit=limit,
            )
            self._day_summary_cache = (generation, [dict(item) for item in summaries])
            return [dict(item) for item in summaries]

    @staticmethod
    @lru_cache(maxsize=256)
    def day_bounds(day: str) -> tuple[float, float]:
        start = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=SITE_TIME_ZONE)
        end = start + timedelta(days=1)
        return start.timestamp(), end.timestamp()

    @staticmethod
    def site_day(epoch_seconds: float) -> str:
        return datetime.fromtimestamp(float(epoch_seconds), tz=SITE_TIME_ZONE).date().isoformat()

    @classmethod
    def _manifest_day_segments(
        cls,
        manifest: Mapping[str, Any],
    ) -> tuple[tuple[str, float, float], ...]:
        started_at = cls._epoch_from_iso(cls._coverage_started_at(manifest))
        if started_at is None or cls._coverage_duration(manifest) <= 0.0:
            return ()
        segments: list[tuple[str, float, float]] = []
        for interval in cls._coverage_intervals(manifest):
            start = started_at + max(0.0, float(interval["start_seconds"]))
            end = started_at + max(0.0, float(interval["end_seconds"]))
            while end > start:
                day = cls.site_day(start)
                _day_start, day_end = cls.day_bounds(day)
                clipped_end = min(end, day_end)
                if clipped_end > start:
                    segments.append((day, start, clipped_end))
                start = clipped_end
        return tuple(segments)

    @staticmethod
    def _summarize_day_segments(
        segments: Sequence[tuple[str, float, float]],
        *,
        days: Iterable[str] = (),
        limit: int = 120,
    ) -> list[dict[str, Any]]:
        coverage_by_day: dict[str, list[tuple[float, float]]] = {}
        known_days = {str(day) for day in days}
        for day, start, end in segments:
            known_days.add(day)
            if end > start:
                coverage_by_day.setdefault(day, []).append((start, end))
        summaries: list[dict[str, Any]] = []
        for day in sorted(known_days, reverse=True)[: max(1, int(limit))]:
            merged: list[list[float]] = []
            for start, end in sorted(coverage_by_day.get(day, [])):
                if merged and start <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], end)
                else:
                    merged.append([start, end])
            summaries.append({
                "date": day,
                "coverage_seconds": round(sum(end - start for start, end in merged), 3),
            })
        return summaries

    def _retention_day_summaries(
        self,
        root: Path,
        *,
        limit: int,
    ) -> tuple[str, list[dict[str, Any]]] | None:
        status = read_recorder_status(
            path=self.recorder_status_path,
            max_age_seconds=None,
        )
        if not isinstance(status, Mapping):
            return None
        try:
            status_root = Path(str(status.get("root") or "")).expanduser().resolve()
        except (OSError, ValueError):
            return None
        if status_root != root:
            return None
        retention = status.get("retention")
        retention = retention if isinstance(retention, Mapping) else {}
        raw_days = retention.get("day_summaries")
        if not isinstance(raw_days, list):
            return None
        days: list[dict[str, Any]] = []
        for raw in raw_days:
            if not isinstance(raw, Mapping):
                return None
            day = str(raw.get("date") or "")
            coverage = _optional_number(raw.get("coverage_seconds"))
            if not DATE_RE.fullmatch(day) or coverage is None or coverage < 0.0:
                return None
            days.append({"date": day, "coverage_seconds": float(coverage)})
        days.sort(key=lambda item: item["date"], reverse=True)
        days = days[: max(1, int(limit))]
        revision = hashlib.sha256(
            json.dumps(days, separators=(",", ":"), sort_keys=True).encode("utf-8")
        ).hexdigest()[:20]
        return revision, days

    @staticmethod
    def _day_session_names(root: Path, day: str) -> list[str]:
        """Return session names that can overlap a campus day.

        Recording session ids use the campus-local day.  A clip can begin on
        the previous day and cross midnight, but a session that begins on the
        following day cannot cover the requested day.  Keep discovery to names
        only; callers should stat/open just the manifests they actually need.
        """

        center = datetime.strptime(day, "%Y-%m-%d")
        prefixes = {
            (center + timedelta(days=offset)).strftime("%Y%m%d")
            for offset in (-1, 0)
        }
        if not root.is_dir():
            return []
        with os.scandir(root) as sessions:
            return [
                session.name
                for session in sessions
                if len(session.name) > 8
                and session.name[8] == "_"
                and session.name[:8] in prefixes
            ]

    @staticmethod
    def _day_manifest_paths(root: Path, day: str) -> list[Path]:
        return [
            root / name / "manifest.json"
            for name in RecordingLibrary._day_session_names(root, day)
        ]

    @staticmethod
    def _prune_manifest_for_library(manifest: dict[str, Any]) -> dict[str, Any]:
        """Drop bulky inference provenance that RecordingLibrary never reads."""
        metadata = manifest.get("metadata")
        if isinstance(metadata, dict) and "inference" in metadata:
            metadata.pop("inference", None)
        return manifest

    def _cached_manifest(
        self,
        manifest_path: Path,
        *,
        signature: tuple[int, int] | None = None,
        cache: bool = True,
    ) -> tuple[Path, dict[str, Any]]:
        """Load one manifest once per on-disk signature."""

        session_dir = manifest_path.parent
        if signature is None:
            stat = manifest_path.stat()
            signature = (int(stat.st_mtime_ns), int(stat.st_size))
        session_id = session_dir.name
        with self._session_lock:
            cached = self._session_cache.get(session_id)
            if cached is not None and cached[0] == signature:
                self._session_cache.move_to_end(session_id)
                return cached[1], cached[2]
        manifest = self._prune_manifest_for_library(load_manifest(session_dir))
        if cache:
            with self._session_lock:
                self._session_cache[session_id] = (signature, session_dir, manifest)
                self._session_cache.move_to_end(session_id)
                while len(self._session_cache) > SESSION_CACHE_SIZE:
                    self._session_cache.popitem(last=False)
        return session_dir, manifest

    def _store_generation(self, root: Path) -> str:
        """Cheap store generation with a bounded check for in-place manifest edits.

        Session creation/restoration changes the recording-root mtime. The live
        recorder session changes when a chunk rolls or closes. Operator metadata
        writes use this library and explicitly clear caches. Other tools can
        rewrite a finalized manifest without changing the root directory, so
        recheck saved manifest fingerprints once per minute, not on every poll.
        """

        try:
            root_mtime_ns = int(root.stat().st_mtime_ns)
        except OSError:
            return f"{root}:missing"
        status = read_recorder_status(path=self.recorder_status_path, max_age_seconds=5.0)
        session = "" if status is None else str(status.get("session") or "")
        mode = "" if status is None else str(status.get("mode") or "")
        return f"{root}:{root_mtime_ns}:{mode}:{session}:{self._metadata_generation}:{int(time.monotonic() // 60)}"

    def _invalidate_metadata_caches(self) -> None:
        self._metadata_generation += 1
        with self._session_lock:
            self._session_cache.clear()
        with self._catalog_lock:
            self._catalog_cache.clear()
            self._page_cache.clear()
        with self._day_lock:
            self._day_cache.clear()
        with self._day_summary_lock:
            self._day_summary_cache = None
            self._day_summary_sessions.clear()
        with self._attendance_lock:
            self._attendance_cache.clear()
        with self._frame_cache_lock:
            self._frame_cache.clear()

    def _day_snapshot(self, day: str) -> _DaySnapshot:
        root = self.root()
        generation = self._store_generation(root)
        with self._day_lock:
            cached = self._day_cache.get(day)
            if cached is not None and cached.generation == generation:
                self._day_cache.move_to_end(day)
                return cached

        manifest_paths = self._day_manifest_paths(root, day)
        manifest_revision, inventory = self._manifest_inventory(manifest_paths)
        revision = f"{root}:{manifest_revision}"
        previous: _DaySnapshot | None = None
        with self._day_lock:
            cached = self._day_cache.get(day)
            if cached is not None and cached.revision == revision:
                refreshed = _DaySnapshot(
                    generation=generation,
                    revision=revision,
                    root_available=root.is_dir(),
                    manifests=cached.manifests,
                    signatures=cached.signatures,
                )
                self._day_cache[day] = refreshed
                self._day_cache.move_to_end(day)
                return refreshed
            previous = cached
            if previous is None:
                while len(self._day_cache) >= DAY_SNAPSHOT_CACHE_SIZE:
                    self._day_cache.popitem(last=False)

        manifests: list[tuple[Path, dict[str, Any]]] = []
        previous_manifests = (
            {session_dir.name: (session_dir, manifest) for session_dir, manifest in previous.manifests}
            if previous is not None
            else {}
        )
        previous_signatures = dict(previous.signatures) if previous is not None else {}
        day_compact = day.replace("-", "")
        day_start, day_end = self.day_bounds(day)
        with self._day_summary_lock:
            self._load_day_summary_disk_cache(root)
            known_day_segments = dict(self._day_summary_sessions)
        for manifest_path, signature in inventory:
            session_id = manifest_path.parent.name
            if previous_signatures.get(session_id) == signature:
                reused = previous_manifests.get(session_id)
                if reused is not None:
                    manifests.append(reused)
                continue
            same_day = session_id[:8] == day_compact
            if not same_day:
                compact = known_day_segments.get(session_id)
                if (
                    compact is not None
                    and compact[0] == signature
                    and compact[1]
                    and not any(seg_day == day for seg_day, _s, _e in compact[1])
                ):
                    continue
            try:
                session_dir, manifest = self._cached_manifest(
                    manifest_path,
                    signature=signature,
                    cache=same_day,
                )
            except (OSError, ValueError, TypeError):
                continue
            if not same_day:
                started_at = self._epoch_from_iso(self._coverage_started_at(manifest))
                duration = max(0.0, self._coverage_duration(manifest))
                if (
                    started_at is not None
                    and duration > 0.0
                    and (started_at + duration <= day_start or started_at >= day_end)
                ):
                    continue
                with self._session_lock:
                    self._session_cache[session_id] = (signature, session_dir, manifest)
                    self._session_cache.move_to_end(session_id)
                    while len(self._session_cache) > SESSION_CACHE_SIZE:
                        self._session_cache.popitem(last=False)
            manifests.append((session_dir, manifest))
        snapshot = _DaySnapshot(
            generation=generation,
            revision=revision,
            root_available=root.is_dir(),
            manifests=tuple(manifests),
            signatures=tuple(
                (manifest_path.parent.name, signature)
                for manifest_path, signature in inventory
            ),
        )
        with self._day_lock:
            self._day_cache[day] = snapshot
            self._day_cache.move_to_end(day)
            while len(self._day_cache) > DAY_SNAPSHOT_CACHE_SIZE:
                self._day_cache.popitem(last=False)
        return snapshot

    @staticmethod
    def attendance_manifest_paths(root: Path, period: str) -> list[Path]:
        """File dates narrow discovery; source times decide day membership."""
        monthly = len(period) == 7
        first = datetime.strptime(period, "%Y-%m" if monthly else "%Y-%m-%d")
        days = monthrange(first.year, first.month)[1] if monthly else 1
        # The prior clip can span midnight. The next can have a signed lead-in.
        prefixes = [period.replace("-", "")]
        if first > datetime.min:
            prefixes.append((first - timedelta(days=1)).strftime("%Y%m%d"))
        if (datetime.max - first).days >= days:
            prefixes.append((first + timedelta(days=days)).strftime("%Y%m%d"))
        stamps = tuple(prefixes)
        index = root / ATTENDANCE_INDEX_DIRNAME

        def discover(directory: Path) -> list[Path]:
            with os.scandir(directory) as sessions:
                return [
                    root / entry.name / "manifest.json"
                    for entry in sessions
                    if entry.name.startswith(stamps) and entry.name[8:9] == "_"
                    and entry.name[:8].isdigit() and SESSION_RE.fullmatch(entry.name)
                ]

        if (index / ATTENDANCE_INDEX_COMPLETE_MARKER).is_file():
            try:
                return discover(index)
            except OSError:
                pass
        return discover(root) if root.is_dir() else []

    def _attendance_snapshot(self, day: str) -> _DaySnapshot:
        root = self.root()
        available = root.is_dir()
        try:
            paths = self.attendance_manifest_paths(root, day)
        except OSError:
            paths, available = [], False
        revision, inventory = self._manifest_inventory(paths)
        manifests: list[tuple[Path, dict[str, Any]]] = []
        for manifest_path, signature in inventory:
            try:
                manifests.append(self._cached_manifest(manifest_path, signature=signature))
            except FileNotFoundError:
                continue
            except (OSError, ValueError, TypeError):
                available = False
        return _DaySnapshot(
            generation=f"attendance-index:{revision}",
            revision=f"{root}:attendance-index:{revision}",
            root_available=available,
            manifests=tuple(manifests),
            signatures=tuple(
                (manifest_path.parent.name, signature)
                for manifest_path, signature in inventory
            ),
        )

    def list_day(self, day: str, *, include_days: bool = True) -> dict[str, Any]:
        normalized_day = self._validate_day(day)
        snapshot = self._day_snapshot(normalized_day)
        corrections, correction_revision = self._manual_identity_state()
        revision = f"{snapshot.revision}:{correction_revision}"
        day_start, day_end = self.day_bounds(normalized_day)
        with self._catalog_lock:
            cached = self._catalog_cache.get(normalized_day)
            if cached is not None and cached[0] == revision:
                self._catalog_cache.move_to_end(normalized_day)
                payload = dict(cached[1])
                payload["recorder"] = self._recorder_snapshot()
                if include_days and "days" not in payload:
                    day_summaries = self.list_day_summaries()
                    payload["days"] = [item["date"] for item in day_summaries]
                    payload["day_summaries"] = day_summaries
                    self._catalog_cache[normalized_day] = (revision, dict(payload))
                if not include_days:
                    payload.pop("days", None)
                    payload.pop("day_summaries", None)
                return payload

        recordings: list[dict[str, Any]] = []
        for session_dir, manifest in snapshot.manifests:
            try:
                item = self._catalog_item(
                    session_dir,
                    manifest,
                    manual_corrections=corrections,
                )
                item_start = self._epoch_from_iso(item.get("started_at"))
                item_duration = max(0.0, _number(item.get("duration_seconds"), 0.0))
                if item_start is None or item_duration <= 0.0:
                    continue
                if item_start + item_duration <= day_start or item_start >= day_end:
                    continue
                recordings.append(item)
            except (OSError, ValueError, TypeError):
                continue
        self._enrich_event_groups(recordings)
        recordings.sort(key=lambda item: str(item.get("started_at") or ""), reverse=True)
        payload = {
            "available": True,
            "date": normalized_day,
            "revision": revision,
            "recordings": recordings,
            "recorder": self._recorder_snapshot(),
        }
        if include_days:
            day_summaries = self.list_day_summaries()
            payload["days"] = [item["date"] for item in day_summaries]
            payload["day_summaries"] = day_summaries
        with self._catalog_lock:
            self._catalog_cache[normalized_day] = (revision, payload)
            self._catalog_cache.move_to_end(normalized_day)
            while len(self._catalog_cache) > CATALOG_CACHE_SIZE:
                self._catalog_cache.popitem(last=False)
        return payload

    def list_day_page(
        self,
        day: str,
        *,
        before: str = "",
        limit: int = 24,
        focus_session: str = "",
        requested_revision: str = "",
    ) -> dict[str, Any]:
        """Return one stable newest-first page without building the full catalog."""

        normalized_day = self._validate_day(day)
        cursor = str(before or "").strip()
        if cursor and (not SESSION_RE.fullmatch(cursor) or cursor in {".", ".."}):
            raise ValueError("invalid recording cursor")
        focus = str(focus_session or "").strip()
        if focus and (not SESSION_RE.fullmatch(focus) or focus in {".", ".."}):
            raise ValueError("invalid focused recording session")
        page_size = int(limit)
        if page_size < 1 or page_size > 100:
            raise ValueError("recording page size must be between 1 and 100")

        root = self.root()
        corrections, correction_revision = self._manual_identity_state()
        revision_source = "|".join((
            self._store_generation(root),
            normalized_day,
            cursor,
            str(page_size),
            focus,
            correction_revision,
            "page-v1",
        ))
        revision = hashlib.sha256(revision_source.encode("utf-8")).hexdigest()[:20]
        recorder = self._recorder_snapshot()
        if requested_revision and requested_revision == revision:
            return {
                "available": root.is_dir(),
                "date": normalized_day,
                "revision": revision,
                "unchanged": True,
                "recorder": recorder,
            }
        page_key = (normalized_day, cursor, page_size, focus)
        with self._catalog_lock:
            cached_page = self._page_cache.get(page_key)
            if cached_page is not None and cached_page[0] == revision:
                self._page_cache.move_to_end(page_key)
                payload = dict(cached_page[1])
                payload["recorder"] = recorder
                return payload
        day_start, day_end = self.day_bounds(normalized_day)
        recordings: list[dict[str, Any]] = []
        has_more = False

        for session_id in sorted(
            self._day_session_names(root, normalized_day),
            reverse=True,
        ):
            if cursor and session_id >= cursor:
                continue
            try:
                session_dir, manifest = self._cached_manifest(
                    root / session_id / "manifest.json"
                )
            except (OSError, ValueError, TypeError):
                continue
            started_at = self._epoch_from_iso(self._coverage_started_at(manifest))
            duration = max(0.0, self._coverage_duration(manifest))
            if started_at is None or duration <= 0.0:
                continue
            if started_at + duration <= day_start or started_at >= day_end:
                continue
            if len(recordings) >= page_size:
                has_more = True
                break
            try:
                recordings.append(
                    self._catalog_item(
                        session_dir,
                        manifest,
                        manual_corrections=corrections,
                    )
                )
            except (OSError, ValueError, TypeError):
                continue

        next_before = (
            recordings[-1]["session_id"]
            if has_more and recordings
            else None
        )
        if focus and not cursor and all(
            item.get("session_id") != focus for item in recordings
        ):
            try:
                session_dir, manifest = self._session(focus)
                started_at = self._epoch_from_iso(self._coverage_started_at(manifest))
                duration = max(0.0, self._coverage_duration(manifest))
                if (
                    started_at is not None
                    and duration > 0.0
                    and started_at + duration > day_start
                    and started_at < day_end
                ):
                    recordings.append(
                        self._catalog_item(
                            session_dir,
                            manifest,
                            manual_corrections=corrections,
                        )
                    )
            except (FileNotFoundError, OSError, ValueError, TypeError):
                pass

        self._enrich_event_groups(recordings)
        recordings.sort(key=lambda item: str(item.get("started_at") or ""), reverse=True)

        payload = {
            "available": root.is_dir(),
            "date": normalized_day,
            "revision": revision,
            "recordings": recordings,
            "next_before": next_before,
            "recorder": recorder,
        }
        with self._catalog_lock:
            self._page_cache[page_key] = (revision, dict(payload))
            self._page_cache.move_to_end(page_key)
            while len(self._page_cache) > CATALOG_CACHE_SIZE * 2:
                self._page_cache.popitem(last=False)
        return payload

    def unnamed_passages(self, day: str) -> dict[str, Any]:
        return self.crossing_index(day)[0]

    def crossing_index(self, day: str) -> tuple[dict[str, Any], dict[str, str]]:
        """Return public unnamed evidence and a private ID-to-direction index."""
        from pipeline.attendance.store import named_passages

        normalized_day = self._validate_day(day)
        snapshot = self._attendance_snapshot(normalized_day)
        if not snapshot.root_available:
            return {"available": False, "date": normalized_day, "events": []}, {}
        day_start, day_end = self.day_bounds(normalized_day)
        try:
            corrections, correction_revision = self._manual_identity_state()
        except (OSError, sqlite3.Error):
            return {"available": False, "date": normalized_day, "events": []}, {}
        revision = f"{snapshot.revision}:{correction_revision}"
        priorities = {"background": 0, "context": 1, "event": 2}
        selected: dict[str, tuple[tuple[int, int, float], dict[str, Any]]] = {}
        named = set()
        directions: dict[str, str] = {}
        for session_dir, manifest in snapshot.manifests:
            duration = max(0.0, self._coverage_duration(manifest))
            metadata = manifest.get("metadata")
            metadata = metadata if isinstance(metadata, Mapping) else {}
            timing_quality = self._timing_quality(manifest)
            rank = (
                1 if timing_quality == "source_indexed" else 0,
                priorities.get(str(metadata.get("retention_class") or "background"), 0),
                max(0.0, _number(manifest.get("target_fps"), 0.0)),
            )
            for event in self._recording_passage_events(
                manifest,
                manual_corrections=corrections,
            ):
                event_id = str(event.get("event_id") or "").strip()
                direction = str(event.get("direction") or "").casefold()
                status = str(event.get("status") or "").casefold()
                identity_label = str(event.get("identity_label") or "").strip()
                at_seconds = _optional_number(event.get("at_seconds"))
                if not event_id or status != "confirmed" or direction not in {"entry", "exit"} or at_seconds is None:
                    continue
                occurred_at = self._passage_occurrence_epoch(session_dir, manifest, event)
                if occurred_at is None or not day_start <= occurred_at < day_end:
                    continue
                directions.setdefault(event_id, direction)
                if identity_label:
                    named.add(event_id)
                    continue
                started_at = self._epoch_from_iso(self._coverage_started_at(manifest))
                if duration <= 0.0 or started_at is None:
                    continue
                recording_at_seconds = max(0.0, min(duration, round(occurred_at - started_at, 6)))
                payload = {
                    "event_id": event_id,
                    "session_id": session_dir.name,
                    "occurred_at": occurred_at,
                    "recording_at_seconds": recording_at_seconds,
                    "direction": direction,
                    "confidence": event.get("confidence"),
                    "timing_quality": timing_quality,
                }
                previous = selected.get(event_id)
                if previous is None or rank > previous[0]:
                    selected[event_id] = (rank, payload)
        if selected and self.attendance_path is not None:
            try:
                rows = named_passages(self.attendance_path, day_start, day_end, corrections)
                named.update(key for _, key, _ in rows)
            except (OSError, sqlite3.Error):
                return {"available": False, "date": normalized_day, "events": []}, {}
        events = sorted(
            (item[1] for key, item in selected.items() if key not in named),
            key=lambda item: (float(item["occurred_at"]), str(item["event_id"])),
        )
        fingerprint = json.dumps([revision, [e["event_id"] for e in events]])
        return {
            "available": snapshot.root_available,
            "date": normalized_day,
            "revision": hashlib.sha256(fingerprint.encode()).hexdigest()[:20],
            "events": events,
        }, directions

    @staticmethod
    def compact_review_catalog(payload: Mapping[str, Any]) -> dict[str, Any]:
        """Project a day catalog to the fields the dashboard evidence viewer needs.

        Full manifests stay on the Jetson. The dashboard recording viewer only
        needs coverage, playable camera availability, Passage events, and the
        small amount of recorder-health context used to explain gaps.  Keeping
        this projection at the API boundary avoids repeatedly shipping review
        summaries, per-camera identity aggregates, and detailed gap metadata
        over the remote link.
        """

        keep = {
            "session_id",
            "started_at",
            "duration_seconds",
            "target_fps",
            "timing_quality",
            "coverage_intervals",
            "retention_class",
            "event_group_id",
            "ended_reason",
            "health_reasons",
            "passage_events",
            "videos",
            "playable",
        }
        compact = dict(payload)
        recordings: list[dict[str, Any]] = []
        for raw in payload.get("recordings") or []:
            if not isinstance(raw, Mapping):
                continue
            item = {key: value for key, value in raw.items() if key in keep}
            intervals = item.get("coverage_intervals")
            duration = _optional_number(item.get("duration_seconds"))
            if isinstance(intervals, list) and len(intervals) == 1 and duration is not None:
                interval = intervals[0] if isinstance(intervals[0], Mapping) else {}
                start = _optional_number(interval.get("start_seconds"))
                end = _optional_number(interval.get("end_seconds"))
                if start is not None and end is not None and start <= 0.001 and end >= duration - 0.001:
                    item.pop("coverage_intervals", None)
            recordings.append(item)
        compact["recordings"] = recordings
        return compact

    def set_manual_passage_identity(
        self,
        session_id: str,
        event_id: str,
        identity_label: str | None,
        *,
        allowed_labels: set[str] | None = None,
    ) -> dict[str, Any]:
        """Persist one operator identity correction in the attendance journal."""

        normalized_event_id = str(event_id or "").strip()
        if not normalized_event_id:
            raise ValueError("passage event id is required")
        normalized_label = None if identity_label is None else str(identity_label).strip()
        if normalized_label == "":
            normalized_label = None
        if normalized_label is not None and allowed_labels is not None and normalized_label not in allowed_labels:
            raise ValueError("identity is not enrolled")
        if self.attendance_path is None:
            raise RuntimeError("attendance journal path is required for manual identity correction")

        requested_session_dir, requested_manifest = self._session(session_id)
        requested_metadata = requested_manifest.get("metadata")
        requested_metadata = requested_metadata if isinstance(requested_metadata, Mapping) else {}
        group_id = str(requested_metadata.get("event_group_id") or "").strip()

        manifests: list[tuple[Path, dict[str, Any]]] = [
            (requested_session_dir, requested_manifest),
        ]
        if group_id:
            prefix = requested_session_dir.name[:8]
            for manifest_path in self.root().glob(f"{prefix}_*/manifest.json"):
                if manifest_path.parent == requested_session_dir:
                    continue
                try:
                    candidate_manifest = load_manifest(manifest_path.parent)
                except (OSError, ValueError, TypeError):
                    continue
                candidate_metadata = candidate_manifest.get("metadata")
                candidate_metadata = candidate_metadata if isinstance(candidate_metadata, Mapping) else {}
                if str(candidate_metadata.get("event_group_id") or "").strip() != group_id:
                    continue
                manifests.append((manifest_path.parent, candidate_manifest))

        passage: dict[str, Any] | None = None
        passage_session_dir = requested_session_dir
        passage_manifest = requested_manifest
        corrections, _correction_revision = self._manual_identity_state()
        for candidate_session_dir, candidate_manifest in manifests:
            candidate_item = self._catalog_item(
                candidate_session_dir,
                candidate_manifest,
                manual_corrections=corrections,
            )
            candidate_passage = next(
                (
                    event
                    for event in candidate_item.get("passage_events") or []
                    if str(event.get("event_id") or "").strip() == normalized_event_id
                ),
                None,
            )
            if candidate_passage is None:
                continue
            passage = candidate_passage
            passage_session_dir = candidate_session_dir
            passage_manifest = candidate_manifest
            break
        if passage is None:
            raise ValueError("passage event was not found in this recording")

        occurred_at = self._passage_occurrence_epoch(passage_session_dir, passage_manifest, passage)
        from pipeline.attendance.store import set_manual_passage_correction

        set_manual_passage_correction(
            path=self.attendance_path,
            passage_event_id=normalized_event_id,
            identity_label=normalized_label,
            occurred_at=occurred_at,
            direction=str(passage.get("direction") or "") or None,
            status=str(passage.get("status") or "") or None,
            camera_role=(
                str(
                    passage.get("arrival_role")
                    or passage.get("source_role")
                    or ""
                )
                or None
            ),
            confidence=_optional_number(passage.get("confidence")),
        )

        self._invalidate_metadata_caches()
        corrections, _correction_revision = self._manual_identity_state()

        refreshed = self._catalog_item(
            passage_session_dir,
            load_manifest(passage_session_dir),
            manual_corrections=corrections,
        )
        updated = next(
            (
                event
                for event in refreshed.get("passage_events") or []
                if str(event.get("event_id") or "").strip() == normalized_event_id
            ),
            None,
        )
        return {
            "session_id": passage_session_dir.name,
            "event_id": normalized_event_id,
            "identity_label": None if updated is None else updated.get("identity_label"),
            "identity_source": None if updated is None else updated.get("identity_source"),
            "identity_labeled_at": None if updated is None else updated.get("identity_labeled_at"),
            "updated_sessions": [path.name for path, _manifest in manifests],
        }

    def _manual_identity_state(
        self,
        path: Path | None = None,
    ) -> tuple[dict[str, dict[str, Any]], str]:
        target = self.attendance_path if path is None else Path(path)
        if target is None:
            return {}, "none"
        from pipeline.attendance.store import read_manual_passage_corrections

        corrections = read_manual_passage_corrections(path=target)
        encoded = json.dumps(
            corrections,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        return corrections, hashlib.sha256(encoded).hexdigest()[:20]

    @staticmethod
    def _manifest_inventory(
        manifest_paths: list[Path],
    ) -> tuple[str, list[tuple[Path, tuple[int, int]]]]:
        """Fingerprint manifests and retain the signatures for the load pass.

        Day/year browsing calls this often. Stat calls are far cheaper than
        reopening and decoding hundreds of JSON manifests, and any finalized
        manifest rewrite changes the revision so the semantic cache remains
        correct after review-summary backfills. Returning the signatures keeps
        a cold day load from statting every manifest a second time.
        """

        digest = hashlib.blake2b(digest_size=8)
        digest.update(f"catalog-v{CATALOG_SEMANTICS_VERSION}".encode("ascii"))
        inventory: list[tuple[Path, tuple[int, int]]] = []
        for path in sorted(manifest_paths, key=lambda item: item.parent.name):
            try:
                stat = path.stat()
            except OSError:
                continue
            signature = (int(stat.st_mtime_ns), int(stat.st_size))
            inventory.append((path, signature))
            digest.update(path.parent.name.encode("utf-8", errors="replace"))
            digest.update(signature[0].to_bytes(8, "little", signed=False))
            digest.update(signature[1].to_bytes(8, "little", signed=False))
        return f"{len(inventory):x}-{digest.hexdigest()}", inventory

    def _recorder_snapshot(self) -> dict[str, Any] | None:
        status = read_recorder_status(
            path=self.recorder_status_path,
            max_age_seconds=5.0,
        )
        if status is None:
            return None
        mode = str(status.get("mode") or "").strip()
        session = str(status.get("session") or "").strip() or None
        health_reasons = [str(value) for value in (status.get("health_reasons") or [])]
        health_allowed = status.get("health_allowed")
        return {
            "recording": bool(session) and mode in {"background", "event"},
            "mode": mode or None,
            "session": session,
            "session_age_seconds": _optional_number(status.get("session_age_seconds")),
            "effective_fps": _optional_number(status.get("effective_fps")),
            "health_allowed": bool(health_allowed) if health_allowed is not None else None,
            "health_reasons": health_reasons,
            "writer_pairs": int(status.get("writer_pairs") or 0),
            "writer_drops": int(status.get("writer_drops") or 0),
            "source_age_seconds": _optional_number(status.get("source_age_seconds")),
            "last_error": str(status.get("last_error") or "").strip() or None,
            "age_seconds": _optional_number(status.get("age_seconds")),
        }

    def attendance_evidence(
        self,
        day: str,
        *,
        manual_corrections: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Return confirmed named passage facts from saved recording metadata.

        This is a historical fallback for days that predate the attendance
        journal. It reads manifests and the metadata JSONL for sessions that
        already contain accepted known identities. It never decodes video or
        runs inference.
        """

        from pipeline.attendance.store import movement_summary

        normalized_day = self._validate_day(day)
        snapshot = self._attendance_snapshot(normalized_day)
        if manual_corrections is None:
            corrections, correction_revision = self._manual_identity_state()
        else:
            corrections = {
                str(key): dict(value)
                for key, value in manual_corrections.items()
            }
            encoded = json.dumps(
                corrections,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode("utf-8")
            correction_revision = hashlib.sha256(encoded).hexdigest()[:20]
        revision = f"{snapshot.revision}:{correction_revision}"
        with self._attendance_lock:
            cached = self._attendance_cache.get(normalized_day)
            if snapshot.root_available and cached is not None and cached[0] == revision:
                self._attendance_cache.move_to_end(normalized_day)
                return cached[1]
        day_start, day_end = self.day_bounds(normalized_day)
        if not snapshot.root_available:
            return {
                "available": False,
                "date": normalized_day,
                "events": [],
                "presence_events": [],
                "movement_summary": {"entries": 0, "exits": 0, "needs_review": 0},
                "review_events": [],
                "error": "recording root is unavailable",
            }
        candidates: dict[tuple[str, str, str, str], tuple[Path, dict[str, Any], dict[str, Any], float]] = {}
        movement_candidates: dict[str, tuple[Path, dict[str, Any], dict[str, Any], float]] = {}
        presence_candidates: list[dict[str, Any]] = []
        for session_dir, manifest in snapshot.manifests:
            metadata = manifest.get("metadata")
            metadata = metadata if isinstance(metadata, Mapping) else {}
            started_at = self._epoch_from_iso(self._coverage_started_at(manifest))
            if started_at is None:
                continue
            if started_at < day_end and started_at + self._coverage_duration(manifest) > day_start:
                presence_candidates.extend(
                    self._recording_presence_evidence(session_dir, manifest, started_at=started_at)
                )
            group_id = str(metadata.get("event_group_id") or session_dir.name)
            for event in self._recording_passage_events(
                manifest,
                manual_corrections=corrections,
            ):
                label = str(event.get("identity_label") or "").strip()
                direction = str(event.get("direction") or "").casefold()
                status = str(event.get("status") or "").casefold()
                event_id = str(event.get("event_id") or "").strip()
                at_seconds = _optional_number(event.get("at_seconds"))
                if not event_id or at_seconds is None or direction not in {"entry", "exit"}:
                    continue
                occurrence = self._passage_occurrence_epoch(session_dir, manifest, event)
                if occurrence is None or not day_start <= occurrence < day_end:
                    continue
                previous_movement = movement_candidates.get(event_id)
                if previous_movement is None or (
                    (status != "confirmed", occurrence)
                    < (previous_movement[2].get("status") != "confirmed", previous_movement[3])
                ):
                    movement_candidates[event_id] = (session_dir, manifest, event, occurrence)
                if status != "confirmed" or not label:
                    continue
                key = (group_id, event_id, label, direction)
                previous = candidates.get(key)
                if previous is None or occurrence < previous[3]:
                    candidates[key] = (session_dir, manifest, event, occurrence)

        events: list[dict[str, Any]] = []
        for (group_id, event_id, label, direction), (session_dir, manifest, event, occurred_at) in candidates.items():
            started_at = self._epoch_from_iso(self._coverage_started_at(manifest))
            if started_at is None:
                continue
            events.append(
                {
                    "event_id": f"recording:{group_id}:{event_id}",
                    "occurred_at": occurred_at,
                    "monotonic_ms": None,
                    "kind": "entered" if direction == "entry" else "exited",
                    "subject_id": f"known:{label}",
                    "identity_label": label,
                    "camera_role": event.get("arrival_role") or event.get("source_role"),
                    "confidence": event.get("confidence"),
                    "certainty": (
                        "manual" if event.get("identity_source") == "manual" else "confirmed"
                    ),
                    "passage_event_id": event_id,
                    "detail": (
                        "Operator-labeled confirmed passage recovered from saved recording metadata"
                        if event.get("identity_source") == "manual"
                        else "Confirmed passage recovered from saved recording metadata"
                    ),
                    "historical_source": (
                        "recording_manual"
                        if event.get("identity_source") == "manual"
                        else "recording"
                    ),
                    "recording_session_id": session_dir.name,
                    "recording_at_seconds": max(0.0, occurred_at - started_at),
                    "recording_timing_quality": self._timing_quality(manifest),
                }
            )
        events.sort(key=lambda item: float(item["occurred_at"]))
        directions: dict[str, str] = {}
        review_events: list[dict[str, Any]] = []
        for event_id, (session_dir, _manifest, event, occurred_at) in movement_candidates.items():
            direction = str(event.get("direction") or "").casefold()
            status = str(event.get("status") or "").casefold()
            if status == "confirmed":
                directions[event_id] = direction
                continue
            review_started_at = self._epoch_from_iso(self._coverage_started_at(_manifest))
            review_events.append(
                {
                    "event_id": event_id,
                    "occurred_at": occurred_at,
                    "direction": direction,
                    "status": status or "review",
                    "confidence": event.get("confidence"),
                    "reason": event.get("reason"),
                    "session_id": session_dir.name,
                    "at_seconds": (
                        max(0.0, occurred_at - review_started_at)
                        if review_started_at is not None
                        else None
                    ),
                }
            )
        review_events.sort(key=lambda item: float(item["occurred_at"]))
        presence_events = [
            event
            for event in self._dedupe_presence_events(presence_candidates)
            if day_start <= float(event.get("occurred_at") or 0.0) < day_end
        ]
        payload = {
            "available": True,
            "date": normalized_day,
            "events": events,
            "presence_events": presence_events,
            "confirmed_directions": directions,
            "movement_summary": movement_summary(directions, [], len(review_events)),
            "review_events": review_events,
        }
        with self._attendance_lock:
            self._attendance_cache[normalized_day] = (revision, payload)
            self._attendance_cache.move_to_end(normalized_day)
            while len(self._attendance_cache) > ATTENDANCE_CACHE_SIZE:
                self._attendance_cache.popitem(last=False)
        return payload

    def footage_links(
        self,
        day: str,
        occurred_at: Sequence[float | int | None],
        *,
        gap: dict[str, float] | None = None,
    ) -> list[dict[str, Any] | None]:
        """Resolve exact wall-clock observations to retained recording coverage.

        This is intentionally strict. A timestamp outside saved coverage has no
        recording link; callers must not snap it to a nearby clip. A single
        lookup may request separate gap boundaries for an explicit resume action.
        """

        normalized_day = self._validate_day(day)
        priority = {"background": 0, "context": 1, "event": 2}

        def coverage_windows(
            manifests: Sequence[tuple[Path, Mapping[str, Any]]],
        ) -> list[tuple[float, float, int, int, float, str, float, str]]:
            windows: list[tuple[float, float, int, int, float, str, float, str]] = []
            for session_dir, manifest in manifests:
                if self._source_timing(manifest) is None:
                    continue
                if not any(self._available_videos(session_dir, manifest).values()):
                    continue
                started_at = self._epoch_from_iso(self._coverage_started_at(manifest))
                if started_at is None:
                    continue
                metadata = manifest.get("metadata")
                metadata = metadata if isinstance(metadata, Mapping) else {}
                class_priority = priority.get(
                    str(metadata.get("retention_class") or "background"),
                    0,
                )
                fps = max(0.0, _number(manifest.get("target_fps"), 0.0))
                quality = self._timing_quality(manifest)
                quality_priority = 1 if quality == "source_indexed" else 0
                for interval in self._coverage_intervals(manifest):
                    start = started_at + max(0.0, float(interval["start_seconds"]))
                    end = started_at + max(0.0, float(interval["end_seconds"]))
                    if end > start:
                        windows.append((
                            start,
                            end,
                            quality_priority,
                            class_priority,
                            fps,
                            session_dir.name,
                            started_at,
                            quality,
                        ))
            return windows

        epochs: list[float] = []
        for raw in occurred_at:
            try:
                epoch = float(raw) if raw is not None else float("nan")
            except (TypeError, ValueError):
                epoch = float("nan")
            epochs.append(epoch)

        if not any(math.isfinite(epoch) for epoch in epochs):
            return [None for _ in epochs]

        root = self.root()
        session_names = sorted(self._day_session_names(root, normalized_day))
        candidate_names: set[str] = set()
        for epoch in epochs:
            if not math.isfinite(epoch):
                continue
            key = datetime.fromtimestamp(epoch, tz=SITE_TIME_ZONE).strftime("%Y%m%d_%H%M%S")
            same_start = bisect_right(session_names, key)
            same_end = bisect_right(session_names, f"{key}\uffff")
            candidate_names.update(session_names[max(0, same_start - 3):same_end + 1])

        manifests: list[tuple[Path, Mapping[str, Any]]] = []
        for session_id in sorted(candidate_names):
            try:
                manifests.append(self._cached_manifest(root / session_id / "manifest.json"))
            except (OSError, ValueError, TypeError):
                continue

        def resolve(
            windows: Sequence[tuple[float, float, int, int, float, str, float, str]],
        ) -> list[dict[str, Any] | None]:
            links: list[dict[str, Any] | None] = []
            for epoch in epochs:
                if not math.isfinite(epoch):
                    links.append(None)
                    continue
                candidates = [
                    window
                    for window in windows
                    if window[0] <= epoch <= window[1]
                ]
                if not candidates:
                    links.append(None)
                    continue
                selected = max(
                    candidates,
                    key=lambda item: (item[2], item[3], item[4]),
                )
                _, _, _, _, _, session_id, started_at, quality = selected
                links.append({
                    "session_id": session_id,
                    "at_seconds": max(0.0, epoch - started_at),
                    "timing_quality": quality,
                })
            return links

        links = resolve(coverage_windows(manifests))
        if all(link is not None or not math.isfinite(epoch) for link, epoch in zip(links, epochs, strict=True)):
            return links

        snapshot = self._day_snapshot(normalized_day)
        windows = coverage_windows(snapshot.manifests)
        links = resolve(windows)
        if gap is not None and links == [None]:
            epoch = epochs[0]
            start, end = self.day_bounds(normalized_day)
            previous = max((w[1] for w in windows if start <= w[1] < epoch), default=None)
            following = min((w[0] for w in windows if epoch < w[0] < end), default=None)
            if previous is not None:
                gap["previous_end"] = previous
            if following is not None:
                gap["next_at"] = following
        return links

    @staticmethod
    def _recording_presence_evidence(
        session_dir: Path,
        manifest: Mapping[str, Any],
        *,
        started_at: float,
    ) -> list[dict[str, Any]]:
        """Return sparse accepted-identity sightings for attendance estimation.

        The recording summary tells us which sessions contain a known identity,
        so old-day recovery only opens those JSONL files. Within each session we
        keep the first and last accepted sighting for each identity/camera pair.
        That is enough to estimate presence without sending per-frame metadata
        to the dashboard.
        """

        review = manifest.get("review_summary")
        review = review if isinstance(review, Mapping) else {}
        known_labels = {
            str(value).strip()
            for value in (review.get("known_labels") or [])
            if str(value).strip()
        }
        if not known_labels:
            return []

        cameras = manifest.get("cameras")
        cameras = cameras if isinstance(cameras, Mapping) else {}
        role_by_slot: dict[str, str] = {}
        for slot in ("A", "B"):
            camera = cameras.get(slot)
            camera = camera if isinstance(camera, Mapping) else {}
            raw_role = str(camera.get("role") or "").casefold()
            if "inside" in raw_role:
                role_by_slot[slot] = "inside"
            elif "outside" in raw_role:
                role_by_slot[slot] = "outside"
        if not role_by_slot:
            return []

        compact_presence = review.get("known_presence")
        compact_presence = compact_presence if isinstance(compact_presence, list) else []
        if int(review.get("version") or 0) >= 3 and compact_presence:
            session_id = str(manifest.get("session_id") or session_dir.name)
            timing_quality = RecordingLibrary._timing_quality(manifest)
            recovered: list[dict[str, Any]] = []
            for raw_presence in compact_presence:
                if not isinstance(raw_presence, Mapping):
                    continue
                label = str(raw_presence.get("identity_label") or "").strip()
                slot = str(raw_presence.get("camera") or "").upper()
                role = role_by_slot.get(slot)
                if not label or role is None or label.casefold().startswith("unknown"):
                    continue
                first_at = _optional_number(raw_presence.get("first_at_seconds"))
                last_at = _optional_number(raw_presence.get("last_at_seconds"))
                if first_at is None:
                    continue
                times = [
                    ("first", first_at, _optional_number(raw_presence.get("first_confidence"))),
                ]
                if last_at is not None and abs(last_at - first_at) >= 0.5:
                    times.append(
                        ("last", last_at, _optional_number(raw_presence.get("last_confidence")))
                    )
                for position, at_seconds, confidence in times:
                    recovered.append(
                        {
                            "event_id": f"recording-presence:{session_id}:{label}:{role}:{position}",
                            "occurred_at": started_at + max(0.0, at_seconds),
                            "monotonic_ms": None,
                            "kind": "seen_inside" if role == "inside" else "seen_outside",
                            "subject_id": f"known:{label}",
                            "identity_label": label,
                            "camera_role": role,
                            "confidence": confidence,
                            "certainty": "observed",
                            "passage_event_id": None,
                            "detail": "Accepted identity recovered from compact recording metadata",
                            "historical_source": "recording_presence",
                            "recording_session_id": session_id,
                            "recording_at_seconds": max(0.0, at_seconds),
                            "recording_timing_quality": timing_quality,
                        }
                    )
            return recovered

        if int(review.get("version") or 0) >= REVIEW_SUMMARY_VERSION:
            return []

        samples_name = str(manifest.get("samples_file") or "samples.jsonl").strip()
        if not samples_name or Path(samples_name).name != samples_name:
            return []
        samples_path = session_dir / samples_name
        if not samples_path.is_file():
            return []
        fps = _number(manifest.get("target_fps"), 0.0)
        timing_index = TimingIndex.load(session_dir, manifest)
        session_id = str(manifest.get("session_id") or session_dir.name)
        timing_quality = RecordingLibrary._timing_quality(manifest)
        endpoints: dict[tuple[str, str], dict[str, Any]] = {}

        try:
            with open_jsonl_text(samples_path) as handle:
                for line_index, line in enumerate(handle):
                    if line_index >= MAX_SAMPLE_OFFSETS:
                        break
                    try:
                        sample = json.loads(line)
                    except (json.JSONDecodeError, TypeError):
                        continue
                    try:
                        sample_index = int(sample.get("sample_index", line_index))
                    except (TypeError, ValueError):
                        sample_index = line_index
                    actual_sample_time = timing_index.sample_time_seconds(sample_index)
                    if actual_sample_time is not None:
                        sample_wall = started_at + actual_sample_time
                    else:
                        sample_wall = started_at + max(0.0, sample_index / fps) if fps > 0.0 else started_at
                    tracks_root = sample.get("tracks")
                    tracks_root = tracks_root if isinstance(tracks_root, Mapping) else {}
                    for slot, role in role_by_slot.items():
                        slot_payload = tracks_root.get(slot)
                        slot_payload = slot_payload if isinstance(slot_payload, Mapping) else {}
                        raw_tracks = slot_payload.get("tracks")
                        raw_tracks = raw_tracks if isinstance(raw_tracks, list) else []
                        frame = sample.get(slot)
                        frame = frame if isinstance(frame, Mapping) else {}
                        captured_ns = _optional_number(frame.get("captured_at_ns"))
                        for raw_track in raw_tracks:
                            if not isinstance(raw_track, Mapping) or not bool(raw_track.get("is_known")):
                                continue
                            decision_status = str(raw_track.get("decision_status") or "").casefold()
                            if decision_status and decision_status != "accepted":
                                continue
                            label = str(
                                raw_track.get("decision_label")
                                or raw_track.get("label")
                                or ""
                            ).strip()
                            if not label or label not in known_labels or label.casefold().startswith("unknown"):
                                continue
                            occurrence = sample_wall
                            track_monotonic_ms = _optional_number(raw_track.get("timestamp_ms"))
                            if track_monotonic_ms is not None and captured_ns is not None:
                                occurrence += (
                                    track_monotonic_ms - (captured_ns / 1_000_000.0)
                                ) / 1000.0
                            confidence = _optional_number(
                                raw_track.get("decision_score")
                                if raw_track.get("decision_score") is not None
                                else raw_track.get("confidence")
                            )
                            key = (label, role)
                            point = endpoints.get(key)
                            if point is None:
                                endpoints[key] = {
                                    "first": occurrence,
                                    "last": occurrence,
                                    "first_confidence": confidence,
                                    "last_confidence": confidence,
                                }
                            else:
                                if occurrence < float(point["first"]):
                                    point["first"] = occurrence
                                    point["first_confidence"] = confidence
                                if occurrence > float(point["last"]):
                                    point["last"] = occurrence
                                    point["last_confidence"] = confidence
        except OSError:
            return []

        recovered: list[dict[str, Any]] = []
        for (label, role), point in endpoints.items():
            times = [
                ("first", float(point["first"]), point.get("first_confidence")),
                ("last", float(point["last"]), point.get("last_confidence")),
            ]
            if abs(times[1][1] - times[0][1]) < 0.5:
                times = times[:1]
            for position, occurred_at, confidence in times:
                recovered.append(
                    {
                        "event_id": f"recording-presence:{session_id}:{label}:{role}:{position}",
                        "occurred_at": occurred_at,
                        "monotonic_ms": None,
                        "kind": "seen_inside" if role == "inside" else "seen_outside",
                        "subject_id": f"known:{label}",
                        "identity_label": label,
                        "camera_role": role,
                        "confidence": confidence,
                        "certainty": "observed",
                        "passage_event_id": None,
                        "detail": "Accepted identity recovered from saved recording metadata",
                        "historical_source": "recording_presence",
                        "recording_session_id": session_id,
                        "recording_at_seconds": max(0.0, occurred_at - started_at),
                        "recording_timing_quality": timing_quality,
                    }
                )
        return recovered

    @staticmethod
    def _dedupe_presence_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Keep historical presence payloads small despite overlapping clips."""

        buckets: dict[tuple[str, str, int], dict[str, Any]] = {}
        for event in events:
            label = str(event.get("identity_label") or "").strip()
            role = str(event.get("camera_role") or "").strip()
            at = _optional_number(event.get("occurred_at"))
            if not label or role not in {"inside", "outside"} or at is None:
                continue
            key = (label, role, int(at // 30.0))
            current = buckets.get(key)
            if current is None or at < float(current["occurred_at"]):
                buckets[key] = event
        return sorted(buckets.values(), key=lambda item: float(item["occurred_at"]))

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
        timing_index = self._timing_index_for_session(session_dir, manifest)
        timing_rows = timing_index.rows
        try:
            vstat = video_path.stat()
            video_sig = (int(vstat.st_mtime_ns), int(vstat.st_size))
        except OSError:
            video_sig = (0, 0)
        frame_cache_key = (
            session_id,
            slot,
            video_sig,
            round(requested, 3),
            bool(show_boxes),
            bool(show_pose),
            bool(show_labels),
        )
        with self._frame_cache_lock:
            cached_frame = self._frame_cache.get(frame_cache_key)
            if cached_frame is not None:
                self._frame_cache.move_to_end(frame_cache_key)
                return cached_frame

        with self._slot_locks[slot]:
            key = (str(video_path), slot)
            state = self._captures.get(slot)
            if state is None or state.key != key:
                state = self._open_capture(slot, video_path, key)
            fps = state.fps
            frame_count = state.frame_count
            timing_selection = timing_index.select(
                requested_at_seconds=requested,
                slot=slot,
                frame_count=frame_count,
            )
            if timing_selection is not None:
                target_index = timing_selection.video_index
                sample_index = timing_selection.sample_index
            else:
                target_index = 0 if fps <= 0.0 else int(round(requested * fps))
                if frame_count > 0:
                    target_index = min(target_index, frame_count - 1)
                sample_index = target_index

            frame = self._decode_target(state, target_index)
            if frame is None:
                # Reopen decoder once on seek/read failure to recover from stale OpenCV decoder state.
                state = self._open_capture(slot, video_path, key)
                fps = state.fps
                frame_count = state.frame_count
                frame = self._decode_target(state, target_index)
            if frame is None:
                raise RuntimeError("recording frame could not be decoded")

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
                with self._samples_lock:
                    tracks, source_size = self._sample_tracks(
                        session_dir,
                        manifest,
                        slot,
                        sample_index,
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

            if timing_selection is not None:
                duration = self._coverage_duration(manifest)
                if frame_count > 0 and timing_rows:
                    last_visible = next(
                        (
                            row
                            for row in reversed(timing_rows)
                            if int(_number(row.get("video_index"), -1.0)) < frame_count
                        ),
                        None,
                    )
                    if last_visible is not None:
                        first_offset = _optional_number(timing_rows[0].get("pair_source_offset_ms"))
                        last_offset = _optional_number(last_visible.get("pair_source_offset_ms"))
                        hold = 1.0 / max(0.001, _number(manifest.get("target_fps"), fps or 1.0))
                        if first_offset is not None and last_offset is not None:
                            decodable_duration = max(
                                hold,
                                (last_offset - first_offset) / 1000.0 + hold,
                            )
                            duration = min(duration, decodable_duration) if duration > 0.0 else decodable_duration
                actual_at = timing_selection.at_seconds
            else:
                manifest_duration = _number(manifest.get("duration_seconds"), 0.0)
                measured_duration = frame_count / fps if fps > 0.0 and frame_count > 0 else 0.0
                duration = max(manifest_duration, measured_duration)
                actual_at = target_index / fps if fps > 0.0 else requested
            result = RecordingFrame(
                jpeg=encoded.tobytes(),
                at_seconds=max(0.0, actual_at),
                duration_seconds=max(0.0, duration),
                source_fps=max(0.0, fps),
                width=int(width),
                height=int(height),
                track_count=track_count,
                sample_index=sample_index,
                encoded_at_seconds=(
                    timing_selection.encoded_at_seconds
                    if timing_selection is not None
                    else target_index / fps if fps > 0.0 else requested
                ),
                camera_at_seconds=(
                    timing_selection.camera_at_seconds
                    if timing_selection is not None
                    else max(0.0, actual_at)
                ),
                pair_skew_ms=(
                    timing_selection.pair_skew_ms
                    if timing_selection is not None
                    else None
                ),
                timing_quality=(
                    timing_selection.timing_quality
                    if timing_selection is not None
                    else "approximate_legacy"
                ),
            )
            with self._frame_cache_lock:
                self._frame_cache[frame_cache_key] = result
                self._frame_cache.move_to_end(frame_cache_key)
                while len(self._frame_cache) > 32:
                    self._frame_cache.popitem(last=False)
            return result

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
        if self._sample_stream is None:
            return [], self._manifest_source_size(manifest, slot)

        index = int(sample_index)
        if not self._ensure_sample_offset(index):
            return [], self._manifest_source_size(manifest, slot)
        payload_key = (key, index)
        if self._sample_payload_key == payload_key and self._sample_payload is not None:
            payload = self._sample_payload
        else:
            try:
                self._sample_stream.seek(self._sample_offsets[index])
                line = self._sample_stream.readline()
                next_offset = self._sample_stream.tell()
                decoded = json.loads(line.decode("utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
                return [], self._manifest_source_size(manifest, slot)
            if not isinstance(decoded, Mapping):
                return [], self._manifest_source_size(manifest, slot)
            if (
                line
                and len(self._sample_offsets) == index + 1
                and len(self._sample_offsets) < MAX_SAMPLE_OFFSETS
            ):
                self._sample_offsets.append(next_offset)
            payload = decoded
            self._sample_payload_key = payload_key
            self._sample_payload = payload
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
            self._sample_stream = open_jsonl_binary(path)
            self._sample_key = key
            self._sample_offsets = [0]
        except OSError:
            self._close_samples()

    def _ensure_sample_offset(self, index: int) -> bool:
        stream = self._sample_stream
        if stream is None or index < 0 or index >= MAX_SAMPLE_OFFSETS:
            return False
        if not self._sample_offsets:
            self._sample_offsets.append(0)
        while len(self._sample_offsets) <= index:
            try:
                stream.seek(self._sample_offsets[-1])
                line = stream.readline()
                next_offset = stream.tell()
            except OSError:
                return False
            if not line:
                return False
            self._sample_offsets.append(next_offset)
        return True

    def _close_samples(self) -> None:
        stream = self._sample_stream
        self._sample_stream = None
        self._sample_key = None
        self._sample_offsets = []
        self._sample_payload_key = None
        self._sample_payload = None
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass

    def _timing_index_for_session(
        self,
        session_dir: Path,
        manifest: Mapping[str, Any],
    ) -> TimingIndex:
        timing = manifest.get("timing")
        timing = timing if isinstance(timing, Mapping) else {}
        name = str(timing.get("index_file") or "").strip()
        if not name or Path(name).name != name:
            return TimingIndex([])
        path = session_dir / name
        try:
            stat = path.stat()
        except OSError:
            return TimingIndex([])
        key = (str(path), int(stat.st_mtime_ns), int(stat.st_size))
        with self._timing_lock:
            cached = self._timing_cache.get(key)
            if cached is not None:
                self._timing_cache.move_to_end(key)
                return cached
            index = TimingIndex.load(session_dir, manifest)
            self._timing_cache[key] = index
            self._timing_cache.move_to_end(key)
            while len(self._timing_cache) > TIMING_CACHE_SIZE:
                self._timing_cache.popitem(last=False)
            return index

    @staticmethod
    def _source_timing(manifest: Mapping[str, Any]) -> Mapping[str, Any] | None:
        timing = manifest.get("timing")
        if not isinstance(timing, Mapping):
            return None
        if str(timing.get("quality") or "").strip() != "source_indexed":
            return None
        if not str(timing.get("coverage_started_at") or "").strip():
            return None
        return timing

    @staticmethod
    def _coverage_started_at(manifest: Mapping[str, Any]) -> Any:
        timing = RecordingLibrary._source_timing(manifest)
        if timing is not None:
            return timing.get("coverage_started_at")
        return manifest.get("started_at")

    @staticmethod
    def _coverage_duration(manifest: Mapping[str, Any]) -> float:
        timing = RecordingLibrary._source_timing(manifest)
        if timing is not None:
            return max(0.0, _number(timing.get("coverage_duration_seconds"), 0.0))
        return max(0.0, _number(manifest.get("duration_seconds"), 0.0))

    @staticmethod
    def _coverage_intervals(manifest: Mapping[str, Any]) -> list[dict[str, float]]:
        timing = RecordingLibrary._source_timing(manifest)
        if timing is None:
            duration = RecordingLibrary._coverage_duration(manifest)
            return [] if duration <= 0.0 else [{"start_seconds": 0.0, "end_seconds": duration}]
        intervals: list[dict[str, float]] = []
        for raw in timing.get("coverage_intervals") or []:
            if not isinstance(raw, Mapping):
                continue
            start = _optional_number(raw.get("start_seconds"))
            end = _optional_number(raw.get("end_seconds"))
            if start is None or end is None or end <= start:
                continue
            intervals.append({"start_seconds": max(0.0, start), "end_seconds": max(0.0, end)})
        return intervals

    @staticmethod
    def _timing_quality(manifest: Mapping[str, Any]) -> str:
        return "source_indexed" if RecordingLibrary._source_timing(manifest) is not None else "approximate_legacy"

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
            decision_status = str(track.get("decision_status") or "").strip().casefold()
            decision_label = str(track.get("decision_label") or "").strip()
            fallback_label = str(track.get("label") or "").strip()
            known_label = decision_label or (fallback_label if bool(track.get("is_known")) else "")
            is_known = bool(known_label) and (not decision_status or decision_status == "accepted")
            passage_identity = track.get("passage_identity")
            passage_identity = (
                passage_identity if isinstance(passage_identity, Mapping) else {}
            )
            passage_label = str(passage_identity.get("label") or "").strip()
            appearance_identity = track.get("appearance_identity")
            appearance_identity = (
                appearance_identity if isinstance(appearance_identity, Mapping) else {}
            )
            appearance_label = str(appearance_identity.get("label") or "").strip()
            provisional_labels = {
                label
                for label, status in (
                    (passage_label, passage_identity.get("status")),
                    (appearance_label, appearance_identity.get("status")),
                )
                if label and str(status or "").casefold() == "provisional"
            }
            provisional_label = (
                next(iter(provisional_labels))
                if not is_known and len(provisional_labels) == 1
                else ""
            )
            is_provisional = bool(provisional_label)

            is_spoof = str(track.get("pad_status") or "").casefold() == "spoof"
            color = person_box_color(
                is_known=is_known,
                is_spoof=is_spoof,
                is_provisional=is_provisional,
            )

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
                            draw_person_box(frame, scaled_bbox, color)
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
                draw_pose(frame, points)

            if not show_labels or scaled_bbox is None:
                continue
            if is_known:
                label = known_label
            elif is_provisional:
                label = f"{provisional_label} ?"
            else:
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

    @staticmethod
    def _decode_target(state: _DecoderState, target_index: int) -> Any | None:
        if state.last_frame_index == target_index and state.last_frame is not None:
            return state.last_frame.copy()

        # Read forward for nearby frames instead of issuing a codec seek every UI tick.
        forward_limit = max(4, int(max(1.0, state.fps) * 2.0))
        if target_index < state.next_frame_index or target_index - state.next_frame_index > forward_limit:
            state.capture.set(cv2.CAP_PROP_POS_FRAMES, float(target_index))
            state.next_frame_index = target_index
            state.last_frame_index = None
            state.last_frame = None

        frame = None
        while state.next_frame_index <= target_index:
            ok, decoded = state.capture.read()
            if not ok or decoded is None:
                return None
            frame = decoded
            state.next_frame_index += 1
        if frame is not None:
            state.last_frame_index = target_index
            state.last_frame = frame.copy()
        return frame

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
        manifest_path = session_dir / "manifest.json"
        if session_dir.parent != root:
            raise FileNotFoundError("recording session not found")
        try:
            return self._cached_manifest(manifest_path)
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
    def _validate_month(month: str) -> str:
        value = str(month).strip()
        if not MONTH_RE.fullmatch(value):
            raise ValueError("recording month must use YYYY-MM")
        try:
            datetime.strptime(value, "%Y-%m")
        except ValueError as exc:
            raise ValueError("recording month must use YYYY-MM") from exc
        return value

    @staticmethod
    def _epoch_from_iso(value: Any) -> float | None:
        try:
            return datetime.fromisoformat(str(value)).timestamp()
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _passage_occurrence_epoch(
        session_dir: Path,
        manifest: Mapping[str, Any],
        event: Mapping[str, Any],
    ) -> float | None:
        started = RecordingLibrary._epoch_from_iso(RecordingLibrary._coverage_started_at(manifest))
        offset = _optional_number(event.get("at_seconds"))
        if started is None or offset is None or not math.isfinite(offset):
            return None
        review = manifest.get("review_summary")
        version = _optional_number(review.get("version")) if isinstance(review, Mapping) else None
        if (version or 0) < 3:
            exact = RecordingLibrary._legacy_passage_epoch(session_dir, manifest, str(event["event_id"]))
            if exact is not None and math.isfinite(exact):
                return exact
        return started + offset

    @staticmethod
    def _legacy_passage_epoch(
        session_dir: Path,
        manifest: Mapping[str, Any],
        event_id: str,
    ) -> float | None:
        samples_name = str(manifest.get("samples_file") or "samples.jsonl").strip()
        if not samples_name or Path(samples_name).name != samples_name:
            return None
        samples_path = session_dir / samples_name
        fps = _number(manifest.get("target_fps"), 0.0)
        started_at = RecordingLibrary._epoch_from_iso(
            RecordingLibrary._coverage_started_at(manifest)
        )
        if fps <= 0.0 or started_at is None or not samples_path.is_file():
            return None
        timing_index = TimingIndex.load(session_dir, manifest)
        try:
            with open_jsonl_text(samples_path) as handle:
                for line_index, line in enumerate(handle):
                    if line_index >= MAX_SAMPLE_OFFSETS:
                        break
                    try:
                        sample = json.loads(line)
                    except (json.JSONDecodeError, TypeError):
                        continue
                    if not isinstance(sample, Mapping):
                        continue
                    tracks = sample.get("tracks")
                    tracks = tracks if isinstance(tracks, Mapping) else {}
                    passage = tracks.get("passage")
                    passage = passage if isinstance(passage, Mapping) else {}
                    ring = passage.get("events")
                    if not isinstance(ring, list) or not ring:
                        ring = [passage.get("last_event")]
                    matched = next((
                        entry for entry in ring if isinstance(entry, Mapping)
                        and str(entry.get("event_id") or "").strip() == event_id
                    ), None)
                    if matched is None:
                        continue
                    try:
                        sample_index = int(sample.get("sample_index", line_index))
                    except (TypeError, ValueError):
                        sample_index = line_index
                    actual_sample_time = timing_index.sample_time_seconds(sample_index)
                    sample_wall = started_at + (
                        max(0.0, actual_sample_time)
                        if actual_sample_time is not None
                        else max(0.0, sample_index / fps)
                    )
                    event_monotonic_ms = _optional_number(matched.get("timestamp_ms"))
                    captured_monotonic_ns = _sample_capture_ns(sample)
                    if event_monotonic_ms is not None and captured_monotonic_ns is not None:
                        return sample_wall + (
                            event_monotonic_ms - (captured_monotonic_ns / 1_000_000.0)
                        ) / 1000.0
                    return sample_wall
        except OSError:
            return None
        return None

    @staticmethod
    def _recording_passage_events(
        manifest: Mapping[str, Any],
        *,
        manual_corrections: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Return only passage facts backed by this recording's own footage.

        ``linked_events`` is allowed to enrich identity/status after a clip is
        closed, but it must not create a passage in a clip by itself. The
        automatic recorder can remain in one event group across rotations or a
        health pause, so group-wide metadata may contain a later passage that
        never appears in an earlier video. Review-summary passage rows are
        sample-derived and therefore prove footage coverage. Older metadata
        that carries an explicit in-clip ``at_seconds`` is also accepted.
        """
        metadata = manifest.get("metadata")
        metadata = metadata if isinstance(metadata, Mapping) else {}
        passage = metadata.get("passage")
        if isinstance(passage, Mapping) and passage.get("shadow") is True:
            return []
        passage_mode = (
            str(passage.get("mode") or "").casefold()
            if isinstance(passage, Mapping)
            else ""
        )
        implicit_confirmed = passage_mode in {"dual_passage", "track_pair", "doorway_flow"}
        review = manifest.get("review_summary")
        review = review if isinstance(review, Mapping) else {}
        linked_event_ids = {
            str(value).strip()
            for value in (metadata.get("linked_event_ids") or [])
            if str(value).strip()
        }
        passage_triggered = bool(
            {str(reason) for reason in (metadata.get("trigger_reasons") or [])}
            & {"passage_confirmed", "passage_expired"}
        )
        source_timed_summary = (_optional_number(review.get("version")) or 0) >= 3
        if not source_timed_summary and not linked_event_ids and not passage_triggered:
            return []

        duration = RecordingLibrary._coverage_duration(manifest)

        def is_near_recording(event: Mapping[str, Any]) -> bool:
            at_seconds = _optional_number(event.get("at_seconds"))
            if at_seconds is None or at_seconds < -0.5:
                return False
            return duration <= 0.0 or at_seconds <= duration + 0.5

        passages: dict[str, dict[str, Any]] = {}
        footage_backed: set[str] = set()
        raw_review = review.get("passage_events")
        raw_review = raw_review if isinstance(raw_review, list) else []
        for raw_event in raw_review:
            event = RecordingLibrary._normalize_passage_event(raw_event)
            if event is None:
                continue
            event_id = str(event.get("event_id") or "").strip()
            if not source_timed_summary and linked_event_ids and event_id not in linked_event_ids:
                continue
            if not is_near_recording(event):
                continue
            footage_backed.add(event_id)
            passages[event_id] = RecordingLibrary._merge_passage_event(
                passages.get(event_id),
                event,
            )

        raw_linked = metadata.get("linked_events")
        raw_linked = raw_linked if isinstance(raw_linked, list) else []
        for raw_event in raw_linked:
            event = RecordingLibrary._normalize_passage_event(raw_event)
            if event is None:
                continue
            event_id = str(event.get("event_id") or "").strip()
            if linked_event_ids and event_id not in linked_event_ids:
                continue
            if event_id not in footage_backed:
                if not is_near_recording(event):
                    continue
                footage_backed.add(event_id)
                passages[event_id] = event
                continue
            existing = passages.get(event_id)
            merged = dict(existing or event)
            for key in (
                "direction",
                "status",
                "identity_label",
                "identity_source",
                "identity_confidence",
                "identity_labeled_at",
                "confidence",
                "reason",
            ):
                if key in event:
                    merged[key] = event.get(key)
            passages[event_id] = merged

        events = [
            RecordingLibrary._apply_manual_identity_override(event, metadata)
            for event in passages.values()
            if str(event.get("event_id") or "").strip() in footage_backed
        ]
        if implicit_confirmed:
            for event in events:
                if not str(event.get("status") or "").strip():
                    event["status"] = "confirmed"
        if not manual_corrections:
            return events
        return [
            RecordingLibrary._apply_journal_identity_override(
                event,
                manual_corrections,
            )
            for event in events
        ]

    @staticmethod
    def passage_labels_by_day(
        session_dir: Path,
        manifest: Mapping[str, Any],
        *,
        manual_corrections: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, dict[str, str]]:
        labels: dict[str, dict[str, str]] = {}

        for event in RecordingLibrary._recording_passage_events(
            manifest,
            manual_corrections=manual_corrections,
        ):
            label = str(event.get("identity_label") or "").strip()
            direction = str(event.get("direction") or "").casefold()
            status = str(event.get("status") or "").casefold()
            if (
                label
                and not label.casefold().startswith("unknown")
                and status == "confirmed"
                and direction in {"entry", "exit"}
            ):
                occurred = RecordingLibrary._passage_occurrence_epoch(session_dir, manifest, event)
                if occurred is not None:
                    labels.setdefault(RecordingLibrary.site_day(occurred), {})[event["event_id"]] = label
        return labels

    @staticmethod
    def _available_videos(session_dir: Path, manifest: Mapping[str, Any]) -> dict[str, bool]:
        videos = manifest.get("videos")
        videos = videos if isinstance(videos, Mapping) else {}
        return {
            slot: bool(
                isinstance(videos.get(slot), str)
                and Path(str(videos[slot])).name == str(videos[slot])
                and (session_dir / str(videos[slot])).is_file()
            )
            for slot in ("A", "B")
        }

    @staticmethod
    def _catalog_item(
        session_dir: Path,
        manifest: Mapping[str, Any],
        *,
        manual_corrections: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        metadata = manifest.get("metadata")
        metadata = metadata if isinstance(metadata, Mapping) else {}
        cameras = manifest.get("cameras")
        cameras = cameras if isinstance(cameras, Mapping) else {}
        review = manifest.get("review_summary")
        review = review if isinstance(review, Mapping) else {}
        review_cameras = review.get("cameras")
        review_cameras = review_cameras if isinstance(review_cameras, Mapping) else {}
        available_videos = RecordingLibrary._available_videos(session_dir, manifest)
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
        passage_events = RecordingLibrary._recording_passage_events(
            manifest,
            manual_corrections=manual_corrections,
        )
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
        known_presence: list[dict[str, Any]] = []
        for raw_presence in review.get("known_presence") or []:
            if not isinstance(raw_presence, Mapping):
                continue
            label = str(raw_presence.get("identity_label") or "").strip()
            camera = str(raw_presence.get("camera") or "").upper()
            first_at = _optional_number(raw_presence.get("first_at_seconds"))
            if not label or label.casefold().startswith("unknown") or camera not in {"A", "B"} or first_at is None:
                continue
            last_at = _optional_number(raw_presence.get("last_at_seconds"))
            known_presence.append(
                {
                    "identity_label": label,
                    "camera": camera,
                    "first_at_seconds": max(0.0, first_at),
                    "last_at_seconds": max(0.0, last_at) if last_at is not None else max(0.0, first_at),
                    "first_confidence": _optional_number(raw_presence.get("first_confidence")),
                    "last_confidence": _optional_number(raw_presence.get("last_confidence")),
                    "samples": max(0, int(raw_presence.get("samples") or 0)),
                }
            )
        return {
            "session_id": session_dir.name,
            "state": manifest.get("state"),
            "started_at": RecordingLibrary._coverage_started_at(manifest),
            "session_started_at": manifest.get("started_at"),
            "finished_at": manifest.get("finished_at"),
            "duration_seconds": RecordingLibrary._coverage_duration(manifest),
            "recorder_elapsed_seconds": _number(
                manifest.get("recorder_elapsed_seconds"),
                _number(manifest.get("duration_seconds"), 0.0),
            ),
            "timing_quality": RecordingLibrary._timing_quality(manifest),
            "coverage_intervals": RecordingLibrary._coverage_intervals(manifest),
            "coverage_gaps": list(
                (RecordingLibrary._source_timing(manifest) or {}).get("coverage_gaps") or []
            ),
            "wall_clock_adjusted": bool(
                (RecordingLibrary._source_timing(manifest) or {}).get("wall_clock_adjusted")
            ),
            "target_fps": _number(manifest.get("target_fps"), 0.0),
            "payload_bytes": int(manifest.get("payload_bytes") or 0),
            "paired_samples": int(manifest.get("paired_samples") or 0),
            "dropped_pairs": int(manifest.get("dropped_pairs") or 0),
            "retention_class": str(metadata.get("retention_class") or "background"),
            "event_group_id": metadata.get("event_group_id"),
            "trigger_reasons": list(metadata.get("trigger_reasons") or []),
            "ended_reason": metadata.get("ended_reason"),
            "health_reasons": [str(value) for value in (metadata.get("health_reasons") or [])],
            "linked_event_ids": linked_event_ids,
            "known_labels": known_labels,
            "known_presence": known_presence,
            "known_count": len(known_labels),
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
            "identity_source": (
                None if event.get("identity_source") in (None, "") else str(event.get("identity_source"))
            ),
            "identity_confidence": (
                None
                if event.get("identity_confidence") in (None, "")
                else _number(event.get("identity_confidence"), 0.0)
            ),
            "identity_labeled_at": (
                None
                if event.get("identity_labeled_at") in (None, "")
                else str(event.get("identity_labeled_at"))
            ),
            "confidence": (
                None if event.get("confidence") in (None, "") else _number(event.get("confidence"), 0.0)
            ),
            "reason": str(event.get("reason") or ""),
            "source_camera": (
                str(event.get("source_camera") or source.get("slot_id") or "").upper() or None
            ),
            "source_role": str(event.get("source_role") or source.get("camera_role") or "") or None,
            "source_track_id": (
                event.get("source_track_id")
                if event.get("source_track_id") is not None
                else source.get("track_id")
            ),
            "source_evidence_timestamp_ms": (
                event.get("source_evidence_timestamp_ms")
                if event.get("source_evidence_timestamp_ms") is not None
                else source.get("evidence_timestamp_ms")
            ),
            "arrival_camera": (
                str(event.get("arrival_camera") or arrival.get("slot_id") or "").upper() or None
            ),
            "arrival_role": str(event.get("arrival_role") or arrival.get("camera_role") or "") or None,
            "arrival_track_id": (
                event.get("arrival_track_id")
                if event.get("arrival_track_id") is not None
                else arrival.get("track_id")
            ),
            "arrival_evidence_timestamp_ms": (
                event.get("arrival_evidence_timestamp_ms")
                if event.get("arrival_evidence_timestamp_ms") is not None
                else arrival.get("evidence_timestamp_ms")
            ),
            "sample_index": event.get("sample_index"),
            "at_seconds": event.get("at_seconds"),
        }

    @staticmethod
    def _apply_manual_identity_override(
        event: Mapping[str, Any],
        metadata: Mapping[str, Any],
    ) -> dict[str, Any]:
        merged = dict(event)
        event_id = str(merged.get("event_id") or "").strip()
        raw_overrides = metadata.get("manual_identity_labels")
        overrides = raw_overrides if isinstance(raw_overrides, Mapping) else {}
        raw_override = overrides.get(event_id)
        override = raw_override if isinstance(raw_override, Mapping) else {}
        label = str(override.get("identity_label") or "").strip()
        if not label:
            return merged
        merged["identity_label"] = label
        merged["identity_source"] = "manual"
        merged["identity_labeled_at"] = str(override.get("labeled_at") or "") or None
        return merged

    @staticmethod
    def _apply_journal_identity_override(
        event: Mapping[str, Any],
        corrections: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Any]:
        merged = dict(event)
        event_id = str(merged.get("event_id") or "").strip()
        raw = corrections.get(event_id)
        correction = raw if isinstance(raw, Mapping) else {}
        label = str(correction.get("identity_label") or "").strip()
        if not label:
            return merged
        merged["identity_label"] = label
        merged["identity_source"] = "manual"
        corrected_at = _optional_number(correction.get("corrected_at"))
        merged["identity_labeled_at"] = (
            None
            if corrected_at is None
            else datetime.fromtimestamp(corrected_at, tz=SITE_TIME_ZONE).isoformat(timespec="seconds")
        )
        return merged

    @staticmethod
    def _merge_passage_event(
        existing: Mapping[str, Any] | None,
        incoming: Mapping[str, Any],
    ) -> dict[str, Any]:
        merged = dict(incoming)
        if existing is None:
            return merged
        if merged.get("sample_index") is None:
            merged["sample_index"] = existing.get("sample_index")
        if merged.get("at_seconds") is None:
            merged["at_seconds"] = existing.get("at_seconds")
        return merged

    @staticmethod
    def _enrich_event_groups(recordings: list[dict[str, Any]]) -> None:
        groups: dict[str, set[str]] = {}
        for item in recordings:
            group_id = str(item.get("event_group_id") or "").strip()
            if not group_id:
                continue
            labels = groups.setdefault(group_id, set())
            labels.update(
                str(value)
                for value in (item.get("known_labels") or [])
                if str(value).strip()
            )

        for item in recordings:
            group_id = str(item.get("event_group_id") or "").strip()
            labels = groups.get(group_id)
            if labels is None:
                item["related_known_labels"] = []
                continue
            own_labels = {str(value) for value in (item.get("known_labels") or []) if str(value).strip()}
            item["related_known_labels"] = sorted(labels - own_labels)


def _number(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _optional_number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _sample_capture_ns(sample: Mapping[str, Any]) -> float | None:
    captured: list[float] = []
    for slot in ("A", "B"):
        frame = sample.get(slot)
        frame = frame if isinstance(frame, Mapping) else {}
        value = _optional_number(frame.get("captured_at_ns"))
        if value is not None:
            captured.append(value)
    if captured:
        return max(captured)
    return _optional_number(sample.get("recorded_at_monotonic_ns"))
