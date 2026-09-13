from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, BinaryIO, Mapping

import cv2

from ..person.body_pose import COCO_SKELETON
from .automatic_recording import default_automatic_recordings_dir
from .recorder_status import read_recorder_status
from .recording_sessions import load_manifest, update_recording_metadata
from .recording_sidecars import open_jsonl_binary, open_jsonl_text
from .recording_timing import (
    load_timing_rows,
    sample_time_seconds,
    select_timing_sample,
)


DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MONTH_RE = re.compile(r"^\d{4}-\d{2}$")
YEAR_RE = re.compile(r"^\d{4}$")
SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
MAX_THUMBNAIL_WIDTH = 640
JPEG_QUALITY = 70
MAX_FOCUS_SAMPLES = 1_200
FOCUS_CACHE_SIZE = 64
MAX_SAMPLE_OFFSETS = 20_000
CATALOG_CACHE_SIZE = 4
OVERVIEW_CACHE_SIZE = 24
ATTENDANCE_CACHE_SIZE = 14
TIMING_CACHE_SIZE = 8
CATALOG_SEMANTICS_VERSION = 3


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
        self._focus_cache: OrderedDict[tuple[object, ...], dict[str, Any]] = OrderedDict()
        self._sample_stream: BinaryIO | None = None
        self._sample_key: tuple[str, int, int] | None = None
        self._sample_offsets: list[int] = []
        self._timing_lock = threading.Lock()
        self._timing_cache: OrderedDict[tuple[str, int, int], list[dict[str, Any]]] = OrderedDict()
        self._overview_lock = threading.Lock()
        self._overview_cache: OrderedDict[str, tuple[str, dict[str, Any]]] = OrderedDict()
        self._attendance_cache: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
        self._catalog_lock = threading.Lock()
        self._catalog_cache: OrderedDict[str, tuple[str, dict[str, Any]]] = OrderedDict()

    def close(self) -> None:
        with self._decoder_lock:
            self._close_captures()
            self._close_samples()
        with self._timing_lock:
            self._timing_cache.clear()
        with self._focus_lock:
            self._focus_cache.clear()
        with self._overview_lock:
            self._overview_cache.clear()
            self._attendance_cache.clear()
        with self._catalog_lock:
            self._catalog_cache.clear()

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
                manifest_path = child / "manifest.json"
                if not child.is_dir() or not manifest_path.is_file():
                    continue
                try:
                    manifest = load_manifest(child)
                except (OSError, ValueError, TypeError):
                    continue
                started_at = self._epoch_from_iso(self._coverage_started_at(manifest))
                duration = self._coverage_duration(manifest)
                if started_at is None or duration <= 0.0:
                    continue
                start_day = datetime.fromtimestamp(started_at).date()
                end_day = datetime.fromtimestamp(max(started_at, started_at + duration - 0.001)).date()
                current = start_day
                while current <= end_day:
                    days.add(current.isoformat())
                    current += timedelta(days=1)
        except OSError:
            return []
        return sorted(days, reverse=True)[: max(1, int(limit))]

    @staticmethod
    def _day_bounds(day: str) -> tuple[float, float]:
        start = datetime.strptime(day, "%Y-%m-%d").astimezone()
        end = (datetime.strptime(day, "%Y-%m-%d") + timedelta(days=1)).astimezone()
        return start.timestamp(), end.timestamp()

    @staticmethod
    def _day_manifest_paths(root: Path, day: str) -> list[Path]:
        center = datetime.strptime(day, "%Y-%m-%d")
        prefixes = {
            (center + timedelta(days=offset)).strftime("%Y%m%d")
            for offset in (-1, 0, 1)
        }
        paths: list[Path] = []
        if root.is_dir():
            for prefix in sorted(prefixes):
                paths.extend(root.glob(f"{prefix}_*/manifest.json"))
        return list(dict.fromkeys(paths))

    def list_day(self, day: str) -> dict[str, Any]:
        normalized_day = self._validate_day(day)
        root = self.root()
        manifest_paths = self._day_manifest_paths(root, normalized_day)
        revision = self._manifest_revision(manifest_paths)
        day_start, day_end = self._day_bounds(normalized_day)
        with self._catalog_lock:
            cached = self._catalog_cache.get(normalized_day)
            if cached is not None and cached[0] == revision:
                self._catalog_cache.move_to_end(normalized_day)
                payload = dict(cached[1])
                payload["recorder"] = self._recorder_snapshot()
                return payload

        recordings: list[dict[str, Any]] = []
        for manifest_path in manifest_paths:
            try:
                manifest = load_manifest(manifest_path.parent)
                item = self._catalog_item(manifest_path.parent, manifest)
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
            "days": self.list_days(),
            "recordings": recordings,
            "recorder": self._recorder_snapshot(),
        }
        with self._catalog_lock:
            self._catalog_cache[normalized_day] = (revision, payload)
            self._catalog_cache.move_to_end(normalized_day)
            while len(self._catalog_cache) > CATALOG_CACHE_SIZE:
                self._catalog_cache.popitem(last=False)
        return payload

    def set_manual_passage_identity(
        self,
        session_id: str,
        event_id: str,
        identity_label: str | None,
        *,
        allowed_labels: set[str] | None = None,
    ) -> dict[str, Any]:
        """Persist an operator identity correction for one saved passage.

        Raw recognition and passage metadata remain untouched. The correction
        lives beside them in manifest metadata so review can always distinguish
        human labeling from automatic identity evidence.
        """

        normalized_event_id = str(event_id or "").strip()
        if not normalized_event_id:
            raise ValueError("passage event id is required")
        normalized_label = None if identity_label is None else str(identity_label).strip()
        if normalized_label == "":
            normalized_label = None
        if normalized_label is not None and allowed_labels is not None and normalized_label not in allowed_labels:
            raise ValueError("identity is not enrolled")

        requested_session_dir, requested_manifest = self._session(session_id)
        requested_metadata = requested_manifest.get("metadata")
        requested_metadata = requested_metadata if isinstance(requested_metadata, Mapping) else {}
        group_id = str(requested_metadata.get("event_group_id") or "").strip()

        # One logical doorway event may span multiple event/context recordings.
        # Resolve the passage from the whole group and mirror the operator
        # override to every manifest in that group so later catalog/attendance
        # reconstruction cannot resurrect a conflicting automatic copy.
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
        for candidate_session_dir, candidate_manifest in manifests:
            candidate_item = self._catalog_item(candidate_session_dir, candidate_manifest)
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
            break
        if passage is None:
            raise ValueError("passage event was not found in this recording")

        labeled_at = datetime.now().astimezone().isoformat(timespec="seconds")
        updated_sessions: list[str] = []
        for candidate_session_dir, candidate_manifest in manifests:
            metadata = candidate_manifest.get("metadata")
            metadata = metadata if isinstance(metadata, Mapping) else {}
            raw_overrides = metadata.get("manual_identity_labels")
            overrides = dict(raw_overrides) if isinstance(raw_overrides, Mapping) else {}
            if normalized_label is None:
                if normalized_event_id not in overrides:
                    continue
                overrides.pop(normalized_event_id, None)
            else:
                overrides[normalized_event_id] = {
                    "identity_label": normalized_label,
                    "labeled_at": labeled_at,
                    "source": "operator",
                }
            update_recording_metadata(
                candidate_session_dir,
                {"manual_identity_labels": overrides},
            )
            updated_sessions.append(candidate_session_dir.name)

        with self._catalog_lock:
            self._catalog_cache.clear()
        with self._overview_lock:
            self._overview_cache.clear()
            self._attendance_cache.clear()

        refreshed = self._catalog_item(
            passage_session_dir,
            load_manifest(passage_session_dir),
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
            "updated_sessions": updated_sessions,
        }

    def recording_year_overview(self, year: str, *, month: str | None = None) -> dict[str, Any]:
        """Return a cheap manifest-only index for calendar/heatmap browsing.

        The overview deliberately does not open video or ``samples.jsonl``.
        Review summary v3 already carries the small amount of identity timing
        needed here. Desktop attendance normally asks for one month so opening
        that tab does not scan a whole year of manifests. The year-only form is
        retained for compatibility and diagnostics.
        """

        normalized_year = self._validate_year(year)
        normalized_month = self._validate_month(month) if month is not None else None
        if normalized_month is not None and not normalized_month.startswith(f"{normalized_year}-"):
            raise ValueError("recording month must belong to requested year")
        cache_key = normalized_month or normalized_year
        root = self.root()
        glob_prefix = normalized_month.replace("-", "") if normalized_month is not None else normalized_year
        glob_suffix = "??_*/manifest.json" if normalized_month is not None else "????_*/manifest.json"
        manifest_paths = list(root.glob(f"{glob_prefix}{glob_suffix}")) if root.is_dir() else []
        revision = self._manifest_revision(manifest_paths)
        with self._overview_lock:
            cached = self._overview_cache.get(cache_key)
            if cached is not None and cached[0] == revision:
                self._overview_cache.move_to_end(cache_key)
                return cached[1]

        days: dict[str, dict[str, Any]] = {}
        if root.is_dir():
            for manifest_path in manifest_paths:
                session_dir = manifest_path.parent
                stamp = session_dir.name[:8]
                if len(stamp) != 8 or not stamp.isdigit():
                    continue
                day = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"
                try:
                    manifest = load_manifest(session_dir)
                except (OSError, ValueError, TypeError):
                    continue
                metadata = manifest.get("metadata")
                metadata = metadata if isinstance(metadata, Mapping) else {}
                review = manifest.get("review_summary")
                review = review if isinstance(review, Mapping) else {}
                started_at = self._epoch_from_iso(self._coverage_started_at(manifest))
                duration = self._coverage_duration(manifest)
                entry = days.setdefault(
                    day,
                    {
                        "date": day,
                        "intervals": [],
                        "recording_count": 0,
                        "event_groups": set(),
                        "entry_event_groups": set(),
                        "exit_event_groups": set(),
                        "unconfirmed_event_groups": set(),
                        "inside_event_groups": set(),
                        "outside_event_groups": set(),
                        "known_recordings": 0,
                        "known_moment_keys": set(),
                        "known_inside_moment_keys": set(),
                        "known_outside_moment_keys": set(),
                        "people": {},
                    },
                )
                entry["recording_count"] += 1
                if started_at is not None and duration > 0:
                    intervals = self._coverage_intervals(manifest)
                    if intervals:
                        entry["intervals"].extend(
                            (
                                started_at + interval["start_seconds"],
                                started_at + interval["end_seconds"],
                            )
                            for interval in intervals
                        )
                    else:
                        entry["intervals"].append((started_at, started_at + duration))

                session_id = str(manifest.get("session_id") or session_dir.name)
                retention = str(metadata.get("retention_class") or "background")
                event_group = str(metadata.get("event_group_id") or session_id)
                moment_key = f"event:{event_group}" if retention == "event" else f"recording:{session_id}"
                if retention == "event":
                    entry["event_groups"].add(event_group)

                cameras = manifest.get("cameras")
                cameras = cameras if isinstance(cameras, Mapping) else {}
                role_by_slot: dict[str, str] = {}
                for slot in ("A", "B"):
                    camera = cameras.get(slot)
                    camera = camera if isinstance(camera, Mapping) else {}
                    role = str(camera.get("role") or "").casefold()
                    if "inside" in role:
                        role_by_slot[slot] = "inside"
                    elif "outside" in role:
                        role_by_slot[slot] = "outside"

                recorded_passages = self._recording_passage_events(manifest)

                if retention == "event":
                    has_crossing = False
                    for p_ev in recorded_passages:
                        p_dir = str(p_ev.get("direction") or "").casefold()
                        p_status = str(p_ev.get("status") or "").casefold()
                        if p_status == "confirmed":
                            if p_dir == "entry":
                                entry["entry_event_groups"].add(event_group)
                                has_crossing = True
                            elif p_dir == "exit":
                                entry["exit_event_groups"].add(event_group)
                                has_crossing = True
                        elif p_status or p_dir:
                            entry["unconfirmed_event_groups"].add(event_group)
                            has_crossing = True

                    rev_cams = review.get("cameras")
                    rev_cams = rev_cams if isinstance(rev_cams, Mapping) else {}
                    has_inside = False
                    has_outside = False
                    for slot, role in role_by_slot.items():
                        c_rev = rev_cams.get(slot) if isinstance(rev_cams, Mapping) else {}
                        tracks = int(c_rev.get("unique_tracks") or 0) if isinstance(c_rev, Mapping) else 0
                        labels = c_rev.get("known_labels") or [] if isinstance(c_rev, Mapping) else []
                        if tracks > 0 or labels:
                            if role == "inside":
                                has_inside = True
                            elif role == "outside":
                                has_outside = True
                    if not has_crossing:
                        if has_inside:
                            entry["inside_event_groups"].add(event_group)
                        if has_outside:
                            entry["outside_event_groups"].add(event_group)

                known_labels = {
                    str(label).strip()
                    for label in (review.get("known_labels") or [])
                    if str(label).strip() and not str(label).casefold().startswith("unknown")
                }
                for event in recorded_passages:
                    label = str(event.get("identity_label") or "").strip()
                    direction = str(event.get("direction") or "").casefold()
                    status = str(event.get("status") or "").casefold()
                    if not label or status != "confirmed" or direction not in {"entry", "exit"}:
                        continue
                    known_labels.add(label)
                    person = _overview_person(entry, label)
                    person["inside_evidence"] = True
                    person["_inside_moments"].add(moment_key)
                    entry["known_inside_moment_keys"].add(moment_key)
                for event in recorded_passages:
                    label = str(event.get("identity_label") or "").strip()
                    if label and not label.casefold().startswith("unknown"):
                        known_labels.add(label)
                compact_presence = review.get("known_presence")
                compact_presence = compact_presence if isinstance(compact_presence, list) else []
                seen_in_presence: set[str] = set()
                if started_at is not None:
                    for raw_presence in compact_presence:
                        if not isinstance(raw_presence, Mapping):
                            continue
                        label = str(raw_presence.get("identity_label") or "").strip()
                        if not label or label.casefold().startswith("unknown"):
                            continue
                        first_at = _optional_number(raw_presence.get("first_at_seconds"))
                        last_at = _optional_number(raw_presence.get("last_at_seconds"))
                        if first_at is None:
                            continue
                        if last_at is None:
                            last_at = first_at
                        person = _overview_person(entry, label)
                        current_first = _optional_number(person.get("first_seen_at"))
                        current_last = _optional_number(person.get("last_seen_at"))
                        person["first_seen_at"] = started_at + first_at if current_first is None else min(current_first, started_at + first_at)
                        person["last_seen_at"] = started_at + last_at if current_last is None else max(current_last, started_at + last_at)
                        person["samples"] += max(1, int(raw_presence.get("samples") or 0))
                        role = role_by_slot.get(str(raw_presence.get("camera") or "").upper())
                        if role is not None:
                            person[f"{role}_evidence"] = True
                            person[f"_{role}_moments"].add(moment_key)
                            entry[f"known_{role}_moment_keys"].add(moment_key)
                            role_first = _optional_number(person.get(f"{role}_first_seen_at"))
                            role_last = _optional_number(person.get(f"{role}_last_seen_at"))
                            person[f"{role}_first_seen_at"] = (
                                started_at + first_at
                                if role_first is None
                                else min(role_first, started_at + first_at)
                            )
                            person[f"{role}_last_seen_at"] = (
                                started_at + last_at
                                if role_last is None
                                else max(role_last, started_at + last_at)
                            )
                        seen_in_presence.add(label)

                # Older review summaries still retain per-camera known labels.
                # Use those only as a side/evidence flag. The camera-wide
                # first/last person timestamps are not identity-specific, so we
                # deliberately do not turn them into fake per-person times.
                review_cameras = review.get("cameras")
                review_cameras = review_cameras if isinstance(review_cameras, Mapping) else {}
                for slot, role in role_by_slot.items():
                    camera_review = review_cameras.get(slot)
                    camera_review = camera_review if isinstance(camera_review, Mapping) else {}
                    for raw_label in camera_review.get("known_labels") or []:
                        label = str(raw_label).strip()
                        if not label or label.casefold().startswith("unknown"):
                            continue
                        known_labels.add(label)
                        person = _overview_person(entry, label)
                        person[f"{role}_evidence"] = True
                        person[f"_{role}_moments"].add(moment_key)
                        entry[f"known_{role}_moment_keys"].add(moment_key)

                if known_labels or seen_in_presence:
                    entry["known_recordings"] += 1

                # Older summaries can still tell us that a known person was in
                # a recording. That is enough to light the calendar day without
                # pretending we know exact sighting times.
                for label in known_labels:
                    person = _overview_person(entry, label)
                    if label in seen_in_presence or started_at is None:
                        continue
                    current_first = _optional_number(person.get("first_seen_at"))
                    current_last = _optional_number(person.get("last_seen_at"))
                    person["first_seen_at"] = started_at if current_first is None else min(current_first, started_at)
                    # We only know the identity appeared somewhere in this
                    # recording, not that they stayed for its entire duration.
                    person["last_seen_at"] = started_at if current_last is None else max(current_last, started_at)

                for label in known_labels | seen_in_presence:
                    person = _overview_person(entry, label)
                    person["recordings"] += 1
                    person["_moments"].add(moment_key)
                    entry["known_moment_keys"].add(moment_key)

        overview_days: list[dict[str, Any]] = []
        for day in sorted(days):
            entry = days[day]
            people = [
                {
                    "identity_label": label,
                    **{key: value for key, value in values.items() if not key.startswith("_")},
                    "moments": len(values["_moments"]),
                    "inside_moments": len(values["_inside_moments"]),
                    "outside_moments": len(values["_outside_moments"]),
                }
                for label, values in sorted(entry["people"].items())
            ]
            overview_days.append(
                {
                    "date": day,
                    "coverage_seconds": round(_merged_interval_seconds(entry["intervals"]), 3),
                    "recording_count": int(entry["recording_count"]),
                    "event_count": len(entry["event_groups"]),
                    "event_counts": {
                        "entry": len(entry["entry_event_groups"]),
                        "exit": len(entry["exit_event_groups"]),
                        "unconfirmed": len(entry["unconfirmed_event_groups"]),
                        "inside": len(entry["inside_event_groups"]),
                        "outside": len(entry["outside_event_groups"]),
                    },
                    "known_recordings": int(entry["known_recordings"]),
                    "known_moments": len(entry["known_moment_keys"]),
                    "known_inside_moments": len(entry["known_inside_moment_keys"]),
                    "known_outside_moments": len(entry["known_outside_moment_keys"]),
                    "known_people_count": len(people),
                    "people": people,
                }
            )
        payload = {"available": True, "year": normalized_year, "revision": revision, "days": overview_days}
        if normalized_month is not None:
            payload["month"] = normalized_month
        with self._overview_lock:
            self._overview_cache[cache_key] = (revision, payload)
            self._overview_cache.move_to_end(cache_key)
            while len(self._overview_cache) > OVERVIEW_CACHE_SIZE:
                self._overview_cache.popitem(last=False)
        return payload

    @staticmethod
    def _manifest_revision(manifest_paths: list[Path]) -> str:
        """Cheaply fingerprint finalized manifest metadata without parsing it.

        Day/year browsing calls this often. Stat calls are far cheaper than
        reopening and decoding hundreds of JSON manifests, and any finalized
        manifest rewrite changes the revision so the semantic cache remains
        correct after review-summary backfills.
        """

        digest = hashlib.blake2b(digest_size=8)
        digest.update(f"catalog-v{CATALOG_SEMANTICS_VERSION}".encode("ascii"))
        count = 0
        for path in sorted(manifest_paths, key=lambda item: item.parent.name):
            try:
                stat = path.stat()
            except OSError:
                continue
            count += 1
            digest.update(path.parent.name.encode("utf-8", errors="replace"))
            digest.update(int(stat.st_mtime_ns).to_bytes(8, "little", signed=False))
            digest.update(int(stat.st_size).to_bytes(8, "little", signed=False))
        return f"{count:x}-{digest.hexdigest()}"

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

    def attendance_evidence(self, day: str) -> dict[str, Any]:
        """Return confirmed named passage facts from saved recording metadata.

        This is a historical fallback for days that predate the attendance
        journal. It reads manifests and the metadata JSONL for sessions that
        already contain accepted known identities. It never decodes video or
        runs inference.
        """

        normalized_day = self._validate_day(day)
        cache_ttl = 5.0 if normalized_day == datetime.now().strftime("%Y-%m-%d") else 3600.0
        now = time.monotonic()
        with self._overview_lock:
            cached = self._attendance_cache.get(normalized_day)
            if cached is not None and now - cached[0] < cache_ttl:
                self._attendance_cache.move_to_end(normalized_day)
                return cached[1]
        root = self.root()
        day_start, day_end = self._day_bounds(normalized_day)
        if not root.is_dir():
            # A missing/unmounted recording root is different from a valid
            # recording store that simply has no footage for this day.  The
            # desktop can still use the authoritative attendance journal, but
            # must not interpret an unavailable sparse fallback as an empty
            # observation set.
            return {
                "available": False,
                "date": normalized_day,
                "events": [],
                "presence_events": [],
                "error": "recording root is unavailable",
            }
        candidates: dict[tuple[str, str, str, str], tuple[Path, dict[str, Any], dict[str, Any], float]] = {}
        presence_candidates: list[dict[str, Any]] = []
        for manifest_path in self._day_manifest_paths(root, normalized_day):
            try:
                manifest = load_manifest(manifest_path.parent)
            except (OSError, ValueError, TypeError):
                continue
            metadata = manifest.get("metadata")
            metadata = metadata if isinstance(metadata, Mapping) else {}
            started_at = self._epoch_from_iso(self._coverage_started_at(manifest))
            if started_at is None:
                continue
            presence_candidates.extend(
                self._recording_presence_evidence(
                    manifest_path.parent,
                    manifest,
                    started_at=started_at,
                )
            )
            group_id = str(metadata.get("event_group_id") or manifest_path.parent.name)
            for event in self._recording_passage_events(manifest):
                label = str(event.get("identity_label") or "").strip()
                direction = str(event.get("direction") or "").casefold()
                status = str(event.get("status") or "").casefold()
                event_id = str(event.get("event_id") or "").strip()
                if status != "confirmed" or direction not in {"entry", "exit"} or not label:
                    continue
                at_seconds = _optional_number(event.get("at_seconds"))
                if at_seconds is None:
                    continue
                occurrence = started_at + max(0.0, at_seconds)
                if occurrence < day_start or occurrence >= day_end:
                    continue
                key = (group_id, event_id, label, direction)
                previous = candidates.get(key)
                if previous is None or occurrence < previous[3]:
                    candidates[key] = (manifest_path.parent, manifest, event, occurrence)

        events: list[dict[str, Any]] = []
        for (group_id, event_id, label, direction), (session_dir, manifest, event, fallback_at) in candidates.items():
            started_at = self._epoch_from_iso(self._coverage_started_at(manifest))
            if started_at is None:
                continue
            exact_occurrence = self._passage_occurrence_epoch(session_dir, manifest, event_id)
            occurred_at = fallback_at if exact_occurrence is None else exact_occurrence
            if occurred_at < day_start or occurred_at >= day_end:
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
                }
            )
        events.sort(key=lambda item: float(item["occurred_at"]))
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
        }
        with self._overview_lock:
            self._attendance_cache[normalized_day] = (time.monotonic(), payload)
            self._attendance_cache.move_to_end(normalized_day)
            while len(self._attendance_cache) > ATTENDANCE_CACHE_SIZE:
                self._attendance_cache.popitem(last=False)
        return payload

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
        to the desktop.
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
                        }
                    )
            return recovered

        samples_name = str(manifest.get("samples_file") or "samples.jsonl").strip()
        if not samples_name or Path(samples_name).name != samples_name:
            return []
        samples_path = session_dir / samples_name
        if not samples_path.is_file():
            return []
        fps = _number(manifest.get("target_fps"), 0.0)
        timing_rows = load_timing_rows(session_dir, manifest)
        session_id = str(manifest.get("session_id") or session_dir.name)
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
                    actual_sample_time = sample_time_seconds(timing_rows, sample_index)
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
        timing_rows = self._timing_rows_for_session(session_dir, manifest)

        with self._decoder_lock:
            key = (str(video_path), slot)
            state = self._captures.get(slot)
            if state is None or state.key != key:
                state = self._open_capture(slot, video_path, key)
            fps = state.fps
            frame_count = state.frame_count
            timing_selection = select_timing_sample(
                timing_rows,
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
                # OpenCV occasionally leaves a saved-video decoder in a bad
                # state after a seek or interrupted read. Reopen this one slot
                # and retry once instead of turning a transient decoder hiccup
                # into a frozen recording viewer.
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
                # A crash can leave a valid timing row whose encoded frame was
                # never committed. Never extend review past the last frame the
                # decoder can actually open.
                if frame_count > 0 and timing_rows:
                    visible_rows = [
                        row
                        for row in timing_rows
                        if int(_number(row.get("video_index"), -1.0)) < frame_count
                    ]
                    if visible_rows:
                        first_offset = _optional_number(timing_rows[0].get("pair_source_offset_ms"))
                        last_offset = _optional_number(visible_rows[-1].get("pair_source_offset_ms"))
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
            return RecordingFrame(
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

        index = int(sample_index)
        if index < 0 or index >= len(self._sample_offsets):
            # Saved metadata is frame-specific. If a crash or truncated JSONL
            # leaves the video/timing index ahead of samples.jsonl, never reuse
            # the last good row and paint stale identities onto a later frame.
            return [], self._manifest_source_size(manifest, slot)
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
            stream = open_jsonl_binary(path)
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

    def _timing_rows_for_session(
        self,
        session_dir: Path,
        manifest: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        timing = manifest.get("timing")
        timing = timing if isinstance(timing, Mapping) else {}
        name = str(timing.get("index_file") or "").strip()
        if not name or Path(name).name != name:
            return []
        path = session_dir / name
        try:
            stat = path.stat()
        except OSError:
            return []
        key = (str(path), int(stat.st_mtime_ns), int(stat.st_size))
        with self._timing_lock:
            cached = self._timing_cache.get(key)
            if cached is not None:
                self._timing_cache.move_to_end(key)
                return cached
            rows = load_timing_rows(session_dir, manifest)
            self._timing_cache[key] = rows
            self._timing_cache.move_to_end(key)
            while len(self._timing_cache) > TIMING_CACHE_SIZE:
                self._timing_cache.popitem(last=False)
            return rows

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
            color = (
                (40, 40, 235)
                if is_spoof
                else (70, 220, 120)
                if is_known
                else (0, 255, 255)
                if is_provisional
                else (0, 190, 255)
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

    def focus(self, session_id: str, *, event_id: str | None = None) -> dict[str, Any]:
        """Return the most useful camera/time for one selected recording.

        This is deliberately lazy. The day catalog only reads manifests; the
        exact per-sample metadata is inspected only after a user selects one
        event/context clip. No video is decoded to make this choice.
        """
        requested_event_id = str(event_id or "").strip()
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

        if requested_event_id:
            event = next(
                (
                    candidate
                    for candidate in self._recording_passage_events(manifest)
                    if str(candidate.get("event_id") or "").strip() == requested_event_id
                ),
                None,
            )
            if event is None:
                raise ValueError("passage event is not backed by this recording")
            at_seconds = _optional_number(event.get("at_seconds"))
            if at_seconds is None:
                raise ValueError("passage event has no saved recording time")
            arrival_slot = str(event.get("arrival_camera") or "").upper()
            source_slot = str(event.get("source_camera") or "").upper()
            if arrival_slot in available:
                primary_slot = arrival_slot
                reason = "passage_arrival"
            elif source_slot in available:
                primary_slot = source_slot
                reason = "passage_source"
            else:
                primary_slot = default_slot
                reason = "passage_time"
            return {
                "primary_camera": primary_slot,
                "at_seconds": round(at_seconds, 3),
                "reason": reason,
            }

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
            timing = manifest.get("timing")
            timing = timing if isinstance(timing, Mapping) else {}
            timing_name = str(timing.get("index_file") or "").strip()
            timing_path = session_dir / timing_name if timing_name and Path(timing_name).name == timing_name else None
            timing_stat = timing_path.stat() if timing_path is not None and timing_path.is_file() else None
            cache_key = (
                session_dir.name,
                requested_event_id,
                int(manifest_stat.st_mtime_ns),
                int(manifest_stat.st_size),
                int(samples_stat.st_mtime_ns),
                int(samples_stat.st_size),
                0 if timing_stat is None else int(timing_stat.st_mtime_ns),
                0 if timing_stat is None else int(timing_stat.st_size),
            )
        except OSError:
            cache_key = (session_dir.name, requested_event_id, 0, 0, 0, 0, 0, 0)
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
        timing_rows = self._timing_rows_for_session(session_dir, manifest)
        scores = {"A": 0.0, "B": 0.0}
        strongest_sample = {"A": (0.0, 0), "B": (0.0, 0)}
        passage_choice: tuple[int, int, str, str, float] | None = None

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
                        sample_event_id = str(last_event.get("event_id") or "").strip()
                        event_matches = (
                            sample_event_id == requested_event_id
                            if requested_event_id
                            else bool(linked_event_ids) and sample_event_id in linked_event_ids
                        )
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
                                indexed_time = sample_time_seconds(timing_rows, sample_index)
                                event_at_seconds = (
                                    indexed_time
                                    if indexed_time is not None
                                    else sample_index / source_fps if source_fps > 0.0 else 0.0
                                )
                                event_timestamp_ms = _optional_number(last_event.get("timestamp_ms"))
                                captured_at_ns = _sample_capture_ns(sample)
                                if event_timestamp_ms is not None and captured_at_ns is not None:
                                    event_at_seconds += (
                                        event_timestamp_ms - (captured_at_ns / 1_000_000.0)
                                    ) / 1000.0
                                candidate = (
                                    priority,
                                    -sample_index,
                                    candidate_slot,
                                    "passage_arrival" if priority == 2 else "passage_source",
                                    round(event_at_seconds, 3),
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
            _, negative_index, primary_slot, reason, focus_at_seconds = passage_choice
            sample_index = -negative_index
        else:
            primary_slot = max(
                available or [default_slot],
                key=lambda value: (scores.get(value, 0.0), value == default_slot),
            )
            sample_index = strongest_sample.get(primary_slot, (0.0, 0))[1]
            reason = "activity" if scores.get(primary_slot, 0.0) > 0.0 else "default"
            indexed_time = sample_time_seconds(timing_rows, sample_index)
            focus_at_seconds = (
                round(indexed_time, 3)
                if indexed_time is not None
                else round(sample_index / source_fps, 3) if source_fps > 0.0 else 0.0
            )

        result = {
            "primary_camera": primary_slot,
            "at_seconds": focus_at_seconds,
            "reason": reason,
        }
        with self._focus_lock:
            self._focus_cache[cache_key] = dict(result)
            self._focus_cache.move_to_end(cache_key)
            while len(self._focus_cache) > FOCUS_CACHE_SIZE:
                self._focus_cache.popitem(last=False)
        return result

    @staticmethod
    def _decode_target(state: _DecoderState, target_index: int) -> Any | None:
        # Normal playback asks for nearby increasing frames. Read forward
        # instead of issuing a codec seek for every UI tick. Large jumps and
        # backwards seeks still use CAP_PROP_POS_FRAMES.
        forward_limit = max(4, int(max(1.0, state.fps) * 2.0))
        if target_index < state.next_frame_index or target_index - state.next_frame_index > forward_limit:
            state.capture.set(cv2.CAP_PROP_POS_FRAMES, float(target_index))
            state.next_frame_index = target_index

        frame = None
        while state.next_frame_index <= target_index:
            ok, decoded = state.capture.read()
            if not ok or decoded is None:
                return None
            frame = decoded
            state.next_frame_index += 1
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
    def _validate_year(year: str) -> str:
        value = str(year).strip()
        if not YEAR_RE.fullmatch(value):
            raise ValueError("recording year must use YYYY")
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
        timing_rows = load_timing_rows(session_dir, manifest)
        try:
            with open_jsonl_text(samples_path) as handle:
                for line_index, line in enumerate(handle):
                    if line_index >= MAX_SAMPLE_OFFSETS:
                        break
                    try:
                        sample = json.loads(line)
                    except (json.JSONDecodeError, TypeError):
                        continue
                    tracks = sample.get("tracks")
                    tracks = tracks if isinstance(tracks, Mapping) else {}
                    passage = tracks.get("passage")
                    passage = passage if isinstance(passage, Mapping) else {}
                    last_event = passage.get("last_event")
                    if not isinstance(last_event, Mapping):
                        continue
                    if str(last_event.get("event_id") or "").strip() != event_id:
                        continue
                    try:
                        sample_index = int(sample.get("sample_index", line_index))
                    except (TypeError, ValueError):
                        sample_index = line_index
                    actual_sample_time = sample_time_seconds(timing_rows, sample_index)
                    sample_wall = started_at + (
                        max(0.0, actual_sample_time)
                        if actual_sample_time is not None
                        else max(0.0, sample_index / fps)
                    )
                    event_monotonic_ms = _optional_number(last_event.get("timestamp_ms"))
                    captured_monotonic_ns = _sample_capture_ns(sample)
                    if event_monotonic_ms is not None and captured_monotonic_ns is not None:
                        # Passage timestamps and source capture timestamps share
                        # the Jetson monotonic clock. This recovers the actual
                        # crossing time even when an already-finished passage
                        # is present in sample 0 of a later/pre-roll segment.
                        return sample_wall + (
                            event_monotonic_ms - (captured_monotonic_ns / 1_000_000.0)
                        ) / 1000.0
                    return sample_wall
        except OSError:
            return None
        return None

    @staticmethod
    def _recording_passage_events(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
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
        if not linked_event_ids and not passage_triggered:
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
            if linked_event_ids and event_id not in linked_event_ids:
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
            # Finalized metadata may gain a name/status after the sample was
            # written. Use only those semantic fields. Camera geometry and
            # timing stay sample-derived because they describe what this video
            # actually contains.
            existing = passages.get(event_id)
            merged = dict(existing or event)
            for key in (
                "direction",
                "status",
                "identity_label",
                "identity_source",
                "identity_labeled_at",
                "confidence",
                "reason",
            ):
                if key in event:
                    merged[key] = event.get(key)
            passages[event_id] = merged

        return [
            RecordingLibrary._apply_manual_identity_override(event, metadata)
            for event in passages.values()
            if str(event.get("event_id") or "").strip() in footage_backed
        ]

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
        passage_events = RecordingLibrary._recording_passage_events(manifest)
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
            "identity_source": (
                None if event.get("identity_source") in (None, "") else str(event.get("identity_source"))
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
            "arrival_camera": (
                str(event.get("arrival_camera") or arrival.get("slot_id") or "").upper() or None
            ),
            "arrival_role": str(event.get("arrival_role") or arrival.get("camera_role") or "") or None,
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


def _overview_person(day: dict[str, Any], label: str) -> dict[str, Any]:
    people = day["people"]
    person = people.get(label)
    if person is None:
        person = {
            "first_seen_at": None,
            "last_seen_at": None,
            "inside_first_seen_at": None,
            "inside_last_seen_at": None,
            "outside_first_seen_at": None,
            "outside_last_seen_at": None,
            "inside_evidence": False,
            "outside_evidence": False,
            "samples": 0,
            "recordings": 0,
            "_moments": set(),
            "_inside_moments": set(),
            "_outside_moments": set(),
        }
        people[label] = person
    return person


def _merged_interval_seconds(intervals: list[tuple[float, float]]) -> float:
    valid = sorted((start, end) for start, end in intervals if end > start)
    if not valid:
        return 0.0
    total = 0.0
    range_start, range_end = valid[0]
    for start, end in valid[1:]:
        if start <= range_end + 1.0:
            range_end = max(range_end, end)
            continue
        total += range_end - range_start
        range_start, range_end = start, end
    total += range_end - range_start
    return total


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
