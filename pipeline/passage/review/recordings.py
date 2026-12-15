"""Fast coarse-to-fine video investigation for coding agents.

The harness has one job: turn recordings into a small number of synchronized,
model-readable visual pages without hiding the evidence boundary. Development
mode may use saved model metadata. Blind mode may use candidate-independent
person-stack sidecars (YOLO/pose/tracker/timing) plus pixels, but never Passage
or identity/recognition outputs. Domain validation code still decides whether
sampled review can support a claim; a coarse packet is never proof that an
event is absent.
"""
from __future__ import annotations

import argparse
import base64
import gzip
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import shutil
import sys
import time
import tarfile
import tempfile
from typing import Any, Iterable, Iterator, Mapping, Sequence

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PIPELINE_SRC = _REPO_ROOT / "."
_REVIEW_OWNER_ROOT = _REPO_ROOT / "pipeline" / "passage" / "review"
REVIEW_OUTPUT_ROOT = _REVIEW_OWNER_ROOT / "output"
DEFAULT_REVIEW_BATCH_ROOT = REVIEW_OUTPUT_ROOT / "review_batches"
DEFAULT_BENCHMARK_LABEL_AUDIT_ROOT = REVIEW_OUTPUT_ROOT / "benchmark_label_audit"
REVIEW_OUTPUT_RELATIVE = REVIEW_OUTPUT_ROOT.relative_to(_REPO_ROOT).as_posix()
if str(_PIPELINE_SRC) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_SRC))

from pipeline.passage.review import DEFAULT_REVIEW_ROOT

from pipeline.recording.sidecars import (
    camera_evidence_unavailable, loads_person_sample, open_jsonl_text, recorded_passage_status,
)
from pipeline.recording.timing import (
    MAX_AUDIT_SOURCE_GAP_MS, TimingIndex, audit_source_gap_eligible, load_timing_rows, measured_camera_rates,
    measured_source_cadence, sample_capture_ns, verified_audit_source_fps,
)
from pipeline.recording.policy import default_automatic_recordings_dir
from pipeline.recording.writer import (
    PASSAGE_CONTACT_PAIR_SECONDS,
    REVIEW_LEASE_MARKER,
    REVIEW_SUMMARY_VERSION,
    VALIDATION_AUDIT_MARKER,
    passage_review_windows,
    build_recording_review_summary,
)

VIDEO_NAMES = ("camera_a.mp4", "camera_b.mp4")
DEFAULT_BATCH_SOURCE_BYTES = 96 * 1024 * 1024
CANDIDATE_BLIND_BATCH_SOURCE_BYTES = 384 * 1024 * 1024
DEFAULT_SIGNALS = ("pose", "event", "id", "track")
REVIEW_VERSION = 13
SUSTAINED_CONTACT_PAIR_SECONDS = 2.5
CANONICAL_REVIEW_SESSION_RE = re.compile(r"^\d{8}_\d{6}_[0-9A-Fa-f]{8}$")


def _review_lease_marker(session_path: Path) -> Path:
    return session_path.resolve() / REVIEW_LEASE_MARKER


def _write_review_lease_marker(session_path: Path, claim: Mapping[str, Any]) -> None:
    session_path = session_path.resolve()
    if not session_path.is_dir():
        return
    marker = _review_lease_marker(session_path)
    payload = {
        "schema_version": 1,
        "session_id": str(claim.get("session_id") or session_path.name),
        "owner": str(claim.get("owner") or ""),
        "expires_at_unix": float(claim.get("expires_at_unix") or 0.0),
        "purpose": "protect source bytes while an agent review lease is active",
    }
    temporary = marker.with_name(marker.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(marker)


def _remove_review_lease_marker(claim: Mapping[str, Any]) -> None:
    raw_session = str(claim.get("session_path") or "").strip()
    if not raw_session:
        return
    session_path = Path(raw_session)
    marker = _review_lease_marker(session_path)
    if not marker.is_file():
        return
    try:
        marker_payload = _json(marker)
    except (OSError, ValueError, TypeError):
        marker.unlink(missing_ok=True)
        return
    marker_owner = str(marker_payload.get("owner") or "")
    claim_owner = str(claim.get("owner") or "")
    if not marker_owner or marker_owner == claim_owner:
        marker.unlink(missing_ok=True)


def _json(path: Path) -> dict[str, Any]:
    # Accept UTF-8 BOM written by Windows PowerShell.
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_sha256(path: Path, expected_sha256: str, *, label: str) -> None:
    """Fail closed when a remote/local inventory dependency has drifted."""
    expected = str(expected_sha256).strip().lower()
    actual = _sha256(path).lower() if path.is_file() else "missing"
    if actual != expected:
        raise RuntimeError(
            f"{label} mismatch; sync the canonical dependency before planning review "
            f"(expected {expected}, found {actual})"
        )


def _file_fingerprint(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _cached_file_fingerprint(
    path: Path,
    *,
    cache: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Return a stat-validated SHA fingerprint for review-time reuse.

    The cache is only a latency optimization for review packets.  Certified
    truth still re-hashes source bytes directly during promotion/freeze.
    """
    path = path.resolve()
    stat = path.stat()
    key = str(path)
    files = cache.setdefault("files", {})
    prior = files.get(key) if isinstance(files, dict) else None
    if (
        isinstance(prior, Mapping)
        and int(prior.get("bytes", -1)) == int(stat.st_size)
        and int(prior.get("mtime_ns", -1)) == int(stat.st_mtime_ns)
        and isinstance(prior.get("sha256"), str)
        and len(str(prior.get("sha256"))) == 64
    ):
        return {
            "path": key,
            "bytes": int(stat.st_size),
            "sha256": str(prior["sha256"]),
        }, True
    sha256 = _sha256(path)
    if not isinstance(files, dict):
        files = {}
        cache["files"] = files
    files[key] = {
        "bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "sha256": sha256,
    }
    return {"path": key, "bytes": int(stat.st_size), "sha256": sha256}, False


def _packet_source_fingerprints(
    session: Path,
    *,
    mode: str,
    cache_dir: Path | None = None,
) -> list[dict[str, Any]]:
    del mode
    videos = _session_videos(session)
    if cache_dir is None:
        return [_file_fingerprint(path) for _, path in videos]
    cache_path = cache_dir.resolve() / ".source_hash_cache.json"
    try:
        cache = _json(cache_path) if cache_path.is_file() else {"schema_version": 1, "files": {}}
    except (OSError, ValueError, TypeError):
        cache = {"schema_version": 1, "files": {}}
    fingerprints: list[dict[str, Any]] = []
    changed = False
    for _, path in videos:
        fingerprint, reused = _cached_file_fingerprint(path, cache=cache)
        fingerprints.append(fingerprint)
        changed = changed or not reused
    if changed or not cache_path.is_file():
        _write(cache_path, cache)
    return fingerprints


def _navigation_fingerprints(session: Path, *, mode: str) -> list[dict[str, Any]]:
    paths: list[Path] = []
    manifest = session / "manifest.json"
    samples = _samples_path(session)
    if manifest.is_file():
        paths.append(manifest)
    if samples.is_file():
        paths.append(samples)
    del mode
    return [_file_fingerprint(path) for path in paths]


def _packet_page_rows(packet: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    rows: list[Mapping[str, Any]] = []
    overview = packet.get("overview") or {}
    rows.extend(row for row in overview.get("pages") or [] if isinstance(row, Mapping))
    for key in ("focus_windows", "contrast_windows"):
        for window in packet.get(key) or []:
            if not isinstance(window, Mapping):
                continue
            story = window.get("storyboard") or {}
            rows.extend(row for row in story.get("pages") or [] if isinstance(row, Mapping))
            trail_result = window.get("trail") or {}
            rows.extend(row for row in trail_result.get("pages") or [] if isinstance(row, Mapping))
    return rows


_TRANSPORT_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def _stage_review_transport(
    review_dir: Path,
    staged_dir: Path,
    *,
    image_paths: Sequence[Path] | None = None,
) -> None:
    """Copy agent-useful review state plus only the requested packet visuals."""
    if staged_dir.exists():
        shutil.rmtree(staged_dir)
    staged_dir.mkdir(parents=True, exist_ok=False)
    for name in ("review.json", "index.json", "metadata.json"):
        source = review_dir / name
        if source.is_file():
            shutil.copy2(source, staged_dir / name)
    sources = image_paths if image_paths is not None else review_dir.rglob("*")
    for raw_source in sources:
        source = Path(raw_source).resolve()
        if not source.is_file() or source.suffix.lower() not in _TRANSPORT_IMAGE_SUFFIXES:
            continue
        try:
            relative = source.relative_to(review_dir.resolve())
        except ValueError as exc:
            raise ValueError(f"transport image is outside review directory: {source}") from exc
        target = staged_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def _build_dense_overviews(
    sheet_pages: Sequence[Path],
    staged_dir: Path,
    session_id: str,
    *,
    pages_per_overview: int = 4,
) -> list[Path]:
    """Build small readable indexes over dense sheet pages.

    One giant native-FPS overview becomes too tall to inspect reliably. Keep
    each index bounded to a 2x2 group while leaving the original pages intact.
    """
    if pages_per_overview < 1:
        raise ValueError("pages_per_overview must be positive")
    pages = [Path(path) for path in sheet_pages]
    if len(pages) <= 1:
        return []
    overview_paths: list[Path] = []
    chunks = [
        pages[index:index + pages_per_overview]
        for index in range(0, len(pages), pages_per_overview)
    ]
    for chunk_index, chunk in enumerate(chunks, 1):
        tiles: list[np.ndarray] = []
        for page_path in chunk:
            image = cv2.imread(str(page_path))
            if image is None:
                continue
            tile_width = min(840, image.shape[1])
            tile_height = max(1, int(round(image.shape[0] * tile_width / image.shape[1])))
            image = cv2.resize(image, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
            header = np.zeros((36, tile_width, 3), dtype=np.uint8)
            cv2.putText(
                header,
                page_path.stem,
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            tiles.append(np.vstack([header, image]))
        if not tiles:
            continue
        columns = min(2, len(tiles))
        rows = math.ceil(len(tiles) / columns)
        cell_w = max(tile.shape[1] for tile in tiles)
        cell_h = max(tile.shape[0] for tile in tiles)
        canvas = np.zeros((rows * cell_h, columns * cell_w, 3), dtype=np.uint8)
        for index, tile in enumerate(tiles):
            row_index, column_index = divmod(index, columns)
            y0 = row_index * cell_h
            x0 = column_index * cell_w
            canvas[y0:y0 + tile.shape[0], x0:x0 + tile.shape[1]] = tile
        suffix = "" if len(chunks) == 1 else f"_{chunk_index:03d}"
        overview_path = staged_dir / f"dense_overview_{session_id}{suffix}.jpg"
        cv2.imwrite(str(overview_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
        overview_paths.append(overview_path)
    return overview_paths


def _packet_cache_valid(
    packet: Mapping[str, Any],
    *,
    request: Mapping[str, Any],
    source_fingerprints: Sequence[Mapping[str, Any]],
    navigation_fingerprints: Sequence[Mapping[str, Any]],
) -> bool:
    if packet.get("purpose") != "agentic coarse-to-fine local video packet":
        return False
    if packet.get("review_version") != REVIEW_VERSION:
        return False
    if packet.get("request") != dict(request):
        return False
    if packet.get("source_fingerprints") != list(source_fingerprints):
        return False
    if packet.get("navigation_fingerprints") != list(navigation_fingerprints):
        return False
    pages = _packet_page_rows(packet)
    if not pages:
        return False
    for page in pages:
        path = Path(str(page.get("path") or ""))
        expected = str(page.get("sha256") or "").lower()
        if not path.is_file() or not expected or _sha256(path) != expected:
            return False
    return True


def _reset_stale_packet_output(
    output_dir: Path,
    existing: Mapping[str, Any] | None,
    *,
    preserve_review: bool = False,
    preserve_focus: bool = False,
) -> None:
    """Remove only files owned by this harness before rebuilding a stale packet."""

    if not output_dir.exists():
        return
    if existing is None:
        owned_names = {"index.json", "review.json", "safe_evidence.json", "overview", "focus", "contrast"}
        collisions = sorted(path.name for path in output_dir.iterdir() if path.name in owned_names)
        if collisions and not preserve_review:
            raise RuntimeError(
                "agent packet output is missing a reusable index but contains harness-owned "
                f"paths {collisions}: {output_dir}"
            )
        if not collisions:
            return
    elif existing.get("purpose") != "agentic coarse-to-fine local video packet":
        raise RuntimeError(
            f"refusing to replace output not owned by the agent video harness: {output_dir}"
        )
    for name in ("overview", "focus", "contrast"):
        if name == "focus" and preserve_focus:
            continue
        path = output_dir / name
        if path.exists():
            if path.is_symlink() or path.resolve().parent != output_dir.resolve():
                raise RuntimeError(f"refusing to remove redirected packet directory: {path}")
            shutil.rmtree(path)
    safe_evidence = output_dir / "safe_evidence.json"
    if safe_evidence.is_file():
        safe_evidence.unlink()
    index_path = output_dir / "index.json"
    if index_path.exists():
        index_path.unlink()


def _focused_window_id(index: int, settings: Mapping[str, Any]) -> str:
    """Stable evidence directory for one explicit review range/cadence."""
    start_ms = int(round(float(settings["start_seconds"]) * 1000))
    end_ms = int(round(float(settings["end_seconds"]) * 1000))
    if settings.get("native_fps"):
        cadence = "native"
    elif isinstance(settings.get("sample_fps"), (int, float)):
        cadence = f"f{int(round(float(settings['sample_fps']) * 1000)):06d}"
    else:
        cadence = "auto"
    camera = str(settings.get("camera") or "both").replace("/", "_").replace("\\", "_")
    return f"W{index:03d}_{start_ms:08d}_{end_ms:08d}_{cadence}_{camera}"


def _samples_path(session: Path) -> Path:
    manifest_path = session / "manifest.json"
    if manifest_path.is_file():
        try:
            name = str(_json(manifest_path).get("samples_file") or "samples.jsonl").strip()
        except (OSError, ValueError, TypeError):
            name = "samples.jsonl"
        if name and Path(name).name == name:
            return session / name
    return session / "samples.jsonl"


def _probe(path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"could not open video: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if fps <= 0 or count <= 0:
        raise RuntimeError(f"invalid video metadata: {path}")
    return {
        "path": str(path.resolve()),
        "fps": round(fps, 6),
        "frame_count": count,
        "duration_seconds": round(count / fps, 6),
        "width": width,
        "height": height,
        "bytes": path.stat().st_size,
    }


def _session_videos(session: Path, camera: str = "both") -> list[tuple[str, Path]]:
    if camera not in {"both", "inside", "outside"}:
        raise ValueError("camera must be inside, outside, or both")
    videos: list[tuple[str, Path]] = []
    aliases = (
        ("A / INSIDE", ("camera_a.mp4", "cam_A.mp4")),
        ("B / OUTSIDE", ("camera_b.mp4", "cam_B.mp4")),
    )
    for label, names in aliases:
        if camera != "both" and camera.upper() not in label:
            continue
        for name in names:
            path = session / name
            if path.is_file():
                videos.append((label, path))
                break
    if not videos and camera == "both":
        for path in sorted(session.glob("*.mp4")):
            videos.append((path.stem, path))
    if not videos:
        raise FileNotFoundError(f"no video files in {session}")
    return videos


def _filter_doorway_windows(sessions: list[dict[str, Any]], *, quality: bool = False) -> None:
    """Resolve two-camera contact from compact metadata, including file edges."""
    ordered = sorted(sessions, key=lambda row: row["session_id"])
    for index, row in enumerate(ordered):
        if row.get("review_windows") is None:
            continue
        activity = row["camera_activity"]
        if any(activity.get(role, {}).get("bottom_contact_intervals") is None for role in ("inside", "outside")):
            continue
        fps = float(row.get("target_fps") or 0)
        kept = []
        needs_neighbor = False
        for window in row["review_windows"]:
            first_frame = round(window["start_seconds"] * fps)
            last_frame = round(window["end_seconds"] * fps) - 1
            padding = math.ceil(PASSAGE_CONTACT_PAIR_SECONDS * fps)
            candidates = [row]
            if row.get("boundary_context_required"):
                if first_frame == 0:
                    candidates.extend(ordered[max(0, index - 1):index])
                if last_frame + 1 == row["paired_samples"]:
                    candidates.extend(ordered[index + 1:index + 2])
            matched = False
            uncertain = False
            for role, other in (("inside", "outside"), ("outside", "inside")):
                for contact in activity[role]["bottom_contact_intervals"]:
                    if (int(contact["last_sample_index"]) < round(window["start_seconds"] * fps)
                            or int(contact["first_sample_index"]) >= round(window["end_seconds"] * fps)):
                        continue
                    for candidate in candidates:
                        intervals = candidate["camera_activity"].get(other, {}).get("bottom_contact_intervals")
                        if intervals == []:
                            continue
                        shift = 0.0
                        if candidate is not row:
                            starts = [item.get("source_started_at") for item in (row, candidate)]
                            if not all(starts) or row.get("wall_clock_adjusted") or candidate.get("wall_clock_adjusted"):
                                uncertain = True
                                continue
                            shift = datetime.fromisoformat(starts[1]).timestamp() - datetime.fromisoformat(starts[0]).timestamp()
                            if (shift > float(contact["end_seconds"]) + PASSAGE_CONTACT_PAIR_SECONDS
                                    or shift + float(candidate.get("duration_seconds") or 0) < float(contact["start_seconds"]) - PASSAGE_CONTACT_PAIR_SECONDS):
                                continue
                        if intervals is None:
                            uncertain = True
                            continue
                        for opposite in intervals:
                            if candidate is row and (int(opposite["last_sample_index"]) < first_frame - padding
                                                     or int(opposite["first_sample_index"]) > last_frame + padding):
                                continue
                            gap = max(float(contact["start_seconds"]), float(opposite["start_seconds"]) + shift) - min(
                                float(contact["end_seconds"]), float(opposite["end_seconds"]) + shift)
                            if gap <= PASSAGE_CONTACT_PAIR_SECONDS:
                                matched = True
                                needs_neighbor |= candidate is not row
                                # A matched contact is not proof of footage between files.
                                # Count each seam once, on the later recording.
                                if quality and shift < 0 and row["timing_integrity"] and candidate["timing_integrity"]:
                                    duration = candidate.get("duration_seconds")
                                    if duration:
                                        row["contact_seam_ms"] = round(max(0, -shift - duration) * 1000, 3)
            if matched or uncertain:
                kept.append(window)
                needs_neighbor |= uncertain
        row["review_windows"] = kept
        row["boundary_context_required"] = needs_neighbor


def _contact_quality(item: Mapping[str, Any]) -> dict[str, Any]:
    """Cheap review triage, not a label or an independent-audit certificate."""
    if item["state"] != "complete":
        return {"status": "unfinished"}
    rows = load_timing_rows(Path(item["path"]), {"timing": {"index_file": item["timing_index_file"]}})
    if item["timing_integrity"] is False or not rows or len(rows) != item["paired_samples"] or any(
        row.get("sample_index") != i or row.get("video_index") != i
        for i, row in enumerate(rows)
    ):
        return {"status": "incomplete_index"}
    cadence = measured_source_cadence(rows)
    rates = measured_camera_rates(cadence)
    if not rates:
        return {"status": "unverified_clock"}
    minimum = min(rates.values())
    gap_ok = audit_source_gap_eligible(cadence)
    status = "low_rate" if minimum < 10.0 else ("ok" if gap_ok else "source_gap")
    return {
        "status": "seam_gap" if item.get("contact_seam_ms", 0) > MAX_AUDIT_SOURCE_GAP_MS else status,
        "basis": cadence["basis"],
        "minimum_fps": minimum,
        "within_file_gap_ok": gap_ok,
        "max_gap_ms": max(
            (camera["max_source_gap_ms"] for camera in cadence["cameras"].values()
             if camera["max_source_gap_ms"] is not None),
            default=None,
        ),
    }


def _review_duration_seconds(manifest: Mapping[str, Any]) -> float | None:
    """Event offsets refer to capture coverage; legacy clips only have writer elapsed."""
    timing = manifest.get("timing")
    coverage = timing.get("coverage_duration_seconds") if isinstance(timing, Mapping) else None
    if isinstance(coverage, (int, float)) and math.isfinite(coverage) and coverage > 0:
        return float(coverage)
    elapsed = manifest.get("duration_seconds")
    return float(elapsed) if isinstance(elapsed, (int, float)) and math.isfinite(elapsed) else None


def catalog(
    root: Path,
    *,
    mode: str = "discovery",
    interesting_only: bool = False,
    limit: int | None = None,
    date: str | None = None,
    quality: bool = False,
    include_events: bool = False,
) -> dict[str, Any]:
    """Fast many-recording inventory with a candidate-blind activity mode."""
    if mode not in {"discovery", "blind"}:
        raise ValueError("mode must be discovery or blind")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    root = root.resolve()
    date_key = None
    if date is not None:
        date_key = date.replace("-", "").strip()
        if len(date_key) != 8 or not date_key.isdigit():
            raise ValueError("date must be YYYY-MM-DD")

    sessions: list[dict[str, Any]] = []
    counters: dict[str, set[int]] = {}
    paths = sorted(path for path in root.iterdir() if path.is_dir())
    if date_key is not None:
        selected = [index for index, path in enumerate(paths) if path.name.startswith(date_key)]
        paths = paths[max(0, selected[0] - 1):selected[-1] + 2] if selected else []
    for session in paths:
        manifest_path = session / "manifest.json"
        samples_path = _samples_path(session)
        summary: Mapping[str, Any] = {}
        manifest: Mapping[str, Any] = {}
        duration = None
        if manifest_path.is_file():
            try:
                manifest = _json(manifest_path)
                summary = manifest.get("review_summary") or {}
                duration = _review_duration_seconds(manifest)
            except (OSError, ValueError, TypeError):
                manifest = {}
                summary = {}

        review_windows = passage_review_windows(
            summary, fps=float(manifest.get("target_fps") or 0),
            duration_seconds=int(manifest.get("paired_samples") or 0) / max(1.0, float(manifest.get("target_fps") or 0)),
        )
        metadata = manifest.get("metadata") if isinstance(manifest.get("metadata"), Mapping) else {}
        manifest_cameras = manifest.get("cameras") if isinstance(manifest.get("cameras"), Mapping) else {}
        summary_cameras = summary.get("cameras") if isinstance(summary.get("cameras"), Mapping) else {}
        camera_activity: dict[str, dict[str, Any]] = {}
        for slot, raw_stats in summary_cameras.items():
            if not isinstance(raw_stats, Mapping):
                continue
            raw_camera = manifest_cameras.get(slot) if isinstance(manifest_cameras.get(slot), Mapping) else {}
            raw_role = str(raw_camera.get("role") or "").lower()
            role = "inside" if "inside" in raw_role else "outside" if "outside" in raw_role else None
            if role is None:
                continue
            samples_with_people = int(raw_stats.get("samples_with_people") or 0)
            camera_activity[role] = {
                "slot": str(slot),
                "has_people": samples_with_people > 0,
                "samples_with_people": samples_with_people,
                "peak_people": int(raw_stats.get("peak_people") or 0),
                "first_person_at_seconds": raw_stats.get("first_person_at_seconds"),
                "last_person_at_seconds": raw_stats.get("last_person_at_seconds"),
                "has_bottom_contact": (
                    None
                    if raw_stats.get("has_bottom_contact") is None
                    else bool(raw_stats.get("has_bottom_contact"))
                ),
                "samples_with_bottom_contact": (
                    None
                    if raw_stats.get("samples_with_bottom_contact") is None
                    else int(raw_stats.get("samples_with_bottom_contact") or 0)
                ),
                "max_bottom_ratio": raw_stats.get("max_bottom_ratio"),
                "first_bottom_contact_at_seconds": raw_stats.get("first_bottom_contact_at_seconds"),
                "last_bottom_contact_at_seconds": raw_stats.get("last_bottom_contact_at_seconds"),
                "bottom_contact_intervals": raw_stats.get("bottom_contact_intervals"),
            }
        camera_activity_available = set(camera_activity) == {"inside", "outside"}
        paired_camera_activity = (
            bool(camera_activity["inside"]["has_people"] and camera_activity["outside"]["has_people"])
            if camera_activity_available
            else None
        )
        bottom_contact_available = (
            camera_activity_available
            and all(camera_activity[role].get("has_bottom_contact") is not None for role in ("inside", "outside"))
        )
        paired_bottom_contact = (
            bool(
                camera_activity["inside"]["has_bottom_contact"]
                and camera_activity["outside"]["has_bottom_contact"]
            )
            if bottom_contact_available
            else None
        )
        timing = manifest.get("timing") if isinstance(manifest.get("timing"), Mapping) else {}
        timing_sample_count = int(timing.get("sample_count") or 0)
        timing_integrity_available = timing_sample_count > 0
        timing_integrity = (
            bool(
                timing.get("quality") == "source_indexed"
                and int(manifest.get("paired_samples") or 0) == timing_sample_count
            )
            if timing_integrity_available
            else None
        )
        timing_anchor = timing.get("anchor") if isinstance(timing.get("anchor"), Mapping) else {}
        ntp_synchronized = timing_anchor.get("ntp_synchronized")
        world_clock_integrity = (
            bool(ntp_synchronized) and not bool(timing.get("wall_clock_adjusted"))
            if timing_integrity_available and ntp_synchronized is not None
            else None
        )
        row: dict[str, Any] = {
            "session_id": session.name,
            "path": str(session),
            "has_manifest": manifest_path.is_file(),
            "has_samples": samples_path.is_file(),
            "has_people": bool(summary.get("has_people")),
            "peak_people": int(summary.get("peak_people") or 0),
            "state": manifest.get("state"),
            "duration_seconds": None if duration is None else float(duration),
            "target_fps": None if manifest.get("target_fps") is None else float(manifest.get("target_fps")),
            "paired_samples": int(manifest.get("paired_samples") or 0),
            "dropped_pairs": int(manifest.get("dropped_pairs") or 0),
            "retention_class": metadata.get("retention_class"),
            "validation_audit": bool(metadata.get("validation_audit")),
            "first_person_at_seconds": summary.get("first_person_at_seconds"),
            "last_person_at_seconds": summary.get("last_person_at_seconds"),
            "camera_activity": camera_activity,
            "camera_activity_available": camera_activity_available,
            "paired_camera_activity": paired_camera_activity,
            "bottom_contact_available": bottom_contact_available,
            "paired_bottom_contact": paired_bottom_contact,
            "review_windows": review_windows,
            "boundary_context_required": bool(summary.get("boundary_context_required")),
            "timing_integrity": timing_integrity,
            "timing_integrity_available": timing_integrity_available,
            "world_clock_integrity": world_clock_integrity,
            "ntp_synchronized_at_start": ntp_synchronized,
            "recording_timezone": timing_anchor.get("timezone"),
            "timing_sample_count": timing_sample_count,
            "timing_index_file": timing.get("index_file") or "timing.jsonl",
            "wall_clock_adjusted": bool(timing.get("wall_clock_adjusted")),
            "max_wall_clock_error_ms": timing.get("max_wall_clock_error_ms"),
            "source_started_at": timing.get("coverage_started_at"),
        }
        if mode == "discovery":
            count_sequence = include_events and quality and (not date_key or session.name.startswith(date_key))
            in_clip_events = _in_clip_passage_events(manifest, counters if count_sequence else None)
            if include_events:
                row["passage_events"] = in_clip_events
            row.update({
                "known_labels": list(summary.get("known_labels") or []),
                "known_count": int(summary.get("known_count") or 0),
                "passage_event_count": sum(event["within_capture"] for event in in_clip_events),
            })
        sessions.append(row)

    _filter_doorway_windows(sessions, quality=quality)
    if date_key is not None:
        sessions = [row for row in sessions if row["session_id"].startswith(date_key)]

    if mode == "blind":
        sessions.sort(key=lambda row: (
            -int(row.get("paired_bottom_contact") is True),
            -int(row.get("paired_camera_activity") is True),
            -int(row.get("paired_camera_activity") is None),
            -int(bool(row["has_people"])),
            -int(row["peak_people"]),
            -float(row.get("duration_seconds") or 0.0),
            str(row["session_id"]),
        ))
    else:
        sessions.sort(key=lambda row: (
            -int(row["passage_event_count"]),
            -int(bool(row["known_count"])),
            -int(bool(row["has_people"])),
            str(row["session_id"]),
        ))

    total_sessions = len(sessions)
    if interesting_only:
        if mode == "blind":
            sessions = [row for row in sessions if row["has_people"]]
        else:
            sessions = [
                row for row in sessions
                if row["passage_event_count"] or row["known_count"] or row["has_people"]
            ]
    if limit is not None:
        sessions = sessions[:limit]

    summary: dict[str, Any] = {
        "total_session_count": total_sessions,
        "returned_session_count": len(sessions),
        "session_count": len(sessions),
        "sessions_with_people": sum(bool(row["has_people"]) for row in sessions),
        "sessions_with_paired_camera_activity": sum(
            row.get("paired_camera_activity") is True for row in sessions
        ),
        "sessions_with_one_sided_camera_activity": sum(
            bool(row.get("has_people")) and row.get("paired_camera_activity") is False
            for row in sessions
        ),
        "sessions_with_paired_bottom_contact": sum(
            row.get("paired_bottom_contact") is True for row in sessions
        ),
        "sessions_with_bottom_contact_unknown": sum(
            row.get("paired_bottom_contact") is None for row in sessions
        ),
        "sessions_with_timing_integrity": sum(row.get("timing_integrity") is True for row in sessions),
        "sessions_with_timing_integrity_failure": sum(row.get("timing_integrity") is False for row in sessions),
        "sessions_with_world_clock_adjustment": sum(row.get("world_clock_integrity") is False for row in sessions),
        "total_duration_seconds": round(
            sum(float(row.get("duration_seconds") or 0.0) for row in sessions), 3
        ),
        "people_session_duration_seconds": round(
            sum(
                float(row.get("duration_seconds") or 0.0)
                for row in sessions
                if row["has_people"]
            ),
            3,
        ),
    }
    if quality:
        paired = [
            row for row in sessions
            if row["paired_bottom_contact"] or (row["boundary_context_required"] and row["review_windows"])
        ]
        for row in paired:
            row["contact_quality"] = _contact_quality(row)
        summary["contact_quality"] = {
            "scope": "Paired or boundary contact. Full-session timing and file seams, not crossing truth.",
            "within_file": sum(row["paired_bottom_contact"] is True for row in paired),
            "status_counts": dict(Counter(row["contact_quality"]["status"] for row in paired)),
            "with_dropped_pairs": sum(row["dropped_pairs"] > 0 for row in paired),
            "needs_neighbor": sum(row["boundary_context_required"] for row in paired),
            "peak_per_camera": max(
                (camera["peak_people"] for row in paired for camera in row["camera_activity"].values()),
                default=None,
            ),
        }
    if mode == "discovery":
        summary["sessions_with_in_clip_passage_events"] = sum(
            bool(row["passage_event_count"]) for row in sessions
        )
        if quality and include_events:
            brackets = [ids for ids in counters.values() if len(ids) >= 2]
            summary["confirmation_sequence"] = {
                "distinct_numbered_confirmations": sum(map(len, counters.values())),
                "runs_with_two_or_more": len(brackets),
                "absent_between_saved_numbers": (
                    sum(max(ids) - min(ids) + 1 - len(ids) for ids in brackets) if brackets else None
                ),
            }

    return {
        "schema_version": 2,
        "purpose": "fast recording catalog from compact metadata",
        "root": str(root),
        "mode": mode,
        "metadata_policy": (
            "manifest_review_summary_opened"
            if mode == "discovery"
            else "person_activity_metadata_only_candidate_passage_output_hidden"
        ),
        "date": date,
        "summary": summary,
        "sessions": sessions,
    }


def _in_clip_passage_events(
    manifest: Mapping[str, Any], counters: dict[str, set[int]] | None = None,
) -> list[dict[str, Any]]:
    """Keep nearby events for navigation, but only count actual source coverage."""
    metadata = manifest.get("metadata")
    passage = metadata.get("passage") if isinstance(metadata, Mapping) else None
    run = None
    if isinstance(passage, Mapping):
        if passage.get("shadow") is True:
            return []
        if str(passage.get("mode") or "").casefold() == "dual_passage":
            run = passage.get("run_id")
            if not isinstance(run, str) or run != metadata.get("engine_run_id"):
                run = None
    summary = manifest.get("review_summary") if isinstance(manifest.get("review_summary"), Mapping) else {}
    duration = _review_duration_seconds(manifest)
    timing = manifest.get("timing")
    intervals = timing.get("coverage_intervals") if isinstance(timing, Mapping) else None
    rows: list[dict[str, Any]] = []
    for raw in summary.get("passage_events") or []:
        if not isinstance(raw, Mapping):
            continue
        event_id = str(raw.get("event_id") or "").strip()
        if not event_id:
            continue
        status = recorded_passage_status(raw.get("status"), passage).casefold()
        # Sequence numbers span a run, including evidence outside this clip.
        if counters is not None and run and status == "confirmed":
            prefix, _, number = event_id.rpartition(":")
            if prefix == run and re.fullmatch(r"[1-9][0-9]{0,15}", number):
                counters.setdefault(run, set()).add(int(number))
        if type(raw.get("at_seconds")) not in (int, float):
            continue
        at_seconds = float(raw["at_seconds"])
        if not math.isfinite(at_seconds) or at_seconds < -2.0:
            continue
        if duration is not None and at_seconds > duration + 2.0:
            continue
        in_span = duration is not None and 0.0 <= at_seconds < duration
        in_gap = in_span and isinstance(intervals, list) and not any(
            isinstance(part, Mapping)
            and isinstance(part.get("start_seconds"), (int, float))
            and isinstance(part.get("end_seconds"), (int, float))
            and part["start_seconds"] <= at_seconds < part["end_seconds"]
            for part in intervals
        )
        rows.append({
            "event_id": event_id,
            "within_capture": in_span and not in_gap,
            "in_capture_gap": in_gap,
            "at_seconds": round(max(0.0, at_seconds), 3),
            "direction": raw.get("direction"),
            "status": status,
            "confidence": raw.get("confidence"),
            "reason": raw.get("reason"),
        })
    return rows


def _navigation_stat_signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _cached_safe_plan(
    session: Path,
    samples_path: Path,
    *,
    media_fps: float | None,
    cache_root: Path,
    max_windows: int = 6,
    max_contrast_windows: int = 2,
) -> tuple[dict[str, Any], bool]:
    """Cache safe navigation analysis; truth still binds exact reviewed video SHA."""
    signature = _navigation_stat_signature(samples_path)
    parameters = {
        "review_version": REVIEW_VERSION,
        "availability_contract": 2,
        "media_fps": media_fps,
        "max_windows": max_windows,
        "max_contrast_windows": max_contrast_windows,
    }
    cache_path = cache_root / f"{session.name}.safe-plan.json"
    if cache_path.is_file():
        try:
            cached = _json(cache_path)
            if (
                cached.get("input_signature") == signature
                and cached.get("parameters") == parameters
                and isinstance(cached.get("plan"), Mapping)
            ):
                return dict(cached["plan"]), True
        except (OSError, ValueError, TypeError):
            pass
    plan = plan_from_safe_samples(
        samples_path,
        max_windows=max_windows,
        max_contrast_windows=max_contrast_windows,
        media_fps=media_fps,
    )
    cache_root.mkdir(parents=True, exist_ok=True)
    _write(cache_path, {
        "schema_version": 1,
        "purpose": "navigation-only safe sidecar cache",
        "session_id": session.name,
        "input_signature": signature,
        "parameters": parameters,
        "plan": plan,
        "warning": "Stat-keyed cache is navigation only. Benchmark truth remains pixel-reviewed and exact-SHA-bound.",
    })
    return plan, False


def _active_review_claims(
    review_root: Path,
    *,
    now_seconds: float | None = None,
    orphan_ttl_seconds: float = 1200.0,
) -> dict[str, dict[str, Any]]:
    """Load non-expired session leases and clean stale claim directories."""
    now = time.time() if now_seconds is None else float(now_seconds)
    claims_root = review_root / ".claims"
    if not claims_root.is_dir():
        return {}
    active: dict[str, dict[str, Any]] = {}
    for claim_dir in claims_root.iterdir():
        if not claim_dir.is_dir():
            continue
        claim_path = claim_dir / "claim.json"
        try:
            claim = _json(claim_path) if claim_path.is_file() else {}
        except (OSError, ValueError, TypeError):
            claim = {}
        expires = claim.get("expires_at_unix")
        if not isinstance(expires, (int, float)):
            try:
                expires = claim_dir.stat().st_mtime + orphan_ttl_seconds
            except OSError:
                continue
        if float(expires) <= now:
            _remove_review_lease_marker(claim)
            shutil.rmtree(claim_dir, ignore_errors=True)
            continue
        session_id = str(claim.get("session_id") or claim_dir.name).strip()
        if session_id:
            active[session_id] = {
                **claim,
                "session_id": session_id,
                "expires_at_unix": float(expires),
            }
    return active


def _claim_review_session(
    review_root: Path,
    *,
    session_id: str,
    owner: str,
    ttl_seconds: float,
    now_seconds: float | None = None,
    session_path: Path | None = None,
) -> dict[str, Any] | None:
    """Atomically lease one recording session; None means another agent won."""
    if not session_id or any(
        char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
        for char in session_id
    ):
        raise ValueError(f"unsafe review claim session id: {session_id!r}")
    owner = str(owner).strip()
    if not owner:
        raise ValueError("review claim owner must not be empty")
    if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
        raise ValueError("review claim TTL must be positive")
    now = time.time() if now_seconds is None else float(now_seconds)
    claims_root = review_root / ".claims"
    claims_root.mkdir(parents=True, exist_ok=True)
    claim_dir = claims_root / session_id
    try:
        claim_dir.mkdir()
    except FileExistsError:
        return None
    claim = {
        "schema_version": 1,
        "session_id": session_id,
        "owner": owner,
        "claimed_at_unix": now,
        "expires_at_unix": now + float(ttl_seconds),
        "purpose": "short-lived agent review lease; review.json remains authoritative",
    }
    if session_path is not None:
        claim["session_path"] = str(session_path.resolve())
    try:
        _write(claim_dir / "claim.json", claim)
        if session_path is not None:
            _write_review_lease_marker(session_path, claim)
    except Exception:
        _remove_review_lease_marker(claim)
        shutil.rmtree(claim_dir, ignore_errors=True)
        raise
    return claim


def _renew_review_claim(
    review_root: Path,
    *,
    session_id: str,
    owner: str,
    ttl_seconds: float,
    now_seconds: float | None = None,
    session_path: Path | None = None,
) -> dict[str, Any] | None:
    """Renew an owned session lease or reacquire it if it expired and is free."""
    now = time.time() if now_seconds is None else float(now_seconds)
    active = _active_review_claims(
        review_root,
        now_seconds=now,
        orphan_ttl_seconds=ttl_seconds,
    ).get(session_id)
    if active is None:
        return _claim_review_session(
            review_root,
            session_id=session_id,
            owner=owner,
            ttl_seconds=ttl_seconds,
            now_seconds=now,
            session_path=session_path,
        )
    if str(active.get("owner") or "") != str(owner):
        return None
    claim = dict(active)
    claim["expires_at_unix"] = now + float(ttl_seconds)
    if session_path is not None:
        claim["session_path"] = str(session_path.resolve())
    _write(review_root / ".claims" / session_id / "claim.json", claim)
    raw_session = str(claim.get("session_path") or "").strip()
    if raw_session:
        _write_review_lease_marker(Path(raw_session), claim)
    return claim


def _release_review_claim(review_path: Path) -> bool:
    """Release the session lease associated with a canonical review path."""
    review_path = review_path.resolve()
    session_id = review_path.parent.name
    review_root = review_path.parent.parent
    claim_dir = review_root / ".claims" / session_id
    if not claim_dir.is_dir():
        return False
    claim_path = claim_dir / "claim.json"
    try:
        claim = _json(claim_path) if claim_path.is_file() else {}
    except (OSError, ValueError, TypeError):
        claim = {}
    _remove_review_lease_marker(claim)
    shutil.rmtree(claim_dir)
    return True


def release_review_claims_by_owner(
    review_root: Path,
    *,
    owner: str,
) -> dict[str, Any]:
    """Release all active leases owned by one agent/batch without deleting review state."""
    owner = str(owner).strip()
    if not owner:
        raise ValueError("claim owner must not be empty")
    review_root = review_root.resolve()
    active = _active_review_claims(review_root)
    released: list[str] = []
    for session_id, claim in active.items():
        if str(claim.get("owner") or "") != owner:
            continue
        claim_dir = review_root / ".claims" / session_id
        if claim_dir.is_dir():
            _remove_review_lease_marker(claim)
            shutil.rmtree(claim_dir)
            released.append(session_id)
    return {
        "owner": owner,
        "released_count": len(released),
        "released_sessions": sorted(released),
        "review_state_deleted": False,
    }


def _review_selection_lock(saved: Mapping[str, Any]) -> str:
    """A blank draft can narrow its provenance but cannot switch review modes."""
    meta = saved.get("review")
    stored = str(meta.get("selection_integrity") or "").strip() if isinstance(meta, Mapping) else ""
    if any(saved.get(k) for k in ("findings", "reviewed_intervals", "deferred_intervals", "retractions")):
        return stored
    return {
        "candidate_blind_review_packet": "candidate_blind_navigation",
        "development_review_candidate_metadata_available": "passage_output_selected_audit",
    }.get(stored, stored)


def day_plan(
    root: Path,
    *,
    date: str | None,
    benchmark_manifest: Path | None = None,
    review_root: Path | None = None,
    deep_metadata: bool = False,
    include_deferred: bool = False,
    selection_integrity: str | None = None,
    event_context_before: float = 3.0,
    event_context_after: float = 4.0,
    event_merge_gap_seconds: float = 2.0,
    max_event_window_seconds: float = 10.0,
    claim_next: bool = False,
    claim_owner: str | None = None,
    claim_ttl_seconds: float = 1200.0,
) -> dict[str, Any]:
    """Build the simplest useful review inventory for one recording day.

    Only an explicit blind queue is independent of model output. Discovery
    includes both recorded events and person activity selected because no
    event is pending. Neither kind is independent benchmark evidence.
    """
    if event_context_before < 0 or event_context_after < 0:
        raise ValueError("event context must be non-negative")
    if event_merge_gap_seconds < 0 or max_event_window_seconds <= 0:
        raise ValueError("event merge gap must be non-negative and max event window positive")
    if selection_integrity not in {
        None,
        "candidate_blind_navigation",
        "passage_output_selected_audit",
    }:
        raise ValueError(f"unsupported selection_integrity filter: {selection_integrity!r}")
    blind_navigation = selection_integrity == "candidate_blind_navigation"
    root = root.resolve()
    catalog_result = catalog(
        root, mode="blind" if blind_navigation else "discovery", date=date, include_events=not blind_navigation,
    )
    certified: set[str] = set()
    if benchmark_manifest is not None and benchmark_manifest.is_file():
        manifest = _json(benchmark_manifest)
        certified = {
            str(row.get("session_id"))
            for row in manifest.get("sessions") or []
            if isinstance(row, Mapping) and row.get("session_id")
        }
    review_root = (review_root or DEFAULT_REVIEW_ROOT).resolve()
    navigation_cache_root = (
        REVIEW_OUTPUT_ROOT if review_root == DEFAULT_REVIEW_ROOT.resolve()
        else review_root.parent
    ) / "review_cache"

    sessions: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    review_selection_integrities: dict[str, set[str]] = {}
    # Do not let a busier adjacent clip consume the real occurrence first.
    covered_ids = {
        event["event_id"] for row in catalog_result["sessions"]
        for event in row.get("passage_events", ()) if event["within_capture"]
    }
    seen_event_ids: set[str] = set()
    metadata_cache_hits = 0
    metadata_cache_misses = 0
    for row in catalog_result["sessions"]:
        session = Path(str(row["path"]))
        events = []
        for event in row.get("passage_events", ()):
            event_id = str(event.get("event_id") or "")
            if event_id and (event_id in seen_event_ids or (
                not event["within_capture"] and event_id in covered_ids
            )):
                continue
            if event_id:
                seen_event_ids.add(event_id)
            events.append(event)
        # Findings and review windows use encoded-video time. Lookback,
        # jitter and gaps can make the capture clock much longer than playback.
        duration = float(row.get("duration_seconds") or 0.0)
        fps = float(row.get("target_fps") or 0.0)
        if (events or row.get("has_people")) and fps > 0 and row["paired_samples"]:
            duration = row["paired_samples"] / fps
            clock = TimingIndex.load(session, {"timing": {"index_file": row["timing_index_file"]}})

            def media_time(source: float) -> float:
                tick = clock.select(requested_at_seconds=source, slot="A", frame_count=row["paired_samples"])
                return min(duration, source) if tick is None else tick.video_index / fps

            for event in events:
                source = event["at_seconds"]
                event["source_seconds"] = source
                event["at_seconds"] = media_time(source)
            for field in ("first_person_at_seconds", "last_person_at_seconds"):
                if row.get(field) is not None:
                    row[field] = media_time(row[field])
        session_id = str(row["session_id"])
        review_files = sorted(review_root.glob(f"{session_id}*/review.json")) if review_root.is_dir() else []
        packet_exists = bool(review_files)
        frozen_review_truth = any((path.parent / "frozen_truth.json").is_file() for path in review_files)
        sweep_complete = False
        reviewed_interval_count = 0
        reviewed_finding_count = 0
        reviewed_findings: list[Mapping[str, Any]] = []
        deferred_intervals: list[Mapping[str, Any]] = []
        resolved_deferred_intervals: list[Mapping[str, Any]] = []
        for review_file in review_files:
            try:
                saved_review = _json(review_file)
            except (OSError, ValueError, TypeError):
                continue
            reviewed_interval_count += len(saved_review.get("reviewed_intervals") or [])
            sweep = saved_review.get("sweep")
            if isinstance(sweep, Mapping) and sweep.get("status") == "complete":
                sweep_complete = True
            existing_selection = _review_selection_lock(saved_review)
            if existing_selection:
                review_selection_integrities.setdefault(session_id, set()).add(existing_selection)
            for interval in saved_review.get("deferred_intervals") or []:
                if not isinstance(interval, Mapping):
                    continue
                if interval.get("status") == "deferred":
                    deferred_intervals.append(interval)
                elif interval.get("status") == "resolved":
                    resolved_deferred_intervals.append(interval)
            for finding in saved_review.get("findings") or []:
                if not isinstance(finding, Mapping) or finding.get("status") != "reviewed":
                    continue
                reviewed_finding_count += 1
                reviewed_findings.append(finding)

        if session_id in certified or frozen_review_truth:
            review_status = "certified"
        elif sweep_complete:
            review_status = "complete"
        elif packet_exists:
            review_status = "review_started"
        else:
            review_status = "unreviewed"

        def passage_event_already_reviewed(event: Mapping[str, Any]) -> bool:
            at = float(event.get("at_seconds") or 0.0)
            event_direction = str(event.get("direction") or "").strip().lower()
            for finding in reviewed_findings:
                if not isinstance(finding.get("start_seconds"), (int, float)):
                    continue
                if not isinstance(finding.get("end_seconds"), (int, float)):
                    continue
                finding_truth = str(finding.get("truth") or "").strip().lower()
                finding_direction = str(finding.get("direction") or "").strip().lower()
                if finding_truth == "crossing":
                    if event_direction and finding_direction and event_direction != finding_direction:
                        continue
                    margin = 0.75 if event_direction and finding_direction else 0.25
                else:
                    margin = 0.0
                if (
                    float(finding["start_seconds"]) - margin
                    <= at
                    <= float(finding["end_seconds"]) + margin
                ):
                    return True
            return False

        def passage_event_deferred(event: Mapping[str, Any]) -> bool:
            at = float(event.get("at_seconds") or 0.0)
            return any(
                isinstance(row.get("start_seconds"), (int, float))
                and isinstance(row.get("end_seconds"), (int, float))
                and float(row["start_seconds"]) <= at <= float(row["end_seconds"])
                for row in deferred_intervals
            )

        def passage_event_resolved_defer(event: Mapping[str, Any]) -> bool:
            at = float(event.get("at_seconds") or 0.0)
            return any(
                isinstance(row.get("start_seconds"), (int, float))
                and isinstance(row.get("end_seconds"), (int, float))
                and float(row["start_seconds"]) <= at <= float(row["end_seconds"])
                for row in resolved_deferred_intervals
            )

        reviewed_passage_event_count = sum(passage_event_already_reviewed(event) for event in events)
        resolved_deferred_passage_event_count = sum(
            not passage_event_already_reviewed(event) and passage_event_resolved_defer(event)
            for event in events
        )
        deferred_passage_event_count = sum(
            not passage_event_already_reviewed(event)
            and not passage_event_resolved_defer(event)
            and passage_event_deferred(event)
            for event in events
        )
        pending_passage_event_count = max(
            0,
            len(events)
            - reviewed_passage_event_count
            - resolved_deferred_passage_event_count
            - (0 if include_deferred else deferred_passage_event_count),
        )
        session_row = {
            **row,
            "duration_seconds": duration,
            "review_status": review_status,
            "review_file_count": len(review_files),
            "reviewed_interval_count": reviewed_interval_count,
            "reviewed_finding_count": reviewed_finding_count,
            "deferred_interval_count": len(deferred_intervals),
            "resolved_deferred_interval_count": len(resolved_deferred_intervals),
        }
        if not blind_navigation:
            session_row.update({
                "reviewed_passage_event_count": reviewed_passage_event_count,
                "deferred_passage_event_count": deferred_passage_event_count,
                "resolved_deferred_passage_event_count": resolved_deferred_passage_event_count,
                "pending_passage_event_count": pending_passage_event_count,
                "passage_events": events,
            })
        sessions.append(session_row)
        paired_activity_filtered = (
            blind_navigation
            and row.get("paired_camera_activity") is False
            and not row.get("boundary_context_required")
        )
        paired_bottom_filtered = (
            blind_navigation
            and row.get("paired_bottom_contact") is False
            and not row.get("boundary_context_required")
        )
        timing_filtered = (
            blind_navigation
            and row.get("timing_integrity") is False
        )
        if timing_filtered:
            session_row["candidate_blind_skip_reason"] = "recording timing rows do not match the saved paired-media stream"
        elif paired_activity_filtered:
            session_row["candidate_blind_skip_reason"] = "person activity was not observed on both cameras"
        elif paired_bottom_filtered:
            session_row["candidate_blind_skip_reason"] = "bottom-contact person evidence was not observed on both cameras"
        if (selection_integrity == "candidate_blind_navigation"
                and row.get("review_windows") == []
                and not session_row.get("candidate_blind_skip_reason")):
            session_row["candidate_blind_skip_reason"] = f"no two-camera bottom contact within {PASSAGE_CONTACT_PAIR_SECONDS:g} source seconds"
        event_windows: list[dict[str, Any]] = []
        for event in sorted(events, key=lambda item: float(item["at_seconds"])):
            at = float(event["at_seconds"])
            append_to_prior = False
            if event_windows:
                prior_events = event_windows[-1]["events"]
                first_at = float(prior_events[0]["at_seconds"])
                last_at = float(prior_events[-1]["at_seconds"])
                proposed_start = max(0.0, first_at - event_context_before)
                proposed_end = min(duration, at + event_context_after)
                append_to_prior = (
                    at - last_at <= event_merge_gap_seconds
                    and proposed_end - proposed_start <= max_event_window_seconds
                )
            if append_to_prior:
                event_windows[-1]["events"].append(event)
                event_windows[-1]["end_seconds"] = min(duration, at + event_context_after)
                continue
            event_windows.append({
                "start_seconds": max(0.0, at - event_context_before),
                "end_seconds": min(duration, at + event_context_after),
                "events": [event],
            })
        if not blind_navigation:
            session_row["passage_event_window_count"] = len(event_windows)
        if review_status == "certified" or (review_status == "complete" and not include_deferred):
            continue
        if session_row.get("candidate_blind_skip_reason"):
            continue
        for event_window in event_windows:
            pending_events = [
                event for event in event_window["events"]
                if not passage_event_already_reviewed(event)
                and not passage_event_resolved_defer(event)
                and (include_deferred or not passage_event_deferred(event))
            ]
            if not pending_events:
                continue
            candidates.append({
                "kind": "passage_event",
                "priority": 100,
                "session_id": session_id,
                "session": str(session),
                "start_seconds": round(float(event_window["start_seconds"]), 3),
                "end_seconds": round(float(event_window["end_seconds"]), 3),
                "event_count": len(pending_events),
                "events": pending_events,
                "passage_confidence_max": round(max(
                    (float(event.get("confidence")) for event in pending_events if isinstance(event.get("confidence"), (int, float))),
                    default=0.0,
                ), 6),
                "already_reviewed_event_count": len(event_window["events"]) - len(pending_events),
                "review_status": review_status,
            })

        safe_candidate_count = 0
        samples_path = _samples_path(session)
        if (
            deep_metadata
            and row.get("has_people")
            and pending_passage_event_count == 0
            and samples_path.is_file()
        ):
            try:
                media_fps = float(row.get("target_fps") or 0.0) or None
                safe_plan, cache_hit = _cached_safe_plan(
                    session,
                    samples_path,
                    media_fps=media_fps,
                    cache_root=navigation_cache_root,
                )
                metadata_cache_hits += int(cache_hit)
                metadata_cache_misses += int(not cache_hit)
                session_row["safe_metadata_cache_hit"] = cache_hit
                safe_rows = list(safe_plan.get("windows") or []) + list(
                    safe_plan.get("contrast_candidates") or []
                )
                for safe in safe_rows:
                    start = float(safe.get("start_seconds") or 0.0)
                    end = float(safe.get("end_seconds") or start)
                    if end <= start:
                        continue
                    if any(
                        start < float(event_window["end_seconds"])
                        and end > float(event_window["start_seconds"])
                        for event_window in event_windows
                    ):
                        continue
                    proximity = safe.get("proximity") if isinstance(safe.get("proximity"), Mapping) else {}
                    geometry = str(proximity.get("geometry") or "unknown")
                    priority = min(95, max(40, int(safe.get("priority") or 50)))
                    if geometry == "far_field_only":
                        priority = min(priority, 30)
                    candidates.append({
                        "kind": "metadata_activity",
                        "priority": priority,
                        "session_id": session_id,
                        "session": str(session),
                        "start_seconds": round(max(0.0, start), 3),
                        "end_seconds": round(min(duration, end), 3),
                        "reasons": list(safe.get("reasons") or []),
                        "proximity": dict(proximity),
                        "review_status": review_status,
                        "selection_policy": "candidate-blind YOLO/pose/tracker/timing navigation",
                    })
                    safe_candidate_count += 1
                session_row["safe_metadata_candidate_count"] = safe_candidate_count
            except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
                session_row["safe_metadata_error"] = f"{type(exc).__name__}: {exc}"
        elif deep_metadata and pending_passage_event_count > 0 and not blind_navigation:
            session_row["safe_metadata_deferred"] = "pending_passage_event_audit"

        if (
            row.get("has_people")
            and pending_passage_event_count == 0
            and safe_candidate_count == 0
        ):
            start = float(row.get("first_person_at_seconds") or 0.0)
            end = float(row.get("last_person_at_seconds") or duration)
            if end <= start:
                start, end = 0.0, duration
            candidates.append({
                "kind": "person_activity_without_passage",
                "priority": 55,
                "session_id": session_id,
                "session": str(session),
                "start_seconds": round(max(0.0, start), 3),
                "end_seconds": round(min(duration, end), 3),
                "review_status": review_status,
                "needs_deep_metadata": bool(samples_path.is_file()),
            })

    review_status_rank = {"unreviewed": 0, "review_started": 1, "complete": 2, "certified": 3}
    candidates.sort(key=lambda row: (
        -int(row["priority"]),
        review_status_rank.get(str(row.get("review_status") or ""), 1),
        -float(row.get("passage_confidence_max") or 0.0),
        str(row["session_id"]),
        float(row["start_seconds"]),
    ))
    for candidate in candidates:
        # Hiding model output in the viewer cannot undo a model-selected queue.
        candidate["selection_integrity"] = selection_integrity or "passage_output_selected_audit"
    total_actionable_candidate_count = len(candidates)
    total_pending_passage_window_count = sum(
        row["kind"] == "passage_event" for row in candidates
    )
    provenance_compatible_candidates: list[dict[str, Any]] = []
    provenance_conflicts: list[dict[str, Any]] = []
    provenance_conflict_candidate_count = 0
    for candidate in candidates:
        existing_selections = review_selection_integrities.get(str(candidate["session_id"]), set())
        if existing_selections and any(
            existing != candidate["selection_integrity"]
            for existing in existing_selections
        ):
            provenance_conflict_candidate_count += 1
            provenance_conflicts.append({
                **candidate,
                "existing_selection_integrities": sorted(existing_selections),
            })
            continue
        provenance_compatible_candidates.append(candidate)
    candidates = provenance_compatible_candidates
    matching_selection_candidate_count = len(candidates)
    pending_session_ids = {str(row["session_id"]) for row in candidates}
    active_claims = _active_review_claims(
        review_root,
        orphan_ttl_seconds=claim_ttl_seconds,
    )
    day_session_ids = {str(row["session_id"]) for row in sessions}
    excluded_claimed_candidates = 0
    available_candidates: list[dict[str, Any]] = []
    for candidate in candidates:
        claim = active_claims.get(str(candidate["session_id"]))
        if claim is not None and str(claim.get("owner") or "") != str(claim_owner or ""):
            excluded_claimed_candidates += 1
            continue
        available_candidates.append(candidate)
    candidates = available_candidates

    if claim_next:
        owner = str(claim_owner or "").strip()
        if not owner:
            raise ValueError("claim_next requires claim_owner")
        blocked_sessions: set[str] = set()
        filtered_sessions: set[str] = set()
        selected: dict[str, Any] | None = None
        source_paths = sorted(path for path in root.iterdir() if path.is_dir())
        for candidate in candidates:
            session_id = str(candidate["session_id"])
            if session_id in blocked_sessions:
                continue
            if blind_navigation and candidate.get("session"):
                source = Path(str(candidate["session"]))
                source_index = source_paths.index(source)
                refreshed_metadata = False
                for neighbor in source_paths[max(0, source_index - 1):source_index + 2]:
                    manifest_path = neighbor / "manifest.json"
                    if not manifest_path.is_file():
                        continue
                    manifest = _json(manifest_path)
                    if ((manifest.get("review_summary") or {}).get("version", 0) < REVIEW_SUMMARY_VERSION
                            and manifest.get("paired_samples") and _samples_path(neighbor).is_file()):
                        build_recording_review_summary(neighbor)
                        refreshed_metadata = True
                if refreshed_metadata:
                    refreshed_rows = {row["session_id"]: row for row in catalog(root, mode="blind", date=date)["sessions"]}
                    for row in sessions:
                        refreshed = refreshed_rows[row["session_id"]]
                        row["review_windows"] = refreshed["review_windows"]
                        row["boundary_context_required"] = refreshed["boundary_context_required"]
                session_row = next(row for row in sessions if row["session_id"] == session_id)
                if session_row["review_windows"] == []:
                    filtered_sessions.add(session_id)
                    session_row["candidate_blind_skip_reason"] = "no paired doorway transition neighborhoods"
                    continue
            existing = active_claims.get(session_id)
            if existing is not None:
                if str(existing.get("owner") or "") == owner:
                    candidate["claim"] = existing
                    selected = candidate
                    break
                blocked_sessions.add(session_id)
                continue
            claim = _claim_review_session(
                review_root,
                session_id=session_id,
                owner=owner,
                ttl_seconds=claim_ttl_seconds,
                session_path=(
                    Path(str(candidate.get("session")))
                    if candidate.get("session")
                    else (
                        Path(str((candidate.get("suggested_inspect") or {}).get("session")))
                        if isinstance(candidate.get("suggested_inspect"), Mapping)
                        and (candidate.get("suggested_inspect") or {}).get("session")
                        else None
                    )
                ),
            )
            if claim is None:
                blocked_sessions.add(session_id)
                continue
            candidate["claim"] = claim
            active_claims[session_id] = claim
            selected = candidate
            break
        if blocked_sessions or filtered_sessions:
            pending_session_ids.difference_update(filtered_sessions)
            candidates = [
                row for row in candidates
                if str(row["session_id"]) not in blocked_sessions | filtered_sessions
            ]
            excluded_claimed_candidates += sum(
                str(row["session_id"]) in blocked_sessions for row in available_candidates
            )
            matching_selection_candidate_count -= sum(str(row["session_id"]) in filtered_sessions for row in available_candidates)
        if selected is not None and (not candidates or candidates[0] is not selected):
            candidates = [selected, *[row for row in candidates if row is not selected]]
    for candidate in candidates:
        passage_selected = candidate["kind"] == "passage_event"
        if passage_selected:
            candidate["suggested_inspect"] = {
                "session": candidate["session"],
                "start_seconds": candidate["start_seconds"],
                "end_seconds": candidate["end_seconds"],
                "mode": "discovery",
                "view": "timeline",
            }
        elif candidate["kind"] == "metadata_activity":
            candidate["suggested_inspect"] = {
                "session": candidate["session"],
                "start_seconds": candidate["start_seconds"],
                "end_seconds": candidate["end_seconds"],
                "mode": "blind",
                "view": "timeline",
            }
        else:
            candidate["suggested_inspect"] = {
                "session": candidate["session"],
                "mode": "blind",
                "view": "auto",
            }
    next_candidate = candidates[0] if candidates else None
    neighbor_sessions = []
    if next_candidate is not None:
        retained_ids = sorted(str(row["session_id"]) for row in sessions)
        index = retained_ids.index(str(next_candidate["session_id"]))
        neighbor_sessions = retained_ids[max(0, index - 1):index] + retained_ids[index + 1:index + 2]
    next_source_bytes: int | None = None
    if next_candidate is not None and next_candidate.get("session"):
        try:
            next_source_bytes = sum(
                int(path.stat().st_size)
                for _label, path in _session_videos(Path(str(next_candidate["session"])))
            )
            source = Path(str(next_candidate["session"]))
            if _samples_path(source).is_file():
                next_source_bytes += _samples_path(source).stat().st_size
        except (OSError, ValueError, RuntimeError):
            next_source_bytes = None
    passage_summary = {} if blind_navigation else {
        "passage_event_count": sum(len(row["passage_events"]) for row in sessions),
        "reviewed_passage_event_count": sum(
            int(row.get("reviewed_passage_event_count") or 0) for row in sessions
        ),
        "deferred_passage_event_count": sum(
            int(row.get("deferred_passage_event_count") or 0) for row in sessions
        ),
        "resolved_deferred_passage_event_count": sum(
            int(row.get("resolved_deferred_passage_event_count") or 0) for row in sessions
        ),
        "passage_event_window_count": sum(
            int(row.get("passage_event_window_count") or 0) for row in sessions
        ),
        "pending_passage_event_window_count": total_pending_passage_window_count,
    }
    coverage: dict[str, dict[str, Any]] = {}
    for row in sessions:
        session_id = str(row["session_id"])
        day = f"{session_id[:4]}-{session_id[4:6]}-{session_id[6:8]}"
        counts = coverage.setdefault(day, {
            "retained_sessions": 0, "completed_reviews": 0,
            "filtered_sessions": 0, "pending_sessions": 0, "claimed_sessions": 0,
        })
        counts["retained_sessions"] += 1
        completed = row["review_status"] in {"certified", "complete"}
        counts["completed_reviews"] += int(completed)
        counts["filtered_sessions"] += int(not completed and bool(row.get("candidate_blind_skip_reason")))
        counts["pending_sessions"] += int(session_id in pending_session_ids)
        counts["claimed_sessions"] += int(session_id in active_claims)

    return {
        "schema_version": 1,
        "purpose": "Passage review inventory and candidate queue",
        "coverage": dict(sorted(coverage.items())),
        "date": date,
        "root": str(root),
        "benchmark_manifest": None if benchmark_manifest is None else str(benchmark_manifest.resolve()),
        "review_root": str(review_root),
        "summary": {
            **catalog_result["summary"],
            "quiet_session_count": sum(not bool(row.get("has_people")) for row in sessions),
            **passage_summary,
            "deferred_interval_count": sum(
                int(row.get("deferred_interval_count") or 0) for row in sessions
            ),
            "resolved_deferred_interval_count": sum(
                int(row.get("resolved_deferred_interval_count") or 0) for row in sessions
            ),
            "certified_session_count": sum(row["review_status"] == "certified" for row in sessions),
            "completed_review_session_count": sum(row["review_status"] == "complete" for row in sessions),
            "review_started_session_count": sum(row["review_status"] == "review_started" for row in sessions),
            "unreviewed_person_session_count": sum(
                row["review_status"] == "unreviewed" and bool(row.get("has_people")) for row in sessions
            ),
            "metadata_filtered_unpaired_session_count": sum(
                row.get("candidate_blind_skip_reason") == "person activity was not observed on both cameras"
                for row in sessions
            ),
            "metadata_filtered_missing_bottom_contact_count": sum(
                row.get("candidate_blind_skip_reason") == "bottom-contact person evidence was not observed on both cameras"
                for row in sessions
            ),
            "metadata_filtered_timing_integrity_count": sum(
                row.get("candidate_blind_skip_reason") == "recording timing rows do not match the saved paired-media stream"
                for row in sessions
            ),
            "actionable_candidate_count": (
                matching_selection_candidate_count if blind_navigation else total_actionable_candidate_count
            ),
            "provenance_conflict_candidate_count": provenance_conflict_candidate_count,
            "selection_integrity_filter": selection_integrity,
            "matching_selection_candidate_count": matching_selection_candidate_count,
            "available_actionable_candidate_count": len(candidates),
            "available_passage_event_window_count": sum(
                row["kind"] == "passage_event" for row in candidates
            ),
            "metadata_activity_candidate_count": sum(
                row["kind"] == "metadata_activity" for row in candidates
            ),
            "metadata_mode": "deep_sidecar" if deep_metadata else "fast_manifest",
            "metadata_cache_hits": metadata_cache_hits,
            "metadata_cache_misses": metadata_cache_misses,
            "active_claimed_session_count": sum(
                session_id in day_session_ids for session_id in active_claims
            ),
            "excluded_claimed_candidate_count": excluded_claimed_candidates,
        },
        "sessions": sessions,
        "candidates": candidates,
        "provenance_conflicts": provenance_conflicts,
        "next_action": (
            {
                "action": "inspect",
                **dict(next_candidate["suggested_inspect"]),
                "candidate_kind": next_candidate["kind"],
                "selection_integrity": next_candidate["selection_integrity"],
                **({"source_bytes": next_source_bytes} if next_source_bytes is not None else {}),
                "timing_integrity": next((row.get("timing_integrity") for row in sessions if row["session_id"] == next_candidate["session_id"]), None),
                "review_windows": next((row.get("review_windows") for row in sessions if row["session_id"] == next_candidate["session_id"]), None),
                "boundary_context_required": next((row.get("boundary_context_required") for row in sessions if row["session_id"] == next_candidate["session_id"]), False),
                "neighbor_sessions": neighbor_sessions,
                **({"claim": next_candidate["claim"]} if next_candidate.get("claim") else {}),
            }
            if next_candidate is not None
            else {"action": "none", "reason": "no pending candidates for this day"}
        ),
        "policy": (
            (
                f"Candidate-blind navigation uses person-stack metadata, never Passage output. Two-camera bounding-box bottom contact within {PASSAGE_CONTACT_PAIR_SECONDS:g} source seconds selects doorway windows. File edges are checked against neighboring metadata before pixels; unmatched edges are filtered. Unknown metadata stays reviewable. Filtering never establishes truth or absence. "
                if blind_navigation
                else "Passage output is used only to find low-hanging review windows. "
            )
            + (
                "Safe person-stack sidecars narrowed active windows without deciding truth. "
                if deep_metadata
                else "The default pass is manifest-only for low latency; use --deep when sidecar ranking is worth the cost. "
            )
            + "Certified sessions are inventory-only to avoid duplicate work. Pixels decide labels."
        ),
    }


def _crowd_stratum(peak_people: int) -> str:
    if peak_people <= 1:
        return "solo"
    if peak_people == 2:
        return "pair"
    if peak_people <= 5:
        return "small_group"
    return "crowd"


def _duration_stratum(duration_seconds: float) -> str:
    if duration_seconds < 60.0:
        return "short"
    if duration_seconds < 180.0:
        return "medium"
    return "long"


def review_queue(
    root: Path,
    *,
    benchmark_manifest: Path | None = None,
    min_fps: float = 10.0,
    per_day: int = 4,
    limit: int = 40,
) -> dict[str, Any]:
    """Build a deterministic candidate-blind coverage queue for human/agent review."""
    if min_fps <= 0 or per_day <= 0 or limit <= 0:
        raise ValueError("min_fps, per_day and limit must be positive")
    catalog_result = catalog(root, mode="blind", interesting_only=True)
    excluded: set[str] = set()
    if benchmark_manifest is not None:
        manifest = _json(benchmark_manifest)
        for row in manifest.get("sessions") or []:
            if isinstance(row, Mapping) and row.get("session_id"):
                excluded.add(str(row["session_id"]))

    eligible: list[dict[str, Any]] = []
    for row in catalog_result["sessions"]:
        fps = float(row.get("target_fps") or 0.0)
        if fps < min_fps or row["session_id"] in excluded:
            continue
        if row.get("state") != "complete":
            continue
        paired = int(row.get("paired_samples") or 0)
        dropped = int(row.get("dropped_pairs") or 0)
        drop_ratio = dropped / max(1, paired + dropped)
        if paired <= 0 or drop_ratio > 0.02:
            continue
        duration = float(row.get("duration_seconds") or 0.0)
        peak = int(row.get("peak_people") or 0)
        eligible.append({
            **row,
            "drop_ratio": round(drop_ratio, 6),
            "day": str(row["session_id"])[:8],
            "crowd_stratum": _crowd_stratum(peak),
            "duration_stratum": _duration_stratum(duration),
        })

    eligible_crowd_counts = {
        key: sum(row["crowd_stratum"] == key for row in eligible)
        for key in ("solo", "pair", "small_group", "crowd")
    }
    eligible_duration_counts = {
        key: sum(row["duration_stratum"] == key for row in eligible)
        for key in ("short", "medium", "long")
    }
    day_counts: dict[str, int] = {}
    crowd_counts: dict[str, int] = {}
    duration_counts: dict[str, int] = {}
    remaining = list(eligible)
    queue: list[dict[str, Any]] = []
    while remaining and len(queue) < limit:
        candidates = [
            row for row in remaining
            if day_counts.get(str(row["day"]), 0) < per_day
        ]
        if not candidates:
            break
        chosen = min(
            candidates,
            key=lambda row: (
                day_counts.get(str(row["day"]), 0),
                crowd_counts.get(str(row["crowd_stratum"]), 0),
                duration_counts.get(str(row["duration_stratum"]), 0),
                eligible_crowd_counts[str(row["crowd_stratum"])],
                eligible_duration_counts[str(row["duration_stratum"])],
                float(row.get("drop_ratio") or 0.0),
                -int(row.get("peak_people") or 0),
                -float(row.get("duration_seconds") or 0.0),
                str(row["session_id"]),
            ),
        )
        queue.append({
            **chosen,
            "selection_reason": (
                f"candidate-blind coverage: day={chosen['day']}, "
                f"crowd={chosen['crowd_stratum']}, duration={chosen['duration_stratum']}, "
                f"fps={chosen.get('target_fps')}"
            ),
        })
        day = str(chosen["day"])
        crowd = str(chosen["crowd_stratum"])
        duration = str(chosen["duration_stratum"])
        day_counts[day] = day_counts.get(day, 0) + 1
        crowd_counts[crowd] = crowd_counts.get(crowd, 0) + 1
        duration_counts[duration] = duration_counts.get(duration, 0) + 1
        remaining.remove(chosen)

    return {
        "schema_version": 1,
        "purpose": "candidate-blind Passage review coverage queue",
        "metadata_policy": "person_activity_recorder_metadata_only; completed paired recordings; Passage outputs hidden",
        "root": str(root.resolve()),
        "benchmark_manifest": None if benchmark_manifest is None else str(benchmark_manifest.resolve()),
        "parameters": {"min_fps": min_fps, "per_day": per_day, "limit": limit},
        "summary": {
            "eligible_session_count": len(eligible),
            "excluded_benchmark_session_count": len(excluded),
            "selected_session_count": len(queue),
            "selected_day_count": len({row["day"] for row in queue}),
            "crowd_strata": {
                key: sum(row["crowd_stratum"] == key for row in queue) for key in ("solo", "pair", "small_group", "crowd")
            },
            "duration_strata": {
                key: sum(row["duration_stratum"] == key for row in queue) for key in ("short", "medium", "long")
            },
        },
        "sessions": queue,
    }


def triage_review_queue(
    queue_path: Path,
    *,
    max_sessions: int | None = None,
    max_windows: int = 8,
) -> dict[str, Any]:
    """Rank an existing blind coverage queue with safe person-stack evidence.

    The queue determines population coverage first. This second pass only decides
    review order. It never reads Passage or identity/recognition outputs and never
    assigns crossing truth.
    """
    if max_sessions is not None and max_sessions <= 0:
        raise ValueError("max_sessions must be positive")
    if max_windows <= 0:
        raise ValueError("max_windows must be positive")
    queue = _json(queue_path)
    sessions = queue.get("sessions") or []
    if not isinstance(sessions, list):
        raise ValueError("queue sessions must be a list")
    if max_sessions is not None:
        sessions = sessions[:max_sessions]

    rows: list[dict[str, Any]] = []
    for queue_index, raw in enumerate(sessions, 1):
        if not isinstance(raw, Mapping):
            continue
        session_id = str(raw.get("session_id") or "")
        session_raw = str(raw.get("path") or "")
        if not session_id or not session_raw:
            continue
        session = Path(session_raw).expanduser().resolve()
        samples = _samples_path(session)
        if not samples.is_file():
            rows.append({
                "queue_index": queue_index,
                "session_id": session_id,
                "path": str(session),
                "day": raw.get("day"),
                "crowd_stratum": raw.get("crowd_stratum"),
                "duration_stratum": raw.get("duration_stratum"),
                "target_fps": raw.get("target_fps"),
                "peak_people": raw.get("peak_people"),
                "duration_seconds": raw.get("duration_seconds"),
                "status": "sidecar_unavailable",
                "video_reviewable": bool((session / "camera_a.mp4").is_file() and (session / "camera_b.mp4").is_file()),
                "transfer_hint_count": 0,
                "transfer_window_count": 0,
                "both_active_seconds_approx": None,
                "one_sided_active_seconds_approx": None,
                "candidate_windows": [],
                "truth": None,
                "evidence_warning": "Safe sidecar unavailable; retain coverage metadata and use synchronized pixels directly.",
            })
            continue
        fps_value = raw.get("target_fps")
        media_fps = float(fps_value) if isinstance(fps_value, (int, float)) and float(fps_value) > 0 else None
        plan = plan_from_safe_samples(
            samples,
            max_windows=max_windows,
            max_contrast_windows=0,
            media_fps=media_fps,
        )
        transfer_hints = [
            hint
            for window in plan.get("windows") or []
            for hint in window.get("cue_hints") or []
            if str(hint.get("reason") or "").startswith("safe_transfer_like:")
        ]
        transfer_windows = [
            window for window in plan.get("windows") or []
            if any(str(reason).startswith("safe_transfer_like:") for reason in window.get("reasons") or [])
        ]
        timeline = plan.get("timeline") or []
        both_active_bins = [
            bucket for bucket in timeline
            if int(bucket.get("A_max_review_tracks") or 0) > 0
            and int(bucket.get("B_max_review_tracks") or 0) > 0
        ]
        one_sided_active_bins = [
            bucket for bucket in timeline
            if (int(bucket.get("A_max_review_tracks") or 0) > 0)
            != (int(bucket.get("B_max_review_tracks") or 0) > 0)
        ]
        rows.append({
            "queue_index": queue_index,
            "session_id": session_id,
            "path": str(session),
            "day": raw.get("day"),
            "crowd_stratum": raw.get("crowd_stratum"),
            "duration_stratum": raw.get("duration_stratum"),
            "target_fps": raw.get("target_fps"),
            "peak_people": raw.get("peak_people"),
            "duration_seconds": raw.get("duration_seconds"),
            "status": "ready",
            "transfer_hint_count": len(transfer_hints),
            "transfer_window_count": len(transfer_windows),
            "both_active_seconds_approx": len(both_active_bins),
            "one_sided_active_seconds_approx": len(one_sided_active_bins),
            "candidate_windows": [
                {
                    "start_seconds": window.get("start_seconds"),
                    "end_seconds": window.get("end_seconds"),
                    "reasons": list(window.get("reasons") or []),
                    "cue_hints": [
                        hint for hint in (window.get("cue_hints") or [])
                        if str(hint.get("reason") or "").startswith("safe_transfer_like:")
                    ][:8],
                }
                for window in transfer_windows[:4]
            ],
            "truth": None,
            "evidence_warning": "Review-order signal only. Synchronized pixels decide crossing truth.",
        })

    ready = [row for row in rows if row.get("status") == "ready"]
    ready.sort(key=lambda row: (
        -int(row.get("transfer_window_count") or 0),
        -int(row.get("transfer_hint_count") or 0),
        -int(row.get("both_active_seconds_approx") or 0),
        int(row.get("queue_index") or 0),
    ))
    unavailable = [row for row in rows if row.get("status") != "ready"]
    ranked = ready + unavailable
    return {
        "schema_version": 2,
        "purpose": "candidate-blind review-order triage for a coverage-balanced queue",
        "metadata_policy": "YOLO_pose_TrackTrack_timing_only; Passage_and_identity_outputs_not_read",
        "queue": str(queue_path.resolve()),
        "summary": {
            "session_count": len(rows),
            "ready_session_count": len(ready),
            "sidecar_unavailable_session_count": sum(row.get("status") == "sidecar_unavailable" for row in rows),
            "video_reviewable_session_count": sum(row.get("status") == "ready" or bool(row.get("video_reviewable")) for row in rows),
            "sessions_with_transfer_like_cues": sum(bool(row.get("transfer_window_count")) for row in ready),
            "sessions_with_both_camera_activity": sum(bool(row.get("both_active_seconds_approx")) for row in ready),
        },
        "sessions": ranked,
    }


@dataclass(frozen=True)
class Cue:
    time_seconds: float
    reason: str
    priority: int
    detail: str = ""


def _accepted_labels(tracks: Sequence[Mapping[str, Any]]) -> set[str]:
    labels: set[str] = set()
    for track in tracks:
        for key in ("decision_label", "passage_identity", "appearance_identity"):
            value = track.get(key)
            if isinstance(value, str) and value.strip():
                labels.add(value.strip())
    return labels


def _track_ids(tracks: Sequence[Mapping[str, Any]]) -> set[int]:
    return {int(track["track_id"]) for track in tracks if isinstance(track.get("track_id"), int)}


def _pose_ids(tracks: Sequence[Mapping[str, Any]]) -> set[int]:
    return {int(track["track_id"]) for track in tracks if isinstance(track.get("track_id"), int) and track.get("pose_keypoints")}


def _timed_samples(
    lines: Iterable[str], *, blind: bool, media_fps: float | None,
) -> Iterator[tuple[dict[str, Any], float, float, float, bool]]:
    """Select frames in video time; measure proximity on the paired capture clock."""
    decode = loads_person_sample if blind else json.loads
    origin_ns = None
    use_capture = False
    previous_ns = None
    for index, line in enumerate(line for line in lines if line.strip()):
        row = decode(line)
        if not isinstance(row, dict):
            raise ValueError("recording sample must be an object")
        ns = sample_capture_ns(row, legacy_fallback=False)
        if origin_ns is None:
            use_capture = ns is not None
        if not use_capture:
            ns = row.get("recorded_at_monotonic_ns")
        if not isinstance(ns, (int, float)) or not math.isfinite(ns):
            previous_ns = None
            continue
        # Never bridge a missing, stale or discontinuous capture with a
        # writer timestamp. Old recorder-only rows have no source cadence.
        cut = use_capture and origin_ns is not None and (
            previous_ns is None or not 0 < ns - previous_ns <= MAX_AUDIT_SOURCE_GAP_MS * 1e6
        )
        previous_ns = ns
        if origin_ns is None:
            origin_ns = ns
        elapsed = max(0.0, (ns - origin_ns) / 1e9)
        playback = float(row.get("sample_index", index)) / media_fps if media_fps else elapsed
        yield row, playback, elapsed, origin_ns / 1e6, cut


def plan_from_samples(
    samples_path: Path,
    *,
    signals: Sequence[str] = DEFAULT_SIGNALS,
    context_seconds: float = 2.0,
    merge_gap_seconds: float = 2.0,
    max_window_seconds: float = 12.0,
    max_windows: int = 8,
    media_fps: float | None = None,
) -> dict[str, Any]:
    """Stream samples once and return high-value temporal windows.

    This is for development/discovery metadata. Do not use it on a blind holdout
    whose candidate/model output is required to remain unopened.
    """
    allowed = {"pose", "event", "id", "track"}
    wanted = set(signals)
    unknown = wanted - allowed
    if unknown:
        raise ValueError(f"unknown signals: {sorted(unknown)}")
    if min(context_seconds, merge_gap_seconds, max_window_seconds) <= 0 or max_windows <= 0:
        raise ValueError("invalid temporal planning parameters")

    cues: list[Cue] = []
    previous_tracks = {"A": set(), "B": set()}
    previous_pose = {"A": set(), "B": set()}
    lifecycle_suspended = {"A": False, "B": False}
    previous_labels: set[str] = set()
    seen_event_revision: dict[str, int] = {}
    sample_count = 0
    last_time = 0.0
    source_times: list[float] = []
    media_times: list[float] = []

    with open_jsonl_text(samples_path) as handle:
        for row, t, source_t, first_ms, cut in _timed_samples(handle, blind=False, media_fps=media_fps):
            if cut:
                lifecycle_suspended = {"A": True, "B": True}
            if media_fps and "event" in wanted:
                if source_times and source_t <= source_times[-1]:
                    source_times.clear()
                    media_times.clear()
                source_times.append(source_t)
                media_times.append(t)
            last_time = t
            sample_count += 1
            tracks_root = row.get("tracks") or {}
            all_tracks: list[Mapping[str, Any]] = []
            for side in ("A", "B"):
                if camera_evidence_unavailable(row, side):
                    previous_tracks[side] = set()
                    previous_pose[side] = set()
                    lifecycle_suspended[side] = True
                    continue
                side_tracks = ((tracks_root.get(side) or {}).get("tracks") or []) if isinstance(tracks_root, Mapping) else []
                side_tracks = [track for track in side_tracks if isinstance(track, Mapping)]
                all_tracks.extend(side_tracks)
                ids = _track_ids(side_tracks)
                pose = _pose_ids(side_tracks)
                recovering = lifecycle_suspended[side]
                lifecycle_suspended[side] = False
                if not recovering and "pose" in wanted and pose != previous_pose[side]:
                    added, removed = pose - previous_pose[side], previous_pose[side] - pose
                    if added:
                        cues.append(Cue(t, f"pose:{side}:appeared", 90 if side == "A" else 75, f"tracks={sorted(added)}"))
                    if removed:
                        cues.append(Cue(t, f"pose:{side}:ended", 82 if side == "A" else 68, f"tracks={sorted(removed)}"))
                if not recovering and "track" in wanted and ids != previous_tracks[side]:
                    added, removed = ids - previous_tracks[side], previous_tracks[side] - ids
                    if added or removed:
                        cues.append(Cue(t, f"track:{side}:change", 25, f"+{sorted(added)} -{sorted(removed)}"))
                previous_tracks[side] = ids
                previous_pose[side] = pose

            if "id" in wanted:
                labels = _accepted_labels(all_tracks)
                for label in sorted(labels - previous_labels):
                    cues.append(Cue(t, "identity:resolved", 60, label))
                previous_labels = labels

            if "event" in wanted:
                passage = tracks_root.get("passage") if isinstance(tracks_root, Mapping) else None
                if isinstance(passage, Mapping):
                    for event in passage.get("events") or (passage.get("last_event"),):
                        if not isinstance(event, Mapping):
                            continue
                        event_id = str(event.get("event_id") or "")
                        revision = int(event.get("revision") or 0)
                        timestamp_ms = event.get("timestamp_ms")
                        if not event_id or not isinstance(timestamp_ms, (int, float)):
                            continue
                        if revision <= seen_event_revision.get(event_id, -1):
                            continue
                        seen_event_revision[event_id] = revision
                        event_t = (float(timestamp_ms) - first_ms) / 1000.0
                        if -2.0 <= event_t <= source_t + 2.0:
                            if media_fps:
                                event_t = float(np.interp(event_t, source_times, media_times))
                            status = str(event.get("status") or "unknown")
                            direction = str(event.get("direction") or "unknown")
                            cues.append(Cue(max(0.0, event_t), f"passage:{status}", 100, f"{direction} {event_id}"))

    if not sample_count:
        raise RuntimeError(f"samples file is empty: {samples_path}")

    chosen = cues
    chosen.sort(key=lambda cue: cue.time_seconds)
    groups: list[list[Cue]] = []
    for cue in chosen:
        if (not groups or cue.time_seconds - groups[-1][-1].time_seconds > merge_gap_seconds
                or cue.time_seconds - groups[-1][0].time_seconds > max_window_seconds - 2 * context_seconds):
            groups.append([cue])
        else:
            groups[-1].append(cue)

    windows: list[dict[str, Any]] = []
    for group in groups:
        start = max(0.0, min(cue.time_seconds for cue in group) - context_seconds)
        end = min(last_time, max(cue.time_seconds for cue in group) + context_seconds)
        if end - start > max_window_seconds:
            center = max(group, key=lambda cue: cue.priority).time_seconds
            half = max_window_seconds / 2.0
            start, end = max(0.0, center - half), min(last_time, center + half)
        windows.append({
            "start_seconds": round(start, 3),
            "end_seconds": round(end, 3),
            "center_seconds": round((start + end) / 2.0, 3),
            "priority": max(cue.priority for cue in group),
            "reasons": sorted({cue.reason for cue in group}),
            "details": [cue.detail for cue in group if cue.detail][:8],
            "cue_count": len(group),
        })
    windows.sort(key=lambda row: (-int(row["priority"]), float(row["start_seconds"])))
    windows = windows[:max_windows]
    windows.sort(key=lambda row: float(row["start_seconds"]))
    return {
        "schema_version": 1,
        "purpose": "metadata-first temporal investigation plan",
        "metadata_policy": "development_only_model_metadata_opened",
        "samples": str(samples_path.resolve()),
        "signals": list(signals),
        "summary": {"sample_count": sample_count, "cue_count": len(cues), "window_count": len(windows), "duration_seconds": round(last_time, 3)},
        "windows": windows,
    }



def _safe_session_facts(session: Path) -> dict[str, Any]:
    """Compact recorder facts that are safe for candidate-blind review."""
    manifest_path = session / "manifest.json"
    if not manifest_path.is_file():
        return {"session_id": session.name, "manifest": None}
    manifest = _json(manifest_path)
    timing = manifest.get("timing") if isinstance(manifest.get("timing"), Mapping) else {}
    gaps = timing.get("coverage_gaps") if isinstance(timing.get("coverage_gaps"), list) else []
    gap_durations = [
        float(row.get("duration_seconds") or 0.0)
        for row in gaps
        if isinstance(row, Mapping)
    ]
    cameras = manifest.get("cameras") if isinstance(manifest.get("cameras"), Mapping) else {}
    safe_cameras = {
        str(slot): {
            "role": value.get("role"),
            "source_width": value.get("source_width"),
            "source_height": value.get("source_height"),
        }
        for slot, value in cameras.items()
        if isinstance(value, Mapping)
    }
    return {
        "session_id": str(manifest.get("session_id") or session.name),
        "started_at": manifest.get("started_at"),
        "state": manifest.get("state"),
        "duration_seconds": _review_duration_seconds(manifest),
        "target_fps": manifest.get("target_fps"),
        "saved_video_size": manifest.get("saved_video_size"),
        "paired_samples": manifest.get("paired_samples"),
        "dropped_pairs": manifest.get("dropped_pairs"),
        "cameras": safe_cameras,
        "timing": {
            "quality": timing.get("quality"),
            "coverage_duration_seconds": timing.get("coverage_duration_seconds"),
            "coverage_gap_count": len(gaps),
            "coverage_gap_total_seconds": round(sum(gap_durations), 6),
            "coverage_gap_max_seconds": round(max(gap_durations, default=0.0), 6),
        },
        "policy": "Passage and identity/recognition fields intentionally omitted",
    }


def _safe_side_tracks(row: Mapping[str, Any], side: str) -> list[Mapping[str, Any]]:
    tracks_root = row.get("tracks")
    if not isinstance(tracks_root, Mapping):
        return []
    side_root = tracks_root.get(side)
    if not isinstance(side_root, Mapping):
        return []
    tracks = side_root.get("tracks")
    if not isinstance(tracks, list):
        return []
    return [track for track in tracks if isinstance(track, Mapping)]


_SAFE_DETECTOR_SIGNAL_FIELDS = (
    "usable",
    "luma",
    "luma_percentile",
    "reject_below",
    "resume_above",
    "consecutive_frames",
)


def _safe_detector_signal(row: Mapping[str, Any], side: str) -> dict[str, Any] | None:
    """Return only candidate-independent detector-availability diagnostics."""

    camera = row.get(side)
    if not isinstance(camera, Mapping):
        return None
    signal = camera.get("detector_signal")
    if not isinstance(signal, Mapping):
        return None
    return {key: signal[key] for key in _SAFE_DETECTOR_SIGNAL_FIELDS if key in signal}


def _safe_person_like_track(track: Mapping[str, Any], frame_size: Any) -> bool:
    """Conservative navigation filter for plausible person tracks.

    Raw tracks stay in diagnostics. This only decides whether lifecycle churn is
    strong enough to spend scarce blind-review images.
    """
    bbox = track.get("bbox")
    confidence = track.get("confidence")
    if not isinstance(bbox, list) or len(bbox) < 4 or not isinstance(confidence, (int, float)):
        return False
    height = float(frame_size[1]) if isinstance(frame_size, list) and len(frame_size) >= 2 else 1.0
    box_w = max(0.0, float(bbox[2]) - float(bbox[0]))
    box_h = max(0.0, float(bbox[3]) - float(bbox[1]))
    if box_h < max(12.0, 0.04 * height) or box_w <= 0.0 or float(confidence) < 0.2:
        return False
    if box_w / box_h > 1.10:
        return False
    keypoints = track.get("pose_keypoints")
    good_pose = 0
    if isinstance(keypoints, list):
        good_pose = sum(
            isinstance(point, list)
            and len(point) >= 3
            and isinstance(point[2], (int, float))
            and float(point[2]) >= 0.2
            for point in keypoints
        )
    return good_pose >= 3 or float(confidence) >= 0.55


def _bbox_bottom_fraction(track: Mapping[str, Any], frame_size: Any) -> float:
    """How close a box reaches to the bottom edge of the camera frame."""
    bbox = track.get("bbox")
    if not isinstance(bbox, list) or len(bbox) < 4:
        return 0.0
    height = float(frame_size[1]) if isinstance(frame_size, list) and len(frame_size) >= 2 else 0.0
    if height <= 0.0:
        return 0.0
    return max(0.0, min(1.5, float(bbox[3]) / height))


def _diverse_review_windows(
    windows: Sequence[Mapping[str, Any]], *, duration_seconds: float, max_windows: int
) -> list[dict[str, Any]]:
    """Keep high-value windows while spreading attention over long recordings."""
    rows = [dict(row) for row in windows]
    if len(rows) <= max_windows:
        return sorted(rows, key=lambda row: float(row["start_seconds"]))
    duration_seconds = max(duration_seconds, 1e-6)
    chosen: list[dict[str, Any]] = []
    chosen_ids: set[int] = set()
    for bucket_index in range(max_windows):
        start = duration_seconds * bucket_index / max_windows
        end = duration_seconds * (bucket_index + 1) / max_windows
        candidates = [
            (index, row)
            for index, row in enumerate(rows)
            if start <= float(row["center_seconds"]) < end
        ]
        if not candidates:
            continue
        index, row = max(
            candidates,
            key=lambda item: (
                int(item[1]["priority"]),
                int(item[1].get("cue_count") or 0),
                -abs(float(item[1]["center_seconds"]) - (start + end) / 2.0),
            ),
        )
        chosen.append(row)
        chosen_ids.add(index)
    if len(chosen) < max_windows:
        remaining = [
            (index, row) for index, row in enumerate(rows) if index not in chosen_ids
        ]
        remaining.sort(
            key=lambda item: (
                -int(item[1]["priority"]),
                -int(item[1].get("cue_count") or 0),
                float(item[1]["start_seconds"]),
            )
        )
        chosen.extend(row for _, row in remaining[: max_windows - len(chosen)])
    return sorted(chosen[:max_windows], key=lambda row: float(row["start_seconds"]))


def _contrast_review_candidates(
    timeline_rows: Sequence[Mapping[str, Any]],
    *,
    transfer_times: Sequence[float],
    duration_seconds: float,
    max_windows: int,
    guard_seconds: float = 2.5,
    max_window_seconds: float = 8.0,
) -> list[dict[str, Any]]:
    """Rank person-active spans away from transfer-like cues for negative review.

    These are review candidates only. Absence of a sidecar transfer cue is never
    treated as no-crossing truth.
    """
    if max_windows <= 0:
        return []
    eligible: list[dict[str, Any]] = []
    for row in timeline_rows:
        start = float(row.get("start_seconds") or 0.0)
        end = float(row.get("end_seconds") or start)
        center = (start + end) / 2.0
        a = int(row.get("A_max_review_tracks") or 0)
        b = int(row.get("B_max_review_tracks") or 0)
        density = a + b
        if density <= 0:
            continue
        if any(start - guard_seconds <= float(t) <= end + guard_seconds for t in transfer_times):
            continue
        unavailable = sum(
            int(
                row.get(f"{side}_evidence_unavailable_samples")
                if f"{side}_evidence_unavailable_samples" in row
                else row.get(f"{side}_signal_unusable_samples")
                or 0
            )
            for side in ("A", "B")
        )
        if unavailable or row.get("source_discontinuities"):
            continue
        churn = sum(
            int(row.get(key) or 0)
            for key in ("A_births", "B_births", "A_losses", "B_losses")
        )
        ambiguous = int(row.get("A_max_ambiguous_tracks") or 0) + int(
            row.get("B_max_ambiguous_tracks") or 0
        )
        motion = max(float(row.get("A_max_motion") or 0.0), float(row.get("B_max_motion") or 0.0))
        one_sided = bool(a) ^ bool(b)
        a_bottom = float(row.get("A_max_bottom_fraction") or 0.0)
        b_bottom = float(row.get("B_max_bottom_fraction") or 0.0)
        bottom_sides = int(a_bottom >= 0.97) + int(b_bottom >= 0.97)
        doorway_adjustment = {0: -22.0, 1: 10.0, 2: 24.0}[bottom_sides]
        score = (
            45.0
            + min(30.0, density * 5.0)
            + (18.0 if one_sided else 8.0)
            + min(15.0, churn * 2.0)
            + min(10.0, ambiguous * 2.0)
            + min(15.0, motion * 80.0)
            + doorway_adjustment
        )
        eligible.append({
            "start_seconds": start,
            "end_seconds": end,
            "center_seconds": center,
            "score": score,
            "A_tracks": a,
            "B_tracks": b,
            "density": density,
            "churn": churn,
            "ambiguous": ambiguous,
            "motion": motion,
            "one_sided": one_sided,
            "A_bottom_fraction": a_bottom,
            "B_bottom_fraction": b_bottom,
            "bottom_sides": bottom_sides,
        })

    groups: list[list[dict[str, Any]]] = []
    for row in eligible:
        if (
            not groups
            or row["start_seconds"] > groups[-1][-1]["end_seconds"]
            or float(row["end_seconds"]) - float(groups[-1][0]["start_seconds"]) > max_window_seconds
        ):
            groups.append([row])
        else:
            groups[-1].append(row)

    candidates: list[dict[str, Any]] = []
    for group in groups:
        peak = max(group, key=lambda row: float(row["score"]))
        start = float(group[0]["start_seconds"])
        end = float(group[-1]["end_seconds"])
        if end - start > max_window_seconds:
            half = max_window_seconds / 2.0
            center = float(peak["center_seconds"])
            start = max(0.0, center - half)
            end = min(duration_seconds, center + half)
        max_a = max(int(row["A_tracks"]) for row in group)
        max_b = max(int(row["B_tracks"]) for row in group)
        max_bottom_sides = max(int(row["bottom_sides"]) for row in group)
        doorway_reason = {
            0: "background_activity_no_bottom_proximity",
            1: "one_camera_bottom_proximity",
            2: "both_camera_bottom_proximity",
        }[max_bottom_sides]
        candidates.append({
            "start_seconds": round(start, 3),
            "end_seconds": round(end, 3),
            "center_seconds": round(float(peak["center_seconds"]), 3),
            "priority": int(round(float(peak["score"]))),
            "reasons": ["contrast_person_activity_without_transfer_cue", doorway_reason],
            "review_candidate_kind": "contrast_candidate",
            "truth": None,
            "details": [
                f"review_tracks A={max_a} B={max_b}",
                f"peak_density={max(int(row['density']) for row in group)}",
                f"lifecycle_changes={sum(int(row['churn']) for row in group)}",
                f"max_motion={max(float(row['motion']) for row in group):.4f}",
                f"max_bottom_fraction A={max(float(row['A_bottom_fraction']) for row in group):.3f} B={max(float(row['B_bottom_fraction']) for row in group):.3f}",
                f"at_least_{guard_seconds:.1f}s_from_transfer_like_cue",
            ],
            "cue_count": len(group),
            "evidence_warning": "Candidate for visual hard-negative review only; not a no-crossing label.",
        })
    return _diverse_review_windows(
        candidates,
        duration_seconds=duration_seconds,
        max_windows=max_windows,
    )


def plan_from_safe_samples(
    samples_path: Path,
    *,
    context_seconds: float = 2.0,
    merge_gap_seconds: float = 1.5,
    max_window_seconds: float = 10.0,
    max_windows: int = 10,
    max_contrast_windows: int = 3,
    timeline_bin_seconds: float = 1.0,
    media_fps: float | None = None,
) -> dict[str, Any]:
    """Compress YOLO/pose/tracker/timing sidecars without reading Passage/identity.

    This is navigation evidence for blind visual review, never crossing truth.
    """
    if min(context_seconds, merge_gap_seconds, max_window_seconds, timeline_bin_seconds) <= 0:
        raise ValueError("safe planning intervals must be positive")
    if max_windows <= 0 or max_contrast_windows < 0:
        raise ValueError("max_windows must be positive and max_contrast_windows non-negative")

    cues: list[Cue] = []
    timeline: dict[int, dict[str, Any]] = {}
    previous_ids = {"A": set(), "B": set()}
    previous_ambiguous = {"A": 0, "B": 0}
    previous_centers: dict[str, dict[int, tuple[float, float]]] = {"A": {}, "B": {}}
    lifecycle_suspended = {"A": False, "B": False}
    bottom_touch_runs = {"A": 0, "B": 0}
    last_bottom_touch_run_at: dict[str, float | None] = {"A": None, "B": None}
    track_endpoints: dict[str, dict[int, dict[str, Any]]] = {"A": {}, "B": {}}
    recent_changes: list[tuple[float, str, str, int]] = []
    best_transfer: dict[tuple[str, int, str, int], tuple[float, float]] = {}
    last_cue_at: dict[str, float] = {}
    sample_count = 0
    last_time = 0.0
    max_capture_skew_ms = 0.0
    source_clock = "legacy_recorder"

    def add_cue(
        time_seconds: float, reason: str, priority: int, detail: str = "", *, min_gap: float = 0.35
    ) -> None:
        prior = last_cue_at.get(reason)
        if prior is not None and time_seconds - prior < min_gap:
            return
        last_cue_at[reason] = time_seconds
        cues.append(Cue(time_seconds, reason, priority, detail))

    with open_jsonl_text(samples_path) as handle:
        for row, t, source_t, _, cut in _timed_samples(handle, blind=True, media_fps=media_fps):
            if not sample_count and sample_capture_ns(row, legacy_fallback=False) is not None:
                source_clock = "pair_capture"
            sample_count += 1
            last_time = t
            capture_skew = abs(float(row.get("capture_skew_ms") or 0.0))
            max_capture_skew_ms = max(max_capture_skew_ms, capture_skew)
            bin_index = int(math.floor(t / timeline_bin_seconds))
            bucket = timeline.setdefault(bin_index, {
                "start_seconds": round(bin_index * timeline_bin_seconds, 3),
                "end_seconds": round((bin_index + 1) * timeline_bin_seconds, 3),
                "samples": 0,
                "A_max_tracks": 0,
                "B_max_tracks": 0,
                "A_births": 0,
                "B_births": 0,
                "A_losses": 0,
                "B_losses": 0,
                "A_max_pose_tracks": 0,
                "B_max_pose_tracks": 0,
                "A_max_ambiguous_tracks": 0,
                "B_max_ambiguous_tracks": 0,
                "A_max_motion": 0.0,
                "B_max_motion": 0.0,
                "A_max_bottom_fraction": 0.0,
                "B_max_bottom_fraction": 0.0,
                "A_bottom_touch_samples": 0,
                "B_bottom_touch_samples": 0,
                "A_max_bottom_touch_run": 0,
                "B_max_bottom_touch_run": 0,
                "max_capture_skew_ms": 0.0,
                "A_signal_unusable_samples": 0,
                "B_signal_unusable_samples": 0,
                "A_recording_unavailable_samples": 0,
                "B_recording_unavailable_samples": 0,
                "A_evidence_unavailable_samples": 0,
                "B_evidence_unavailable_samples": 0,
                "A_luma_min": None,
                "A_luma_max": None,
                "B_luma_min": None,
                "B_luma_max": None,
            })
            bucket["samples"] += 1
            bucket["max_capture_skew_ms"] = round(max(float(bucket["max_capture_skew_ms"]), capture_skew), 3)

            # A missing capture interval is a break in evidence, not a pair
            # of simultaneous births and losses on the next encoded frame.
            if cut:
                bucket["source_discontinuities"] = bucket.get("source_discontinuities", 0) + 1
                recent_changes.clear()
                for side in ("A", "B"):
                    previous_centers[side].clear()
                    previous_ambiguous[side] = 0
                    bottom_touch_runs[side] = 0
                    last_bottom_touch_run_at[side] = None
                    lifecycle_suspended[side] = True
            sample_changes: list[tuple[str, str, int]] = []
            new_touch = False
            for side in ("A", "B"):
                side_root = row.get(side) if isinstance(row.get(side), Mapping) else {}
                signal = _safe_detector_signal(row, side)
                if isinstance(signal, Mapping):
                    if signal.get("usable") is False:
                        bucket[f"{side}_signal_unusable_samples"] += 1
                    luma = signal.get("luma")
                    if isinstance(luma, (int, float)) and math.isfinite(float(luma)):
                        for suffix, reducer in (("min", min), ("max", max)):
                            key = f"{side}_luma_{suffix}"
                            prior = bucket.get(key)
                            bucket[key] = round(
                                float(luma)
                                if not isinstance(prior, (int, float))
                                else reducer(float(prior), float(luma)),
                                3,
                            )
                if side_root.get("recording_available") is False:
                    bucket[f"{side}_recording_unavailable_samples"] += 1
                evidence_unavailable = camera_evidence_unavailable(row, side)
                if evidence_unavailable:
                    bucket[f"{side}_evidence_unavailable_samples"] += 1
                    # Blackout breaks temporal continuity without fabricating a track-loss lifecycle event.
                    previous_ids[side] = set()
                    previous_ambiguous[side] = 0
                    previous_centers[side] = {}
                    bottom_touch_runs[side] = 0
                    last_bottom_touch_run_at[side] = None
                    recent_changes = [item for item in recent_changes if item[1] != side]
                    lifecycle_suspended[side] = True
                    continue

                side_tracks = _safe_side_tracks(row, side)
                raw_ids = _track_ids(side_tracks)
                frame_root = (row.get("tracks") or {}).get(side) if isinstance(row.get("tracks"), Mapping) else {}
                frame_size = frame_root.get("frame_size") if isinstance(frame_root, Mapping) else None
                review_tracks = [track for track in side_tracks if _safe_person_like_track(track, frame_size)]
                ids = _track_ids(review_tracks)
                for track in review_tracks:
                    track_id = track.get("track_id")
                    bbox = track.get("bbox")
                    if not isinstance(track_id, int) or not isinstance(bbox, list) or len(bbox) < 4:
                        continue
                    endpoint = track_endpoints[side].setdefault(track_id, {
                        "track_id": track_id,
                        "first_seconds": t,
                        "last_seconds": t,
                        "first_bbox": [int(v) for v in bbox[:4]],
                        "last_bbox": [int(v) for v in bbox[:4]],
                        "max_confidence": 0.0,
                        "sample_count": 0,
                        "pose_sample_count": 0,
                    })
                    endpoint["last_seconds"] = t
                    endpoint["last_bbox"] = [int(v) for v in bbox[:4]]
                    endpoint["max_confidence"] = max(
                        float(endpoint["max_confidence"]), float(track.get("confidence") or 0.0)
                    )
                    endpoint["sample_count"] = int(endpoint["sample_count"]) + 1
                    if track.get("pose_keypoints"):
                        endpoint["pose_sample_count"] = int(endpoint["pose_sample_count"]) + 1
                if lifecycle_suspended[side]:
                    added: set[int] = set()
                    removed: set[int] = set()
                    lifecycle_suspended[side] = False
                else:
                    added = ids - previous_ids[side]
                    removed = previous_ids[side] - ids
                bucket[f"{side}_max_tracks"] = max(int(bucket[f"{side}_max_tracks"]), len(raw_ids))
                bucket.setdefault(f"{side}_max_review_tracks", 0)
                bucket[f"{side}_max_review_tracks"] = max(int(bucket[f"{side}_max_review_tracks"]), len(ids))
                max_bottom_fraction = max(
                    (_bbox_bottom_fraction(track, frame_size) for track in review_tracks),
                    default=0.0,
                )
                bucket[f"{side}_max_bottom_fraction"] = round(
                    max(float(bucket[f"{side}_max_bottom_fraction"]), max_bottom_fraction), 4
                )
                touches_bottom = max_bottom_fraction >= 0.97
                if touches_bottom:
                    bucket[f"{side}_bottom_touch_samples"] += 1
                    bottom_touch_runs[side] += 1
                    bucket[f"{side}_max_bottom_touch_run"] = max(
                        int(bucket[f"{side}_max_bottom_touch_run"]),
                        bottom_touch_runs[side],
                    )
                    if bottom_touch_runs[side] >= 2:
                        last_bottom_touch_run_at[side] = source_t
                    if bottom_touch_runs[side] == 2:
                        new_touch = True
                        add_cue(
                            t,
                            f"safe_bottom_proximity:{side}",
                            72,
                            f"person box reached >=97% frame height for 2 consecutive samples on {side}",
                            min_gap=1.0,
                        )
                else:
                    bottom_touch_runs[side] = 0
                bucket[f"{side}_births"] += len(added)
                bucket[f"{side}_losses"] += len(removed)
                pose_count = sum(bool(track.get("pose_keypoints")) for track in side_tracks)
                ambiguous_count = sum(
                    bool((track.get("track_association") or {}).get("ambiguous"))
                    for track in side_tracks
                    if isinstance(track.get("track_association"), Mapping)
                )
                bucket[f"{side}_max_pose_tracks"] = max(int(bucket[f"{side}_max_pose_tracks"]), pose_count)
                bucket[f"{side}_max_ambiguous_tracks"] = max(
                    int(bucket[f"{side}_max_ambiguous_tracks"]), ambiguous_count
                )

                centers: dict[int, tuple[float, float]] = {}
                width = float(frame_size[0]) if isinstance(frame_size, list) and len(frame_size) >= 2 else 1.0
                height = float(frame_size[1]) if isinstance(frame_size, list) and len(frame_size) >= 2 else 1.0
                max_motion = 0.0
                for track in side_tracks:
                    track_id = track.get("track_id")
                    bbox = track.get("bbox")
                    if not isinstance(track_id, int) or not isinstance(bbox, list) or len(bbox) < 4:
                        continue
                    cx = (float(bbox[0]) + float(bbox[2])) / (2.0 * max(width, 1.0))
                    cy = (float(bbox[1]) + float(bbox[3])) / (2.0 * max(height, 1.0))
                    centers[track_id] = (cx, cy)
                    prior = previous_centers[side].get(track_id)
                    if prior is not None:
                        max_motion = max(max_motion, math.hypot(cx - prior[0], cy - prior[1]))
                bucket[f"{side}_max_motion"] = round(max(float(bucket[f"{side}_max_motion"]), max_motion), 5)
                previous_centers[side] = centers

                if added or removed:
                    detail = f"+{sorted(added)} -{sorted(removed)}"
                    add_cue(t, f"safe_track:{side}:change", 35, detail)
                    if len(added) + len(removed) >= 3:
                        add_cue(t, f"safe_track:{side}:churn", 60, detail)
                for track_id in sorted(added):
                    sample_changes.append((side, "birth", track_id))
                for track_id in sorted(removed):
                    sample_changes.append((side, "loss", track_id))
                if ambiguous_count and ambiguous_count != previous_ambiguous[side]:
                    add_cue(t, f"safe_track:{side}:ambiguous", 45, f"count={ambiguous_count}", min_gap=1.0)
                previous_ambiguous[side] = ambiguous_count
                previous_ids[side] = ids

            a_touch = last_bottom_touch_run_at["A"]
            b_touch = last_bottom_touch_run_at["B"]
            if (new_touch and a_touch is not None and b_touch is not None
                    and abs(a_touch - b_touch) <= SUSTAINED_CONTACT_PAIR_SECONDS):
                add_cue(
                    t,
                    "safe_bottom_proximity:both",
                    97,
                    f"both cameras had sustained bottom-edge proximity within {abs(a_touch-b_touch):.3f}s",
                    min_gap=1.5,
                )

            recent_changes = [item for item in recent_changes if 0.0 <= source_t - item[0] <= 2.0]
            for side, kind, track_id in sample_changes:
                for prior_t, prior_side, prior_kind, prior_track_id in recent_changes:
                    if side == prior_side or kind == prior_kind:
                        continue
                    delta = source_t - prior_t
                    if prior_kind == "loss":
                        key = (prior_side, prior_track_id, side, track_id)
                    elif delta <= 0.25:
                        key = (side, track_id, prior_side, prior_track_id)
                        delta = -delta
                    else:
                        continue
                    prior = best_transfer.get(key)
                    if prior is None or abs(delta) < abs(prior[1]):
                        best_transfer[key] = (t, delta)
                recent_changes.append((source_t, side, kind, track_id))

    if not sample_count:
        raise RuntimeError(f"samples file is empty: {samples_path}")

    for key, (playback, delta) in sorted(best_transfer.items(), key=lambda item: item[1][0]):
        loss_side, loss_id, birth_side, birth_id = key
        loss_samples = track_endpoints[loss_side][loss_id]["sample_count"]
        birth_samples = track_endpoints[birth_side][birth_id]["sample_count"]
        if loss_samples < 3 or birth_samples < 3:
            continue
        if delta <= 0.8:
            priority = 98
        elif delta <= 1.5:
            priority = 90
        else:
            priority = 82
        add_cue(
            playback,
            f"safe_transfer_like:{loss_side}_loss_{birth_side}_birth",
            priority,
            (
                f"ordered lifecycle {loss_side}:{loss_id} loss -> "
                f"{birth_side}:{birth_id} birth; delta={delta:+.3f}s; "
                f"support={loss_samples}/{birth_samples} samples"
            ),
            min_gap=0.5,
        )

    timeline_rows = [timeline[index] for index in sorted(timeline)]
    for row in timeline_rows:
        density = int(row.get("A_max_review_tracks", 0)) + int(row.get("B_max_review_tracks", 0))
        churn = int(row["A_births"]) + int(row["B_births"]) + int(row["A_losses"]) + int(row["B_losses"])
        if density >= 3 and churn >= 2:
            center = (float(row["start_seconds"]) + float(row["end_seconds"])) / 2.0
            add_cue(center, "safe_crowd_churn", 70, f"max_tracks={density} lifecycle_changes={churn}")

    transfer_times = [
        cue.time_seconds for cue in cues if cue.reason.startswith("safe_transfer_like:")
    ]
    contrast_candidates = _contrast_review_candidates(
        timeline_rows,
        transfer_times=transfer_times,
        duration_seconds=last_time,
        max_windows=max_contrast_windows,
    )

    cues.sort(key=lambda cue: cue.time_seconds)
    groups: list[list[Cue]] = []
    for cue in cues:
        if (
            not groups
            or cue.time_seconds - groups[-1][-1].time_seconds > merge_gap_seconds
            or cue.time_seconds - groups[-1][0].time_seconds > max_window_seconds - 2 * context_seconds
        ):
            groups.append([cue])
        else:
            groups[-1].append(cue)

    windows: list[dict[str, Any]] = []
    for group in groups:
        start = max(0.0, min(cue.time_seconds for cue in group) - context_seconds)
        end = min(last_time, max(cue.time_seconds for cue in group) + context_seconds)
        if end - start > max_window_seconds:
            center = max(group, key=lambda cue: cue.priority).time_seconds
            half = max_window_seconds / 2.0
            start, end = max(0.0, center - half), min(last_time, center + half)
        ranked_group = sorted(group, key=lambda cue: (-cue.priority, cue.time_seconds))
        windows.append({
            "start_seconds": round(start, 3),
            "end_seconds": round(end, 3),
            "center_seconds": round((start + end) / 2.0, 3),
            "priority": max(cue.priority for cue in group),
            "reasons": sorted({cue.reason for cue in group}),
            "details": [cue.detail for cue in ranked_group if cue.detail][:8],
            "cue_count": len(group),
            "cue_hints": [
                {
                    "time_seconds": round(cue.time_seconds, 3),
                    "reason": cue.reason,
                    "priority": cue.priority,
                    **({"detail": cue.detail} if cue.detail else {}),
                }
                for cue in ranked_group[:12]
            ],
        })
    windows = _diverse_review_windows(
        windows, duration_seconds=last_time, max_windows=max_windows
    )
    def add_proximity_summary(window: dict[str, Any]) -> None:
        start = float(window["start_seconds"])
        end = float(window["end_seconds"])
        overlapping_bins = [
            row for row in timeline_rows
            if float(row["end_seconds"]) >= start and float(row["start_seconds"]) <= end
        ]
        max_bottom = {
            side: max(
                (float(row.get(f"{side}_max_bottom_fraction") or 0.0) for row in overlapping_bins),
                default=0.0,
            )
            for side in ("A", "B")
        }
        touch_samples = {
            side: sum(int(row.get(f"{side}_bottom_touch_samples") or 0) for row in overlapping_bins)
            for side in ("A", "B")
        }
        max_touch_run = {
            side: max(
                (int(row.get(f"{side}_max_bottom_touch_run") or 0) for row in overlapping_bins),
                default=0,
            )
            for side in ("A", "B")
        }
        max_review_tracks = {
            side: max(
                (int(row.get(f"{side}_max_review_tracks") or 0) for row in overlapping_bins),
                default=0,
            )
            for side in ("A", "B")
        }
        sustained = {side: max_touch_run[side] >= 2 for side in ("A", "B")}
        if max_review_tracks["A"] + max_review_tracks["B"] == 0:
            geometry = "unknown_no_person_like_box"
        elif sustained["A"] and sustained["B"]:
            geometry = "near_both"
        elif sustained["A"] or sustained["B"]:
            geometry = "near_one"
        else:
            geometry = "far_field_only"
        window["proximity"] = {
            "geometry": geometry,
            "A_max_bottom_fraction": round(max_bottom["A"], 4),
            "B_max_bottom_fraction": round(max_bottom["B"], 4),
            "A_bottom_touch_samples": touch_samples["A"],
            "B_bottom_touch_samples": touch_samples["B"],
            "A_max_bottom_touch_run": max_touch_run["A"],
            "B_max_bottom_touch_run": max_touch_run["B"],
            "A_max_review_tracks": max_review_tracks["A"],
            "B_max_review_tracks": max_review_tracks["B"],
            "note": "Camera proximity cue only. It does not imply a crossing or no-crossing label.",
        }

    for window in windows:
        add_proximity_summary(window)
        start = float(window["start_seconds"])
        end = float(window["end_seconds"])
        summaries: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}
        for side in ("A", "B"):
            overlapping = [
                endpoint for endpoint in track_endpoints[side].values()
                if float(endpoint["last_seconds"]) >= start
                and float(endpoint["first_seconds"]) <= end
            ]
            overlapping.sort(key=lambda endpoint: (
                -min(end, float(endpoint["last_seconds"])) + max(start, float(endpoint["first_seconds"])),
                -int(endpoint["sample_count"]),
                int(endpoint["track_id"]),
            ))
            for endpoint in overlapping[:16]:
                samples = max(1, int(endpoint["sample_count"]))
                summaries[side].append({
                    "track_id": int(endpoint["track_id"]),
                    "first_seconds": round(float(endpoint["first_seconds"]), 3),
                    "last_seconds": round(float(endpoint["last_seconds"]), 3),
                    "duration_seconds": round(
                        max(0.0, float(endpoint["last_seconds"]) - float(endpoint["first_seconds"])), 3
                    ),
                    "first_bbox": list(endpoint["first_bbox"]),
                    "last_bbox": list(endpoint["last_bbox"]),
                    "max_confidence": round(float(endpoint["max_confidence"]), 3),
                    "sample_count": samples,
                    "pose_fraction": round(int(endpoint["pose_sample_count"]) / samples, 3),
                })
        window["track_endpoints"] = summaries

    for window in contrast_candidates:
        add_proximity_summary(window)

    unavailable_samples = {
        side: sum(int(row.get(f"{side}_evidence_unavailable_samples") or 0) for row in timeline_rows)
        for side in ("A", "B")
    }

    return {
        "schema_version": 2,
        "purpose": "candidate-blind person-stack review index",
        "metadata_policy": "YOLO_pose_TrackTrack_timing_only; Passage_and_identity_outputs_not_read",
        "samples": str(samples_path.resolve()),
        "summary": {
            "sample_count": sample_count,
            "cue_count": len(cues),
            "window_count": len(windows),
            "contrast_candidate_count": len(contrast_candidates),
            "timeline_bin_seconds": timeline_bin_seconds,
            "duration_seconds": round(last_time, 3),
            "max_capture_skew_ms": round(max_capture_skew_ms, 3),
            "source_clock": source_clock,
            "source_discontinuities": sum(row.get("source_discontinuities", 0) for row in timeline_rows),
            "evidence_unavailable_samples": unavailable_samples,
            "evidence_unavailable_fraction": {
                side: round(count / max(1, sample_count), 6)
                for side, count in unavailable_samples.items()
            },
        },
        "windows": windows,
        "contrast_candidates": contrast_candidates,
        "timeline": timeline_rows,
        "evidence_boundary": (
            "Counts, camera-local track endpoints/lifecycle, pose presence, association ambiguity, detector signal, motion and timing are navigation cues only. Explicit recording/detector unavailability is unknown evidence and never a track loss, hard negative, or no-crossing cue. "
            "Track IDs are camera-local evidence handles, never cross-camera identity. No Passage event/score/reason or identity/recognition field is read. Pixels decide labels."
        ),
    }


def _unconfirmed_hint(row: Mapping[str, Any]) -> str:
    """Classify displayed review cues on the capture clock, never the person's identity."""
    try:
        path = _samples_path(Path(row["path"]))
        plan = plan_from_safe_samples(path, max_contrast_windows=0)
    except (OSError, EOFError, ValueError, RuntimeError, TypeError, KeyError):
        return "unreadable_samples"
    summary = plan["summary"]
    if summary["source_clock"] != "pair_capture":
        return "unknown_capture_clock"
    if (summary["sample_count"] != row["paired_samples"] or summary["source_discontinuities"]
            or any(summary["evidence_unavailable_samples"].values())):
        return "evidence_gap"

    duration = summary["duration_seconds"]
    hints = [cue for window in plan["windows"] for cue in window["cue_hints"]]
    contacts = [cue["time_seconds"] for cue in hints if cue["reason"] == "safe_bottom_proximity:both"]
    if not contacts:
        return "no_paired_cue"
    near_edge = False
    interior = set()
    for cue in hints:
        if not cue["reason"].startswith("safe_transfer_like:"):
            continue
        for at in contacts:
            if abs(at - cue["time_seconds"]) > SUSTAINED_CONTACT_PAIR_SECONDS:
                continue
            if min(at, duration - at) < 2.0:
                near_edge = True
            else:
                interior.add(cue["reason"])
    if interior:
        return "interior_both_directions" if len(interior) > 1 else "interior_transfer"
    return "edge_transfer" if near_edge else "paired_without_transfer"


def unconfirmed_activity(root: Path, *, date: str) -> dict[str, Any]:
    """Development-only aggregate. Do not expose model-selected session IDs to blind reviewers."""
    inventory = catalog(root, mode="discovery", date=date, quality=True, include_events=True)
    hints: Counter[str] = Counter()
    ready = confirmed = confirmations = seam_gaps = outside = in_gaps = 0
    for row in inventory["sessions"]:
        quality = row.get("contact_quality") or {}
        if not (row["paired_bottom_contact"] and quality.get("within_file_gap_ok")
                and quality.get("minimum_fps", 0) >= 10):
            continue
        ready += 1
        events = [event for event in row["passage_events"] if event["status"] == "confirmed"]
        saved = sum(event["within_capture"] for event in events)
        gaps = sum(event["in_capture_gap"] for event in events)
        in_gaps += gaps
        outside += len(events) - saved - gaps
        if saved:
            confirmed += 1
            confirmations += saved
        else:
            seam_gaps += int(quality["status"] == "seam_gap")
            hints[_unconfirmed_hint(row)] += 1
    return {
        "date": date,
        "selection_integrity": "passage_output_selected_audit",
        "contact_quality": inventory["summary"]["contact_quality"],
        "paired_clips_with_usable_cadence": ready,
        "clips_with_saved_confirmation": confirmed,
        "saved_confirmations": confirmations,
        "neighbor_confirmations_outside_capture": outside,
        "confirmations_inside_capture_gaps": in_gaps,
        "day_confirmation_sequence": inventory["summary"]["confirmation_sequence"],
        "clips_without_saved_confirmation": sum(hints.values()),
        "unconfirmed_with_contact_seam_gap": seam_gaps,
        "unconfirmed_by_review_hint": dict(sorted(hints.items())),
        "limits": (
            "Top review cues in complete same-file contact clips only. Check neighboring footage at edges. "
            "Sequence gaps cover all retained summaries for the date, not just eligible clips. "
            "They cannot locate events or establish missed crossings. No independent accuracy estimate."
        ),
    }


def metadata_inspect(
    session: Path,
    *,
    mode: str = "blind",
    start_seconds: float | None = None,
    end_seconds: float | None = None,
    timeline_bin_seconds: float = 1.0,
    max_windows: int = 8,
    max_contrast_windows: int = 3,
    signals: Sequence[str] = DEFAULT_SIGNALS,
) -> dict[str, Any]:
    """Expose the same navigation metadata the agent harness uses, without pixels."""
    if mode not in {"blind", "discovery"}:
        raise ValueError("mode must be blind or discovery")
    if timeline_bin_seconds <= 0 or not math.isfinite(timeline_bin_seconds):
        raise ValueError("meta bin must be finite and positive")
    if (start_seconds is None) != (end_seconds is None):
        raise ValueError("metadata range requires both start and end")
    if start_seconds is not None and (start_seconds < 0 or end_seconds <= start_seconds):
        raise ValueError("invalid metadata range")
    session = session.resolve()
    samples = _samples_path(session)
    videos = _session_videos(session, "both")
    source_fps = min(float(_probe(path)["fps"]) for _, path in videos)
    raw_samples: list[dict[str, Any]] = []
    if samples.is_file():
        if mode == "blind":
            plan = plan_from_safe_samples(
                samples,
                max_windows=max_windows,
                max_contrast_windows=max_contrast_windows,
                timeline_bin_seconds=timeline_bin_seconds,
                media_fps=source_fps,
            )
        else:
            plan = plan_from_samples(
                samples,
                signals=signals,
                max_windows=max_windows,
                media_fps=source_fps,
            )

        if start_seconds is not None:
            allowed_track_fields = (
                "track_id", "bbox", "confidence", "timestamp_ms",
                "pose_keypoints", "pose_confidence", "pose_timestamp_ms",
                "age", "hits", "missed_frames", "lost_frames", "state",
            )
            with open_jsonl_text(samples) as handle:
                for row, seconds, source_t, _, cut in _timed_samples(handle, blind=mode == "blind", media_fps=source_fps):
                    if seconds < float(start_seconds):
                        continue
                    if seconds > float(end_seconds):
                        break
                    sample: dict[str, Any] = {
                        "sample_index": row.get("sample_index"),
                        "time_seconds": round(seconds, 6),
                        "source_time_seconds": round(source_t, 6),
                        "source_discontinuity": cut,
                        "capture_skew_ms": row.get("capture_skew_ms"),
                        "cameras": {},
                    }
                    for side in ("A", "B"):
                        frame_root = (
                            (row.get("tracks") or {}).get(side)
                            if isinstance(row.get("tracks"), Mapping)
                            else {}
                        )
                        detector = row.get(side)
                        detector_signal = _safe_detector_signal(row, side)
                        evidence_unavailable = camera_evidence_unavailable(row, side)
                        tracks = []
                        source_tracks = _safe_side_tracks(row, side)
                        for track in (() if evidence_unavailable else source_tracks):
                            safe_track = {
                                key: track[key]
                                for key in allowed_track_fields
                                if key in track
                            }
                            tracks.append(safe_track)
                        sample["cameras"][side] = {
                            "frame_size": frame_root.get("frame_size") if isinstance(frame_root, Mapping) else None,
                            "recording_available": (
                                detector.get("recording_available")
                                if isinstance(detector, Mapping)
                                else None
                            ),
                            "evidence_available": not evidence_unavailable,
                            "detector_signal": detector_signal,
                            "tracks": tracks,
                            "ignored_track_count": len(source_tracks) if evidence_unavailable else 0,
                        }
                    raw_samples.append(sample)
                    if len(raw_samples) >= 64:
                        break
    else:
        plan = {
            "schema_version": 1,
            "purpose": "metadata-only inspection",
            "metadata_policy": "sidecar_missing",
            "summary": {"window_count": 0},
            "windows": [],
            "timeline": [],
            "note": "No samples sidecar exists. Use normal inspect for pixel fallback.",
        }

    if start_seconds is not None:
        start = float(start_seconds)
        end = float(end_seconds)
        if isinstance(plan.get("timeline"), list):
            plan["timeline"] = [
                row for row in plan["timeline"]
                if isinstance(row, Mapping)
                and float(row.get("end_seconds") or row.get("start_seconds") or 0.0) >= start
                and float(row.get("start_seconds") or 0.0) <= end
            ]
        for key in ("windows", "contrast_candidates"):
            if isinstance(plan.get(key), list):
                plan[key] = [
                    row for row in plan[key]
                    if isinstance(row, Mapping)
                    and float(row.get("end_seconds") or row.get("start_seconds") or 0.0) >= start
                    and float(row.get("start_seconds") or 0.0) <= end
                ]

    return {
        "schema_version": 1,
        "purpose": "agent metadata introspection",
        "session": str(session),
        "mode": mode,
        "range": None if start_seconds is None else {
            "start_seconds": round(float(start_seconds), 6),
            "end_seconds": round(float(end_seconds), 6),
        },
        "samples_path": str(samples.resolve()) if samples.is_file() else None,
        "source_fps": source_fps,
        "session_facts": _safe_session_facts(session),
        "plan": plan,
        "raw_samples": raw_samples,
        "evidence_boundary": (
            "Blind metadata view exposes candidate-independent YOLO/pose/tracker/timing navigation only; "
            "explicit recording/detector unavailability is unknown evidence and any tracks in such a row are ignored; "
            "Passage and identity/recognition output stays hidden. Discovery mode may expose saved candidate metadata."
        ),
    }

def _localized_motion(previous: np.ndarray | None, current: np.ndarray) -> float:
    """Score local visual change without letting the static background dominate."""

    if previous is None:
        return 0.0
    if previous.shape != current.shape:
        raise RuntimeError("motion frames changed shape")
    gray_previous = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    gray_current = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    difference = gray_current.astype(np.float32) - gray_previous.astype(np.float32)
    # Subtract common brightness shift so exposure pumping is not treated as body motion.
    delta = np.abs(difference - np.median(difference)).reshape(-1)
    count = max(1, int(round(delta.size * 0.05)))
    top = np.partition(delta, delta.size - count)[-count:]
    return float(top.mean() / 255.0)


def plan_from_pixels(
    session: Path,
    *,
    sample_fps: float = 2.0,
    activity_threshold: float = 0.035,
    context_seconds: float = 2.0,
    merge_gap_seconds: float = 2.0,
    max_window_seconds: float = 12.0,
    max_windows: int = 8,
    analysis_width: int = 224,
    camera: str = "both",
) -> dict[str, Any]:
    """Find candidate-blind activity windows from synchronized camera pixels.

    This is a locator for agent attention. It deliberately does not establish
    event absence and does not open manifest/sample/model metadata.
    """

    if sample_fps <= 0.0 or activity_threshold < 0.0:
        raise ValueError("sample_fps must be positive and activity_threshold non-negative")
    if min(context_seconds, merge_gap_seconds, max_window_seconds) <= 0.0 or max_windows <= 0:
        raise ValueError("invalid pixel planning parameters")
    if analysis_width < 96:
        raise ValueError("analysis_width is too small")

    session = session.resolve()
    videos = _session_videos(session, camera)
    probes = [_probe(path) for _, path in videos]
    duration = min(float(row["duration_seconds"]) for row in probes)
    if duration <= 0.0:
        raise RuntimeError(f"session has no usable duration: {session}")
    step = 1.0 / sample_fps
    times = np.arange(0.0, duration + step * 0.2, step).tolist()
    sampled = _sample_camera_frames(videos, times, analysis_width)

    previous: list[np.ndarray | None] = [None] * len(videos)
    traces: list[dict[str, Any]] = []
    active_times: list[tuple[float, float]] = []
    for index, seconds in enumerate(times):
        scores: list[float] = []
        for camera_index, frames in enumerate(sampled):
            score = _localized_motion(previous[camera_index], frames[index])
            previous[camera_index] = frames[index]
            scores.append(score)
        score = max(scores) if scores else 0.0
        traces.append({
            "time_seconds": round(float(seconds), 3),
            "score": round(score, 6),
            "camera_scores": [round(value, 6) for value in scores],
        })
        if score >= activity_threshold:
            active_times.append((float(seconds), score))

    groups: list[list[tuple[float, float]]] = []
    for row in active_times:
        if not groups or row[0] - groups[-1][-1][0] > merge_gap_seconds:
            groups.append([row])
        else:
            groups[-1].append(row)

    windows: list[dict[str, Any]] = []
    for group in groups:
        start = max(0.0, group[0][0] - context_seconds)
        end = min(duration, group[-1][0] + context_seconds)
        peak_time, peak_score = max(group, key=lambda item: item[1])
        if end - start > max_window_seconds:
            half = max_window_seconds / 2.0
            start = max(0.0, peak_time - half)
            end = min(duration, peak_time + half)
        windows.append({
            "start_seconds": round(start, 3),
            "end_seconds": round(end, 3),
            "center_seconds": round(peak_time, 3),
            "priority": int(round(min(1.0, peak_score) * 1000.0)),
            "reasons": ["pixel_activity"],
            "peak_activity_score": round(peak_score, 6),
            "sample_count": len(group),
        })
    windows.sort(key=lambda row: (-float(row["peak_activity_score"]), float(row["start_seconds"])))
    windows = windows[:max_windows]
    windows.sort(key=lambda row: float(row["start_seconds"]))
    return {
        "schema_version": 1,
        "purpose": "candidate-blind pixel-activity temporal investigation plan",
        "metadata_policy": "candidate_output_metadata_not_opened",
        "session": str(session),
        "parameters": {
            "sample_fps": sample_fps,
            "activity_threshold": activity_threshold,
            "analysis_width": analysis_width,
            "context_seconds": context_seconds,
            "merge_gap_seconds": merge_gap_seconds,
            "max_window_seconds": max_window_seconds,
            "max_windows": max_windows,
        },
        "summary": {
            "duration_seconds": round(duration, 3),
            "sample_count": len(times),
            "active_sample_count": len(active_times),
            "window_count": len(windows),
        },
        "windows": windows,
        "trace": traces,
        "evidence_warning": "Pixel activity is a navigation cue only. Quiet samples do not prove event absence.",
    }


def _sample_frames_sequential(path: Path, times: Sequence[float], width: int) -> list[np.ndarray]:
    probe = _probe(path)
    fps = float(probe["fps"])
    count = int(probe["frame_count"])
    # Map timestamps by containing frame interval (round() skips alternating frames on half-step starts).
    targets = [max(0, min(count - 1, int(math.floor(t * fps + 1e-9)))) for t in times]
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"could not open {path}")
    frames: list[np.ndarray] = []
    try:
        first = min(targets)
        last = max(targets)
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        target_pos = 0
        for frame_index in range(first, last + 1):
            if not cap.grab():
                raise RuntimeError(f"decode failed at frame {frame_index} in {path}")
            if target_pos >= len(targets) or targets[target_pos] != frame_index:
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                raise RuntimeError(f"retrieve failed at frame {frame_index} in {path}")
            h, w = frame.shape[:2]
            out_h = max(90, int(round(h * width / w)))
            resized = cv2.resize(frame, (width, out_h), interpolation=cv2.INTER_AREA)
            while target_pos < len(targets) and targets[target_pos] == frame_index:
                frames.append(resized.copy())
                target_pos += 1
            if target_pos >= len(targets):
                break
    finally:
        cap.release()
    if len(frames) != len(times):
        raise RuntimeError(f"sample extraction ended early for {path}: {len(frames)}/{len(times)}")
    return frames


def _sample_frames_sparse_seek(path: Path, times: Sequence[float], width: int) -> list[np.ndarray]:
    """Read widely separated saved frames without decoding everything between them."""
    probe = _probe(path)
    fps = float(probe["fps"])
    count = int(probe["frame_count"])
    targets = [max(0, min(count - 1, int(math.floor(t * fps + 1e-9)))) for t in times]
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"could not open {path}")
    cache: dict[int, np.ndarray] = {}
    fallback = False
    try:
        for frame_index in dict.fromkeys(targets):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            landed = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES))) - 1
            if not ok or frame is None or landed != frame_index:
                fallback = True
                break
            h, w = frame.shape[:2]
            out_h = max(90, int(round(h * width / w)))
            cache[frame_index] = cv2.resize(frame, (width, out_h), interpolation=cv2.INTER_AREA)
    finally:
        cap.release()
    if fallback:
        return _sample_frames_sequential(path, times, width)
    return [cache[index].copy() for index in targets]


def _sample_frames_auto(path: Path, times: Sequence[float], width: int) -> list[np.ndarray]:
    """Choose sparse seeks or sequential decode from requested-frame density."""
    if not times:
        return []
    probe = _probe(path)
    fps = float(probe["fps"])
    count = int(probe["frame_count"])
    targets = [max(0, min(count - 1, int(math.floor(t * fps + 1e-9)))) for t in times]
    unique_count = len(set(targets))
    span_frames = max(targets) - min(targets) + 1
    # Sequential decode beats random H.264 seeks on short 4-12s windows.
    if unique_count <= 24 and span_frames >= max(96, unique_count * 24):
        return _sample_frames_sparse_seek(path, times, width)
    return _sample_frames_sequential(path, times, width)


def _sample_camera_frames(
    videos: Sequence[tuple[str, Path]], times: Sequence[float], width: int
) -> list[list[np.ndarray]]:
    """Decode independent camera files concurrently, preserving camera order."""
    if len(videos) <= 1:
        return [_sample_frames_auto(videos[0][1], times, width)] if videos else []
    with ThreadPoolExecutor(max_workers=min(2, len(videos))) as executor:
        return list(executor.map(lambda row: _sample_frames_auto(row[1], times, width), videos))


def _square_contact_columns(*, tile_width: int, tile_height: int, tile_count: int) -> int:
    """Choose a compact grid whose rendered page is close to square."""
    if min(tile_width, tile_height, tile_count) <= 0:
        raise ValueError("contact-sheet dimensions must be positive")
    best_columns = 1
    best_score = math.inf
    for columns in range(1, min(tile_count, 6) + 1):
        rows = math.ceil(tile_count / columns)
        aspect = (columns * tile_width) / max(1.0, rows * tile_height)
        empty = columns * rows - tile_count
        score = abs(math.log(max(aspect, 1e-9))) + 0.05 * empty / tile_count
        if score < best_score:
            best_score = score
            best_columns = columns
    return best_columns


def storyboard(
    session: Path,
    output_dir: Path,
    *,
    start_seconds: float,
    end_seconds: float,
    sample_fps: float,
    sample_times: Sequence[float] | None = None,
    tiles_per_page: int = 12,
    columns: int = 0,
    camera_width: int = 420,
    include_metadata: bool = False,
    camera: str = "both",
) -> dict[str, Any]:
    """Render one synchronized window, seeking each video only once."""
    if start_seconds < 0 or end_seconds <= start_seconds or sample_fps <= 0:
        raise ValueError("invalid storyboard window/fps")
    if tiles_per_page <= 0 or columns < 0 or camera_width < 120:
        raise ValueError("invalid storyboard layout")
    videos = _session_videos(session, camera)
    probes = [_probe(path) for _, path in videos]
    duration = min(float(row["duration_seconds"]) for row in probes)
    end_seconds = min(end_seconds, duration)
    if end_seconds <= start_seconds:
        raise ValueError("window is outside video duration")
    if sample_times is None:
        step = 1.0 / sample_fps
        times = np.arange(start_seconds, end_seconds + step * 0.2, step).tolist()
        sampling_mode = "fixed_fps"
    else:
        times = sorted({
            round(float(value), 6)
            for value in sample_times
            if math.isfinite(float(value)) and start_seconds <= float(value) <= end_seconds
        })
        if not times:
            raise ValueError("sample_times contains no values inside the storyboard window")
        sampling_mode = "explicit_times"
    unique_times: list[float] = []
    frame_refs: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, ...]] = set()
    for seconds in times:
        pair = tuple(min(
            int(probe["frame_count"]) - 1,
            max(0, int(math.floor(seconds * float(probe["fps"]) + 1e-9))),
        )
                     for probe in probes)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        unique_times.append(seconds)
        frame_refs.append({"requested_seconds": seconds, "cameras": {
            label[0]: {"frame_index": index, "media_seconds": round(index / float(probe["fps"]), 6)}
            for (label, _), probe, index in zip(videos, probes, pair, strict=True)
        }})
    times = unique_times
    camera_frames = _sample_camera_frames(videos, times, camera_width)
    evidence_path = None
    if include_metadata:
        evidence_path = _frame_evidence(session, output_dir, frame_refs)
    image_h = max(frame.shape[0] for frames in camera_frames for frame in frames)
    header_h = 28
    tile_w = camera_width * len(videos)
    tile_h = header_h + image_h
    effective_columns = columns or _square_contact_columns(
        tile_width=tile_w,
        tile_height=tile_h,
        tile_count=min(tiles_per_page, len(times)),
    )
    tiles: list[np.ndarray] = []
    for index, seconds in enumerate(times):
        tile = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        cadence_label = f"{sample_fps:g}fps" if sampling_mode == "fixed_fps" else "adaptive"
        indices = "/".join(str(row["frame_index"]) for row in frame_refs[index]["cameras"].values())
        cv2.putText(tile, f"t={seconds:.3f}s frames={indices} {cadence_label}", (5, 19), cv2.FONT_HERSHEY_SIMPLEX, .48, (255,255,255), 1, cv2.LINE_AA)
        for camera_index, ((label, _), frames) in enumerate(zip(videos, camera_frames, strict=True)):
            frame = frames[index]
            y = header_h + (image_h - frame.shape[0]) // 2
            x = camera_index * camera_width
            tile[y:y+frame.shape[0], x:x+camera_width] = frame
            cv2.rectangle(tile, (x, header_h), (min(tile_w-1, x+112), header_h+21), (0,0,0), -1)
            cv2.putText(tile, label, (x+4, header_h+16), cv2.FONT_HERSHEY_SIMPLEX, .42, (255,255,255), 1, cv2.LINE_AA)
            if camera_index:
                cv2.line(tile, (x, header_h), (x, tile_h-1), (255,255,255), 2)
        tiles.append(tile)
    pages: list[dict[str, Any]] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for page_start in range(0, len(tiles), tiles_per_page):
        page_tiles = tiles[page_start:page_start+tiles_per_page]
        page_columns = effective_columns if columns else _square_contact_columns(
            tile_width=tile_w,
            tile_height=tile_h,
            tile_count=len(page_tiles),
        )
        rows = math.ceil(len(page_tiles)/page_columns)
        sheet = np.zeros((rows*tile_h, page_columns*tile_w, 3), dtype=np.uint8)
        for local, tile in enumerate(page_tiles):
            r,c = divmod(local, page_columns)
            sheet[r*tile_h:(r+1)*tile_h, c*tile_w:(c+1)*tile_w] = tile
        page_no = len(pages)+1
        page_path = output_dir / f"page_{page_no:03d}.jpg"
        if not cv2.imwrite(str(page_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88]):
            raise RuntimeError(f"could not write {page_path}")
        page_times = times[page_start:page_start + len(page_tiles)]
        pages.append({
            "path": str(page_path.resolve()),
            "sha256": _sha256(page_path),
            "first_time_seconds": round(page_times[0], 3),
            "last_time_seconds": round(page_times[-1], 3),
            "sample_count": len(page_tiles),
            "columns": page_columns,
            "sample_times_seconds": [round(value, 6) for value in page_times],
            "frames": frame_refs[page_start:page_start + len(page_tiles)],
        })
    payload = {
        "schema_version": 1,
        "purpose": "agent synchronized storyboard",
        "session": str(session.resolve()),
        "window": {
            "start_seconds": round(start_seconds,3),
            "end_seconds": round(end_seconds,3),
            "sample_fps": sample_fps,
            "sampling_mode": sampling_mode,
        },
        "videos": [{"label": label, **probe} for (label,_), probe in zip(videos, probes, strict=True)],
        "summary": {
            "sample_count": len(times),
            "page_count": len(pages),
            "columns": effective_columns,
            "layout_mode": "auto_square" if columns == 0 else "explicit",
        },
        "index_path": str((output_dir / "index.json").resolve()),
        "pages": pages,
        "evidence_path": evidence_path,
        "timing_note": "Media time aligns saved frame pairs, not necessarily source camera clocks. Inspect evidence timestamps/skew; older independently recorded videos may need explicit alignment.",
    }
    _write(output_dir / "index.json", payload)
    return payload


def timeline_strip(
    session: Path,
    output_dir: Path,
    *,
    start_seconds: float,
    end_seconds: float,
    frame_budget: int = 8,
    camera_width: int = 300,
    camera: str = "both",
    columns: int = 4,
    include_metadata: bool = False,
) -> dict[str, Any]:
    """Render an LLM-first synchronized timeline with cameras aligned by time.

    Chronology runs left-to-right in blocks. With both Passage cameras the
    outside row is above the inside row, making transfer direction readable
    without repeating two-camera labels inside every tiny grid tile.
    """
    if start_seconds < 0 or end_seconds <= start_seconds:
        raise ValueError("invalid timeline window")
    if not 2 <= frame_budget <= 32:
        raise ValueError("frame_budget must be between 2 and 32")
    if camera_width < 160 or not 2 <= columns <= 6:
        raise ValueError("timeline camera_width must be >=160 and columns within 2..6")
    session = session.resolve()
    output_dir = output_dir.resolve()
    videos = _session_videos(session, camera)
    if len(videos) == 2:
        videos = sorted(videos, key=lambda row: 0 if "OUTSIDE" in row[0] else 1)
    probes = [_probe(path) for _, path in videos]
    duration = min(float(row["duration_seconds"]) for row in probes)
    end_seconds = min(end_seconds, duration)
    if end_seconds <= start_seconds:
        raise ValueError("timeline window is outside video duration")

    requested = np.linspace(start_seconds, end_seconds, frame_budget).tolist()
    times: list[float] = []
    frame_refs: list[dict[str, Any]] = []
    seen: set[tuple[int, ...]] = set()
    for seconds in requested:
        pair = tuple(
            min(
                int(probe["frame_count"]) - 1,
                max(0, int(math.floor(seconds * float(probe["fps"]) + 1e-9))),
            )
            for probe in probes
        )
        if pair in seen:
            continue
        seen.add(pair)
        times.append(seconds)
        frame_refs.append({
            "requested_seconds": round(seconds, 6),
            "cameras": {
                label[0]: {
                    "frame_index": index,
                    "media_seconds": round(index / float(probe["fps"]), 6),
                }
                for (label, _), probe, index in zip(videos, probes, pair, strict=True)
            },
        })
    camera_frames = _sample_camera_frames(videos, times, camera_width)
    camera_quality: dict[str, dict[str, Any]] = {}
    quality_flags: list[str] = []
    for (label, _), frames in zip(videos, camera_frames, strict=True):
        role = "outside" if "OUTSIDE" in label else "inside" if "INSIDE" in label else label.lower()
        per_frame: list[dict[str, float]] = []
        low_texture_frames = 0
        for frame in frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            std = float(np.std(gray))
            p05, p95 = np.percentile(gray, (5, 95))
            dynamic_range = float(p95 - p05)
            edge_fraction = float(np.mean(cv2.Canny(gray, 50, 150) > 0))
            low_texture = std < 20.0 and dynamic_range < 35.0 and edge_fraction < 0.015
            low_texture_frames += int(low_texture)
            per_frame.append({
                "stddev": std,
                "dynamic_range_p05_p95": dynamic_range,
                "edge_fraction": edge_fraction,
            })
        fraction = low_texture_frames / max(1, len(per_frame))
        summary = {
            "sample_count": len(per_frame),
            "median_stddev": round(float(np.median([row["stddev"] for row in per_frame])), 4),
            "median_dynamic_range_p05_p95": round(float(np.median([row["dynamic_range_p05_p95"] for row in per_frame])), 4),
            "median_edge_fraction": round(float(np.median([row["edge_fraction"] for row in per_frame])), 6),
            "low_texture_fraction": round(fraction, 4),
            "possible_low_texture_occlusion": fraction >= 0.8,
        }
        camera_quality[role] = summary
        if summary["possible_low_texture_occlusion"]:
            quality_flags.append(f"possible_low_texture_occlusion:{role}")
    evidence_path = _frame_evidence(session, output_dir, frame_refs) if include_metadata else None
    image_h = max(frame.shape[0] for rows in camera_frames for frame in rows)
    left_w = 104
    time_h = 28
    gap_h = 8
    blocks = math.ceil(len(times) / columns)
    block_h = time_h + len(videos) * image_h + gap_h
    canvas = np.zeros((blocks * block_h - gap_h, left_w + columns * camera_width, 3), dtype=np.uint8)

    for block in range(blocks):
        y0 = block * block_h
        indexes = list(range(block * columns, min(len(times), (block + 1) * columns)))
        for local, index in enumerate(indexes):
            x = left_w + local * camera_width
            cv2.putText(
                canvas,
                f"{times[index]:.2f}s",
                (x + 5, y0 + 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            if local:
                cv2.line(canvas, (x, y0), (x, y0 + time_h + len(videos) * image_h - 1), (72, 72, 72), 1)
        for row_index, ((label, _), frames) in enumerate(zip(videos, camera_frames, strict=True)):
            y = y0 + time_h + row_index * image_h
            role = "OUTSIDE" if "OUTSIDE" in label else "INSIDE" if "INSIDE" in label else label
            cv2.putText(
                canvas,
                role,
                (5, y + 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.47,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            for local, index in enumerate(indexes):
                frame = frames[index]
                x = left_w + local * camera_width
                yy = y + (image_h - frame.shape[0]) // 2
                canvas[yy:yy + frame.shape[0], x:x + camera_width] = frame
        if block < blocks - 1:
            divider_y = y0 + block_h - gap_h // 2
            cv2.line(canvas, (0, divider_y), (canvas.shape[1] - 1, divider_y), (180, 180, 180), 2)

    output_dir.mkdir(parents=True, exist_ok=True)
    image_path = output_dir / "timeline.jpg"
    if not cv2.imwrite(str(image_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise RuntimeError(f"could not write {image_path}")
    page = {
        "path": str(image_path.resolve()),
        "sha256": _sha256(image_path),
        "first_time_seconds": round(times[0], 3),
        "last_time_seconds": round(times[-1], 3),
        "sample_count": len(times),
        "sample_times_seconds": [round(value, 6) for value in times],
        "frames": frame_refs,
    }
    payload = {
        "schema_version": 1,
        "purpose": "agent synchronized camera timeline",
        "session": str(session),
        "window": {
            "start_seconds": round(start_seconds, 3),
            "end_seconds": round(end_seconds, 3),
        },
        "videos": [{"label": label, **probe} for (label, _), probe in zip(videos, probes, strict=True)],
        "summary": {
            "sample_count": len(times),
            "page_count": 1,
            "columns": columns,
            "visual_kind": "aligned_camera_timeline",
            "effective_fps": round((len(times) - 1) / max(1e-6, end_seconds - start_seconds), 6),
            "camera_quality": camera_quality,
            "quality_flags": quality_flags,
            "quality_note": "Quality flags are triage-only pixel cues. They must never create or suppress crossing truth without visual review.",
        },
        "pages": [page],
        "index_path": str((output_dir / "index.json").resolve()),
        "evidence_path": evidence_path,
        "evidence_warning": "Timeline is sparse synchronized navigation. Escalate ambiguity to a dense sheet/native saved FPS before final truth.",
    }
    _write(output_dir / "index.json", payload)
    return payload


def benchmark_label_audit_packet(
    benchmark_manifest: Path,
    output_dir: Path,
    *,
    frames_per_interval: int = 8,
    camera_width: int = 240,
    intervals_per_page: int = 3,
    workers: int = 2,
    session_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Render compact synchronized proof pages around every frozen benchmark label.

    This is a truth-quality re-audit surface, not a blind discovery surface. It
    deliberately selects windows from already-frozen ground truth so an agent can
    challenge those labels without opening candidate Passage output. The packet
    never creates or changes truth by itself.
    """
    if not 4 <= frames_per_interval <= 24:
        raise ValueError("frames_per_interval must be between 4 and 24")
    if camera_width < 160:
        raise ValueError("camera_width must be at least 160")
    if not 1 <= intervals_per_page <= 6:
        raise ValueError("intervals_per_page must be between 1 and 6")
    if not 1 <= workers <= 8:
        raise ValueError("workers must be between 1 and 8")

    benchmark_manifest = benchmark_manifest.resolve()
    output_dir = output_dir.resolve()
    manifest = _json(benchmark_manifest)
    raw_sessions = manifest.get("sessions") or []
    if not isinstance(raw_sessions, list):
        raise ValueError("benchmark manifest sessions must be a list")
    requested = {str(value).strip() for value in (session_ids or []) if str(value).strip()}
    rows = [
        row for row in raw_sessions
        if isinstance(row, Mapping)
        and (not requested or str(row.get("session_id") or "") in requested)
    ]
    if requested:
        found = {str(row.get("session_id") or "") for row in rows}
        missing = sorted(requested - found)
        if missing:
            raise ValueError(f"benchmark session ids not found: {', '.join(missing)}")

    def resolve_repo_path(raw: Any) -> Path:
        value = Path(str(raw or ""))
        return value if value.is_absolute() else (_REPO_ROOT / value)

    def render_session(raw: Mapping[str, Any]) -> dict[str, Any]:
        session_id = str(raw.get("session_id") or "").strip()
        if not session_id:
            raise ValueError("benchmark session row missing session_id")
        ground_truth_path = resolve_repo_path(raw.get("ground_truth"))
        if not ground_truth_path.is_file():
            return {
                "session_id": session_id,
                "status": "ground_truth_missing",
                "ground_truth": str(ground_truth_path),
                "pages": [],
            }
        truth = _json(ground_truth_path)
        review = truth.get("review") if isinstance(truth.get("review"), Mapping) else {}
        source_dir_raw = str(raw.get("source_dir") or "").strip()
        source_dir = resolve_repo_path(source_dir_raw) if source_dir_raw else None
        aggregate_metrics = bool(raw.get("aggregate_metrics", True))
        source_videos = truth.get("source_videos") if isinstance(truth.get("source_videos"), Mapping) else {}
        fps_values = [
            float(meta.get("fps"))
            for role in ("inside", "outside")
            if isinstance((meta := source_videos.get(role)), Mapping) and meta.get("fps")
        ]
        base = {
            "session_id": session_id,
            "aggregate_metrics": aggregate_metrics,
            "review_kind": str(review.get("kind") or "unrecorded"),
            "candidate_output_opened_before_truth": review.get("candidate_output_opened_before_truth"),
            "selection_integrity": str(review.get("selection_integrity") or "").strip() or None,
            "minimum_source_fps": min(fps_values) if fps_values else None,
            "ground_truth": str(ground_truth_path),
            "source_dir": None if source_dir is None else str(source_dir),
        }
        interval_rows: list[dict[str, Any]] = []
        for index, event in enumerate(truth.get("events") or [], start=1):
            if not isinstance(event, Mapping):
                continue
            interval_rows.append({
                "interval_id": str(event.get("event_id") or f"event-{index:03d}"),
                "kind": "crossing",
                "direction": str(event.get("direction") or "").strip() or None,
                "start_seconds": float(event.get("start_seconds") or 0.0),
                "end_seconds": float(event.get("end_seconds") or 0.0),
            })
        for index, negative in enumerate(truth.get("hard_negative_intervals") or [], start=1):
            if not isinstance(negative, Mapping):
                continue
            interval_rows.append({
                "interval_id": str(negative.get("case_id") or f"hard-negative-{index:03d}"),
                "kind": "hard_negative",
                "direction": None,
                "start_seconds": float(negative.get("start_seconds") or 0.0),
                "end_seconds": float(negative.get("end_seconds") or 0.0),
            })
        interval_rows.sort(key=lambda row: (row["start_seconds"], row["end_seconds"], row["kind"]))
        if source_dir is None or not source_dir.is_dir():
            return {
                **base,
                "status": "source_unavailable",
                "intervals": [{**row, "status": "source_unavailable"} for row in interval_rows],
                "pages": [],
            }
        session_output = output_dir / session_id
        rendered: list[dict[str, Any]] = []
        for index, interval in enumerate(interval_rows, start=1):
            start_seconds = float(interval["start_seconds"])
            end_seconds = float(interval["end_seconds"])
            if end_seconds <= start_seconds:
                rendered.append({**interval, "status": "invalid_interval"})
                continue
            pad = 0.5 if interval["kind"] == "crossing" else 0.0
            view_start = max(0.0, start_seconds - pad)
            view_end = end_seconds + pad
            interval_output = session_output / f"interval_{index:03d}"
            try:
                packet = timeline_strip(
                    source_dir,
                    interval_output,
                    start_seconds=view_start,
                    end_seconds=view_end,
                    frame_budget=frames_per_interval,
                    camera_width=camera_width,
                    camera="both",
                    columns=4,
                    include_metadata=False,
                )
                image_path = Path(packet["pages"][0]["path"])
                rendered.append({
                    **interval,
                    "status": "ready",
                    "view_start_seconds": round(view_start, 3),
                    "view_end_seconds": round(float(packet["window"]["end_seconds"]), 3),
                    "image": str(image_path),
                    "image_sha256": _sha256(image_path),
                    "sample_times_seconds": packet["pages"][0]["sample_times_seconds"],
                    "quality_flags": packet["summary"].get("quality_flags") or [],
                })
            except (OSError, RuntimeError, ValueError) as exc:
                rendered.append({**interval, "status": "render_failed", "error": str(exc)})

        ready = [row for row in rendered if row.get("status") == "ready"]
        pages: list[dict[str, Any]] = []
        for page_index, page_start in enumerate(range(0, len(ready), intervals_per_page), start=1):
            page_rows = ready[page_start:page_start + intervals_per_page]
            sections: list[np.ndarray] = []
            width = 0
            for row in page_rows:
                image = cv2.imread(str(row["image"]), cv2.IMREAD_COLOR)
                if image is None:
                    continue
                header_h = 42
                section = np.zeros((header_h + image.shape[0], image.shape[1], 3), dtype=np.uint8)
                label = row["kind"]
                if row.get("direction"):
                    label += f"/{row['direction']}"
                cv2.putText(
                    section,
                    f"{row['interval_id']}  {label}  {row['start_seconds']:.3f}-{row['end_seconds']:.3f}s",
                    (8, 27),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                section[header_h:, :image.shape[1]] = image
                sections.append(section)
                width = max(width, section.shape[1])
            if not sections:
                continue
            total_height = sum(section.shape[0] for section in sections) + 8 * (len(sections) - 1)
            page = np.zeros((total_height, width, 3), dtype=np.uint8)
            y = 0
            for section in sections:
                page[y:y + section.shape[0], :section.shape[1]] = section
                y += section.shape[0] + 8
            session_output.mkdir(parents=True, exist_ok=True)
            page_path = session_output / f"audit_page_{page_index:03d}.jpg"
            if not cv2.imwrite(str(page_path), page, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                raise RuntimeError(f"could not write {page_path}")
            pages.append({
                "path": str(page_path),
                "sha256": _sha256(page_path),
                "interval_ids": [str(row["interval_id"]) for row in page_rows],
            })
        result = {
            **base,
            "status": "ready" if not any(row.get("status") == "render_failed" for row in rendered) else "partial",
            "intervals": rendered,
            "pages": pages,
        }
        _write(session_output / "index.json", result)
        return result

    output_dir.mkdir(parents=True, exist_ok=True)
    if workers == 1 or len(rows) <= 1:
        session_rows = [render_session(row) for row in rows]
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(rows))) as executor:
            session_rows = list(executor.map(render_session, rows))
    session_rows.sort(key=lambda row: row["session_id"])
    payload = {
        "schema_version": 1,
        "purpose": "label-centered Passage benchmark visual re-audit packet",
        "benchmark_manifest": str(benchmark_manifest),
        "benchmark_manifest_sha256": _sha256(benchmark_manifest),
        "summary": {
            "session_count": len(session_rows),
            "source_ready_session_count": sum(row.get("status") in {"ready", "partial"} for row in session_rows),
            "source_unavailable_session_count": sum(row.get("status") == "source_unavailable" for row in session_rows),
            "interval_count": sum(len(row.get("intervals") or []) for row in session_rows),
            "page_count": sum(len(row.get("pages") or []) for row in session_rows),
        },
        "sessions": session_rows,
        "warning": (
            "This packet is selected from already-frozen truth for quality re-audit. "
            "It is not candidate-blind discovery evidence and never changes truth automatically."
        ),
    }
    _write(output_dir / "index.json", payload)
    return payload


def _timeline_budget(start_seconds: float, end_seconds: float, *, ceiling: int = 12) -> int:
    """Choose a small visual budget from span length for first-look timelines."""
    duration = max(1e-6, float(end_seconds) - float(start_seconds))
    return min(max(6, int(round(duration * 3.0)) + 1), max(6, ceiling))


def trail(
    session: Path,
    output_dir: Path,
    *,
    start_seconds: float,
    end_seconds: float,
    frame_budget: int = 16,
    camera_width: int = 720,
    camera: str = "both",
    motion_threshold: float = 22.0,
) -> dict[str, Any]:
    """Compress a short synchronized window into one temporal-motion image.

    Cameras are stacked vertically so the common two-camera result is close to
    square. The static scene remains visible while motion edges are colored from
    early (blue) to late (red). This is a navigation summary, never label truth.
    """
    if start_seconds < 0 or end_seconds <= start_seconds:
        raise ValueError("invalid trail window")
    if not 4 <= frame_budget <= 64:
        raise ValueError("frame_budget must be between 4 and 64")
    if camera_width < 160 or motion_threshold < 0:
        raise ValueError("invalid trail rendering parameters")
    session = session.resolve()
    output_dir = output_dir.resolve()
    videos = _session_videos(session, camera)
    probes = [_probe(path) for _, path in videos]
    duration = min(float(row["duration_seconds"]) for row in probes)
    end_seconds = min(end_seconds, duration)
    if end_seconds <= start_seconds:
        raise ValueError("trail window is outside video duration")

    times = np.linspace(start_seconds, end_seconds, frame_budget).tolist()
    unique_times: list[float] = []
    seen: set[tuple[int, ...]] = set()
    for seconds in times:
        pair = tuple(
            min(
                int(probe["frame_count"]) - 1,
                max(0, int(math.floor(seconds * float(probe["fps"]) + 1e-9))),
            )
            for probe in probes
        )
        if pair in seen:
            continue
        seen.add(pair)
        unique_times.append(seconds)
    times = unique_times
    camera_frames = _sample_camera_frames(videos, times, camera_width)

    panels: list[np.ndarray] = []
    for (label, _), frames in zip(videos, camera_frames, strict=True):
        stack = np.stack(frames).astype(np.uint8)
        background = np.median(stack, axis=0).astype(np.uint8)
        background_gray = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY).astype(np.float32)
        panel = background.astype(np.float32)
        min_area = max(20.0, panel.shape[0] * panel.shape[1] * 0.00035)
        for index, frame in enumerate(frames):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
            delta = gray - background_gray
            delta = np.abs(delta - np.median(delta))
            mask = (delta >= motion_threshold).astype(np.uint8) * 255
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = [contour for contour in contours if cv2.contourArea(contour) >= min_area]
            if not contours:
                continue
            clean = np.zeros(mask.shape, dtype=np.uint8)
            cv2.drawContours(clean, contours, -1, 255, -1)
            progress = index / max(1, len(frames) - 1)
            # OpenCV BGR: blue means early, red means late.
            color = np.array([255.0 * (1.0 - progress), 72.0, 255.0 * progress], dtype=np.float32)
            alpha = (clean.astype(np.float32) / 255.0 * 0.09)[..., None]
            panel = panel * (1.0 - alpha) + color * alpha
            outline = np.clip(panel, 0, 255).astype(np.uint8)
            cv2.drawContours(outline, contours, -1, tuple(int(v) for v in color), 2, cv2.LINE_AA)
            panel = outline.astype(np.float32)
        panel_u8 = np.clip(panel, 0, 255).astype(np.uint8)
        cv2.rectangle(panel_u8, (0, 0), (panel_u8.shape[1] - 1, 42), (0, 0, 0), -1)
        cv2.putText(
            panel_u8,
            f"{label}  {start_seconds:.2f}s -> {end_seconds:.2f}s",
            (12, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        panels.append(panel_u8)

    width = max(panel.shape[1] for panel in panels)
    footer_h = 38
    canvas_h = sum(panel.shape[0] for panel in panels) + footer_h
    canvas = np.zeros((canvas_h, width, 3), dtype=np.uint8)
    y = 0
    for panel in panels:
        canvas[y:y + panel.shape[0], :panel.shape[1]] = panel
        y += panel.shape[0]
    for x in range(width):
        progress = x / max(1, width - 1)
        canvas[y:y + 8, x] = (int(255 * (1 - progress)), 72, int(255 * progress))
    cv2.putText(
        canvas,
        f"EARLY -> LATE   {len(times)} sampled frames   motion summary only",
        (10, y + 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    image_path = output_dir / "trail.jpg"
    if not cv2.imwrite(str(image_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise RuntimeError(f"could not write {image_path}")
    page = {
        "path": str(image_path.resolve()),
        "sha256": _sha256(image_path),
        "first_time_seconds": round(times[0], 3),
        "last_time_seconds": round(times[-1], 3),
        "sample_count": len(times),
    }
    payload = {
        "schema_version": 1,
        "purpose": "agent temporal motion trail",
        "session": str(session),
        "window": {
            "start_seconds": round(start_seconds, 3),
            "end_seconds": round(end_seconds, 3),
        },
        "videos": [{"label": label, **probe} for (label, _), probe in zip(videos, probes, strict=True)],
        "summary": {
            "sample_count": len(times),
            "page_count": 1,
            "visual_kind": "temporal_motion_trail",
            "motion_threshold": motion_threshold,
        },
        "pages": [page],
        "index_path": str((output_dir / "index.json").resolve()),
        "evidence_path": None,
        "evidence_warning": "Trail is a compressed locator. Use synchronized contact sheets/native frames for final truth.",
    }
    _write(output_dir / "index.json", payload)
    return payload


def _frame_evidence(session: Path, output_dir: Path, frame_refs: Sequence[Mapping[str, Any]]) -> str | None:
    """Expose exact sampled-frame numeric evidence without copying identity fields."""
    samples = _samples_path(session)
    if not samples.is_file():
        return None
    wanted = {int(row["frame_index"]) for ref in frame_refs for row in ref["cameras"].values()}
    selected = []
    fields = ("track_id", "bbox", "confidence", "timestamp_ms", "pose_keypoints", "pose_confidence", "pose_timestamp_ms")
    with open_jsonl_text(samples) as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("sample_index") not in wanted:
                continue
            tracks = row.get("tracks") or {}
            selected.append({
                "sample_index": row["sample_index"],
                "recorded_at_monotonic_ns": row.get("recorded_at_monotonic_ns"),
                "capture_skew_ms": row.get("capture_skew_ms"),
                "cameras": {side: {
                    "source": row.get(side),
                    "tracks": [{key: track[key] for key in fields if key in track}
                               for track in (tracks.get(side) or {}).get("tracks", [])],
                } for side in sorted({side for ref in frame_refs for side in ref["cameras"]})},
            })
            if len(selected) == len(wanted):
                break
    path = output_dir / "evidence.json"
    _write(path, {"purpose": "exact sampled-frame discovery evidence, not labels", "samples": selected})
    return str(path.resolve())


def _review_draft(
    output_dir: Path,
    session: Path,
    fingerprints: Sequence[Mapping[str, Any]],
    *,
    mode: str | None = None,
    selection_integrity: str | None = None,
) -> str:
    path = output_dir / "review.json"
    explicit_selection = str(selection_integrity or "").strip() or None
    default_selection = (
        "candidate_blind_review_packet"
        if mode == "blind"
        else "development_review_candidate_metadata_available"
        if mode == "discovery"
        else "not_recorded"
    )
    desired_selection = explicit_selection or default_selection
    candidate_opened = (
        True if desired_selection == "passage_output_selected_audit"
        else False if mode == "blind"
        else None
    )
    if path.exists():
        prior = _json(path)
        updated = False
        if prior.get("source_fingerprints") != list(fingerprints) or prior.get("session") != str(session.resolve()):
            previous = prior.get("source_fingerprints") or []
            same_source = (
                Path(str(prior.get("session") or "")).name == session.name
                and len(previous) == len(fingerprints)
                and all(
                    Path(str(old.get("path") or "")).name == Path(str(new["path"])).name
                    and old.get("bytes") == new["bytes"]
                    and old.get("sha256") == new["sha256"]
                    for old, new in zip(previous, fingerprints)
                )
            )
            if not same_source:
                raise ValueError("review.json belongs to different source bytes; use another output directory")
            prior["session"] = str(session.resolve())
            prior["source_fingerprints"] = list(fingerprints)
            updated = True
        review_meta = prior.get("review") if isinstance(prior.get("review"), Mapping) else {}
        current_selection = str(review_meta.get("selection_integrity") or "").strip()
        if current_selection and current_selection.startswith("candidate_blind") != desired_selection.startswith("candidate_blind"):
            raise ValueError("cannot mix blind and discovery provenance; use another output directory")
        if explicit_selection and current_selection != explicit_selection:
            if any(prior.get(key) for key in ("findings", "reviewed_intervals", "deferred_intervals", "retractions")):
                raise ValueError(
                    "cannot change selection provenance after reviewed findings exist; use another output directory"
                )
            prior["review"] = {
                **review_meta,
                "reviewer_kind": str(review_meta.get("reviewer_kind") or "agent_visual_review"),
                "candidate_output_opened_before_truth": candidate_opened,
                "selection_integrity": explicit_selection,
            }
            updated = True
        if updated:
            _write(path, prior)
        return str(path.resolve())
    _write(path, {
        "schema_version": 1, "session": str(session.resolve()), "source_fingerprints": list(fingerprints),
        "purpose": "agent-authored reviewed findings; empty means unreviewed, never zero crossings",
        "review": {
            "reviewer_kind": "agent_visual_review",
            "candidate_output_opened_before_truth": candidate_opened,
            "selection_integrity": desired_selection,
        },
        "reviewed_intervals": [], "deferred_intervals": [], "findings": [], "retractions": [],
        "finding_template": {"case_id": "replace-me", "status": "unreviewed",
                             "start_seconds": None, "end_seconds": None, "camera_role": "both",
                             "truth": None, "direction": None, "failure_type": None,
                             "notes": "record visible evidence and remaining ambiguity"},
        "instructions": "Review images and zoom ambiguous spans. Add findings with status reviewed only after visual inspection; truth is crossing or no_crossing. Crossing findings must set direction to entry or exit before Passage truth promotion. Times are media seconds. Use passage reconstruct --review this-file --finding case_id for failure reconstruction, or video promote-passage --review this-file to freeze reviewed Passage truth. Sparse review never proves absence across unseen intervals.",
    })
    return str(path.resolve())


def init_review_state(
    session: Path,
    *,
    review_root: Path | None = None,
    selection_integrity: str = "candidate_blind_navigation",
    claim_owner: str | None = None,
) -> dict[str, Any]:
    """Create/resume authoritative review state without rendering image evidence."""
    session = session.resolve()
    if not session.is_dir():
        raise FileNotFoundError(session)
    review_root = (
        review_root.resolve()
        if review_root is not None
        else DEFAULT_REVIEW_ROOT.resolve()
    )
    claim = None
    if claim_owner is not None:
        _active_review_claims(review_root, now_seconds=time.time())
        claim = _claim_review_session(review_root, session_id=session.name, owner=claim_owner,
                                      ttl_seconds=7200, session_path=session)
        if claim is None:
            raise ValueError(f"recording is already claimed by another reviewer: {session.name}")
    review_dir = review_root / session.name
    try:
        review_dir.mkdir(parents=True, exist_ok=True)
        existed = (review_dir / "review.json").is_file()
        fingerprints = _packet_source_fingerprints(session, mode="blind")
        review_path = Path(_review_draft(
            review_dir,
            session,
            fingerprints,
            mode="blind",
            selection_integrity=selection_integrity,
        ))
    except Exception:
        if claim is not None:
            _release_review_claim(review_dir / "review.json")
        raise
    return {
        "session_id": session.name,
        "review_path": str(review_path),
        "selection_integrity": selection_integrity,
        "resumed": existed,
        **({"claim": claim} if claim else {}),
    }


def label_review(
    review_path: Path,
    *,
    truth: str,
    start_seconds: float,
    end_seconds: float,
    case_id: str | None = None,
    notes: str = "",
    camera_role: str = "both",
    release_claim: bool = False,
    count: int = 1,
    details: Any = None,
) -> dict[str, Any]:
    """Record one visual decision without hand-editing review.json.

    `truth` is intentionally tiny: entry, exit, or no_crossing. The review
    remains source-bound by the packet that created it. Promotion still performs
    the final exact-byte verification before benchmark truth is frozen.
    """
    review_path = review_path.resolve()
    if not review_path.is_file():
        raise FileNotFoundError(f"review file does not exist: {review_path}")
    normalized_truth = truth.strip().lower().replace("-", "_")
    if normalized_truth not in {"entry", "exit", "no_crossing"}:
        raise ValueError("truth must be entry, exit, or no_crossing")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer")
    if normalized_truth == "no_crossing" and count != 1:
        raise ValueError("count belongs to crossings, not negative coverage")
    if camera_role not in {"both", "inside", "outside"}:
        raise ValueError("camera_role must be both, inside, or outside")
    start = float(start_seconds)
    end = float(end_seconds)
    if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
        raise ValueError("label interval must be finite with 0 <= start < end")

    review = _json(review_path)
    if not isinstance(review.get("source_fingerprints"), list) or not review.get("source_fingerprints"):
        raise ValueError("review file is missing source fingerprints")
    if not str(review.get("session") or "").strip():
        raise ValueError("review file is missing session")
    findings = review.setdefault("findings", [])
    intervals = review.setdefault("reviewed_intervals", [])
    if not isinstance(findings, list) or not isinstance(intervals, list):
        raise ValueError("review findings/reviewed_intervals must be lists")

    if not case_id:
        case_id = f"{normalized_truth}-{int(round(start * 1000)):08d}-{int(round(end * 1000)):08d}"
    case_id = str(case_id).strip()
    if not case_id:
        raise ValueError("case_id must not be empty")
    finding = {
        "case_id": case_id,
        "status": "reviewed",
        "start_seconds": round(start, 6),
        "end_seconds": round(end, 6),
        "camera_role": camera_role,
        "truth": "no_crossing" if normalized_truth == "no_crossing" else "crossing",
        "direction": None if normalized_truth == "no_crossing" else normalized_truth,
        "failure_type": None,
        "notes": notes.strip(),
        **({"count": count} if count != 1 else {}),
        **({"details": details} if details is not None else {}),
    }
    sibling_index = review_path.with_name("index.json")
    if sibling_index.is_file():
        finding["evidence_index"] = str(sibling_index.resolve())

    existing = next(
        (row for row in findings if isinstance(row, Mapping) and str(row.get("case_id") or "") == case_id),
        None,
    )
    if existing is not None:
        identity_keys = (
            "case_id",
            "status",
            "start_seconds",
            "end_seconds",
            "camera_role",
            "truth",
            "direction",
            "failure_type",
            "count",
            "details",
        )
        existing_identity = {key: existing.get(key) for key in identity_keys}
        requested_identity = {key: finding.get(key) for key in identity_keys}
        if existing_identity != requested_identity:
            raise ValueError(f"case_id already exists with different content: {case_id}")
        existing_notes = str(existing.get("notes") or "")
        requested_notes = str(finding.get("notes") or "")
        claim_released = _release_review_claim(review_path) if release_claim else False
        return {
            "review_path": str(review_path),
            "case_id": case_id,
            "truth": normalized_truth,
            "reused": True,
            "note_mismatch": existing_notes != requested_notes,
            "existing_notes": existing_notes,
            "requested_notes": requested_notes,
            "finding": dict(existing),
            "claim_released": claim_released,
        }

    findings.append(finding)
    intervals.append({
        "start_seconds": round(start, 6),
        "end_seconds": round(end, 6),
        "camera_role": camera_role,
        "notes": notes.strip() or f"reviewed for {case_id}",
    })
    intervals.sort(key=lambda row: (float(row.get("start_seconds") or 0.0), float(row.get("end_seconds") or 0.0)))
    merged: list[dict[str, Any]] = []
    for interval in intervals:
        if not isinstance(interval, Mapping):
            continue
        interval_start = float(interval.get("start_seconds") or 0.0)
        interval_end = float(interval.get("end_seconds") or interval_start)
        role = str(interval.get("camera_role") or "both")
        if merged and role == str(merged[-1].get("camera_role") or "both") and interval_start <= float(merged[-1]["end_seconds"]) + 1e-6:
            merged[-1]["end_seconds"] = round(max(float(merged[-1]["end_seconds"]), interval_end), 6)
            continue
        merged.append(dict(interval))
    review["reviewed_intervals"] = merged
    _write(review_path, review)
    claim_released = _release_review_claim(review_path) if release_claim else False
    return {
        "review_path": str(review_path),
        "case_id": case_id,
        "truth": normalized_truth,
        "reused": False,
        "finding": finding,
        "reviewed_interval_count": len(merged),
        "reviewed_finding_count": sum(
            isinstance(row, Mapping) and row.get("status") == "reviewed"
            for row in findings
        ),
        "claim_released": claim_released,
    }


def _reviewed_intervals_from_findings(findings: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Rebuild conservative reviewed coverage from active reviewed findings only."""
    intervals: list[dict[str, Any]] = []
    for finding in findings:
        if not isinstance(finding, Mapping) or finding.get("status") != "reviewed":
            continue
        start = finding.get("start_seconds")
        end = finding.get("end_seconds")
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            continue
        role = str(finding.get("camera_role") or "both")
        intervals.append({
            "start_seconds": round(float(start), 6),
            "end_seconds": round(float(end), 6),
            "camera_role": role,
            "notes": str(finding.get("notes") or "").strip()
            or f"reviewed for {str(finding.get('case_id') or '').strip()}",
        })
    intervals.sort(key=lambda row: (float(row["start_seconds"]), float(row["end_seconds"])))
    merged: list[dict[str, Any]] = []
    for interval in intervals:
        if (
            merged
            and interval["camera_role"] == merged[-1]["camera_role"]
            and float(interval["start_seconds"]) <= float(merged[-1]["end_seconds"]) + 1e-6
        ):
            merged[-1]["end_seconds"] = round(
                max(float(merged[-1]["end_seconds"]), float(interval["end_seconds"])), 6
            )
            continue
        merged.append(dict(interval))
    return merged


def retract_review(
    review_path: Path,
    *,
    case_id: str,
    reason: str,
    release_claim: bool = False,
) -> dict[str, Any]:
    """Retract one active reviewed finding while preserving an audit trail."""
    review_path = review_path.resolve()
    if not review_path.is_file():
        raise FileNotFoundError(f"review file does not exist: {review_path}")
    case_id = str(case_id or "").strip()
    if not case_id:
        raise ValueError("case_id must not be empty")
    reason = str(reason or "").strip()
    if not reason:
        raise ValueError("retraction reason must not be empty")

    review = _json(review_path)
    findings = review.setdefault("findings", [])
    retractions = review.setdefault("retractions", [])
    if not isinstance(findings, list) or not isinstance(retractions, list):
        raise ValueError("review findings/retractions must be lists")

    prior_retraction = next(
        (
            row for row in retractions
            if isinstance(row, Mapping) and str(row.get("case_id") or "") == case_id
        ),
        None,
    )
    active_index = next(
        (
            index for index, row in enumerate(findings)
            if isinstance(row, Mapping)
            and row.get("status") == "reviewed"
            and str(row.get("case_id") or "") == case_id
        ),
        None,
    )
    if active_index is None:
        if prior_retraction is None:
            raise ValueError(f"reviewed case_id does not exist: {case_id}")
        claim_released = _release_review_claim(review_path) if release_claim else False
        return {
            "review_path": str(review_path),
            "case_id": case_id,
            "action": "retract",
            "reused": True,
            "retraction": dict(prior_retraction),
            "claim_released": claim_released,
        }

    original = dict(findings.pop(active_index))
    retraction = {
        "case_id": case_id,
        "status": "retracted",
        "reason": reason,
        "created_at_unix": round(time.time(), 3),
        "finding": original,
    }
    retractions.append(retraction)
    review["reviewed_intervals"] = _reviewed_intervals_from_findings(
        [row for row in findings if isinstance(row, Mapping)]
    )
    _write(review_path, review)
    claim_released = _release_review_claim(review_path) if release_claim else False
    return {
        "review_path": str(review_path),
        "case_id": case_id,
        "action": "retract",
        "reused": False,
        "retraction": retraction,
        "reviewed_interval_count": len(review["reviewed_intervals"]),
        "reviewed_finding_count": sum(
            isinstance(row, Mapping) and row.get("status") == "reviewed"
            for row in findings
        ),
        "claim_released": claim_released,
    }


def defer_review(
    review_path: Path,
    *,
    start_seconds: float,
    end_seconds: float,
    reason: str,
    notes: str = "",
    camera_role: str = "both",
    defer_id: str | None = None,
    release_claim: bool = False,
) -> dict[str, Any]:
    """Record an inspected-but-unresolved interval without creating truth."""
    review_path = review_path.resolve()
    if not review_path.is_file():
        raise FileNotFoundError(f"review file does not exist: {review_path}")
    if camera_role not in {"both", "inside", "outside"}:
        raise ValueError("camera_role must be both, inside, or outside")
    start = float(start_seconds)
    end = float(end_seconds)
    if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
        raise ValueError("defer interval must be finite with 0 <= start < end")
    normalized_reason = reason.strip().lower().replace("-", "_").replace(" ", "_")
    if normalized_reason not in {
        "ambiguous",
        "camera_occluded",
        "insufficient_evidence",
        "needs_native",
        "source_unavailable",
        "other",
    }:
        notes = "\n".join(part for part in (reason.strip(), notes.strip()) if part)
        normalized_reason = "other" if reason.strip() else "insufficient_evidence"

    review = _json(review_path)
    if not isinstance(review.get("source_fingerprints"), list) or not review.get("source_fingerprints"):
        raise ValueError("review file is missing source fingerprints")
    deferred = review.setdefault("deferred_intervals", [])
    if not isinstance(deferred, list):
        raise ValueError("review deferred_intervals must be a list")
    if not defer_id:
        defer_id = f"defer-{int(round(start * 1000)):08d}-{int(round(end * 1000)):08d}"
    defer_id = str(defer_id).strip()
    if not defer_id:
        raise ValueError("defer_id must not be empty")
    row = {
        "defer_id": defer_id,
        "status": "deferred",
        "start_seconds": round(start, 6),
        "end_seconds": round(end, 6),
        "camera_role": camera_role,
        "reason": normalized_reason,
        "notes": notes.strip(),
        "created_at_unix": round(time.time(), 3),
    }
    review_meta = review.get("review") if isinstance(review.get("review"), Mapping) else {}
    selection_integrity = str(review_meta.get("selection_integrity") or "").strip()
    if selection_integrity:
        row["selection_integrity"] = selection_integrity
    sibling_index = review_path.with_name("index.json")
    if sibling_index.is_file():
        row["evidence_index"] = str(sibling_index.resolve())

    existing = next(
        (item for item in deferred if isinstance(item, Mapping) and str(item.get("defer_id") or "") == defer_id),
        None,
    )
    if existing is not None:
        comparable_keys = [key for key in row if key != "created_at_unix"]
        if any(existing.get(key) != row.get(key) for key in comparable_keys):
            raise ValueError(f"defer_id already exists with different content: {defer_id}")
        claim_released = _release_review_claim(review_path) if release_claim else False
        return {
            "review_path": str(review_path),
            "defer_id": defer_id,
            "action": "defer",
            "reused": True,
            "deferred_interval": dict(existing),
            "claim_released": claim_released,
        }

    deferred.append(row)
    deferred.sort(key=lambda item: (
        float(item.get("start_seconds") or 0.0),
        float(item.get("end_seconds") or 0.0),
        str(item.get("defer_id") or ""),
    ))
    _write(review_path, review)
    claim_released = _release_review_claim(review_path) if release_claim else False
    return {
        "review_path": str(review_path),
        "defer_id": defer_id,
        "action": "defer",
        "reused": False,
        "deferred_interval": row,
        "claim_released": claim_released,
    }


def resolve_defer_review(
    review_path: Path,
    *,
    defer_id: str,
    reason: str,
    release_claim: bool = False,
) -> dict[str, Any]:
    """Resolve one active deferred interval while preserving its audit trail."""
    review_path = review_path.resolve()
    if not review_path.is_file():
        raise FileNotFoundError(f"review file does not exist: {review_path}")
    defer_id = str(defer_id or "").strip()
    if not defer_id:
        raise ValueError("defer_id must not be empty")
    reason = str(reason or "").strip()
    if not reason:
        raise ValueError("defer resolution reason must not be empty")

    review = _json(review_path)
    deferred = review.setdefault("deferred_intervals", [])
    if not isinstance(deferred, list):
        raise ValueError("review deferred_intervals must be a list")
    match = next(
        (
            row for row in deferred
            if isinstance(row, Mapping) and str(row.get("defer_id") or "") == defer_id
        ),
        None,
    )
    if match is None:
        raise ValueError(f"defer_id does not exist: {defer_id}")
    if str(match.get("status") or "") == "resolved":
        existing_reason = str(match.get("resolution_reason") or "").strip()
        reason_mismatch = bool(existing_reason and existing_reason != reason)
        claim_released = _release_review_claim(review_path) if release_claim else False
        return {
            "review_path": str(review_path),
            "defer_id": defer_id,
            "action": "resolve_defer",
            "reused": True,
            "reason_mismatch": reason_mismatch,
            "existing_resolution_reason": existing_reason or None,
            "requested_resolution_reason": reason,
            "deferred_interval": dict(match),
            "claim_released": claim_released,
        }
    if str(match.get("status") or "") != "deferred":
        raise ValueError(f"defer_id is not active: {defer_id}")

    match["status"] = "resolved"
    match["resolution_reason"] = reason
    match["resolved_at_unix"] = round(time.time(), 3)
    _write(review_path, review)
    claim_released = _release_review_claim(review_path) if release_claim else False
    return {
        "review_path": str(review_path),
        "defer_id": defer_id,
        "action": "resolve_defer",
        "reused": False,
        "reason_mismatch": False,
        "deferred_interval": dict(match),
        "claim_released": claim_released,
    }


def apply_review_decisions(
    review_path: Path,
    *,
    decisions: Sequence[Mapping[str, Any]],
    selection_integrity: str | None = None,
    release_claim: bool = False,
    complete: bool = False,
) -> dict[str, Any]:
    """Apply several decisions to one authoritative review in one process."""
    if not decisions:
        raise ValueError("apply-review requires at least one decision")
    normalized_selection = str(selection_integrity or "").strip() or None
    if normalized_selection is not None:
        if normalized_selection not in {
            "candidate_blind_navigation",
            "passage_output_selected_audit",
        }:
            raise ValueError(f"unsupported selection_integrity: {normalized_selection!r}")
        resolved_review_path = review_path.resolve()
        review = _json(resolved_review_path)
        review_meta = review.get("review") if isinstance(review.get("review"), Mapping) else {}
        current_selection = str(review_meta.get("selection_integrity") or "").strip()
        has_review_state = any(
            bool(review.get(key))
            for key in ("findings", "reviewed_intervals", "deferred_intervals", "retractions")
        )
        if current_selection and current_selection != normalized_selection:
            raise ValueError(
                "cannot change selection provenance after it has been recorded; use another review directory"
            )
        if not current_selection:
            if has_review_state:
                raise ValueError(
                    "cannot add selection provenance after reviewed state exists; provenance must be recorded first"
                )
            review_meta = dict(review_meta)
            review_meta["reviewer_kind"] = str(review_meta.get("reviewer_kind") or "agent_visual_review")
            review_meta["candidate_output_opened_before_truth"] = (
                normalized_selection != "candidate_blind_navigation"
            )
            review_meta["selection_integrity"] = normalized_selection
            review["review"] = review_meta
            _write(resolved_review_path, review)
    receipts: list[dict[str, Any]] = []
    for index, raw in enumerate(decisions, 1):
        if not isinstance(raw, Mapping):
            raise ValueError(f"decision {index} must be an object")
        action = str(raw.get("action") or "label").strip().lower().replace("-", "_")
        if action == "label":
            truth = str(raw.get("truth") or "").strip().replace("-", "_")
            if truth not in {"entry", "exit", "no_crossing"}:
                raise ValueError(f"decision {index} has invalid truth: {truth!r}")
            receipt = label_review(
                review_path,
                truth=truth,
                start_seconds=float(raw.get("start_seconds")),
                end_seconds=float(raw.get("end_seconds")),
                case_id=str(raw.get("case_id") or "").strip() or None,
                notes=str(raw.get("notes") or ""),
                camera_role=str(raw.get("camera_role") or "both"),
                release_claim=False,
                count=raw.get("count", 1),
                details=raw.get("details"),
            )
        elif action == "defer":
            receipt = defer_review(
                review_path,
                start_seconds=float(raw.get("start_seconds")),
                end_seconds=float(raw.get("end_seconds")),
                reason=str(raw.get("reason") or ""),
                notes=str(raw.get("notes") or ""),
                camera_role=str(raw.get("camera_role") or "both"),
                defer_id=str(raw.get("defer_id") or "").strip() or None,
                release_claim=False,
            )
        elif action == "retract":
            receipt = retract_review(
                review_path,
                case_id=str(raw.get("case_id") or ""),
                reason=str(raw.get("reason") or ""),
                release_claim=False,
            )
        elif action == "resolve_defer":
            receipt = resolve_defer_review(
                review_path,
                defer_id=str(raw.get("defer_id") or ""),
                reason=str(raw.get("reason") or ""),
                release_claim=False,
            )
        else:
            raise ValueError(f"decision {index} has invalid action: {action!r}")
        receipts.append(receipt)
    if complete:
        review = _json(review_path.resolve())
        review["sweep"] = {
            "status": "complete",
            "completed_at_unix": round(time.time(), 3),
        }
        _write(review_path.resolve(), review)
    claim_released = _release_review_claim(review_path.resolve()) if release_claim else False
    return {
        "review_path": str(review_path.resolve()),
        "action": "apply_review",
        "selection_integrity": normalized_selection,
        "decision_count": len(receipts),
        "reused_count": sum(bool(row.get("reused")) for row in receipts),
        "complete": complete,
        "receipts": receipts,
        "claim_released": claim_released,
    }


def finish_review(review_path: Path, *, release_claim: bool = True) -> dict[str, Any]:
    """Mark an already-written review complete after external durable wiring succeeds."""
    resolved = review_path.resolve()
    review = _json(resolved)
    review["sweep"] = {
        "status": "complete",
        "completed_at_unix": round(time.time(), 3),
    }
    _write(resolved, review)
    claim_released = _release_review_claim(resolved) if release_claim else False
    return {
        "review_path": str(resolved),
        "complete": True,
        "claim_released": claim_released,
    }


def save_sessions(root: Path, review_root: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Stage a whole batch durably; completion waits for the desktop benchmark."""
    sessions = payload.get("sessions") or []
    if not sessions:
        raise ValueError("save requires at least one session")
    selected = []
    for row in sessions:
        session_id = str(row["session_id"])
        if not re.fullmatch(r"[A-Za-z0-9_-]+", session_id):
            raise ValueError("unsafe session id")
        session = root / session_id
        source_videos = row.get("source_videos")
        if not source_videos:
            raise ValueError("saved decisions require reviewed source video hashes")
        videos = {"inside" if "INSIDE" in role else "outside": path for role, path in _session_videos(session)}
        if set(source_videos) != set(videos) or any(_sha256(videos[role]) != digest for role, digest in source_videos.items()):
            raise ValueError(f"source bytes changed since review: {session_id}")
        selected.append((session, row))
    receipts = []
    for session, row in selected:
        state = init_review_state(session, review_root=review_root)
        review_path = Path(state["review_path"])
        replace = row.get("replace", False)
        if not isinstance(replace, bool):
            raise ValueError("replace must be true or false")
        prior = _json(review_path)
        if replace:
            revised = dict(prior)
            revised["retractions"] = list(prior.get("retractions") or []) + [
                {"case_id": finding.get("case_id"), "status": "retracted", "reason": "session re-reviewed from source pixels",
                 "created_at_unix": round(time.time(), 3), "finding": finding}
                for finding in prior.get("findings") or [] if finding.get("status") == "reviewed"
            ]
            for key in ("findings", "reviewed_intervals", "deferred_intervals", "resolved_deferred_intervals"):
                revised[key] = []
            revised.pop("sweep", None)
            _write(review_path, revised)
        try:
            apply_review_decisions(review_path, decisions=row["decisions"], complete=False, release_claim=False)
        except Exception:
            _write(review_path, prior)
            raise
        current = _json(review_path)
        if replace and current.get("findings") == prior.get("findings") and current.get("deferred_intervals") == prior.get("deferred_intervals"):
            _write(review_path, prior)
            current = prior
        has_labels = any(item.get("status") == "reviewed" for item in current.get("findings") or [])
        if has_labels:
            truth = review_path.with_name("frozen_truth.json")
            promote_passage_review(review_path, output_path=truth, require_provenance=True)
            freeze_recording_observations(session, truth, review_path.parent / "observations")
        elif replace:
            review_path.with_name("frozen_truth.json").unlink(missing_ok=True)
        receipts.append({"session_id": session.name, "benchmark_wired": has_labels})
    descriptor, name = tempfile.mkstemp(prefix="smartcampus-review-", suffix=".tar.gz")
    os.close(descriptor)
    archive = Path(name)
    with tarfile.open(archive, "w:gz") as bundle:
        for receipt in receipts:
            directory = review_root / receipt["session_id"]
            for name in ("review.json", "frozen_truth.json", "observations"):
                path = directory / name
                if path.exists():
                    bundle.add(path, arcname=f"{directory.name}/{name}")
    return {"sessions": receipts, "archive": str(archive)}


def wire_review_bundle(archive: Path, mirror_root: Path, manifest_path: Path, *,
                       split: str = "diagnostic", exclude_manifest: Path | None = None) -> dict[str, Any]:
    if split not in {"diagnostic", "heldout"}:
        raise ValueError("unsupported review split")
    manifest = _json(manifest_path)
    if split == "heldout" and any(row.get("split") != "heldout" for row in manifest["sessions"]):
        raise ValueError("heldout manifest must contain only heldout sessions")
    mirror_root = mirror_root.resolve()
    with tarfile.open(archive, "r:gz") as bundle:
        members = bundle.getmembers()
        if any(not (mirror_root / member.name).resolve().is_relative_to(mirror_root)
               or not (member.isfile() or member.isdir()) for member in members):
            raise ValueError("review bundle contains an unsafe path or link")
        if exclude_manifest is not None:
            excluded = {row["session_id"] for row in _json(exclude_manifest)["sessions"]}
            incoming = {member.name.split("/")[0] for member in members}
            if excluded & incoming:
                raise ValueError("review bundle overlaps excluded diagnostic manifest")
        bundle.extractall(mirror_root, members=members, filter="data")
    receipts = []
    for session_id in sorted({member.name.split("/")[0] for member in members}):
        directory = mirror_root / session_id
        truth = directory / "frozen_truth.json"
        review = _json(directory / "review.json")
        has_labels = any(row.get("status") == "reviewed" for row in review.get("findings") or [])
        wire = wire_passage_benchmark_truth(truth, trace_dir=directory / "observations", manifest_path=manifest_path, split=split) if has_labels and truth.is_file() else None
        if not has_labels:
            manifest = _json(manifest_path)
            obsolete = [row for row in manifest["sessions"] if row.get("session_id") == session_id]
            bound_hashes = {row["sha256"] for row in review["source_fingerprints"]}
            obsolete_paths = []
            for row in obsolete:
                path = Path(row["ground_truth"])
                if not path.is_absolute():
                    path = _REPO_ROOT / path
                previous = _json(path)
                if previous.get("session_id") != session_id or {source["sha256"] for source in previous["source_videos"].values()} != bound_hashes:
                    raise ValueError("cannot withdraw benchmark truth bound to different source bytes")
                obsolete_paths.append(path)
            manifest["sessions"] = [row for row in manifest["sessions"] if row.get("session_id") != session_id]
            _write(manifest_path, manifest)
            for path in obsolete_paths:
                path.unlink(missing_ok=True)
            truth.unlink(missing_ok=True)
        receipts.append({"session_id": session_id, "benchmark_wired": wire is not None,
                         "aggregate_metrics": wire.get("aggregate_metrics") if wire else None})
    return {"sessions": receipts}


def finish_sessions(review_root: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    receipts = []
    for row in payload["sessions"]:
        session_id = str(row["session_id"])
        if not re.fullmatch(r"[A-Za-z0-9_-]+", session_id):
            raise ValueError("unsafe session id")
        path = review_root / session_id / "review.json"
        finish_review(path)
        receipts.append({"session_id": session_id, "state": _json(path)})
    archive = payload.get("archive")
    if archive:
        path = Path(str(archive))
        if path.parent == Path(tempfile.gettempdir()) and path.name.startswith("smartcampus-review-") and path.suffixes == [".tar", ".gz"]:
            path.unlink(missing_ok=True)
    return {"sessions": receipts}


def resolve_deferred_by_reason(
    review_root: Path,
    *,
    reason: str,
    resolution_reason: str,
    session_prefix: str = "",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Resolve active deferred intervals with one exact reason across a review root."""
    review_root = review_root.resolve()
    if not review_root.is_dir():
        raise FileNotFoundError(f"review root does not exist: {review_root}")
    reason = str(reason or "").strip()
    if not reason:
        raise ValueError("deferred reason must not be empty")
    resolution_reason = str(resolution_reason or "").strip()
    if not resolution_reason:
        raise ValueError("deferred resolution reason must not be empty")
    session_prefix = str(session_prefix or "").strip()
    if session_prefix and any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for char in session_prefix):
        raise ValueError(f"unsafe session prefix: {session_prefix!r}")

    matches: list[dict[str, Any]] = []
    for review_path in sorted(review_root.glob("*/review.json")):
        session_id = review_path.parent.name
        if session_prefix and not session_id.startswith(session_prefix):
            continue
        review = _json(review_path)
        for row in review.get("deferred_intervals") or []:
            if not isinstance(row, Mapping):
                continue
            if str(row.get("status") or "") != "deferred":
                continue
            if str(row.get("reason") or "") != reason:
                continue
            matches.append({
                "session_id": session_id,
                "review_path": str(review_path.resolve()),
                "defer_id": str(row.get("defer_id") or ""),
                "start_seconds": row.get("start_seconds"),
                "end_seconds": row.get("end_seconds"),
                "reason": reason,
            })

    receipts: list[dict[str, Any]] = []
    if not dry_run:
        for row in matches:
            receipt = resolve_defer_review(
                Path(str(row["review_path"])),
                defer_id=str(row["defer_id"]),
                reason=resolution_reason,
                release_claim=False,
            )
            receipts.append({
                "session_id": row["session_id"],
                "defer_id": row["defer_id"],
                "reused": bool(receipt.get("reused")),
                "reason_mismatch": bool(receipt.get("reason_mismatch")),
            })

    return {
        "review_root": str(review_root),
        "action": "resolve_deferred_by_reason",
        "reason": reason,
        "resolution_reason": resolution_reason,
        "session_prefix": session_prefix or None,
        "dry_run": bool(dry_run),
        "matched_count": len(matches),
        "matched_session_count": len({row["session_id"] for row in matches}),
        "resolved_count": 0 if dry_run else len(receipts),
        "reused_count": sum(bool(row.get("reused")) for row in receipts),
        "matches": matches,
        "receipts": receipts,
    }


def audit_review_state(
    review_root: Path,
    *,
    date: str | None = None,
    benchmark_manifest: Path | None = None,
) -> dict[str, Any]:
    """Audit canonical review state without depending on retained source recordings."""
    review_root = review_root.resolve()
    if not review_root.is_dir():
        raise FileNotFoundError(f"review root does not exist: {review_root}")
    date_prefix: str | None = None
    if date is not None:
        try:
            time.strptime(date, "%Y-%m-%d")
        except ValueError as exc:
            raise ValueError("date must use YYYY-MM-DD") from exc
        date_prefix = date.replace("-", "") + "_"

    certified_session_ids: set[str] = set()
    if benchmark_manifest is not None:
        benchmark_manifest = benchmark_manifest.resolve()
        if not benchmark_manifest.is_file():
            raise FileNotFoundError(f"benchmark manifest does not exist: {benchmark_manifest}")
        manifest = _json(benchmark_manifest)
        certified_session_ids = {
            str(row.get("session_id") or "").strip()
            for row in (manifest.get("sessions") or [])
            if isinstance(row, Mapping) and str(row.get("session_id") or "").strip()
        }

    active_claims = _active_review_claims(review_root)
    rows: list[dict[str, Any]] = []
    for session_dir in sorted(review_root.iterdir(), key=lambda path: path.name):
        session_id = session_dir.name
        if not session_dir.is_dir() or CANONICAL_REVIEW_SESSION_RE.fullmatch(session_id) is None:
            continue
        if date_prefix and not session_id.startswith(date_prefix):
            continue
        review_path = session_dir / "review.json"
        if not review_path.is_file():
            rows.append({
                "session_id": session_id,
                "state": "missing_review_json",
                "zero_state": True,
                "active_defer_count": 0,
                "active_claim": session_id in active_claims,
                "selection_integrity": None,
            })
            continue
        try:
            review = _json(review_path)
        except (OSError, ValueError, TypeError) as exc:
            rows.append({
                "session_id": session_id,
                "state": "invalid_review_json",
                "error": str(exc),
                "zero_state": True,
                "active_defer_count": 0,
                "active_claim": session_id in active_claims,
                "selection_integrity": None,
            })
            continue

        findings = [
            row for row in (review.get("findings") or [])
            if isinstance(row, Mapping) and row.get("status") == "reviewed"
        ]
        reviewed_intervals = [
            row for row in (review.get("reviewed_intervals") or [])
            if isinstance(row, Mapping)
        ]
        deferred = [
            row for row in (review.get("deferred_intervals") or [])
            if isinstance(row, Mapping)
        ]
        active_deferred = [row for row in deferred if row.get("status") == "deferred"]
        resolved_deferred = [row for row in deferred if row.get("status") == "resolved"]
        retractions = [
            row for row in (review.get("retractions") or [])
            if isinstance(row, Mapping)
        ]
        review_meta = review.get("review") if isinstance(review.get("review"), Mapping) else {}
        selection_integrity = str(review_meta.get("selection_integrity") or "").strip() or None
        zero_state = not findings and not reviewed_intervals and not deferred and not retractions
        state = (
            "zero_state" if zero_state
            else "active_deferred" if active_deferred
            else "reviewed" if findings or reviewed_intervals
            else "terminalized"
        )
        rows.append({
            "session_id": session_id,
            "state": state,
            "finding_count": len(findings),
            "reviewed_interval_count": len(reviewed_intervals),
            "active_defer_count": len(active_deferred),
            "resolved_defer_count": len(resolved_deferred),
            "terminal_source_unavailable_count": sum(
                row.get("reason") == "source_unavailable"
                and "terminal unknown" in str(row.get("resolution_reason") or "").lower()
                for row in resolved_deferred
            ),
            "retraction_count": len(retractions),
            "selection_integrity": selection_integrity,
            "zero_state": zero_state,
            "active_claim": session_id in active_claims,
        })

    session_ids = {row["session_id"] for row in rows}
    claims = [
        {
            "session_id": session_id,
            "owner": str(claim.get("owner") or ""),
            "expires_at_unix": float(claim.get("expires_at_unix") or 0.0),
        }
        for session_id, claim in sorted(active_claims.items())
        if session_id in session_ids
    ]
    zero_state = [row["session_id"] for row in rows if row.get("zero_state")]
    active_deferrals = [
        {"session_id": row["session_id"], "count": row["active_defer_count"]}
        for row in rows if row.get("active_defer_count")
    ]
    certified_legacy_provenance = [
        row["session_id"] for row in rows
        if not row.get("selection_integrity")
        and row.get("state") not in {"missing_review_json", "invalid_review_json"}
        and row["session_id"] in certified_session_ids
    ]
    missing_provenance = [
        row["session_id"] for row in rows
        if not row.get("selection_integrity")
        and row.get("state") not in {"missing_review_json", "invalid_review_json"}
        and row["session_id"] not in certified_session_ids
    ]
    invalid = [
        row["session_id"] for row in rows
        if row.get("state") in {"missing_review_json", "invalid_review_json"}
    ]
    incomplete = sorted(set(
        zero_state
        + [row["session_id"] for row in active_deferrals]
        + [row["session_id"] for row in claims]
        + missing_provenance
        + invalid
    ))
    return {
        "review_root": str(review_root),
        "date": date,
        "canonical_session_count": len(rows),
        "zero_state_session_ids": zero_state,
        "active_deferrals": active_deferrals,
        "active_claims": claims,
        "certified_legacy_provenance_session_ids": certified_legacy_provenance,
        "missing_provenance_session_ids": missing_provenance,
        "invalid_session_ids": invalid,
        "incomplete_session_ids": incomplete,
        "complete": not incomplete,
        "rows": rows,
    }


def _review_interval_covers(
    intervals: Sequence[Mapping[str, Any]],
    *,
    start_seconds: float,
    end_seconds: float,
) -> bool:
    return any(
        float(row.get("start_seconds", math.inf)) <= start_seconds
        and float(row.get("end_seconds", -math.inf)) >= end_seconds
        for row in intervals
    )


def promote_passage_review(
    review_path: Path,
    output_path: Path,
    *,
    require_provenance: bool = False,
) -> dict[str, Any]:
    """Freeze reviewed video-harness findings into source-bound Passage truth.

    The review remains the authority for labels. This helper only validates the
    already-reviewed intervals, binds them to the exact paired video bytes, and
    converts the small common schema into Passage's installed-evaluation schema.
    It never infers direction or expands sparse review into whole-session truth.
    """

    review = _json(review_path)
    review_provenance = review.get("review") if isinstance(review.get("review"), Mapping) else {}
    if require_provenance:
        missing = [
            key for key in ("reviewer_kind", "candidate_output_opened_before_truth", "selection_integrity")
            if key not in review_provenance
        ]
        if missing:
            raise ValueError(
                "Passage promotion requires explicit review provenance; missing: " + ", ".join(missing)
            )
        if not str(review_provenance.get("reviewer_kind") or "").strip():
            raise ValueError("Passage promotion requires a non-empty reviewer_kind")
        if not str(review_provenance.get("selection_integrity") or "").strip():
            raise ValueError("Passage promotion requires a non-empty selection_integrity")
    session_raw = str(review.get("session") or "").strip()
    if not session_raw:
        raise ValueError("review.json is missing session")
    session = Path(session_raw).expanduser().resolve()
    if not session.is_dir():
        raise FileNotFoundError(f"review session is missing: {session}")

    expected_fingerprints = review.get("source_fingerprints")
    if not isinstance(expected_fingerprints, list) or not expected_fingerprints:
        raise ValueError("review.json is missing source_fingerprints")
    actual_fingerprints = _packet_source_fingerprints(session, mode="blind")
    if expected_fingerprints != actual_fingerprints:
        raise ValueError("review source bytes changed; rebuild/review before Passage promotion")

    videos = _session_videos(session)
    by_role = {
        ("inside" if "INSIDE" in label else "outside"): path
        for label, path in videos
    }
    if set(by_role) != {"inside", "outside"}:
        raise ValueError("Passage promotion requires one inside and one outside video")
    probes = {role: _probe(path) for role, path in by_role.items()}
    if probes["inside"]["frame_count"] != probes["outside"]["frame_count"]:
        raise ValueError("Passage promotion requires paired videos with equal frame count")
    if abs(float(probes["inside"]["fps"]) - float(probes["outside"]["fps"])) > 1e-6:
        raise ValueError("Passage promotion requires paired videos with equal FPS")

    manifest_path = session / "manifest.json"
    recording = _json(manifest_path) if manifest_path.is_file() else {}
    audit_marked = (session / VALIDATION_AUDIT_MARKER).is_file()
    audit_claimed = (recording.get("metadata") or {}).get("validation_audit") is True
    audit_capture = None
    if audit_marked or audit_claimed:
        timing = recording.get("timing") or {}
        timing_name = str(timing.get("index_file") or "timing.jsonl")
        timing_path = session / timing_name
        cadence = measured_source_cadence(load_timing_rows(session, recording))
        audit_capture = {
            "marker_present": audit_marked,
            "manifest_declared": audit_claimed,
            "timing_index_sha256": _sha256(timing_path) if timing_path.is_file() else None,
            "source_cadence": cadence,
        }

    reviewed_intervals = review.get("reviewed_intervals") or []
    if not isinstance(reviewed_intervals, list):
        raise ValueError("reviewed_intervals must be a list")
    findings = review.get("findings") or []
    if not isinstance(findings, list):
        raise ValueError("findings must be a list")
    reviewed = [row for row in findings if isinstance(row, Mapping) and row.get("status") == "reviewed"]
    if not reviewed:
        raise ValueError("Passage promotion requires at least one status=reviewed finding")

    event_ids: set[str] = set()
    events: list[dict[str, Any]] = []
    hard_negatives: list[dict[str, Any]] = []
    for row in reviewed:
        case_id = str(row.get("case_id") or "").strip()
        if not case_id:
            raise ValueError("reviewed finding is missing case_id")
        if case_id in event_ids:
            raise ValueError(f"duplicate reviewed case_id: {case_id}")
        event_ids.add(case_id)
        if str(row.get("camera_role") or "both") != "both":
            raise ValueError(
                f"Passage promotion requires both-camera review: case_id={case_id}"
            )
        start = float(row.get("start_seconds"))
        end = float(row.get("end_seconds"))
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            raise ValueError(f"invalid reviewed interval: case_id={case_id}")
        if not _review_interval_covers(reviewed_intervals, start_seconds=start, end_seconds=end):
            raise ValueError(
                f"reviewed finding is not covered by reviewed_intervals: case_id={case_id}"
            )
        truth = str(row.get("truth") or "")
        notes = str(row.get("notes") or "").strip()
        if truth == "no_crossing":
            hard_negatives.append(
                {
                    "start_seconds": start,
                    "end_seconds": end,
                    "description": notes or case_id,
                    **({"details": row["details"]} if "details" in row else {}),
                }
            )
            continue
        if truth != "crossing":
            raise ValueError(f"unknown reviewed truth for {case_id}: {truth!r}")
        direction = str(row.get("direction") or "")
        if direction not in {"entry", "exit"}:
            raise ValueError(
                f"crossing finding requires explicit direction entry|exit: case_id={case_id}"
            )
        for person in range(int(row.get("count", 1))):
            events.append({
                "event_id": case_id if row.get("count", 1) == 1 else f"{case_id}:p{person + 1:02d}",
                "direction": direction,
                "start_seconds": start,
                "end_seconds": end,
                **({"description": notes} if notes else {}),
                **({"details": row["details"]} if "details" in row else {}),
            })

    truth_review = {
        "kind": "video_agent_review",
        "source_review": str(review_path.resolve()),
        "limits": "Only promoted reviewed findings are certified. Unreviewed spans are not claimed event-free.",
    }
    for key in (
        "reviewer",
        "reviewer_kind",
        "candidate_output_opened_before_truth",
        "selection_integrity",
    ):
        if key in review_provenance:
            truth_review[key] = review_provenance[key]

    truth = {
        "schema_version": 1,
        "session_id": session.name,
        "timebase": {
            "mode": "paired_media_time",
            "master_camera": "inside",
            "master_file": by_role["inside"].name,
            "note": "Paired recorder media. Truth is limited to explicitly reviewed findings promoted from video review.",
        },
        "review": truth_review,
        "source_videos": {
            role: {
                "frames": int(probes[role]["frame_count"]),
                "fps": float(probes[role]["fps"]),
                "sha256": _sha256(by_role[role]),
            }
            for role in ("inside", "outside")
        },
        "events": events,
        "hard_negative_intervals": hard_negatives,
    }
    if audit_capture is not None:
        truth["audit_capture"] = audit_capture
    if output_path.exists():
        existing = _json(output_path)
        for key in ("session_id", "source_videos", "timebase"):
            if existing.get(key) != truth.get(key):
                raise ValueError(f"cannot revise Passage truth bound to different {key}: {output_path}")
        if existing.get("audit_capture") != truth.get("audit_capture"):
            raise ValueError(f"cannot revise Passage truth bound to different audit_capture: {output_path}")
        if existing == truth:
            return truth
    _write(output_path, truth)
    return truth


def freeze_recording_observations(session: Path, truth_path: Path, output_dir: Path) -> dict[str, Any]:
    """Retain anonymous, source-bound observations once, without rerunning perception."""
    truth = _json(truth_path)
    manifest = _json(session / "manifest.json")
    if truth["session_id"] != session.name:
        raise ValueError("recorded observation session differs from reviewed truth")
    samples_path = session / str(manifest["samples_file"])
    sources = truth["source_videos"]
    frames = int(sources["inside"]["frames"])
    if int(sources["outside"]["frames"]) != frames or int(manifest["paired_samples"]) != frames:
        raise ValueError("recorded observations do not match the reviewed paired frames")
    output_dir.mkdir(parents=True, exist_ok=True)
    tracks_keys = ("track_id", "bbox", "confidence", "pose_keypoints", "track_association")
    paths = {slot: output_dir / f"camera_{slot}.samples.jsonl.gz" for slot in ("A", "B")}
    handles = {slot: gzip.open(path.with_suffix(".tmp.gz"), "wt", encoding="utf-8") for slot, path in paths.items()}
    count = 0
    origin = None
    try:
        with open_jsonl_text(samples_path) as samples:
            for line in samples:
                if not line.strip():
                    continue
                sample = loads_person_sample(line)
                if int(sample["sample_index"]) != count:
                    raise ValueError("recorded observations are not contiguous")
                if origin is None:
                    origin = min(int(sample[slot]["captured_at_ns"]) for slot in ("A", "B"))
                for slot in ("A", "B"):
                    camera = sample[slot]
                    stream = sample["tracks"][slot]
                    tracks = [{**{key: track[key] for key in tracks_keys if key in track},
                               "frame_index": count}
                              for track in stream.get("tracks") or []]
                    row = {"sample_index": count,
                           slot: {"frame_index": count, "source_frame_index": camera["frame_index"],
                                  "captured_at_ns": int(camera["captured_at_ns"]) - origin,
                                  "engine_run_id": camera.get("engine_run_id"),
                                  "tracker_lifecycle": camera.get("tracker_lifecycle")},
                           "tracks": {slot: {"frame_index": count, "frame_size": stream["frame_size"], "tracks": tracks}}}
                    for key in ("detections", "recording_available", "recording_unavailable_reason", "detector_signal"):
                        if key in camera:
                            row[slot][key] = camera[key]
                    handles[slot].write(json.dumps(row, separators=(",", ":")) + "\n")
                count += 1
    finally:
        for handle in handles.values():
            handle.close()
    if count != frames:
        raise ValueError("recorded observations are incomplete for the reviewed source")
    cameras = {}
    for slot, path in paths.items():
        path.with_suffix(".tmp.gz").replace(path)
        cameras[slot] = {"source_frames": count, "trace_file": path.name, "sha256": _sha256(path)}
    report = {"session_id": truth["session_id"], "origin": "recorded_person_metadata",
              "sources": sources, "cameras": cameras,
              "recording_sidecar_sha256": _sha256(samples_path),
              "capture_origin_ns": origin, "frame_count": count,
              "timing": {"truth_timebase": "paired_media_time", "observation_timebase": "relative_capture_time"}}
    if "audit_capture" in truth:
        report["audit_capture"] = truth["audit_capture"]
    _write(output_dir / "report.json", report)
    return report


def wire_passage_benchmark_truth(
    truth_path: Path,
    *,
    source_dir: Path | None = None,
    trace_dir: Path | None = None,
    manifest_path: Path,
    ground_truth_dir: Path | None = None,
    split: str = "diagnostic",
) -> dict[str, Any]:
    """Wire one already-frozen review into the canonical benchmark inventory.

    This is bookkeeping only. It never creates labels or changes reviewed truth.
    Aggregate eligibility is derived from frozen provenance plus source FPS.
    """
    if split not in {"diagnostic", "heldout"}:
        raise ValueError("unsupported review split")
    truth_path = truth_path.resolve()
    source_dir = source_dir.resolve() if source_dir is not None else None
    trace_dir = trace_dir.resolve() if trace_dir is not None else None
    manifest_path = manifest_path.resolve()
    if not truth_path.is_file():
        raise FileNotFoundError(truth_path)
    truth = _json(truth_path)
    session_id = str(truth.get("session_id") or "").strip()
    if not session_id:
        raise ValueError("frozen Passage truth is missing session_id")
    if not (truth.get("events") or truth.get("hard_negative_intervals")):
        raise ValueError("benchmark wiring requires at least one reviewed event or hard negative")
    manifest = _json(manifest_path)
    sessions = manifest.get("sessions")
    if not isinstance(sessions, list):
        raise ValueError("benchmark manifest sessions must be a list")
    existing = next((item for item in sessions if isinstance(item, Mapping) and item.get("session_id") == session_id), None)

    source_contract = truth.get("source_videos") or {}
    if trace_dir is not None:
        report = _json(trace_dir / "report.json")
        if report.get("origin") != "recorded_person_metadata" or report.get("session_id") != session_id:
            raise ValueError("benchmark observation binding differs from frozen truth")
        if report.get("sources") != source_contract:
            raise ValueError("benchmark observation sources differ from frozen truth")
        for slot in ("A", "B"):
            camera = report["cameras"][slot]
            if _sha256(trace_dir / camera["trace_file"]) != camera["sha256"]:
                raise ValueError("benchmark observation bytes changed after freezing")
    else:
        if source_dir is None or not source_dir.is_dir() or source_dir.name != session_id:
            raise ValueError("benchmark wiring requires the session's bound observations or source videos")
        videos = _session_videos(source_dir)
        by_role = {
            ("inside" if "INSIDE" in label else "outside"): path
            for label, path in videos
        }
        if set(by_role) != {"inside", "outside"}:
            raise ValueError("benchmark source requires one inside and one outside video")
        source_contract = truth.get("source_videos") if isinstance(truth.get("source_videos"), Mapping) else {}
        for role in ("inside", "outside"):
            expected = source_contract.get(role) if isinstance(source_contract.get(role), Mapping) else {}
            actual = _probe(by_role[role])
            digest = _sha256(by_role[role])
            if digest != str(expected.get("sha256") or ""):
                raise ValueError(f"{session_id}: {role} benchmark source hash differs from frozen truth")
            if int(actual["frame_count"]) != int(expected.get("frames") or -1):
                raise ValueError(f"{session_id}: {role} benchmark source frame count differs from frozen truth")
            if not math.isclose(float(actual["fps"]), float(expected.get("fps") or 0.0), rel_tol=0.0, abs_tol=1e-6):
                raise ValueError(f"{session_id}: {role} benchmark source FPS differs from frozen truth")

    review = truth.get("review") if isinstance(truth.get("review"), Mapping) else {}
    candidate_hidden = review.get("candidate_output_opened_before_truth") is False
    selection = str(review.get("selection_integrity") or "")
    candidate_blind = selection.startswith("candidate_blind")
    min_fps = min(float((source_contract[role] or {}).get("fps") or 0.0) for role in ("inside", "outside"))
    audit_capture = truth.get("audit_capture") if isinstance(truth.get("audit_capture"), Mapping) else None
    measured_min_fps = verified_audit_source_fps(audit_capture) if audit_capture is not None else None
    audit_eligible = (
        measured_min_fps >= 10.0 if measured_min_fps is not None
        else audit_capture is None and min_fps >= 10.0  # historical non-audit regression suite
    )
    aggregate = bool(candidate_hidden and candidate_blind and audit_eligible)

    suffix = "blind" if candidate_hidden and candidate_blind else "reviewed"
    truth_root = (
        ground_truth_dir.resolve()
        if ground_truth_dir is not None
        else manifest_path.parent
    )
    canonical_truth = truth_root / f"passage_{session_id}_{suffix}.json"
    if existing is not None:
        canonical_truth = Path(existing["ground_truth"])
        if not canonical_truth.is_absolute():
            canonical_truth = _REPO_ROOT / canonical_truth
    if canonical_truth.is_file():
        prior = _json(canonical_truth)
        for key in ("session_id", "source_videos"):
            if prior.get(key) != truth.get(key):
                raise ValueError(f"cannot revise canonical truth bound to different {key}: {canonical_truth}")
        for key in ("mode", "master_camera", "master_file"):
            if prior.get("timebase", {}).get(key) != truth.get("timebase", {}).get(key):
                raise ValueError(f"cannot revise canonical truth bound to different timebase {key}: {canonical_truth}")
    if existing is not None and not existing.get("aggregate_metrics", True):
        aggregate = False

    tags = ["field", "reviewed"]
    if candidate_blind:
        tags.append("blind_review")
    if candidate_hidden:
        tags.append("candidate_output_hidden")
    if truth.get("events"):
        directions = {str(row.get("direction") or "") for row in truth.get("events") or [] if isinstance(row, Mapping)}
        for direction in ("entry", "exit"):
            if direction in directions:
                tags.append(direction)
    if truth.get("hard_negative_intervals"):
        tags.append("hard_negative")
    tags.append("native_rate_source" if audit_eligible else "low_rate_source")
    if audit_capture is not None:
        tags.append("independent_audit" if audit_eligible else "unqualified_audit")

    source_rel = f"{REVIEW_OUTPUT_RELATIVE}/benchmark_sources/{session_id}"
    trace_rel = (trace_dir.relative_to(_REPO_ROOT).as_posix() if trace_dir is not None and trace_dir.is_relative_to(_REPO_ROOT)
                 else str(trace_dir) if trace_dir is not None else f"{REVIEW_OUTPUT_RELATIVE}/replays/{session_id}")
    try:
        truth_rel = canonical_truth.relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        truth_rel = str(canonical_truth)
    row: dict[str, Any] = {
        "session_id": session_id,
        "split": split,
        "aggregate_metrics": aggregate,
        **({"source_dir": source_rel} if trace_dir is None else {"evidence_origin": "recorded_person_metadata"}),
        "trace_dir": trace_rel,
        "ground_truth": truth_rel,
        "source_tags": tags,
    }
    if not aggregate:
        reasons = []
        if not candidate_hidden:
            reasons.append("candidate output was not confirmed hidden before truth")
        if not candidate_blind:
            reasons.append("selection provenance was not candidate-blind")
        if min_fps < 10.0:
            reasons.append(f"source rate {min_fps:g} FPS is below the 10 FPS aggregate floor")
        if audit_capture is not None and not audit_eligible:
            reasons.append("audit marker, manifest and measured per-camera source rate did not qualify")
        if existing is not None and not existing.get("aggregate_metrics", True):
            reasons.append("existing source retains its diagnostic selection provenance")
        row["aggregation_note"] = "; ".join(reasons) or "diagnostic-only reviewed truth"

    if existing is not None:
        _write(canonical_truth, truth)
        changed = any(existing.get(key) != value for key, value in row.items() if key != "split")
        existing.update({key: value for key, value in row.items() if key != "split"})
        if aggregate:
            existing.pop("aggregation_note", None)
        if trace_dir is not None:
            existing.pop("source_dir", None)
        _write(manifest_path, manifest)
        return {
            "session_id": session_id,
            "aggregate_metrics": bool(existing.get("aggregate_metrics", True)),
            "ground_truth": str(existing.get("ground_truth")),
            "reused": not changed,
        }
    _write(canonical_truth, truth)
    sessions.append(row)
    _write(manifest_path, manifest)
    return {
        "session_id": session_id,
        "aggregate_metrics": aggregate,
        "ground_truth": truth_rel,
        "reused": False,
    }


def zoom(
    session: Path,
    output_dir: Path,
    *,
    start_seconds: float,
    end_seconds: float,
    center_seconds: float | None = None,
    frame_budget: int = 16,
    focus_seconds: float = 2.0,
    columns: int = 0,
    camera_width: int = 420,
    include_metadata: bool = False,
    fps_ceiling: float = 5.0,
    sample_fps: float | None = None,
    camera: str = "both",
) -> dict[str, Any]:
    """Start sparse, refine changing intervals, and leave unused image budget unused."""
    videos = _session_videos(session, camera)
    probes = [_probe(path) for _, path in videos]
    end_seconds = min(end_seconds, min(float(probe["duration_seconds"]) for probe in probes))
    ceiling = min(fps_ceiling, min(float(probe["fps"]) for probe in probes))
    if (not all(math.isfinite(v) for v in (start_seconds, end_seconds, ceiling, focus_seconds))
            or start_seconds < 0 or end_seconds <= start_seconds or ceiling <= 0 or focus_seconds <= 0):
        raise ValueError("invalid inspection interval or cadence")
    if not 2 <= frame_budget <= 64:
        raise ValueError("frame_budget must be between 2 and 64")
    duration = end_seconds - start_seconds
    if sample_fps is not None:
        if not math.isfinite(sample_fps) or sample_fps <= 0:
            raise ValueError("--fps must be finite and positive")
        rate = min(sample_fps, min(float(probe["fps"]) for probe in probes))
        if math.ceil(duration * rate) + 1 > frame_budget:
            times = np.linspace(start_seconds, end_seconds, frame_budget).tolist()
        else:
            times = np.arange(start_seconds, end_seconds, 1.0 / rate).tolist() + [end_seconds]
        sampling = {"method": "explicit_fps_bounded_by_frames", "requested_fps": sample_fps}
    else:
        coarse = np.linspace(start_seconds, end_seconds,
                             min(frame_budget, max(2, math.ceil(duration) + 1))).tolist()
        frames = _sample_camera_frames(videos, coarse, 160)
        scores = [max(_localized_motion(camera[i - 1], camera[i]) for camera in frames)
                  for i in range(1, len(coarse))]
        times, sampling = _motion_sample_times(coarse, scores, frame_budget=frame_budget,
                                              fps_ceiling=ceiling, center_seconds=center_seconds,
                                              focus_seconds=focus_seconds)
    rendered = storyboard(
        session,
        output_dir,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        sample_fps=1.0,
        sample_times=times,
        tiles_per_page=min(8, frame_budget),
        columns=columns,
        camera_width=camera_width,
        include_metadata=include_metadata,
        camera=camera,
    )
    rendered["adaptive_sampling"] = {
        "center_seconds": round((start_seconds + end_seconds) / 2.0 if center_seconds is None else center_seconds, 6),
        "frame_budget": frame_budget,
        "focus_seconds": focus_seconds,
        "sample_times": times,
        **sampling,
    }
    _write(output_dir / "index.json", rendered)
    return rendered


def _motion_sample_times(
    coarse: Sequence[float], scores: Sequence[float], *, frame_budget: int,
    fps_ceiling: float, center_seconds: float | None = None, focus_seconds: float = 2.0,
) -> tuple[list[float], dict[str, Any]]:
    """Spend images where pixels change, keeping endpoints of quiet context.

    The 0.035 probe scale is the existing review activity locator, not a Passage
    decision threshold. Reliability/absence claims still require separate review.
    """
    if len(scores) != len(coarse) - 1 or len(coarse) < 2:
        raise ValueError("motion scores must align with probe intervals")
    selected = {round(coarse[0], 6), round(coarse[-1], 6)}
    candidates: dict[float, float] = {}
    intervals = []
    for start, end, score in zip(coarse[:-1], coarse[1:], scores, strict=True):
        rate = min(fps_ceiling, 1.0 + int(score / 0.035)) if score >= 0.035 else 0.0
        intervals.append({"start_seconds": start, "end_seconds": end,
                          "change_score": round(score, 6), "target_fps": rate})
        if not rate:
            continue
        count = max(2, int((end - start) * rate) + 1)
        for value in np.linspace(start, end, count):
            time = round(float(value), 6)
            near_center = center_seconds is not None and abs(time - center_seconds) <= focus_seconds / 2
            weight = score + (1.0 if time in {round(start, 6), round(end, 6)} else 0.0)
            candidates[time] = max(candidates.get(time, 0), weight + (0.1 if near_center else 0))
    ranked = sorted(set(candidates) - selected, key=lambda value: (-candidates[value], value))
    selected.update(ranked[:max(0, frame_budget - len(selected))])
    return sorted(selected), {
        "method": "1fps_probe_then_motion_refinement", "fps_ceiling": fps_ceiling,
        "probe_intervals": intervals,
        "quiet_intervals": sum(row["target_fps"] == 0 for row in intervals),
        "note": "Unused budget stays unused. Quiet spans are summarized by context endpoints, not certified empty. Use --fps to override for an ambiguous event.",
    }


def _inspection_ranges(
    session: Path, segments: Sequence[Mapping[str, Any]], *, camera: str,
    sample_fps: float | None, frame_budget: int,
) -> list[dict[str, Any]]:
    """Small review recipe: one range, camera, cadence, and image limit per row."""
    if not isinstance(segments, list) or not 1 <= len(segments) <= 16:
        raise ValueError("--segments must be a JSON list of 1 to 16 ranges")
    result = []
    for row in segments:
        if not isinstance(row, Mapping) or set(row) - {"seconds", "frame_range", "camera", "fps", "max_frames"}:
            raise ValueError("range fields are seconds or frame_range, camera, fps, max_frames")
        if ("seconds" in row) == ("frame_range" in row):
            raise ValueError("each range needs exactly one of seconds or frame_range")
        selected_camera = row.get("camera", camera)
        reference = _probe(_session_videos(session, selected_camera)[0][1])
        values = row.get("seconds", row.get("frame_range"))
        if not isinstance(values, list) or len(values) != 2:
            raise ValueError("range must contain [start, end]")
        start, end = map(float, values)
        if not math.isfinite(start) or not math.isfinite(end) or end < start:
            raise ValueError("range must be finite and ordered")
        if "frame_range" in row:
            if start != int(start) or end != int(end) or start < 1 or end > reference["frame_count"]:
                raise ValueError("frame_range is 1-based inclusive within the selected video (inside reference for both)")
            start = (start - 1) / reference["fps"]
            end = max((end - 1) / reference["fps"], start + 1e-6)
        elif start < 0 or end <= start:
            raise ValueError("seconds must be non-negative with end after start")
        budget = row.get("max_frames", frame_budget)
        if not isinstance(budget, int) or not 2 <= budget <= 64:
            raise ValueError("max_frames must be an integer within 2..64")
        fps = row.get("fps", sample_fps)
        native_fps = (
            isinstance(fps, str) and fps.strip().lower() == "native"
        ) or fps == -1.0
        if native_fps:
            fps = float(reference["fps"])
        if fps is not None and (not isinstance(fps, (float, int)) or not math.isfinite(fps) or fps <= 0):
            raise ValueError("fps must be positive, 'native', or null for automatic sparse review")
        result.append({"start_seconds": start, "end_seconds": end, "camera": selected_camera,
                       "sample_fps": fps, "frame_budget": budget, "native_fps": native_fps})
    return result



def exhaustive_review(
    session: Path,
    output_dir: Path,
    *,
    sample_fps: float = 8.0,
    max_frames_per_chunk: int = 64,
    camera_width: int = 560,
    columns: int = 0,
    tiles_per_page: int = 12,
    camera: str = "both",
) -> dict[str, Any]:
    """Render an entire short recording as bounded synchronized pixel evidence."""
    if sample_fps <= 0:
        raise ValueError("sample_fps must be positive")
    if not 8 <= max_frames_per_chunk <= 64:
        raise ValueError("max_frames_per_chunk must be between 8 and 64")
    if camera_width < 120 or columns < 0 or tiles_per_page <= 0:
        raise ValueError("invalid exhaustive-review layout")
    session = session.resolve()
    output_dir = output_dir.resolve()
    videos = _session_videos(session, camera)
    probes = [_probe(path) for _, path in videos]
    duration = min(float(row["duration_seconds"]) for row in probes)
    if duration <= 0:
        raise RuntimeError(f"session has no usable duration: {session}")
    source_fingerprints = _packet_source_fingerprints(
        session,
        mode="blind",
        cache_dir=output_dir,
    )
    chunk_span = max(1.0 / sample_fps, (max_frames_per_chunk - 1) / sample_fps)
    chunks: list[dict[str, Any]] = []
    start = 0.0
    index = 1
    while start < duration - 1e-6:
        end = min(duration, start + chunk_span)
        rendered = storyboard(
            session,
            output_dir / "chunks" / f"C{index:03d}",
            start_seconds=start,
            end_seconds=end,
            sample_fps=sample_fps,
            tiles_per_page=tiles_per_page,
            columns=columns,
            camera_width=camera_width,
            include_metadata=False,
            camera=camera,
        )
        chunks.append({
            "chunk_id": f"C{index:03d}",
            "start_seconds": round(start, 6),
            "end_seconds": round(end, 6),
            "sample_count": int(rendered["summary"]["sample_count"]),
            "pages": rendered["pages"],
        })
        if end >= duration - 1e-6:
            break
        start = end
        index += 1
    source_fps = min(float(row["fps"]) for row in probes)
    source_frame_counts = {
        label[0]: int(probe["frame_count"])
        for (label, _), probe in zip(videos, probes, strict=True)
    }
    rendered_indices: dict[str, set[int]] = {side: set() for side in source_frame_counts}
    for chunk in chunks:
        for page in chunk["pages"]:
            for frame in page.get("frames") or []:
                for side, ref in (frame.get("cameras") or {}).items():
                    if side in rendered_indices and isinstance(ref, Mapping):
                        rendered_indices[side].add(int(ref["frame_index"]))
    every_saved_frame_rendered = all(
        len(rendered_indices[side]) == count
        and (not rendered_indices[side] or min(rendered_indices[side]) == 0)
        and (not rendered_indices[side] or max(rendered_indices[side]) == count - 1)
        for side, count in source_frame_counts.items()
    )
    result = {
        "schema_version": 2,
        "review_version": REVIEW_VERSION,
        "purpose": "candidate-blind exhaustive synchronized pixel review",
        "mode": "blind",
        "session": str(session),
        "source_fingerprints": source_fingerprints,
        "parameters": {
            "sample_fps": sample_fps,
            "max_frames_per_chunk": max_frames_per_chunk,
            "camera_width": camera_width,
            "columns": columns,
            "tiles_per_page": tiles_per_page,
            "camera": camera,
        },
        "summary": {
            "duration_seconds": round(duration, 6),
            "chunk_count": len(chunks),
            "sample_count": sum(int(row["sample_count"]) for row in chunks),
            "full_span_rendered": True,
            "every_saved_frame_rendered": every_saved_frame_rendered,
            "unique_saved_frames_rendered": {
                side: len(values) for side, values in rendered_indices.items()
            },
            "source_frame_counts": source_frame_counts,
            "source_fps": round(source_fps, 6),
            "sampling_step_seconds": round(1.0 / sample_fps, 6),
        },
        "chunks": chunks,
        "review_path": _review_draft(output_dir, session, source_fingerprints, mode="blind"),
        "index_path": str((output_dir / "index.json").resolve()),
        "evidence_warning": (
            "Every sampled timestamp is pixel-grounded and Passage/identity outputs are hidden. "
            + (
                "Every saved frame is present in the rendered evidence. A reviewer must still inspect the pages before claiming review coverage."
                if every_saved_frame_rendered
                else "Some saved frames are absent from the rendered evidence. Do not claim every-frame review coverage."
            )
        ),
    }
    _write(output_dir / "index.json", result)
    return result


def _focused_next_action(focus: Sequence[Mapping[str, Any]]) -> str:
    if any(bool(row.get("native_fps")) for row in focus):
        return (
            "Native saved-frame evidence is rendered. If the synchronized pixels are decisive, label only the inspected interval. "
            "If not, tighten the time range or isolate one camera before adding more evidence."
        )
    if any(str(row.get("visual_kind")) == "trail" for row in focus):
        return (
            "Trail is for motion localization. Once the interesting seconds are known, rerun that short range with auto/timeline; "
            "use --fps 8 for ambiguity and --fps native only for final proof."
        )
    dense_fps = [
        float(row["sample_fps"])
        for row in focus
        if str(row.get("visual_kind")) == "sheet"
        and isinstance(row.get("sample_fps"), (int, float))
    ]
    if dense_fps and max(dense_fps) >= 8.0:
        return (
            "Dense chronology is rendered. If the crossing/no-crossing decision is clear, label it. "
            "Escalate only the remaining ambiguous subspan to --fps native."
        )
    if dense_fps:
        return (
            "Focused chronology is rendered. If ambiguity remains, rerun only that subspan with --fps 8; "
            "reserve --fps native for the final unresolved transition."
        )
    return (
        "Timeline is the first look. If ambiguity remains, rerun the same range with --fps 8; "
        "for final every-saved-frame proof use --fps native. Record only the interval actually inspected."
    )

def packet(
    session: Path,
    output_dir: Path,
    *,
    mode: str = "discovery",
    signals: Sequence[str] = DEFAULT_SIGNALS,
    overview_fps: float | None = None,
    overview_frames: int = 8,
    focus_fps: float = 5.0,
    max_windows: int = 8,
    max_contrast_windows: int = 3,
    blind_activity_fps: float = 2.0,
    blind_activity_threshold: float = 0.035,
    max_focus_frames: int = 24,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
    center_seconds: float | None = None,
    frame_budget: int = 8,
    focus_seconds: float = 2.0,
    sample_fps: float | None = None,
    camera: str = "both",
    camera_width: int = 420,
    columns: int = 0,
    view: str = "auto",
    segments: Sequence[Mapping[str, Any]] | None = None,
    selection_integrity: str | None = None,
) -> dict[str, Any]:
    """Build one bounded coarse-to-fine packet for an agent.

    Discovery mode may use full saved model metadata. Blind mode uses only
    candidate-independent person-stack sidecars plus pixels; Passage and identity
    outputs remain hidden. Sampling is navigation, never negative truth.
    """
    session = session.resolve()
    output_dir = output_dir.resolve()
    videos = _session_videos(session, camera)
    probes = [_probe(path) for _, path in videos]
    duration = min(float(probe["duration_seconds"]) for probe in probes)
    native_requested = sample_fps == -1.0
    if native_requested:
        sample_fps = min(float(probe["fps"]) for probe in probes)
    if mode not in {"discovery", "blind"}:
        raise ValueError("mode must be discovery or blind")
    if mode == "discovery" and (selection_integrity or "").strip().startswith("candidate_blind"):
        raise ValueError("candidate-blind selection requires blind inspection")
    if view not in {"auto", "timeline", "sheet", "trail", "both"}:
        raise ValueError("view must be auto, timeline, sheet, trail, or both")
    if camera_width < 120 or columns < 0:
        raise ValueError("camera_width must be >=120 and columns must be non-negative (0=auto)")
    if overview_frames <= 0:
        raise ValueError("overview_frames must be positive")
    if not 2 <= max_focus_frames <= 64:
        raise ValueError("max_focus_frames must be between 2 and 64")
    if not 2 <= frame_budget <= 64:
        raise ValueError("frame_budget must be between 2 and 64")
    if (start_seconds is None) != (end_seconds is None):
        raise ValueError("supply both --start and --end for focused inspection")
    if sample_fps is not None and start_seconds is None and segments is None:
        raise ValueError("--fps requires --start/--end or --segments")
    if segments is not None and start_seconds is not None:
        raise ValueError("choose --segments or --start/--end")
    range_sample_fps = -1.0 if native_requested else sample_fps
    ranges = _inspection_ranges(session, segments, camera=camera, sample_fps=range_sample_fps,
                                frame_budget=frame_budget) if segments is not None else []
    if start_seconds is not None:
        ranges = [{"start_seconds": start_seconds, "end_seconds": end_seconds,
                   "camera": camera, "sample_fps": sample_fps, "frame_budget": frame_budget,
                   "native_fps": native_requested}]
    request = {
        "mode": mode,
        "signals": list(signals),
        "overview_fps": overview_fps,
        "overview_frames": overview_frames,
        "focus_fps": focus_fps,
        "max_windows": max_windows,
        "max_contrast_windows": max_contrast_windows,
        "blind_activity_fps": blind_activity_fps,
        "blind_activity_threshold": blind_activity_threshold,
        "max_focus_frames": max_focus_frames,
        "start_seconds": start_seconds, "end_seconds": end_seconds,
        "center_seconds": center_seconds, "frame_budget": frame_budget, "focus_seconds": focus_seconds,
        "sample_fps": sample_fps,
        "native_fps": native_requested,
        "selection_integrity": selection_integrity,
        "camera": camera, "camera_width": camera_width, "columns": columns, "view": view, "segments": segments,
    }
    source_fingerprints = _packet_source_fingerprints(
        session,
        mode=mode,
        cache_dir=output_dir,
    )
    navigation_fingerprints = (
        [] if (mode == "blind" and ranges) else _navigation_fingerprints(session, mode=mode)
    )
    index_path = output_dir / "index.json"
    existing: Mapping[str, Any] | None = None
    review_exists = (output_dir / "review.json").exists()
    if review_exists:
        _review_draft(
            output_dir,
            session,
            source_fingerprints,
            mode=mode,
            selection_integrity=selection_integrity,
        )
    if index_path.is_file():
        existing = _json(index_path)
        if _packet_cache_valid(
            existing,
            request=request,
            source_fingerprints=source_fingerprints,
            navigation_fingerprints=navigation_fingerprints,
        ):
            return {
                **existing,
                "review_path": _review_draft(
                    output_dir,
                    session,
                    source_fingerprints,
                    mode=mode,
                    selection_integrity=selection_integrity,
                ),
                "reused": True,
            }
    _reset_stale_packet_output(
        output_dir,
        existing,
        preserve_review=review_exists,
        preserve_focus=bool(ranges and review_exists),
    )
    if ranges:
        focus = []
        for index, settings in enumerate(ranges, 1):
            window_id = _focused_window_id(index, settings)
            selected_view = (
                "timeline" if settings.get("sample_fps") is None else "sheet"
            ) if view == "auto" else view
            timeline_result = None
            sheet_result = None
            trail_result = None
            zoom_settings = {
                key: settings[key]
                for key in ("start_seconds", "end_seconds", "camera", "sample_fps", "frame_budget")
                if key in settings
            }
            if selected_view == "timeline":
                timeline_result = timeline_strip(
                    session,
                    output_dir / "focus" / window_id / "timeline",
                    start_seconds=float(settings["start_seconds"]),
                    end_seconds=float(settings["end_seconds"]),
                    frame_budget=_timeline_budget(
                        float(settings["start_seconds"]),
                        float(settings["end_seconds"]),
                        ceiling=min(12, int(settings["frame_budget"])),
                    ),
                    camera_width=max(220, min(340, camera_width)),
                    camera=str(settings["camera"]),
                    include_metadata=mode == "discovery",
                )
            if selected_view in {"sheet", "both"}:
                if settings.get("native_fps"):
                    sheet_result = storyboard(
                        session,
                        output_dir / "focus" / window_id / "sheet",
                        start_seconds=float(settings["start_seconds"]),
                        end_seconds=float(settings["end_seconds"]),
                        sample_fps=float(settings["sample_fps"]),
                        tiles_per_page=8,
                        columns=columns,
                        camera_width=camera_width,
                        include_metadata=mode == "discovery",
                        camera=str(settings["camera"]),
                    )
                    sheet_result["adaptive_sampling"] = {
                        "method": "native_saved_frames",
                        "requested_fps": "native",
                        "resolved_fps": float(settings["sample_fps"]),
                        "note": "Native means every saved frame reached by the requested media interval; pages are only a presentation split.",
                    }
                    _write(Path(sheet_result["index_path"]), sheet_result)
                else:
                    sheet_result = zoom(
                        session,
                        output_dir / "focus" / window_id / "sheet",
                        center_seconds=center_seconds,
                        focus_seconds=focus_seconds,
                        include_metadata=mode == "discovery",
                        fps_ceiling=focus_fps,
                        camera_width=camera_width,
                        columns=columns,
                        **zoom_settings,
                    )
            if selected_view in {"trail", "both"}:
                trail_result = trail(
                    session,
                    output_dir / "focus" / window_id / "trail",
                    start_seconds=float(settings["start_seconds"]),
                    end_seconds=float(settings["end_seconds"]),
                    frame_budget=max(4, min(32, int(settings["frame_budget"]))),
                    camera_width=max(camera_width, 560),
                    camera=str(settings["camera"]),
                )
            primary = timeline_result or sheet_result or trail_result
            focus.append({
                "window_id": window_id,
                **settings,
                "reasons": ["requested_interval"],
                "visual_kind": selected_view,
                "storyboard": primary,
                **({"trail": trail_result} if sheet_result is not None and trail_result is not None else {}),
            })
        result = {
            "schema_version": 1, "review_version": REVIEW_VERSION,
            "purpose": "agentic coarse-to-fine local video packet", "mode": mode,
            "session": str(session), "request": request, "source_fingerprints": source_fingerprints,
            "navigation_fingerprints": navigation_fingerprints,
            "overview": {}, "focus_windows": focus,
            "review_path": _review_draft(
                output_dir,
                session,
                source_fingerprints,
                mode=mode,
                selection_integrity=selection_integrity,
            ),
            "index_path": str(index_path), "reused": False,
            "next_action": _focused_next_action(focus),
        }
        _write(index_path, result)
        return result
    effective_overview_fps = overview_fps if overview_fps is not None else min(
        1.0,
        max(1, overview_frames - 1) / max(duration, 1e-6),
    )
    if effective_overview_fps <= 0:
        raise ValueError("overview_fps must be positive")
    source_fps = min(float(_probe(path)["fps"]) for _, path in videos)
    plan = None
    if mode == "discovery":
        samples = _samples_path(session)
        if samples.is_file():
            plan = plan_from_samples(samples, signals=signals, max_windows=max_windows, media_fps=source_fps)
        else:
            plan = plan_from_pixels(
                session,
                sample_fps=blind_activity_fps,
                activity_threshold=blind_activity_threshold,
                max_windows=max_windows,
                camera=camera,
            )
            plan["note"] = "samples.jsonl missing; used candidate-blind pixel activity"
    else:
        samples = _samples_path(session)
        if samples.is_file():
            plan = plan_from_safe_samples(
                samples,
                max_windows=max_windows,
                max_contrast_windows=max_contrast_windows,
                media_fps=source_fps,
            )
            plan["note"] = (
                "blind mode used YOLO/pose/tracker/timing sidecars only; "
                "Passage and identity/recognition outputs were not read"
            )
        else:
            plan = plan_from_pixels(
                session,
                sample_fps=blind_activity_fps,
                activity_threshold=blind_activity_threshold,
                max_windows=max_windows,
                camera=camera,
            )
            plan["note"] = "safe samples missing; blind mode fell back to candidate-blind pixel activity"
        safe_evidence_path = output_dir / "safe_evidence.json"
        _write(safe_evidence_path, {
            "schema_version": 1,
            "purpose": "candidate-blind agent navigation evidence",
            "session_facts": _safe_session_facts(session),
            "plan": plan,
            "source_video_fingerprints": source_fingerprints,
            "navigation_fingerprints": navigation_fingerprints,
        })

    if overview_fps is None:
        overview = timeline_strip(
            session,
            output_dir / "overview",
            start_seconds=0.0,
            end_seconds=duration,
            frame_budget=max(2, min(12, overview_frames)),
            camera_width=max(220, min(300, camera_width)),
            camera=camera,
            include_metadata=mode == "discovery",
        )
    else:
        overview = storyboard(
            session,
            output_dir / "overview",
            start_seconds=0.0,
            end_seconds=duration,
            sample_fps=effective_overview_fps,
            include_metadata=mode == "discovery",
            camera=camera,
            camera_width=camera_width,
            columns=columns,
            tiles_per_page=min(8, overview_frames),
        )
    focus: list[dict[str, Any]] = []
    selected_view = "timeline" if view == "auto" else view
    for index, window in enumerate(plan.get("windows") or [], 1):
        timeline_result = None
        sheet_result = None
        trail_result = None
        base_dir = output_dir / "focus" / f"W{index:03d}"
        if selected_view == "timeline":
            timeline_result = timeline_strip(
                session,
                base_dir / "timeline",
                start_seconds=float(window["start_seconds"]),
                end_seconds=float(window["end_seconds"]),
                frame_budget=_timeline_budget(
                    float(window["start_seconds"]),
                    float(window["end_seconds"]),
                    ceiling=min(12, max_focus_frames),
                ),
                camera_width=max(220, min(340, camera_width)),
                camera=camera,
                include_metadata=mode == "discovery",
            )
        if selected_view in {"sheet", "both"}:
            sheet_result = zoom(
                session,
                base_dir / "sheet",
                start_seconds=float(window["start_seconds"]),
                end_seconds=float(window["end_seconds"]),
                frame_budget=max_focus_frames,
                fps_ceiling=focus_fps,
                include_metadata=mode == "discovery",
                camera=camera,
                camera_width=camera_width,
                columns=columns,
            )
        if selected_view in {"trail", "both"}:
            trail_result = trail(
                session,
                base_dir / "trail",
                start_seconds=float(window["start_seconds"]),
                end_seconds=float(window["end_seconds"]),
                frame_budget=max(4, min(32, max_focus_frames)),
                camera_width=max(camera_width, 560),
                camera=camera,
            )
        rendered = timeline_result or sheet_result or trail_result
        focus.append({
            "window_id": f"W{index:03d}",
            **window,
            "visual_kind": selected_view,
            "effective_focus_fps": (rendered["summary"]["sample_count"] - 1) /
                                   (float(window["end_seconds"]) - float(window["start_seconds"])),
            "storyboard": rendered,
            **({"trail": trail_result} if sheet_result is not None and trail_result is not None else {}),
        })
    contrast: list[dict[str, Any]] = []
    if mode == "blind":
        for index, window in enumerate(plan.get("contrast_candidates") or [], 1):
            timeline_result = None
            sheet_result = None
            trail_result = None
            base_dir = output_dir / "contrast" / f"C{index:03d}"
            if selected_view == "timeline":
                timeline_result = timeline_strip(
                    session,
                    base_dir / "timeline",
                    start_seconds=float(window["start_seconds"]),
                    end_seconds=float(window["end_seconds"]),
                    frame_budget=_timeline_budget(
                        float(window["start_seconds"]),
                        float(window["end_seconds"]),
                        ceiling=min(12, max_focus_frames),
                    ),
                    camera_width=max(220, min(340, camera_width)),
                    camera=camera,
                    include_metadata=False,
                )
            if selected_view in {"sheet", "both"}:
                sheet_result = zoom(
                    session,
                    base_dir / "sheet",
                    start_seconds=float(window["start_seconds"]),
                    end_seconds=float(window["end_seconds"]),
                    frame_budget=max_focus_frames,
                    fps_ceiling=focus_fps,
                    include_metadata=False,
                    camera=camera,
                    camera_width=camera_width,
                    columns=columns,
                )
            if selected_view in {"trail", "both"}:
                trail_result = trail(
                    session,
                    base_dir / "trail",
                    start_seconds=float(window["start_seconds"]),
                    end_seconds=float(window["end_seconds"]),
                    frame_budget=max(4, min(32, max_focus_frames)),
                    camera_width=max(camera_width, 560),
                    camera=camera,
                )
            rendered = timeline_result or sheet_result or trail_result
            contrast.append({
                "window_id": f"C{index:03d}",
                **window,
                "visual_kind": selected_view,
                "storyboard": rendered,
                **({"trail": trail_result} if sheet_result is not None and trail_result is not None else {}),
            })

    result = {
        "schema_version": 1,
        "review_version": REVIEW_VERSION,
        "purpose": "agentic coarse-to-fine local video packet",
        "mode": mode,
        "session": str(session),
        "request": request,
        "source_fingerprints": source_fingerprints,
        "navigation_fingerprints": navigation_fingerprints,
        "safe_evidence_path": (str((output_dir / "safe_evidence.json").resolve()) if mode == "blind" else None),
        "strategy": {
            "overview_fps": round(effective_overview_fps, 6),
            "overview_frame_budget": overview_frames,
            "focus_fps_ceiling": focus_fps,
            "max_focus_frames_per_window": max_focus_frames,
            "max_focus_windows": max_windows,
            "max_contrast_windows": max_contrast_windows,
            "blind_activity_fps": blind_activity_fps,
            "blind_activity_threshold": blind_activity_threshold,
            "visual_mode": selected_view,
            "metadata_signals_requested": list(signals) if mode == "discovery" else [],
            "safe_person_stack_metadata_used": (
                mode == "blind" and plan.get("metadata_policy", "").startswith("YOLO_pose_TrackTrack")
            ),
            "metadata_opened": plan.get("metadata_policy") != "candidate_output_metadata_not_opened",
            "metadata_policy": plan.get("metadata_policy"),
        },
        "plan": plan,
        "overview": overview,
        "focus_windows": focus,
        "contrast_windows": contrast,
        "index_path": str(index_path),
        "review_path": _review_draft(
            output_dir,
            session,
            source_fingerprints,
            mode=mode,
            selection_integrity=selection_integrity,
        ),
        "next_action": _focused_next_action(focus),
        "evidence_warning": "Person-stack metadata and coarse sampling are locators, not proof of event absence. Blind labels remain grounded in synchronized pixels; Passage and identity outputs stay hidden.",
        "reused": False,
    }
    _write(index_path, result)
    return result


def batch_first_look(
    root: Path,
    *,
    date: str,
    batch_id: str,
    claim_owner: str,
    count: int = 4,
    benchmark_manifest: Path | None = None,
    review_root: Path | None = None,
    batch_root: Path | None = None,
    claim_ttl_seconds: float = 1200.0,
    deep_metadata: bool = False,
    include_deferred: bool = False,
    selection_integrity: str | None = None,
    frame_budget: int = 8,
    workers: int = 4,
    max_source_bytes: int | None = DEFAULT_BATCH_SOURCE_BYTES,
) -> dict[str, Any]:
    """Claim distinct sessions and render their first looks in one process.

    The normal per-session review directories remain authoritative.  The batch
    directory is only a disposable transport bundle so remote agents can pay
    SSH/SCP setup once for several independent cases.
    """
    batch_started = time.perf_counter()
    if not 1 <= count <= 32:
        raise ValueError("batch count must be between 1 and 32")
    if not 2 <= frame_budget <= 16:
        raise ValueError("batch frame_budget must be between 2 and 16")
    if not 1 <= workers <= 8:
        raise ValueError("batch workers must be between 1 and 8")
    if max_source_bytes is not None and max_source_bytes <= 0:
        raise ValueError("batch max_source_bytes must be positive when provided")
    if not batch_id or any(
        char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
        for char in batch_id
    ):
        raise ValueError(f"unsafe batch id: {batch_id!r}")
    owner = str(claim_owner).strip()
    if not owner:
        raise ValueError("batch claim_owner must not be empty")

    root = root.resolve()
    review_root = (
        review_root.resolve()
        if review_root is not None
        else DEFAULT_REVIEW_ROOT.resolve()
    )
    batch_root = (
        batch_root.resolve()
        if batch_root is not None
        else DEFAULT_REVIEW_BATCH_ROOT.resolve()
    )
    batch_dir = batch_root / batch_id
    if batch_dir.exists():
        raise ValueError(f"batch output already exists: {batch_dir}")
    batch_dir.mkdir(parents=True, exist_ok=False)

    plan = day_plan(
        root,
        date=date,
        benchmark_manifest=benchmark_manifest,
        review_root=review_root,
        deep_metadata=deep_metadata,
        include_deferred=include_deferred,
        selection_integrity=selection_integrity,
        claim_owner=owner,
        claim_ttl_seconds=claim_ttl_seconds,
    )
    jobs: list[dict[str, Any]] = []
    seen_sessions: set[str] = set()
    planned_source_bytes = 0
    effective_max_source_bytes = max_source_bytes
    skipped_source_budget_count = 0
    oversized_source_candidate_count = 0
    skipped_oversized_source_candidate_count = 0
    oversized_fallback: dict[str, Any] | None = None
    batch_selection_integrity: str | None = None
    batch_mode: str | None = None
    skipped_selection_integrity_count = 0
    skipped_existing_provenance_count = 0
    batch_review_status: str | None = None
    skipped_review_status_count = 0

    def build_unclaimed_job(
        *,
        candidate: Mapping[str, Any],
        session_id: str,
        session: Path,
        mode: str,
        requested_view: str,
        start_seconds: Any,
        end_seconds: Any,
        source_bytes: int,
    ) -> dict[str, Any]:
        view = "timeline" if start_seconds is not None and end_seconds is not None else requested_view
        return {
            "candidate": candidate,
            "session_id": session_id,
            "session": session,
            "mode": mode,
            "view": view,
            "start_seconds": start_seconds,
            "end_seconds": end_seconds,
            "review_dir": review_root / session_id,
            "source_bytes": source_bytes,
        }

    def claim_job(job: Mapping[str, Any]) -> dict[str, Any] | None:
        claim = _claim_review_session(
            review_root,
            session_id=str(job["session_id"]),
            owner=owner,
            ttl_seconds=claim_ttl_seconds,
            session_path=Path(job["session"]),
        )
        if claim is None:
            return None
        return {**job, "claim": claim}

    for candidate in plan.get("candidates") or []:
        if len(jobs) >= count:
            break
        session_id = str(candidate.get("session_id") or "").strip()
        if not session_id or session_id in seen_sessions:
            continue
        seen_sessions.add(session_id)
        candidate_selection = str(candidate.get("selection_integrity") or "").strip()
        review_path = review_root / session_id / "review.json"
        if review_path.is_file():
            try:
                saved_review = _json(review_path)
            except (OSError, ValueError, TypeError):
                saved_review = {}
            existing_selection = _review_selection_lock(saved_review)
            if existing_selection and existing_selection != candidate_selection:
                skipped_existing_provenance_count += 1
                continue
        # Keep output-guided event views separate from image-only activity
        # views, even when both came from the same discovery queue.
        suggested = dict(candidate.get("suggested_inspect") or {})
        mode = str(suggested.get("mode") or "blind")
        if batch_selection_integrity is None:
            batch_mode = mode
            batch_selection_integrity = candidate_selection
            if (
                max_source_bytes == DEFAULT_BATCH_SOURCE_BYTES
                and candidate_selection == "candidate_blind_navigation"
            ):
                effective_max_source_bytes = CANDIDATE_BLIND_BATCH_SOURCE_BYTES
        elif candidate_selection != batch_selection_integrity or mode != batch_mode:
            skipped_selection_integrity_count += 1
            continue
        review_status = str(candidate.get("review_status") or "unreviewed").strip() or "unreviewed"
        if batch_review_status is None:
            batch_review_status = review_status
            if max_source_bytes is not None and review_status == "review_started":
                effective_max_source_bytes = (
                    None
                    if effective_max_source_bytes is None
                    else effective_max_source_bytes * 2
                )
        elif review_status != batch_review_status:
            skipped_review_status_count += 1
            continue
        session = Path(str(suggested.get("session") or candidate.get("session") or ""))
        requested_view = str(suggested.get("view") or "auto")
        start_seconds = suggested.get("start_seconds")
        end_seconds = suggested.get("end_seconds")
        source_bytes = sum(
            path.stat().st_size
            for path in (session / VIDEO_NAMES[0], session / VIDEO_NAMES[1])
            if path.is_file()
        )
        unclaimed_job = build_unclaimed_job(
            candidate=candidate,
            session_id=session_id,
            session=session,
            mode=mode,
            requested_view=requested_view,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
            source_bytes=source_bytes,
        )
        if effective_max_source_bytes is not None and source_bytes > effective_max_source_bytes:
            oversized_source_candidate_count += 1
            if oversized_fallback is None:
                oversized_fallback = unclaimed_job
            continue
        if (
            effective_max_source_bytes is not None
            and planned_source_bytes + source_bytes > effective_max_source_bytes
        ):
            skipped_source_budget_count += 1
            continue
        claimed_job = claim_job(unclaimed_job)
        if claimed_job is None:
            continue
        jobs.append(claimed_job)
        planned_source_bytes += source_bytes

    oversized_singleton = False
    if not jobs and oversized_fallback is not None:
        claimed_fallback = claim_job(oversized_fallback)
        if claimed_fallback is not None:
            jobs.append(claimed_fallback)
            planned_source_bytes = int(claimed_fallback["source_bytes"])
            oversized_singleton = True

    skipped_oversized_source_candidate_count = max(
        0,
        oversized_source_candidate_count - int(oversized_singleton),
    )
    skipped_source_budget_count += skipped_oversized_source_candidate_count

    def render_job(job: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
        render_started = time.perf_counter()
        candidate = job["candidate"]
        session_id = str(job["session_id"])
        review_dir = Path(job["review_dir"])
        try:
            rendered = packet(
                Path(job["session"]),
                review_dir,
                mode=str(job["mode"]),
                start_seconds=(
                    None if job.get("start_seconds") is None
                    else float(job["start_seconds"])
                ),
                end_seconds=(
                    None if job.get("end_seconds") is None
                    else float(job["end_seconds"])
                ),
                frame_budget=frame_budget,
                view=str(job["view"]),
                selection_integrity=str(candidate.get("selection_integrity") or "") or None,
            )
        except Exception as exc:
            _release_review_claim(review_dir / "review.json")
            return "error", {
                "session_id": session_id,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }

        staged_dir = batch_dir / session_id
        rendered_images = [
            Path(str(page.get("path") or ""))
            for page in _packet_page_rows(rendered)
            if str(page.get("path") or "").strip()
        ]
        _stage_review_transport(review_dir, staged_dir, image_paths=rendered_images)
        staged_images = sorted(
            str(path.relative_to(batch_dir)).replace("\\", "/")
            for path in staged_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in _TRANSPORT_IMAGE_SUFFIXES
        )
        staged_bytes = sum(
            path.stat().st_size
            for path in staged_dir.rglob("*")
            if path.is_file()
        )
        focus_windows = list(rendered.get("focus_windows") or [])
        first_storyboard = (
            focus_windows[0].get("storyboard")
            if focus_windows and isinstance(focus_windows[0], Mapping)
            else {}
        )
        storyboard_summary = (
            first_storyboard.get("summary")
            if isinstance(first_storyboard, Mapping)
            else {}
        )
        return "entry", {
            "session_id": session_id,
            "candidate_kind": candidate.get("kind"),
            "priority": candidate.get("priority"),
            "start_seconds": job.get("start_seconds"),
            "end_seconds": job.get("end_seconds"),
            "mode": job.get("mode"),
            "view": job.get("view"),
            "selection_integrity": candidate.get("selection_integrity"),
            "claim": job.get("claim"),
            "review_dir": str(review_dir),
            "staged_dir": str(staged_dir),
            "source_bytes": job.get("source_bytes"),
            "quality_flags": list((storyboard_summary or {}).get("quality_flags") or []),
            "camera_quality": dict((storyboard_summary or {}).get("camera_quality") or {}),
            "images": staged_images,
            "staged_bytes": staged_bytes,
            "render_seconds": round(max(0.0, time.perf_counter() - render_started), 3),
            "next_action": rendered.get("next_action"),
        }

    entries: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    if jobs:
        with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as executor:
            for kind, row in executor.map(render_job, jobs):
                (entries if kind == "entry" else errors).append(row)

    planned_count = len(jobs)
    source_budget_unfilled_slots = max(0, count - planned_count)
    source_budget_underfilled = bool(
        source_budget_unfilled_slots
        and (skipped_source_budget_count or oversized_singleton)
    )

    mosaic_pages: list[str] = []
    if entries:
        mosaic_dir = batch_dir / "mosaics"
        mosaic_dir.mkdir(parents=True, exist_ok=True)
        for page_index in range(0, len(entries), 4):
            chunk = entries[page_index:page_index + 4]
            tiles: list[np.ndarray] = []
            for row in chunk:
                images = list(row.get("images") or [])
                if not images:
                    continue
                image_path = batch_dir / images[0]
                image = cv2.imread(str(image_path))
                if image is None:
                    continue
                tile_width = min(1100, image.shape[1])
                tile_height = max(1, int(round(image.shape[0] * tile_width / image.shape[1])))
                image = cv2.resize(image, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
                header = np.zeros((52, tile_width, 3), dtype=np.uint8)
                label = (
                    f"{row['session_id']}  "
                    f"{float(row['start_seconds']):.2f}-{float(row['end_seconds']):.2f}s"
                    if row.get("start_seconds") is not None and row.get("end_seconds") is not None
                    else str(row["session_id"])
                )
                flags = list(row.get("quality_flags") or [])
                if flags:
                    label += "  Q:" + ",".join(flag.split(":", 1)[-1] for flag in flags)
                cv2.putText(
                    header,
                    label,
                    (12, 34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                tiles.append(np.vstack([header, image]))
            if not tiles:
                continue
            columns = 2 if len(tiles) > 1 else 1
            rows = math.ceil(len(tiles) / columns)
            cell_w = max(tile.shape[1] for tile in tiles)
            cell_h = max(tile.shape[0] for tile in tiles)
            canvas = np.zeros((rows * cell_h, columns * cell_w, 3), dtype=np.uint8)
            for index, tile in enumerate(tiles):
                row_index, column_index = divmod(index, columns)
                y0 = row_index * cell_h
                x0 = column_index * cell_w
                canvas[y0:y0 + tile.shape[0], x0:x0 + tile.shape[1]] = tile
            page_path = mosaic_dir / f"page_{page_index // 4 + 1:03d}.jpg"
            cv2.imwrite(str(page_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
            mosaic_pages.append(str(page_path.relative_to(batch_dir)).replace("\\", "/"))

    result = {
        "schema_version": 1,
        "purpose": "batched first-look Passage review transport",
        "date": date,
        "batch_id": batch_id,
        "batch_dir": str(batch_dir),
        "claim_owner": owner,
        "requested_count": count,
        "planned_count": planned_count,
        "workers": workers,
        "max_source_bytes": max_source_bytes,
        "effective_max_source_bytes": effective_max_source_bytes,
        "planned_source_bytes": planned_source_bytes,
        "skipped_source_budget_count": skipped_source_budget_count,
        "oversized_source_candidate_count": oversized_source_candidate_count,
        "skipped_oversized_source_candidate_count": skipped_oversized_source_candidate_count,
        "oversized_singleton": oversized_singleton,
        "selection_integrity": batch_selection_integrity,
        "skipped_selection_integrity_count": skipped_selection_integrity_count,
        "skipped_existing_provenance_count": skipped_existing_provenance_count,
        "review_status": batch_review_status,
        "skipped_review_status_count": skipped_review_status_count,
        "source_budget_unfilled_slots": source_budget_unfilled_slots,
        "source_budget_underfilled": source_budget_underfilled,
        "staged_bytes": sum(int(row.get("staged_bytes") or 0) for row in entries),
        "elapsed_seconds": round(max(0.0, time.perf_counter() - batch_started), 3),
        "rendered_count": len(entries),
        "error_count": len(errors),
        "entries": entries,
        "mosaic_pages": mosaic_pages,
        "errors": errors,
        "inventory_summary": plan.get("summary"),
        "note": (
            "Per-session pipeline/passage/review/data/reviews directories are authoritative. "
            "This batch directory is disposable transport evidence only."
        ),
    }
    _write(batch_dir / "batch.json", result)
    return result


def refine_review_batch(
    source_batch: Path,
    *,
    output_batch_id: str,
    batch_root: Path | None = None,
    sample_fps: float = 8.0,
    frame_budget: int = 64,
    session_ids: Sequence[str] | None = None,
    claim_ttl_seconds: float = 1200.0,
    workers: int = 4,
) -> dict[str, Any]:
    """Escalate an existing first-look batch without replanning the day queue."""
    batch_started = time.perf_counter()
    native_requested = sample_fps == -1.0
    if not native_requested and (not math.isfinite(sample_fps) or sample_fps <= 0):
        raise ValueError("refine sample_fps must be positive or -1 for native")
    if not 2 <= frame_budget <= 64:
        raise ValueError("refine frame_budget must be between 2 and 64")
    if not 1 <= workers <= 8:
        raise ValueError("refine workers must be between 1 and 8")
    if not output_batch_id or any(
        char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
        for char in output_batch_id
    ):
        raise ValueError(f"unsafe output batch id: {output_batch_id!r}")

    source_batch = source_batch.resolve()
    source = _json(source_batch)
    if source.get("purpose") != "batched first-look Passage review transport":
        raise ValueError(f"not a first-look review batch: {source_batch}")
    source_entries = list(source.get("entries") or [])
    if not source_entries:
        raise ValueError("source review batch has no entries")
    owner = str(source.get("claim_owner") or "").strip()
    if not owner:
        raise ValueError("source review batch is missing claim_owner")
    selected_ids = {str(value).strip() for value in (session_ids or []) if str(value).strip()}
    source_ids = {
        str(row.get("session_id") or "").strip()
        for row in source_entries
        if isinstance(row, Mapping) and str(row.get("session_id") or "").strip()
    }
    unknown_ids = sorted(selected_ids - source_ids)
    if unknown_ids:
        raise ValueError(
            "refine session ids are not in the source batch: " + ", ".join(unknown_ids)
        )

    first_review_dir = Path(str(source_entries[0].get("review_dir") or ""))
    review_root = first_review_dir.parent.resolve()
    batch_root = (
        batch_root.resolve()
        if batch_root is not None
        else DEFAULT_REVIEW_BATCH_ROOT.resolve()
    )
    output_dir = batch_root / output_batch_id
    if output_dir.exists():
        raise ValueError(f"refine batch output already exists: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)

    jobs: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for row in source_entries:
        session_id = str(row.get("session_id") or "").strip()
        if not session_id or (selected_ids and session_id not in selected_ids):
            continue
        review_dir = review_root / session_id
        review_path = review_dir / "review.json"
        if not review_path.is_file():
            errors.append({
                "session_id": session_id,
                "error_type": "MissingReview",
                "error": f"missing review state: {review_path}",
            })
            continue
        review = _json(review_path)
        session_path = Path(str(review.get("session") or ""))
        claim = _renew_review_claim(
            review_root,
            session_id=session_id,
            owner=owner,
            ttl_seconds=claim_ttl_seconds,
            session_path=session_path,
        )
        if claim is None:
            errors.append({
                "session_id": session_id,
                "error_type": "ClaimConflict",
                "error": "session lease is currently owned by another agent",
            })
            continue
        jobs.append({
            "source_entry": row,
            "session_id": session_id,
            "session": session_path,
            "review_dir": review_dir,
            "claim": claim,
        })

    def render_job(job: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
        render_started = time.perf_counter()
        row = job["source_entry"]
        session_id = str(job["session_id"])
        review_dir = Path(job["review_dir"])
        try:
            raw_start = row.get("start_seconds")
            raw_end = row.get("end_seconds")
            if raw_start is None and raw_end is None:
                session_path = Path(job["session"])
                effective_start = 0.0
                effective_end = min(
                    float(_probe(path)["duration_seconds"])
                    for _, path in _session_videos(session_path, "both")
                )
            else:
                effective_start = float(raw_start)
                effective_end = float(raw_end)
            rendered = packet(
                Path(job["session"]),
                review_dir,
                mode=str(row.get("mode") or "blind"),
                start_seconds=effective_start,
                end_seconds=effective_end,
                sample_fps=sample_fps,
                frame_budget=frame_budget,
                view="sheet",
                selection_integrity=str(row.get("selection_integrity") or "") or None,
            )
        except FileNotFoundError as exc:
            claim_released = _release_review_claim(review_dir / "review.json")
            return "error", {
                "session_id": session_id,
                "error_type": "SourceUnavailable",
                "error": str(exc),
                "terminal": True,
                "claim_released": claim_released,
            }
        except Exception as exc:
            return "error", {
                "session_id": session_id,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        staged_dir = output_dir / session_id
        rendered_images = [
            Path(str(page.get("path") or ""))
            for page in _packet_page_rows(rendered)
            if str(page.get("path") or "").strip()
        ]
        _stage_review_transport(review_dir, staged_dir, image_paths=rendered_images)
        sheet_pages = sorted(staged_dir.rglob("sheet/page_*.jpg"))
        overview_paths = _build_dense_overviews(sheet_pages, staged_dir, session_id)
        overview_images = [
            str(path.relative_to(output_dir)).replace("\\", "/")
            for path in overview_paths
        ]
        overview_rel = overview_images[0] if overview_images else None
        staged_images = sorted(
            str(path.relative_to(output_dir)).replace("\\", "/")
            for path in staged_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in _TRANSPORT_IMAGE_SUFFIXES
        )
        staged_bytes = sum(
            path.stat().st_size
            for path in staged_dir.rglob("*")
            if path.is_file()
        )
        return "entry", {
            "session_id": session_id,
            "candidate_kind": row.get("candidate_kind"),
            "priority": row.get("priority"),
            "start_seconds": effective_start,
            "end_seconds": effective_end,
            "mode": row.get("mode"),
            "view": "sheet",
            "sample_fps": sample_fps,
            "selection_integrity": row.get("selection_integrity"),
            "review_dir": str(review_dir),
            "staged_dir": str(staged_dir),
            "claim": job.get("claim"),
            "overview_image": overview_rel,
            "overview_images": overview_images,
            "images": staged_images,
            "sheet_page_count": len(sheet_pages),
            "staged_bytes": staged_bytes,
            "render_seconds": round(max(0.0, time.perf_counter() - render_started), 3),
            "next_action": rendered.get("next_action"),
        }

    entries: list[dict[str, Any]] = []
    if jobs:
        with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as executor:
            for kind, row in executor.map(render_job, jobs):
                (entries if kind == "entry" else errors).append(row)
    result = {
        "schema_version": 1,
        "purpose": "batched Passage review refinement transport",
        "date": source.get("date"),
        "source_batch": str(source_batch),
        "source_batch_id": source.get("batch_id"),
        "batch_id": output_batch_id,
        "batch_dir": str(output_dir),
        "claim_owner": owner,
        "requested_count": len(jobs),
        "workers": workers,
        "sample_fps": sample_fps,
        "frame_budget": frame_budget,
        "staged_bytes": sum(int(row.get("staged_bytes") or 0) for row in entries),
        "elapsed_seconds": round(max(0.0, time.perf_counter() - batch_started), 3),
        "rendered_count": len(entries),
        "error_count": len(errors),
        "entries": entries,
        "mosaic_pages": [],
        "errors": errors,
        "note": "Dense refinement only; individual review.json files remain authoritative.",
    }
    _write(output_dir / "batch.json", result)
    return result


def label_review_batch(
    source_batch: Path,
    *,
    decisions: Sequence[Mapping[str, Any]],
    output_batch_id: str,
    batch_root: Path | None = None,
) -> dict[str, Any]:
    """Record reviewed decisions for a claimed first-look batch in one process."""
    if not output_batch_id or any(
        char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
        for char in output_batch_id
    ):
        raise ValueError(f"unsafe output batch id: {output_batch_id!r}")
    source_batch = source_batch.resolve()
    source = _json(source_batch)
    if source.get("purpose") != "batched first-look Passage review transport":
        raise ValueError(f"not a first-look review batch: {source_batch}")
    source_entries = list(source.get("entries") or [])
    if not source_entries:
        raise ValueError("source review batch has no entries")
    owner = str(source.get("claim_owner") or "").strip()
    if not owner:
        raise ValueError("source review batch is missing claim_owner")
    first_review_dir = Path(str(source_entries[0].get("review_dir") or ""))
    review_root = first_review_dir.parent.resolve()
    allowed_sessions = {
        str(row.get("session_id") or "").strip()
        for row in source_entries
        if str(row.get("session_id") or "").strip()
    }
    if not decisions:
        raise ValueError("label batch requires at least one decision")

    normalized: list[dict[str, Any]] = []
    for index, raw in enumerate(decisions, 1):
        if not isinstance(raw, Mapping):
            raise ValueError(f"decision {index} must be an object")
        session_id = str(raw.get("session_id") or "").strip()
        if session_id not in allowed_sessions:
            raise ValueError(f"decision {index} references a session outside the source batch: {session_id!r}")
        action = str(raw.get("action") or "label").strip().lower().replace("-", "_")
        if action not in {"label", "defer", "retract", "resolve_defer"}:
            raise ValueError(f"decision {index} has invalid action: {action!r}")
        row = {
            "session_id": session_id,
            "action": action,
        }
        if action == "retract":
            case_id = str(raw.get("case_id") or "").strip()
            reason = str(raw.get("reason") or "").strip()
            if not case_id:
                raise ValueError(f"decision {index} retract action requires case_id")
            if not reason:
                raise ValueError(f"decision {index} retract action requires reason")
            row["case_id"] = case_id
            row["reason"] = reason
        elif action == "resolve_defer":
            defer_id = str(raw.get("defer_id") or "").strip()
            reason = str(raw.get("reason") or "").strip()
            if not defer_id:
                raise ValueError(f"decision {index} resolve_defer action requires defer_id")
            if not reason:
                raise ValueError(f"decision {index} resolve_defer action requires reason")
            row["defer_id"] = defer_id
            row["reason"] = reason
        else:
            start = float(raw.get("start_seconds"))
            end = float(raw.get("end_seconds"))
            if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
                raise ValueError(f"decision {index} has invalid interval")
            row["start_seconds"] = start
            row["end_seconds"] = end
            row["notes"] = str(raw.get("notes") or "")
            row["camera_role"] = str(raw.get("camera_role") or "both")
        if action == "label":
            truth = str(raw.get("truth") or "").strip().replace("-", "_")
            if truth not in {"entry", "exit", "no_crossing"}:
                raise ValueError(f"decision {index} has invalid truth: {truth!r}")
            row["truth"] = truth
            row["case_id"] = str(raw.get("case_id") or "").strip() or None
        elif action == "defer":
            reason = str(raw.get("reason") or "").strip()
            if not reason:
                raise ValueError(f"decision {index} defer action requires reason")
            row["reason"] = reason
            row["defer_id"] = str(raw.get("defer_id") or "").strip() or None
        normalized.append(row)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in normalized:
        grouped.setdefault(str(row["session_id"]), []).append(row)

    batch_root = (
        batch_root.resolve()
        if batch_root is not None
        else DEFAULT_REVIEW_BATCH_ROOT.resolve()
    )
    output_dir = batch_root / output_batch_id
    if output_dir.exists():
        raise ValueError(f"label batch output already exists: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)

    entries: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for session_id, rows in grouped.items():
        review_dir = review_root / session_id
        review_path = review_dir / "review.json"
        session_results: list[dict[str, Any]] = []
        session_failed = False
        for row in rows:
            try:
                if row["action"] == "defer":
                    receipt = defer_review(
                        review_path,
                        start_seconds=float(row["start_seconds"]),
                        end_seconds=float(row["end_seconds"]),
                        reason=str(row["reason"]),
                        notes=str(row.get("notes") or ""),
                        camera_role=str(row.get("camera_role") or "both"),
                        defer_id=row.get("defer_id"),
                        release_claim=False,
                    )
                elif row["action"] == "retract":
                    receipt = retract_review(
                        review_path,
                        case_id=str(row["case_id"]),
                        reason=str(row["reason"]),
                        release_claim=False,
                    )
                elif row["action"] == "resolve_defer":
                    receipt = resolve_defer_review(
                        review_path,
                        defer_id=str(row["defer_id"]),
                        reason=str(row["reason"]),
                        release_claim=False,
                    )
                else:
                    receipt = label_review(
                        review_path,
                        truth=str(row["truth"]),
                        start_seconds=float(row["start_seconds"]),
                        end_seconds=float(row["end_seconds"]),
                        case_id=row.get("case_id"),
                        notes=str(row.get("notes") or ""),
                        camera_role=str(row.get("camera_role") or "both"),
                        release_claim=False,
                    )
                session_results.append(receipt)
            except Exception as exc:
                session_failed = True
                errors.append({
                    "session_id": session_id,
                    "action": row.get("action"),
                    "case_id": row.get("case_id") or row.get("defer_id"),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                })
                break

        claim_released = False
        claim_status = "not_active"
        if not session_failed:
            active = _active_review_claims(review_root).get(session_id)
            if active is not None:
                if str(active.get("owner") or "") == owner:
                    claim_released = _release_review_claim(review_path)
                    claim_status = "released" if claim_released else "not_active"
                else:
                    claim_status = "owned_by_other"
            staged_dir = output_dir / session_id
            shutil.copytree(review_dir, staged_dir)
            entries.append({
                "session_id": session_id,
                "decision_count": len(session_results),
                "label_count": sum(
                    row.get("action") not in {"defer", "retract", "resolve_defer"}
                    for row in session_results
                ),
                "defer_count": sum(row.get("action") == "defer" for row in session_results),
                "retract_count": sum(row.get("action") == "retract" for row in session_results),
                "resolved_defer_count": sum(
                    row.get("action") == "resolve_defer" for row in session_results
                ),
                "reused_count": sum(bool(row.get("reused")) for row in session_results),
                "claim_released": claim_released,
                "claim_status": claim_status,
                "review_dir": str(review_dir),
                "staged_dir": str(staged_dir),
            })

    result = {
        "schema_version": 1,
        "purpose": "batched Passage review decision receipt",
        "source_batch": str(source_batch),
        "source_batch_id": source.get("batch_id"),
        "batch_id": output_batch_id,
        "batch_dir": str(output_dir),
        "claim_owner": owner,
        "requested_decision_count": len(normalized),
        "completed_session_count": len(entries),
        "error_count": len(errors),
        "entries": entries,
        "errors": errors,
        "note": (
            "Successful labels, deferrals, and retractions are written to authoritative review.json. Deferred intervals are queue state, not truth. "
            "Their batch lease is released when still active; "
            "claim_status=not_active means it had already expired or been released. "
            "Failed sessions remain claimed for correction."
        ),
    }
    _write(output_dir / "batch.json", result)
    return result



def _compact_cli_result(command: str, result: Mapping[str, Any]) -> dict[str, Any]:
    """Keep agent stdout bounded; full packet/index data stays on disk."""
    if command in {"save-sessions", "wire-bundle", "finish-sessions", "unconfirmed"}:
        return dict(result)
    def pages(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [{key: row[key] for key in ("path", "first_time_seconds", "last_time_seconds", "sample_count")
                 if key in row} for row in rows]
    if command == "day":
        candidates = list(result.get("candidates") or [])
        provenance_conflicts = list(result.get("provenance_conflicts") or [])
        visible = []
        for row in candidates[:8]:
            visible.append({
                key: row[key]
                for key in (
                    "kind", "priority", "session_id", "start_seconds", "end_seconds",
                    "event_count", "passage_confidence_max", "review_status",
                    "selection_integrity", "needs_deep_metadata", "reasons", "proximity",
                )
                if key in row
            })
        visible_conflicts = []
        for row in provenance_conflicts[:8]:
            visible_conflicts.append({
                key: row[key]
                for key in (
                    "kind", "priority", "session_id", "start_seconds", "end_seconds",
                    "event_count", "passage_confidence_max", "review_status",
                    "selection_integrity", "existing_selection_integrities",
                )
                if key in row
            })
        return {
            "date": result.get("date"),
            "coverage": result.get("coverage"),
            "summary": result.get("summary"),
            "next_action": result.get("next_action"),
            "candidates": visible,
            "provenance_conflicts": visible_conflicts,
            "stdout_truncated": len(candidates) > len(visible),
            "provenance_conflicts_truncated": len(provenance_conflicts) > len(visible_conflicts),
            "policy": result.get("policy"),
        }
    if command in {"batch", "refine"}:
        visible_entries = []
        for row in list(result.get("entries") or []):
            images = list(row.get("images") or [])
            preferred_image = row.get("overview_image") or (images[0] if images else None)
            visible_entries.append({
                key: row[key]
                for key in (
                    "session_id", "candidate_kind", "priority", "start_seconds",
                    "end_seconds", "mode", "view", "selection_integrity", "quality_flags",
                    "overview_images", "sheet_page_count", "staged_bytes", "render_seconds",
                )
                if key in row
            } | ({"image": preferred_image} if preferred_image else {}))
        compact = {
            "date": result.get("date"),
            "batch_id": result.get("batch_id"),
            "batch_dir": result.get("batch_dir"),
            "requested_count": result.get("requested_count"),
            "workers": result.get("workers"),
            "rendered_count": result.get("rendered_count"),
            "error_count": result.get("error_count"),
            "mosaic_pages": result.get("mosaic_pages"),
            "staged_bytes": result.get("staged_bytes"),
            "elapsed_seconds": result.get("elapsed_seconds"),
            "entries": visible_entries,
            "errors": result.get("errors"),
            "note": result.get("note"),
        }
        if command == "batch":
            compact.update({
                "planned_count": result.get("planned_count"),
                "max_source_bytes": result.get("max_source_bytes"),
                "effective_max_source_bytes": result.get("effective_max_source_bytes"),
                "planned_source_bytes": result.get("planned_source_bytes"),
                "skipped_source_budget_count": result.get("skipped_source_budget_count"),
                "oversized_source_candidate_count": result.get("oversized_source_candidate_count"),
                "skipped_oversized_source_candidate_count": result.get("skipped_oversized_source_candidate_count"),
                "oversized_singleton": result.get("oversized_singleton"),
                "selection_integrity": result.get("selection_integrity"),
                "skipped_selection_integrity_count": result.get("skipped_selection_integrity_count"),
                "skipped_existing_provenance_count": result.get("skipped_existing_provenance_count"),
                "review_status": result.get("review_status"),
                "skipped_review_status_count": result.get("skipped_review_status_count"),
                "source_budget_unfilled_slots": result.get("source_budget_unfilled_slots"),
                "source_budget_underfilled": result.get("source_budget_underfilled"),
            })
        return compact
    if command == "label-batch":
        return dict(result)
    if command == "release-claims":
        return dict(result)
    if result.get("purpose") == "agent metadata introspection":
        plan = result.get("plan") or {}
        timeline = list(plan.get("timeline") or [])
        raw_samples = list(result.get("raw_samples") or [])
        return {
            "session": result.get("session"),
            "mode": result.get("mode"),
            "range": result.get("range"),
            "samples_path": result.get("samples_path"),
            "metadata_path": result.get("metadata_path"),
            "source_fps": result.get("source_fps"),
            "session_facts": result.get("session_facts"),
            "summary": plan.get("summary"),
            "windows": plan.get("windows"),
            "contrast_candidates": plan.get("contrast_candidates"),
            "timeline": timeline[:12],
            "raw_sample_count": len(raw_samples),
            "stdout_truncated": len(timeline) > 12,
            "evidence_boundary": result.get("evidence_boundary"),
        }
    if command in {"catalog", "queue", "triage-queue"}:
        sessions = list(result.get("sessions") or [])
        visible = sessions[:20]
        return {
            "summary": result.get("summary"),
            "sessions": visible,
            "stdout_truncated": len(sessions) > len(visible),
            "note": "Use --output to persist the complete catalog." if len(sessions) > len(visible) else None,
        }
    if command == "plan":
        return {
            "summary": result.get("summary"),
            "signals": result.get("signals"),
            "windows": result.get("windows"),
        }
    if command == "promote-passage":
        return dict(result)
    if command == "wire-benchmark":
        return dict(result)
    if command == "init-review":
        return dict(result)
    if command == "audit-reviews":
        rows = list(result.get("rows") or [])
        return {
            "date": result.get("date"),
            "canonical_session_count": result.get("canonical_session_count"),
            "complete": result.get("complete"),
            "zero_state_session_ids": result.get("zero_state_session_ids"),
            "active_deferrals": result.get("active_deferrals"),
            "active_claims": result.get("active_claims"),
            "certified_legacy_provenance_session_ids": result.get("certified_legacy_provenance_session_ids"),
            "missing_provenance_session_ids": result.get("missing_provenance_session_ids"),
            "invalid_session_ids": result.get("invalid_session_ids"),
            "incomplete_session_ids": result.get("incomplete_session_ids"),
            "terminal_source_unavailable_session_count": sum(
                bool(row.get("terminal_source_unavailable_count")) for row in rows
            ),
        }
    if command == "audit-benchmark-labels":
        sessions = list(result.get("sessions") or [])
        visible = [
            {
                key: row.get(key)
                for key in (
                    "session_id",
                    "status",
                    "aggregate_metrics",
                    "review_kind",
                    "candidate_output_opened_before_truth",
                    "selection_integrity",
                    "minimum_source_fps",
                )
            }
            | {
                "interval_count": len(row.get("intervals") or []),
                "pages": [page.get("path") for page in (row.get("pages") or [])],
            }
            for row in sessions[:20]
        ]
        return {
            "benchmark_manifest": result.get("benchmark_manifest"),
            "benchmark_manifest_sha256": result.get("benchmark_manifest_sha256"),
            "summary": result.get("summary"),
            "sessions": visible,
            "stdout_truncated": len(sessions) > len(visible),
            "warning": result.get("warning"),
        }
    if command in {
        "label",
        "retract",
        "resolve-defer",
        "apply-review",
        "resolve-deferred-by-reason",
    }:
        return dict(result)
    if command == "exhaustive":
        return {
            "session": result.get("session"),
            "summary": result.get("summary"),
            "chunks": [
                {
                    "chunk_id": row.get("chunk_id"),
                    "start_seconds": row.get("start_seconds"),
                    "end_seconds": row.get("end_seconds"),
                    "sample_count": row.get("sample_count"),
                    "pages": pages(row.get("pages") or []),
                }
                for row in (result.get("chunks") or [])
            ],
            "review_path": result.get("review_path"),
            "index_path": result.get("index_path"),
        }
    if command in {"storyboard", "zoom", "trail"}:
        return {
            "session": result.get("session"),
            "window": result.get("window"),
            "summary": result.get("summary"),
            "adaptive_sampling": result.get("adaptive_sampling"),
            "pages": pages(result.get("pages") or []),
            "index_path": result.get("index_path"),
        }
    def compact_windows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        compact: list[dict[str, Any]] = []
        for window in rows:
            storyboard_result = window.get("storyboard") or {}
            trail_result = window.get("trail") or {}
            compact.append({
                "window_id": window.get("window_id"),
                "visual_kind": window.get("visual_kind", "sheet"),
                "camera": window.get("camera", (result.get("request") or {}).get("camera", "both")),
                "start_seconds": window.get("start_seconds"),
                "end_seconds": window.get("end_seconds"),
                "priority": window.get("priority"),
                "reasons": window.get("reasons"),
                "proximity": window.get("proximity"),
                "review_candidate_kind": window.get("review_candidate_kind"),
                "truth": window.get("truth"),
                "pages": pages(storyboard_result.get("pages") or []),
                "trail_pages": pages(trail_result.get("pages") or []),
                "evidence_path": storyboard_result.get("evidence_path"),
                "sampling": {key: value for key, value in (storyboard_result.get("adaptive_sampling") or {}).items()
                             if key in {"method", "fps_ceiling", "quiet_intervals", "note", "requested_fps"}},
            })
        return compact

    focus = compact_windows(result.get("focus_windows") or [])
    contrast = compact_windows(result.get("contrast_windows") or [])
    overview = result.get("overview") or {}
    return {
        "session": result.get("session"),
        "mode": result.get("mode"),
        "reused": bool(result.get("reused")),
        "strategy": result.get("strategy"),
        "plan_summary": (result.get("plan") or {}).get("summary"),
        "overview_pages": pages(overview.get("pages") or []),
        "focus_windows": focus,
        "contrast_windows": contrast,
        "index_path": result.get("index_path"),
        "review_path": result.get("review_path"),
        "next_action": result.get("next_action"),
    }


def _parse_fps_cli(value: str) -> float:
    text = str(value).strip().lower()
    if text == "native":
        return -1.0
    try:
        fps = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("fps must be a positive number or 'native'") from exc
    if not math.isfinite(fps) or fps <= 0:
        raise argparse.ArgumentTypeError("fps must be a positive number or 'native'")
    return fps


def main() -> None:
    parser = argparse.ArgumentParser(description="Review recordings and keep labels tied to visible source frames")
    sub = parser.add_subparsers(
        dest="command",
        required=True,
        metavar="{day,unconfirmed,audit-reviews,audit-benchmark-labels,inspect,label,retract,resolve-defer,apply-review,resolve-deferred-by-reason}",
    )
    for command in ("save-sessions", "finish-sessions"):
        p = sub.add_parser(command)
        p.add_argument("--payload-base64", required=True)
        p.add_argument("--root", type=Path, default=default_automatic_recordings_dir())
        p.add_argument("--review-root", type=Path, default=DEFAULT_REVIEW_ROOT)
    p = sub.add_parser("wire-bundle")
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--mirror-root", type=Path, required=True)
    p.add_argument("--benchmark-manifest", type=Path, required=True)
    p.add_argument("--split", choices=("diagnostic", "heldout"), default="diagnostic")
    p.add_argument("--exclude-manifest", type=Path)
    p = sub.add_parser("audit-reviews", help="audit canonical review state without requiring retained source recordings")
    p.add_argument(
        "--review-root",
        type=Path,
        default=DEFAULT_REVIEW_ROOT,
    )
    p.add_argument("--date", help="optional recording day, YYYY-MM-DD")
    p.add_argument("--benchmark-manifest", type=Path)
    p.add_argument("--benchmark-sha256", help=argparse.SUPPRESS)
    p = sub.add_parser(
        "audit-benchmark-labels",
        help="render label-centered synchronized pixels for benchmark truth re-audit",
    )
    p.add_argument(
        "--benchmark-manifest",
        type=Path,
        default=_REPO_ROOT / "pipeline" / "passage" / "review" / "labels" / "passage_current_real_benchmark.json",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_BENCHMARK_LABEL_AUDIT_ROOT,
    )
    p.add_argument("--frames", type=int, default=8, help="synchronized pixel samples per frozen interval")
    p.add_argument("--camera-width", type=int, default=240)
    p.add_argument("--intervals-per-page", type=int, default=3)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--sessions", help="optional comma-separated benchmark session ids")
    p.add_argument("--full", action="store_true")
    p = sub.add_parser("day", help="plan one recording day from metadata and review state")
    p.add_argument(
        "--root",
        type=Path,
        default=default_automatic_recordings_dir(),
        help="recording archive root; defaults to pipeline/recording/data",
    )
    p.add_argument("--date", help="recording day, YYYY-MM-DD; omit for retained-archive coverage")
    p.add_argument("--benchmark-manifest", type=Path, default=_REPO_ROOT / "pipeline" / "passage" / "review" / "labels" / "passage_current_real_benchmark.json")
    p.add_argument("--benchmark-sha256", help=argparse.SUPPRESS)
    p.add_argument("--review-root", type=Path)
    p.add_argument("--claim-next", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--claim-owner", help=argparse.SUPPRESS)
    p.add_argument("--claim-ttl-seconds", type=float, default=1200.0, help=argparse.SUPPRESS)
    p.add_argument("--deep", action="store_true", help="also rank active no-event footage from safe YOLO/pose/tracker sidecars")
    p.add_argument("--include-deferred", action="store_true", help="include previously deferred intervals for a cleanup/revisit pass")
    p.add_argument(
        "--selection-integrity",
        choices=("candidate_blind_navigation", "passage_output_selected_audit"),
        help="limit the day queue before claiming/ranking the next action",
    )
    p.add_argument("--output", type=Path)
    p.add_argument("--full", action="store_true", help="print the complete machine-readable day inventory instead of the bounded summary")
    p = sub.add_parser("label", help="record one reviewed entry, exit, or no-crossing decision")
    p.add_argument("--review", type=Path, required=True)
    p.add_argument("--truth", choices=("entry", "exit", "no_crossing", "no-crossing"), required=True)
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--end", type=float, required=True)
    p.add_argument("--case-id")
    p.add_argument("--notes", default="")
    p.add_argument("--camera-role", choices=("both", "inside", "outside"), default="both")
    p.add_argument("--release-claim", action="store_true", help=argparse.SUPPRESS)
    p = sub.add_parser("retract", help="retract one reviewed finding while preserving audit history")
    p.add_argument("--review", type=Path, required=True)
    p.add_argument("--case-id", required=True)
    p.add_argument("--reason", required=True)
    p.add_argument("--release-claim", action="store_true", help=argparse.SUPPRESS)
    p = sub.add_parser("resolve-defer", help="resolve one active deferred interval while preserving audit history")
    p.add_argument("--review", type=Path, required=True)
    p.add_argument("--defer-id", required=True)
    p.add_argument("--reason", required=True)
    p.add_argument("--release-claim", action="store_true", help=argparse.SUPPRESS)
    p = sub.add_parser("apply-review", help="apply several decisions to one review in one process")
    p.add_argument("--review", type=Path, required=True)
    p.add_argument("--decisions-base64", required=True)
    p.add_argument("--release-claim", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--complete", action="store_true", help=argparse.SUPPRESS)
    p = sub.add_parser("finish-review")
    p.add_argument("--review", type=Path, required=True)
    p.add_argument("--keep-claim", action="store_true", help=argparse.SUPPRESS)
    p = sub.add_parser(
        "resolve-deferred-by-reason",
        help="resolve active deferred intervals with one exact reason across a review root",
    )
    p.add_argument("--review-root", type=Path, required=True)
    p.add_argument("--reason", required=True)
    p.add_argument("--resolution-reason", required=True)
    p.add_argument("--session-prefix", default="")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("batch")
    p.add_argument(
        "--root",
        type=Path,
        default=default_automatic_recordings_dir(),
    )
    p.add_argument("--date", required=True)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-source-mb", type=float, default=96.0)
    p.add_argument("--batch-id", required=True)
    p.add_argument("--claim-owner", required=True)
    p.add_argument("--claim-ttl-seconds", type=float, default=1200.0)
    p.add_argument("--benchmark-manifest", type=Path, default=_REPO_ROOT / "pipeline" / "passage" / "review" / "labels" / "passage_current_real_benchmark.json")
    p.add_argument("--benchmark-sha256", help=argparse.SUPPRESS)
    p.add_argument("--review-root", type=Path)
    p.add_argument("--batch-root", type=Path)
    p.add_argument("--deep", action="store_true")
    p.add_argument("--include-deferred", action="store_true")
    p.add_argument("--selection-integrity", choices=("candidate_blind_navigation", "passage_output_selected_audit"))
    p.add_argument("--full", action="store_true")
    p = sub.add_parser("refine")
    p.add_argument("--source-batch", type=Path, required=True)
    p.add_argument("--output-batch-id", required=True)
    p.add_argument("--batch-root", type=Path)
    p.add_argument(
        "--fps",
        type=_parse_fps_cli,
        default=8.0,
        help="refinement cadence: positive number or 'native' for every saved frame",
    )
    p.add_argument("--frames", type=int, default=64)
    p.add_argument("--sessions", help="optional comma-separated session ids from the source batch")
    p.add_argument("--claim-ttl-seconds", type=float, default=1200.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--full", action="store_true")
    p = sub.add_parser("label-batch")
    p.add_argument("--source-batch", type=Path, required=True)
    p.add_argument("--decisions-base64", required=True)
    p.add_argument("--output-batch-id", required=True)
    p.add_argument("--batch-root", type=Path)
    p.add_argument("--full", action="store_true")
    p = sub.add_parser("release-claims")
    p.add_argument("--review-root", type=Path, required=True)
    p.add_argument("--owner", required=True)
    p = sub.add_parser("unconfirmed", help="aggregate unconfirmed development cues without identifying sessions")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--date", required=True)
    p = sub.add_parser("catalog")
    p.add_argument("--root", type=Path, required=True); p.add_argument("--mode", choices=("discovery","blind"), default="discovery"); p.add_argument("--interesting-only", action="store_true"); p.add_argument("--date", help="limit to one recording day, YYYY-MM-DD"); p.add_argument("--top", type=int); p.add_argument("--output", type=Path)
    p.add_argument("--full", action="store_true", help="print all selected catalog rows")
    p.add_argument("--quality", action="store_true", help="check paired-contact source clocks without video or sample decoding")
    p = sub.add_parser("queue")
    p.add_argument("--root", type=Path, required=True); p.add_argument("--benchmark-manifest", type=Path); p.add_argument("--min-fps", type=float, default=10.0); p.add_argument("--per-day", type=int, default=4); p.add_argument("--limit", type=int, default=40); p.add_argument("--output", type=Path)
    p = sub.add_parser("triage-queue")
    p.add_argument("--queue", type=Path, required=True); p.add_argument("--max-sessions", type=int); p.add_argument("--max-windows", type=int, default=8); p.add_argument("--output", type=Path)
    p = sub.add_parser("plan")
    p.add_argument("--session", type=Path, required=True); p.add_argument("--signals", default="pose,event,id,track"); p.add_argument("--max-windows", type=int, default=8); p.add_argument("--output", type=Path)
    p = sub.add_parser("storyboard")
    p.add_argument("--session", type=Path, required=True); p.add_argument("--start", type=float, required=True); p.add_argument("--end", type=float, required=True); p.add_argument("--fps", type=float, required=True); p.add_argument("--output-dir", type=Path, required=True); p.add_argument("--camera-width", type=int, default=420); p.add_argument("--tiles-per-page", type=int, default=12); p.add_argument("--columns", type=int, default=0, help="0 chooses a near-square grid automatically"); p.add_argument("--camera", choices=("inside","outside","both"), default="both")
    p = sub.add_parser("trail")
    p.add_argument("--session", type=Path, required=True); p.add_argument("--start", type=float, required=True); p.add_argument("--end", type=float, required=True); p.add_argument("--frames", type=int, default=16); p.add_argument("--camera-width", type=int, default=720); p.add_argument("--camera", choices=("inside","outside","both"), default="both"); p.add_argument("--motion-threshold", type=float, default=22.0); p.add_argument("--output-dir", type=Path, required=True)
    p = sub.add_parser("zoom")
    p.add_argument("--session", type=Path, required=True); p.add_argument("--start", type=float, required=True); p.add_argument("--end", type=float, required=True); p.add_argument("--center", type=float); p.add_argument("--frames", type=int, default=16); p.add_argument("--focus-seconds", type=float, default=2.0); p.add_argument("--camera-width", type=int, default=420); p.add_argument("--columns", type=int, default=0, help="0 chooses a near-square grid automatically"); p.add_argument("--output-dir", type=Path, required=True)
    p = sub.add_parser("exhaustive")
    p.add_argument("--session", type=Path, required=True); p.add_argument("--fps", type=float, default=8.0); p.add_argument("--frames-per-chunk", type=int, default=64); p.add_argument("--camera-width", type=int, default=560); p.add_argument("--columns", type=int, default=0, help="0 chooses a near-square grid automatically"); p.add_argument("--tiles-per-page", type=int, default=12); p.add_argument("--camera", choices=("inside","outside","both"), default="both"); p.add_argument("--output-dir", type=Path, required=True)
    p = sub.add_parser("promote-passage")
    p.add_argument("--review", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--require-provenance", action="store_true", help=argparse.SUPPRESS)
    p = sub.add_parser("freeze-observations")
    p.add_argument("--session", type=Path, required=True)
    p.add_argument("--truth", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)

    p = sub.add_parser("wire-benchmark")
    p.add_argument("--truth", type=Path, required=True)
    p.add_argument("--source-dir", type=Path)
    p.add_argument("--trace-dir", type=Path)
    p.add_argument(
        "--benchmark-manifest",
        type=Path,
        default=_REPO_ROOT / "pipeline" / "passage" / "review" / "labels" / "passage_current_real_benchmark.json",
    )
    p = sub.add_parser("init-review")
    p.add_argument("--claim-owner", help=argparse.SUPPRESS)
    p.add_argument("--session", type=Path, required=True)
    p.add_argument("--review-root", type=Path)
    p.add_argument(
        "--selection-integrity",
        default="candidate_blind_navigation",
        choices=("candidate_blind_navigation", "passage_output_selected_audit"),
    )
    p = sub.add_parser("inspect", help="build the normal bounded coarse-to-fine agent review packet")
    p.add_argument("--session", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, help="defaults to pipeline/passage/review/data/reviews/<session-id>")
    p.add_argument("--transport-dir", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--mode", choices=("discovery", "blind"), default="blind")
    p.add_argument("--signals", default="pose,event,id,track")
    p.add_argument("--overview-fps", type=float)
    p.add_argument("--overview-frames", type=int, default=8, help="sparse whole-session context budget; auto uses one aligned timeline")
    p.add_argument("--focus-fps", type=float, default=5.0, help="automatic refinement ceiling; quiet spans use fewer images")
    p.add_argument("--max-focus-frames", type=int, default=24)
    p.add_argument("--max-windows", type=int, default=8)
    p.add_argument("--max-contrast-windows", type=int, default=3, help="candidate-blind person-active spans with usable evidence from both cameras for visual hard-negative review; never auto-labeled")
    p.add_argument("--blind-activity-fps", type=float, default=2.0)
    p.add_argument("--blind-activity-threshold", type=float, default=0.035)
    p.add_argument("--start", "--from", dest="start", type=float, help="focus on a known interval without scanning the whole clip")
    p.add_argument("--end", "--to", dest="end", type=float)
    p.add_argument("--center", type=float)
    p.add_argument("--frames", type=int, default=8, help="first-look visual budget; dense sheets can use more with an explicit override")
    p.add_argument("--focus-seconds", type=float, default=2.0)
    p.add_argument("--fps", type=_parse_fps_cli, help="explicit cadence for --start/--end: positive number is bounded by --frames; 'native' renders every saved frame in the range")
    p.add_argument("--camera", choices=("inside", "outside", "both"), default="both")
    p.add_argument("--camera-width", type=int, default=420, help="rendered width per camera tile")
    p.add_argument("--columns", type=int, default=0, help="0 chooses a near-square contact-sheet grid automatically")
    p.add_argument("--view", choices=("auto", "timeline", "sheet", "trail", "both", "meta"), default="auto", help="auto uses aligned timelines; sheet is dense chronology, trail is motion-only localization, meta renders no pixels and exposes camera/detector availability diagnostics")
    p.add_argument("--selection-integrity", help="selection provenance from the day plan, e.g. passage_output_selected_audit")
    p.add_argument("--meta-bin", type=float, default=1.0, help="seconds per metadata timeline bin for --view meta; lower values give deeper temporal detail")
    p.add_argument("--full", action="store_true", help="print the complete packet/metadata JSON instead of the compact agent summary")
    p.add_argument("--segments", type=Path, help='JSON list: {"seconds":[12,18],"camera":"outside","fps":2,"max_frames":16}, or {"frame_range":[1,15]}; frames are 1-based inclusive')
    args = parser.parse_args()
    if args.command in {"save-sessions", "finish-sessions"}:
        payload = json.loads(base64.b64decode(args.payload_base64))
        result = save_sessions(args.root, args.review_root, payload) if args.command == "save-sessions" else finish_sessions(args.review_root, payload)
    elif args.command == "wire-bundle":
        result = wire_review_bundle(args.archive, args.mirror_root, args.benchmark_manifest,
                                    split=args.split, exclude_manifest=args.exclude_manifest)
    elif args.command == "day":
        if args.benchmark_sha256:
            _require_sha256(args.benchmark_manifest, args.benchmark_sha256, label="benchmark manifest")
        result = day_plan(
            args.root,
            date=args.date,
            benchmark_manifest=args.benchmark_manifest,
            review_root=args.review_root,
            deep_metadata=args.deep,
            include_deferred=args.include_deferred,
            selection_integrity=args.selection_integrity,
            claim_next=args.claim_next,
            claim_owner=args.claim_owner,
            claim_ttl_seconds=args.claim_ttl_seconds,
        )
        if args.output:
            _write(args.output, result)
    elif args.command == "label":
        result = label_review(
            args.review,
            truth=args.truth,
            start_seconds=args.start,
            end_seconds=args.end,
            case_id=args.case_id,
            notes=args.notes,
            camera_role=args.camera_role,
            release_claim=args.release_claim,
        )
    elif args.command == "retract":
        result = retract_review(
            args.review,
            case_id=args.case_id,
            reason=args.reason,
            release_claim=args.release_claim,
        )
    elif args.command == "resolve-defer":
        result = resolve_defer_review(
            args.review,
            defer_id=args.defer_id,
            reason=args.reason,
            release_claim=args.release_claim,
        )
    elif args.command == "apply-review":
        try:
            decoded = base64.b64decode(args.decisions_base64, validate=True).decode("utf-8")
            decision_payload = json.loads(decoded)
        except Exception as exc:
            raise ValueError("apply-review decisions must be valid base64-encoded UTF-8 JSON") from exc
        decisions = decision_payload.get("decisions") if isinstance(decision_payload, Mapping) else decision_payload
        if not isinstance(decisions, list):
            raise ValueError("apply-review JSON must be an array or an object with a decisions array")
        selection_integrity = (
            str(decision_payload.get("selection_integrity") or "").strip() or None
            if isinstance(decision_payload, Mapping)
            else None
        )
        result = apply_review_decisions(
            args.review,
            decisions=decisions,
            selection_integrity=selection_integrity,
            release_claim=args.release_claim,
            complete=args.complete,
        )
    elif args.command == "finish-review":
        result = finish_review(args.review, release_claim=not args.keep_claim)
    elif args.command == "audit-reviews":
        if args.benchmark_sha256:
            _require_sha256(args.benchmark_manifest, args.benchmark_sha256, label="benchmark manifest")
        result = audit_review_state(
            args.review_root,
            date=args.date,
            benchmark_manifest=args.benchmark_manifest,
        )
    elif args.command == "audit-benchmark-labels":
        result = benchmark_label_audit_packet(
            args.benchmark_manifest,
            args.output_dir,
            frames_per_interval=args.frames,
            camera_width=args.camera_width,
            intervals_per_page=args.intervals_per_page,
            workers=args.workers,
            session_ids=(
                [value.strip() for value in args.sessions.split(",") if value.strip()]
                if args.sessions else None
            ),
        )
    elif args.command == "resolve-deferred-by-reason":
        result = resolve_deferred_by_reason(
            args.review_root,
            reason=args.reason,
            resolution_reason=args.resolution_reason,
            session_prefix=args.session_prefix,
            dry_run=args.dry_run,
        )
    elif args.command == "batch":
        if args.benchmark_sha256:
            _require_sha256(args.benchmark_manifest, args.benchmark_sha256, label="benchmark manifest")
        result = batch_first_look(
            args.root,
            date=args.date,
            batch_id=args.batch_id,
            claim_owner=args.claim_owner,
            count=args.count,
            benchmark_manifest=args.benchmark_manifest,
            review_root=args.review_root,
            batch_root=args.batch_root,
            claim_ttl_seconds=args.claim_ttl_seconds,
            deep_metadata=args.deep,
            include_deferred=args.include_deferred,
            selection_integrity=args.selection_integrity,
            frame_budget=args.frames,
            workers=args.workers,
            max_source_bytes=(
                None if args.max_source_mb <= 0
                else int(args.max_source_mb * 1024 * 1024)
            ),
        )
    elif args.command == "refine":
        result = refine_review_batch(
            args.source_batch,
            output_batch_id=args.output_batch_id,
            batch_root=args.batch_root,
            sample_fps=args.fps,
            frame_budget=args.frames,
            session_ids=(
                [value.strip() for value in args.sessions.split(",") if value.strip()]
                if args.sessions else None
            ),
            claim_ttl_seconds=args.claim_ttl_seconds,
            workers=args.workers,
        )
    elif args.command == "label-batch":
        try:
            decoded = base64.b64decode(args.decisions_base64, validate=True).decode("utf-8")
            decision_payload = json.loads(decoded)
        except Exception as exc:
            raise ValueError("label-batch decisions must be valid base64-encoded UTF-8 JSON") from exc
        decisions = decision_payload.get("decisions") if isinstance(decision_payload, Mapping) else decision_payload
        if not isinstance(decisions, list):
            raise ValueError("label-batch JSON must be an array or an object with a decisions array")
        result = label_review_batch(
            args.source_batch,
            decisions=decisions,
            output_batch_id=args.output_batch_id,
            batch_root=args.batch_root,
        )
    elif args.command == "release-claims":
        result = release_review_claims_by_owner(
            args.review_root,
            owner=args.owner,
        )
    elif args.command == "unconfirmed":
        result = unconfirmed_activity(args.root, date=args.date)
    elif args.command == "catalog":
        result = catalog(args.root, mode=args.mode, interesting_only=args.interesting_only,
                         limit=args.top, date=args.date, quality=args.quality)
        if args.output:
            _write(args.output, result)
    elif args.command == "queue":
        result = review_queue(
            args.root,
            benchmark_manifest=args.benchmark_manifest,
            min_fps=args.min_fps,
            per_day=args.per_day,
            limit=args.limit,
        )
        if args.output: _write(args.output, result)
    elif args.command == "triage-queue":
        result = triage_review_queue(
            args.queue,
            max_sessions=args.max_sessions,
            max_windows=args.max_windows,
        )
        if args.output: _write(args.output, result)
    elif args.command == "plan":
        result = plan_from_samples(_samples_path(args.session), signals=[v.strip() for v in args.signals.split(",") if v.strip()], max_windows=args.max_windows)
        if args.output: _write(args.output, result)
    elif args.command == "storyboard":
        result = storyboard(
            args.session,
            args.output_dir,
            start_seconds=args.start,
            end_seconds=args.end,
            sample_fps=args.fps,
            camera_width=args.camera_width,
            tiles_per_page=args.tiles_per_page,
            columns=args.columns,
            camera=args.camera,
        )
    elif args.command == "trail":
        result = trail(
            args.session,
            args.output_dir,
            start_seconds=args.start,
            end_seconds=args.end,
            frame_budget=args.frames,
            camera_width=args.camera_width,
            camera=args.camera,
            motion_threshold=args.motion_threshold,
        )
    elif args.command == "zoom":
        result = zoom(
            args.session,
            args.output_dir,
            start_seconds=args.start,
            end_seconds=args.end,
            center_seconds=args.center,
            frame_budget=args.frames,
            focus_seconds=args.focus_seconds,
            camera_width=args.camera_width,
            columns=args.columns,
        )
    elif args.command == "exhaustive":
        result = exhaustive_review(
            args.session,
            args.output_dir,
            sample_fps=args.fps,
            max_frames_per_chunk=args.frames_per_chunk,
            camera_width=args.camera_width,
            columns=args.columns,
            tiles_per_page=args.tiles_per_page,
            camera=args.camera,
        )
    elif args.command == "promote-passage":
        result = promote_passage_review(
            args.review,
            args.output,
            require_provenance=args.require_provenance,
        )
    elif args.command == "freeze-observations":
        result = freeze_recording_observations(args.session, args.truth, args.output_dir)
    elif args.command == "wire-benchmark":
        result = wire_passage_benchmark_truth(
            args.truth,
            source_dir=args.source_dir, trace_dir=args.trace_dir,
            manifest_path=args.benchmark_manifest,
        )
    elif args.command == "init-review":
        result = init_review_state(
            args.session,
            review_root=args.review_root,
            selection_integrity=args.selection_integrity,
            claim_owner=args.claim_owner,
        )
    else:
        output_dir = args.output_dir or (DEFAULT_REVIEW_ROOT / args.session.name)
        signals = [v.strip() for v in args.signals.split(",") if v.strip()]
        if args.view == "meta":
            result = metadata_inspect(
                args.session,
                mode=args.mode,
                start_seconds=args.start,
                end_seconds=args.end,
                timeline_bin_seconds=args.meta_bin,
                max_windows=args.max_windows,
                max_contrast_windows=args.max_contrast_windows,
                signals=signals,
            )
            output_dir.mkdir(parents=True, exist_ok=True)
            meta_path = output_dir / "metadata.json"
            _write(meta_path, result)
            result["metadata_path"] = str(meta_path.resolve())
        else:
            sample_fps = args.fps
            result = packet(
                args.session,
                output_dir,
                mode=args.mode,
                signals=signals,
                overview_fps=args.overview_fps,
                overview_frames=args.overview_frames,
                focus_fps=args.focus_fps,
                max_windows=args.max_windows,
                max_contrast_windows=args.max_contrast_windows,
                blind_activity_fps=args.blind_activity_fps,
                blind_activity_threshold=args.blind_activity_threshold,
                max_focus_frames=args.max_focus_frames,
                start_seconds=args.start, end_seconds=args.end, center_seconds=args.center,
                frame_budget=args.frames, focus_seconds=args.focus_seconds,
                sample_fps=sample_fps,
                camera=args.camera,
                camera_width=args.camera_width,
                columns=args.columns,
                view=args.view,
                segments=json.loads(args.segments.read_text(encoding="utf-8")) if args.segments else None,
                selection_integrity=args.selection_integrity,
            )
        if args.transport_dir is not None:
            image_paths = [
                Path(str(page.get("path") or ""))
                for page in _packet_page_rows(result)
                if str(page.get("path") or "").strip()
            ]
            _stage_review_transport(
                output_dir,
                args.transport_dir,
                image_paths=image_paths,
            )
            result["transport_dir"] = str(args.transport_dir.resolve())
    full_stdout = bool(getattr(args, "full", False))
    print(json.dumps(result if full_stdout else _compact_cli_result(args.command, result), indent=2))


if __name__ == "__main__":
    main()
