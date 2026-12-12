"""Video-native Passage review transport for multimodal agents.

Media preparation, inspection and time mapping for the shared review workflow.
It never calls a model or decides Passage truth.
"""
from __future__ import annotations

import argparse
import base64
import functools
import hashlib
import json
import math
import re
import gzip
from pathlib import Path
import shutil
import subprocess
import sys
import time
from statistics import median
from datetime import datetime, timedelta
from typing import Any, Mapping, Sequence

import cv2

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PIPELINE_SRC = _REPO_ROOT / "."
if str(_PIPELINE_SRC) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_SRC))

from pipeline.recording.writer import (
    PASSAGE_BOTTOM_CONTACT_RATIO,
    REVIEW_SUMMARY_VERSION,
    VALIDATION_AUDIT_MARKER,
    build_recording_review_summary,
    passage_review_windows,
)
from pipeline.recording.sidecars import camera_evidence_unavailable, loads_person_sample, open_jsonl_text, samples_path
from pipeline.recording.timing import (
    MAX_AUDIT_SOURCE_GAP_MS, audit_source_gap_eligible,
    load_timing_rows, measured_camera_rates, measured_source_cadence,
)
from pipeline.recording.library import SITE_TIME_ZONE


PACKAGE_FILENAME = "package.json"
VIDEO_FILENAME = "review.mp4"
PACKAGE_SCHEMA_VERSION = 15
REFINEMENT_SCHEMA_VERSION = 2
CROSSING_GUIDANCE = (
    "Pixels decide crossing truth; metadata and model predictions do not. "
    "Label a crossing only when visible motion supports entry (outside to inside) or exit "
    "(inside to outside). A crossing can occur outside one view. The views can overlap, "
    "and paired frames can be slightly skewed. Appearance, disappearance or resemblance "
    "alone does not prove a crossing or the same person. Leave unclear events unknown. "
)
REVIEW_HINT = (
    "Left is outside; right is inside. Use video for motion and images for exact-frame checks. "
    "You can use both for the same review. " + CROSSING_GUIDANCE +
    "F is the original source-frame number. Save crossings with truth "
    "set to entry or exit and integer start_frame/end_frame. Keep the media name. Optional tracks use "
    "{ref,start_frame,end_frame} only for portions visibly belonging to that person. "
    "Use refine or image zoom for unclear spans. Fetch neighboring footage or defer clipped "
    "events. Mark a whole clip no_crossing only after inspecting every clip or image page. "
    "Save handles time mapping and keeps labels before clearing disposable review media."
)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _clip_filename(index: int, sources: Mapping[str, Any], timing: Mapping[str, Any], clip: Mapping[str, Any]) -> str:
    binding = {"sources": {role: {key: source[key] for key in ("sha256", "fps", "frame_count")} for role, source in sources.items()},
               "segments": timing["segments"], "slowdown": timing["slowdown_factor"],
               "media_sha256": clip["sha256"], "offset": clip["overview_start_seconds"]}
    if timing.get("source_clock_sha256"):
        binding["source_clock_sha256"] = timing["source_clock_sha256"]
        binding["observations_sha256"] = timing["observations_sha256"]
    token = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()[:16]
    return f"review-{index:03d}-{token}.mp4"


def _refinement_filename(metadata: Mapping[str, Any]) -> str:
    binding = {"sources": metadata["source_clips"], "start": metadata["overview_start_seconds"],
               "end": metadata["overview_end_seconds"], "fps": metadata["inspection_fps"]}
    if metadata.get("crop") is not None:
        binding["crop"] = metadata["crop"]
    token = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()[:20]
    return f"refine-{token}.mp4"


def _session_videos(session: Path) -> tuple[Path, Path]:
    result: list[Path] = []
    for names in (("camera_a.mp4", "cam_A.mp4"), ("camera_b.mp4", "cam_B.mp4")):
        found = next((session / name for name in names if (session / name).is_file()), None)
        if found is None:
            raise FileNotFoundError(f"paired Passage videos are incomplete in {session}")
        result.append(found)
    return result[0], result[1]


def _probe(path: Path) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"could not open video: {path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    if fps <= 0 or frames <= 0 or width <= 0 or height <= 0:
        raise RuntimeError(f"invalid video metadata: {path}")
    return {
        "path": str(path.resolve()),
        "fps": round(fps, 6),
        "frame_count": frames,
        "duration_seconds": round(frames / fps, 6),
        "width": width,
        "height": height,
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _timing_rows(session: Path, manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    timing = dict(manifest.get("timing") or {})
    timing.setdefault("index_file", "timing.jsonl")
    rows = load_timing_rows(session, {"timing": timing})
    for index, row in enumerate(rows):
        if int(row.get("sample_index", index)) != index or int(row.get("video_index", index)) != index:
            raise ValueError("source timing index is not contiguous with the saved frames")
    return rows


def _timing_summary(raw_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Record source-timing diagnostics while keeping labels on media time."""
    skews: list[float] = []
    encoded: list[float] = []
    for row in raw_rows:
        try:
            skews.append(abs(float(row["pair_skew_ms"])))
        except (KeyError, TypeError, ValueError):
            pass
        try:
            encoded.append(float(row["encoded_at_seconds"]))
        except (KeyError, TypeError, ValueError):
            pass
    skews.sort()
    p95 = None
    if skews:
        p95 = skews[min(len(skews) - 1, math.ceil(0.95 * len(skews)) - 1)]
    return {
        "mode": "paired_media_time",
        "master_camera": "inside",
        "player_seconds_are_truth_seconds": True,
        "source_timing_index_present": bool(raw_rows),
        "source_timing_row_count": len(raw_rows),
        "source_cadence": measured_source_cadence(raw_rows),
        "max_pair_skew_ms": None if not skews else round(max(skews), 6),
        "p95_pair_skew_ms": None if p95 is None else round(p95, 6),
        "last_encoded_at_seconds": None if not encoded else round(max(encoded), 6),
        "note": (
            "Recorder timing is audit metadata only. Passage review labels use review.mp4 "
            "player seconds on the shared paired-media timeline."
        ),
    }


def _source_clock(manifest: Mapping[str, Any], rows: list[dict[str, Any]], indices: list[int]) -> list[dict[str, Any]]:
    """Display the recorder's anchored source clock, never playback or file-name time."""
    anchor = (manifest.get("timing") or {}).get("anchor") or {}
    wall_ns = anchor.get("wall_unix_ns")
    clock = []
    for index in indices:
        at = None
        offset = rows[index].get("pair_source_offset_ms") if rows else None
        if wall_ns is not None and offset is not None:
            unix_ns = int(wall_ns) + round(float(offset) * 1_000_000)
            recorded = datetime.fromtimestamp(unix_ns // 1_000_000_000, SITE_TIME_ZONE) + timedelta(microseconds=(unix_ns % 1_000_000_000) // 1_000)
            at = recorded.isoformat(timespec="milliseconds")
        clock.append({"frame": index, "recorded_at": at})
    return clock


def _track_fragments(observations: list[dict[str, Any]], clock: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Give camera-local tracker IDs stable references across missing detections."""
    clock_by_frame = {row["frame"]: row["recorded_at"] for row in clock}
    fragments = []
    latest = {}
    for row in observations:
        index = row["sample_index"]
        for slot, role in (("A", "inside"), ("B", "outside")):
            camera = row["tracks"].get(slot) or {}
            for track in sorted(camera.get("tracks", []), key=lambda item: item["track_id"]):
                key = (slot, camera.get("engine_run_id"), track["track_id"])
                fragment = latest.get(key)
                if fragment is None:
                    fragment = {"ref": f"T{len(fragments) + 1}", "camera": role,
                                "track_id": track["track_id"], "engine_run_id": camera.get("engine_run_id"),
                                "start_frame": index, "end_frame": index,
                                "start_at": clock_by_frame.get(index), "end_at": clock_by_frame.get(index)}
                    fragments.append(fragment)
                    latest[key] = fragment
                fragment["end_frame"] = index
                fragment["end_at"] = clock_by_frame.get(index)
    return fragments


def _anonymous_observations(session: Path, indices: list[int], fps: float) -> list[dict[str, Any]]:
    selected = set(indices)
    observations = []
    if not samples_path(session).is_file():
        return observations
    with open_jsonl_text(samples_path(session)) as source:
        for line in source:
            row = loads_person_sample(line)
            index = int(row["sample_index"])
            if index not in selected:
                continue
            tracks = {}
            for slot in ("A", "B"):
                camera = (row.get("tracks") or {}).get(slot)
                if not isinstance(camera, Mapping):
                    continue
                tracks[slot] = {key: camera[key] for key in ("frame_size", "captured_at_ns", "engine_run_id", "tracker_lifecycle") if key in camera}
                frame = row.get(slot) or {}
                tracks[slot].update({key: frame[key] for key in ("frame_index", "captured_at_ns", "engine_run_id", "tracker_lifecycle", "recording_available") if key in frame})
                if camera_evidence_unavailable(row, slot):
                    tracks[slot].pop("tracker_lifecycle", None)
                    tracks[slot].update(evidence_unavailable=True, tracks=[])
                    continue
                tracks[slot]["tracks"] = [{key: track[key] for key in ("track_id", "bbox", "confidence", "pose_keypoints", "track_association") if key in track} for track in camera.get("tracks", [])]
            observations.append({"sample_index": index, "session_seconds": index / fps, "tracks": tracks})
    return observations


def _recorded_frames(clock: list[dict[str, Any]], start: Any, end: Any) -> tuple[int, int]:
    left, right = datetime.fromisoformat(str(start)), datetime.fromisoformat(str(end))
    if left.tzinfo is None or right.tzinfo is None or right < left:
        raise ValueError("recorded timestamps require a date, timezone and ordered bounds")
    frames = [(row["frame"], datetime.fromisoformat(row["recorded_at"]))
              for row in clock if row["recorded_at"] is not None]
    steps = [(b - a).total_seconds() for (i, a), (j, b) in zip(frames, frames[1:])
             if j == i + 1 and b > a]
    tolerance = max(.002, median(steps) / 2 if steps else 0)
    def nearest(at: datetime, *, last: bool) -> int:
        distances = [(abs((timestamp - at).total_seconds()), frame) for frame, timestamp in frames]
        distance = min((delta for delta, _ in distances), default=float("inf"))
        if distance > tolerance + 1e-6:
            raise ValueError("printed recorded timestamps must be within half a retained frame interval; omitted footage cannot be labeled")
        matches = [frame for delta, frame in distances if abs(delta - distance) < 1e-9]
        return max(matches) if last else min(matches)
    start_frame = nearest(left, last=False)
    return start_frame, start_frame if left == right else nearest(right, last=True)


def _doorway_contacts(observations: list[dict[str, Any]], fragments: list[dict[str, Any]], clock: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Factual bottom-contact spans, with no crossing or identity prediction."""
    contacts: dict[tuple[str, int], list[int]] = {}
    for row in observations:
        for slot, role in (("A", "inside"), ("B", "outside")):
            camera = row["tracks"].get(slot) or {}
            height = (camera.get("frame_size") or [0, 0])[1]
            for track in camera.get("tracks", []):
                if height and track.get("bbox") and track["bbox"][3] / height >= PASSAGE_BOTTOM_CONTACT_RATIO:
                    contacts.setdefault((role, track["track_id"]), []).append(row["sample_index"])
    by_frame = {row["frame"]: row["recorded_at"] for row in clock}
    spans = []
    for fragment in fragments:
        frames = [index for index in contacts.get((fragment["camera"], fragment["track_id"]), [])
                  if fragment["start_frame"] <= index <= fragment["end_frame"]]
        if frames:
            spans.append({"ref": fragment["ref"], "camera": fragment["camera"],
                          "start_frame": frames[0], "end_frame": frames[-1],
                          "start_at": by_frame.get(frames[0]), "end_at": by_frame.get(frames[-1])})
    return spans


def _write_clock_subtitles(path: Path, clock: list[dict[str, Any]], observations: list[dict[str, Any]], fragments: list[dict[str, Any]], *, width: int, height: int, fps: float) -> None:
    font_size = max(12, round(width / 48))
    track_font_size = max(12, font_size - 4)
    by_frame = {row["sample_index"]: row for row in observations}
    references = {(item["camera"], item["track_id"], index): item["ref"]
                  for item in fragments for index in range(item["start_frame"], item["end_frame"] + 1)}
    def ass_time(seconds: float) -> str:
        # Floor boundaries so every video frame receives its own clock at PTS,
        # despite ASS's centisecond precision (15 FPS / 4 is not integral).
        ticks = math.floor(seconds * 100 + 1e-7)
        return f"{ticks // 360000}:{ticks // 6000 % 60:02}:{ticks // 100 % 60:02}.{ticks % 100:02}"
    header = (
        f"[Script Info]\nScriptType: v4.00+\nPlayResX: {width}\nPlayResY: {height}\n"
        "[V4+ Styles]\nFormat: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding\n"
        f"Style: Clock,DejaVu Sans,{font_size},&H00FFFFFF,&H00FFFFFF,&H40000000,&H40000000,0,0,0,0,100,100,0,0,3,1,0,8,0,0,0,1\n"
        f"Style: Track,DejaVu Sans,{track_font_size},&H0000FFCC,&H0000FFCC,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,1,0,7,0,0,0,1\n"
        "[Events]\nFormat: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n"
    )
    with path.open("w", encoding="utf-8") as handle:
        handle.write(header)
        for index, row in enumerate(clock):
            text = f"F {row['frame']}"
            interval = f"{ass_time(index / fps)},{ass_time((index + 1) / fps)}"
            handle.write(f"Dialogue: 3,{interval},Clock,,0,0,0,,{{\\an8\\pos({width // 2},0)}}{text}\n")
            badge_width = math.ceil(len(text) * font_size * .7) + 4
            occupied = [((width - badge_width) / 2, 0, (width + badge_width) / 2, font_size + 2)]
            for slot, role, x_origin in (("B", "outside", 0), ("A", "inside", width / 2)):
                camera = (by_frame.get(row["frame"], {}).get("tracks") or {}).get(slot) or {}
                size = camera.get("frame_size")
                if not size or size[0] <= 0 or size[1] <= 0:
                    continue
                for track in camera.get("tracks", []):
                    box, track_id = track.get("bbox"), track.get("track_id")
                    if not box or len(box) != 4 or not isinstance(track_id, int):
                        continue
                    x1, y1, x2, y2 = box
                    x1, x2 = (round(x_origin + min(size[0], max(0, x)) * width / 2 / size[0]) for x in (x1, x2))
                    y1, y2 = (round(min(size[1], max(0, y)) * height / size[1]) for y in (y1, y2))
                    outline = f"{{\\an7\\pos(0,0)\\p1\\bord1\\3c&H00FFCC&\\1a&HFF&}}m {x1} {y1} l {x2} {y1} {x2} {y2} {x1} {y2} {x1} {y1}"
                    ref = references[(role, track_id, row['frame'])]
                    # Keep the full tag in its camera viewport, including clipped boxes.
                    label_width = math.ceil(len(ref) * track_font_size * .7) + 4
                    label_height = track_font_size + 4
                    label_x = max(round(x_origin) + 2, min(x1 + 2, round(x_origin + width / 2) - label_width - 2))
                    label_y = y1 - label_height - 2
                    if label_y < 2:
                        label_y = y1 + 2
                    label_y = max(2, min(label_y, height - label_height - 2))
                    # Move crowded tags down in small rows instead of painting over another ID.
                    while (label_y + 2 * label_height + 4 <= height
                           and any(label_x < right + 2 and label_x + label_width > left - 2
                                   and label_y < bottom + 2 and label_y + label_height > top - 2
                                   for left, top, right, bottom in occupied)):
                        label_y += label_height + 2
                    occupied.append((label_x, label_y, label_x + label_width, label_y + label_height))
                    if label_y > y2:
                        outline += f" m {max(x1, min(x2, label_x))} {y2} l {label_x} {label_y}"
                    label = f"{{\\an7\\q2\\pos({label_x},{label_y})}}{ref}"
                    handle.write(f"Dialogue: 1,{interval},Track,,0,0,0,,{outline}\n")
                    handle.write(f"Dialogue: 2,{interval},Track,,0,0,0,,{label}\n")


def _ffmpeg() -> str:
    value = shutil.which("ffmpeg")
    if not value:
        raise RuntimeError("ffmpeg is required for video-native review packages")
    return value


@functools.lru_cache(maxsize=8)
def _ffmpeg_has_encoder(name: str) -> bool:
    completed = subprocess.run(
        [_ffmpeg(), "-hide_banner", "-encoders"],
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.returncode == 0 and name in completed.stdout


def prepare_review_video(
    session: Path,
    output_dir: Path,
    *,
    camera_width: int = 480,
    crf: int = 24,
    preset: str = "veryfast",
    encoder: str = "auto",
    overwrite: bool = False,
    selection_integrity: str | None = None,
    slowdown: float = 4.0,
    inspection_fps: float | None = None,
    full_source: bool = False,
    review_windows: list[dict[str, float]] | None = None,
) -> dict[str, Any]:
    if inspection_fps is not None:
        if inspection_fps not in (1, 4, 8):
            raise ValueError("inspection_fps must be 1, 4 or 8")
        slowdown = inspection_fps
    if not math.isfinite(slowdown) or slowdown <= 0:
        raise ValueError("slowdown must be finite and positive")
    if camera_width < 160:
        raise ValueError("camera_width must be at least 160")
    if not 0 <= crf <= 51:
        raise ValueError("crf must be between 0 and 51")
    allowed_presets = {"ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow"}
    if preset not in allowed_presets:
        raise ValueError("unsupported x264 preset")
    if encoder not in {"auto", "libx264", "h264_nvenc"}:
        raise ValueError("encoder must be auto, libx264, or h264_nvenc")
    session = session.resolve()
    output_dir = output_dir.resolve()
    if not session.is_dir():
        raise FileNotFoundError(f"recording session does not exist: {session}")
    inside, outside = _session_videos(session)
    inside_meta = _probe(inside)
    outside_meta = _probe(outside)
    if abs(float(inside_meta["fps"]) - float(outside_meta["fps"])) > 0.01:
        raise ValueError("paired cameras have different encoded frame rates")
    if int(inside_meta["frame_count"]) != int(outside_meta["frame_count"]):
        raise ValueError("paired cameras have different encoded frame counts")
    target_width = min(camera_width, int(inside_meta["width"]), int(outside_meta["width"]))
    manifest_path = session / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    audit_marked = (session / VALIDATION_AUDIT_MARKER).is_file()
    audit_claimed = (manifest.get("metadata") or {}).get("validation_audit") is True
    raw_timing = _timing_rows(session, manifest)
    timing = _timing_summary(raw_timing)
    timing_rows = int(timing.get("source_timing_row_count") or 0)
    if timing_rows and int(inside_meta["frame_count"]) != timing_rows:
        raise ValueError(
            "paired video frame count does not match the source timing index; "
            "refusing metadata/video-misaligned review media"
        )
    if (manifest_path.is_file() and samples_path(session).is_file()
            and (manifest.get("review_summary") or {}).get("version", 0) < REVIEW_SUMMARY_VERSION):
        manifest["review_summary"] = build_recording_review_summary(session)
    source_fps = float(inside_meta["fps"])
    source_duration = int(inside_meta["frame_count"]) / source_fps
    windows = review_windows
    if windows is None and not full_source:
        windows = passage_review_windows(
            manifest.get("review_summary") or {}, fps=source_fps,
            duration_seconds=source_duration,
        )
    if full_source:
        windows = None
    if windows == []:
        raise ValueError("no paired doorway neighborhoods in this session")
    windows = windows or [{"start_seconds": 0.0, "end_seconds": source_duration}]
    if any(not 0 <= window["start_seconds"] < window["end_seconds"] <= source_duration + 1e-6 for window in windows):
        raise ValueError("review windows must stay inside the paired source footage")
    indices = [index for window in windows for index in range(round(window["start_seconds"] * source_fps), round(window["end_seconds"] * source_fps))]
    clock = _source_clock(manifest, raw_timing, indices)
    observations = _anonymous_observations(session, indices, source_fps)
    fragments = _track_fragments(observations, clock)
    observation_bytes = ("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in observations)).encode()
    timing["observations_sha256"] = hashlib.sha256(observation_bytes).hexdigest()
    clock_bytes = (json.dumps(clock, separators=(",", ":")) + "\n").encode()
    timing["source_clock_sha256"] = hashlib.sha256(clock_bytes).hexdigest()
    timing["source_clock"] = "source-clock.json"
    segments = []
    offset = 0.0
    for window in windows:
        length = window["end_seconds"] - window["start_seconds"]
        segments.append({"video_start_seconds": offset, "video_end_seconds": offset + length * slowdown,
                         "session_start_seconds": window["start_seconds"],
                         "session_end_seconds": window["end_seconds"]})
        offset += length * slowdown
    timing["segments"] = segments
    timing["slowdown_factor"] = slowdown
    timing["player_seconds_are_truth_seconds"] = slowdown == 1.0 and windows == [{"start_seconds": 0.0, "end_seconds": source_duration}]
    timing["note"] = "Saved frame indices bind each review segment to the original paired-media timeline."
    selected_encoder = "h264_nvenc" if encoder == "auto" and _ffmpeg_has_encoder("h264_nvenc") else encoder
    if selected_encoder == "auto":
        selected_encoder = "libx264"

    package_path = output_dir / PACKAGE_FILENAME
    prior = None
    if package_path.is_file():
        try:
            prior = json.loads(package_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            prior = None
        if not overwrite and isinstance(prior, dict) and prior.get("schema_version") == PACKAGE_SCHEMA_VERSION:
            sources = prior.get("sources") or {}
            encode = prior.get("encode") or {}
            if (
                (sources.get("inside") or {}).get("sha256") == inside_meta["sha256"]
                and (sources.get("outside") or {}).get("sha256") == outside_meta["sha256"]
                and int(encode.get("camera_width", -1)) == target_width
                and int(encode.get("crf", -1)) == crf
                and str(encode.get("preset") or "") == preset
                and str(encode.get("codec") or "") == selected_encoder
                and (prior.get("timing") or {}).get("segments") == segments
                and (prior.get("timing") or {}).get("slowdown_factor") == slowdown
                and (prior.get("timing") or {}).get("source_clock_sha256") == timing["source_clock_sha256"]
                and (prior.get("timing") or {}).get("observations_sha256") == timing["observations_sha256"]
                and (prior.get("timing") or {}).get("source_cadence") == timing["source_cadence"]
                and (prior.get("review_contract") or {}).get("audit_marked") is audit_marked
                and (prior.get("review_contract") or {}).get("audit_claimed") is audit_claimed
                and (output_dir / "source-clock.json").is_file()
                and _sha256(output_dir / "source-clock.json") == timing["source_clock_sha256"]
                and prior.get("track_fragments") == fragments
                and all((output_dir / row["path"]).is_file() for row in prior.get("clips", []))
            ):
                prior["cache_reused"] = True
                prior["last_used_unix"] = time.time()
                _write_json(package_path, prior)
                return prior

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "source-clock.json").write_bytes(clock_bytes)
    output_fps = source_fps / slowdown
    clock_subtitles = output_dir / "source-clock.ass"
    _write_clock_subtitles(clock_subtitles, clock, observations, fragments, width=target_width * 2,
                           height=round(int(inside_meta["height"]) * target_width / int(inside_meta["width"]) / 2) * 2,
                           fps=output_fps)
    # Scale/stack once and encode selected neighborhoods as one watchable video.
    parts = [f"[0:v]scale={target_width}:-2[inside]",
             f"[1:v]scale={target_width}:-2[outside]",
             "[outside][inside]hstack=inputs=2[paired]"]
    if len(windows) == 1:
        start, end = windows[0]["start_seconds"], windows[0]["end_seconds"]
        parts.append(f"[paired]trim=start_frame={round(start * source_fps)}:end_frame={round(end * source_fps)},setpts={slowdown:g}*(PTS-STARTPTS)[v]")
    else:
        labels = "".join(f"[part{i}]" for i in range(len(windows)))
        parts.append(f"[paired]split={len(windows)}{labels}")
        for i, window in enumerate(windows):
            parts.append(f"[part{i}]trim=start_frame={round(window['start_seconds'] * source_fps)}:end_frame={round(window['end_seconds'] * source_fps)},setpts={slowdown:g}*(PTS-STARTPTS)[clip{i}]")
        clips = "".join(f"[clip{i}]" for i in range(len(windows)))
        parts.append(f"{clips}concat=n={len(windows)}:v=1:a=0[v]")
    # Source clocks come from metadata; presentation PTS uses selected-frame order.
    # Reset after concat so segment rounding cannot shift per-frame overlays.
    parts.append(f"[v]setpts=N/({output_fps:.9f}*TB),ass=source-clock.ass[clocked]")
    filter_graph = ";".join(parts)
    def encode_command(codec: str) -> list[str]:
        command = [_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
                   "-i", str(inside), "-i", str(outside),
                   "-filter_complex_threads", "1", "-filter_complex", filter_graph,
                   "-map", "[clocked]", "-an"]
        if codec == "h264_nvenc":
            command += ["-c:v", codec, "-preset", "p4", "-tune", "hq",
                        "-rc", "vbr", "-cq", str(min(51, crf + 4)), "-b:v", "0"]
        else:
            command += ["-c:v", codec, "-threads", "1", "-preset", preset, "-crf", str(crf)]
        command += ["-r", f"{output_fps:.9f}", "-vsync", "cfr", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(output_dir / "review-tmp-000.mp4")]
        return command

    command = encode_command(selected_encoder)
    completed = subprocess.run(command, cwd=output_dir, check=False, capture_output=True, text=True)
    if completed.returncode and encoder == "auto" and selected_encoder == "h264_nvenc":
        selected_encoder = "libx264"
        command = encode_command(selected_encoder)
        completed = subprocess.run(command, cwd=output_dir, check=False, capture_output=True, text=True)
    clock_subtitles.unlink()
    if completed.returncode:
        for path in output_dir.glob("review-tmp-*.mp4"):
            path.unlink()
        raise RuntimeError(f"ffmpeg review encode failed: {completed.stderr.strip()}")
    path = output_dir / "review-tmp-000.mp4"
    metadata = _probe(path)
    if metadata["frame_count"] != len(indices):
        raise ValueError("review encoding changed the selected frame count")
    name = _clip_filename(0, {"inside": inside_meta, "outside": outside_meta}, timing,
                          {**metadata, "overview_start_seconds": 0})
    path.replace(output_dir / name)
    clips = [{**metadata, "path": name, "overview_start_seconds": 0,
              "source_start_frame": indices[0], "source_end_frame": indices[-1],
              "doorway_contacts": _doorway_contacts(observations, fragments, clock)}]
    offset = len(indices) / output_fps
    review_meta = {**clips[0], "duration_seconds": round(offset, 6),
                   "bytes": sum(row["bytes"] for row in clips),
                   "frame_count": sum(row["frame_count"] for row in clips)}
    timing["review_duration_seconds"] = round(offset, 6)
    context_path = output_dir / "tracks.jsonl.gz"
    if observations:
        context_path.write_bytes(gzip.compress(observation_bytes, mtime=0))
    elif context_path.is_file():
        context_path.unlink()
    now = time.time()
    package = {
        "schema_version": PACKAGE_SCHEMA_VERSION,
        "kind": "passage_video_native_review_package",
        "session_id": session.name,
        "created_unix": now,
        "last_used_unix": now,
        "disposable_review_cache": True,
        "source_session": str(session),
        "selection_integrity": selection_integrity,
        "sources": {"inside": inside_meta, "outside": outside_meta},
        "video": {
            **clips[0],
            "path": clips[0]["path"],
            "layout": "left=outside,right=inside",
        },
        "clips": clips,
        "observations": "tracks.jsonl.gz" if context_path.is_file() else None,
        "track_fragments": fragments,
        "neighbor_sessions": prior.get("neighbor_sessions", []) if isinstance(prior, dict) else [],
        "encode": {
            "codec": selected_encoder,
            "encoder_requested": encoder,
            "crf": crf,
            "preset": preset,
            "camera_width": target_width,
            "source_bytes": int(inside_meta["bytes"]) + int(outside_meta["bytes"]),
            "transport_bytes": int(review_meta["bytes"]),
            "compression_ratio": round(
                (int(inside_meta["bytes"]) + int(outside_meta["bytes"]))
                / max(1, int(review_meta["bytes"])),
                3,
            ),
        },
        "timing": timing,
        "review_contract": {
            "pixels_decide_truth": True,
            "candidate_output_included": False,
            "audit_marked": audit_marked,
            "audit_claimed": audit_claimed,
            "label_timebase": "burned-in source frames; recorded timestamps and player seconds also map automatically",
            "boundary_context_required": bool((manifest.get("review_summary") or {}).get("boundary_context_required")),
        },
        "agent_controls": {
            "refinement_optional": True,
            "inspection_fps_default": 4.0,
            "inspection_fps_min": 1.0,
            "inspection_fps_max": 8.0,
        },
        "cache_reused": False,
    }
    _write_json(package_path, package)
    current_clips = {clip["path"] for clip in clips}
    for stale in output_dir.glob("review-*.mp4"):
        if stale.name not in current_clips and re.fullmatch(r"review-\d{3}-[0-9a-f]{16}\.mp4", stale.name):
            stale.unlink()
    for metadata in (output_dir / "refinements").glob("refine-*.json"):
        refinement = json.loads(metadata.read_text(encoding="utf-8"))
        sources = set(refinement.get("source_clips") or [refinement.get("source_media")])
        if refinement.get("kind") == "passage_video_refinement" and not sources.issubset(current_clips):
            metadata.with_suffix(".mp4").unlink(missing_ok=True)
            metadata.unlink()
    return package


def _load_package(package_path: Path) -> tuple[Path, dict[str, Any]]:
    path = package_path.resolve()
    if path.is_dir():
        path = path / PACKAGE_FILENAME
    package = json.loads(path.read_text(encoding="utf-8-sig"))
    if package.get("kind") != "passage_video_native_review_package":
        raise ValueError("not a Passage video-native review package")
    return path, package


def _media_coordinates(package_file: Path, package: Mapping[str, Any], media: str | None) -> tuple[float, float, float]:
    """Local player seconds -> overview seconds, bound to the reviewed bytes."""
    clips = package.get("clips") or [package["video"]]
    if media is None:
        if len(clips) != 1 or package.get("schema_version", 0) >= 8:
            raise ValueError("specify media using the reviewed clip filename")
        media = clips[0]["path"]
    for index, clip in enumerate(clips):
        if media == clip["path"]:
            if package.get("schema_version", 0) >= 8 and media != _clip_filename(index, package["sources"], package["timing"], clip):
                raise ValueError("review timing or source binding changed; prepare and review again")
            if _sha256(package_file.parent / media) != clip["sha256"]:
                raise ValueError("review media bytes changed; review the current clip before saving")
            return float(clip.get("overview_start_seconds", 0)), 1.0, float(clip["duration_seconds"])
    path = (package_file.parent / media).resolve()
    if not path.is_relative_to(package_file.parent / "refinements"):
        raise ValueError("media is not a clip or refinement of this package")
    refinement = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if refinement.get("source_clips"):
        if path.name != _refinement_filename(refinement) or not math.isclose(
            float(refinement["slowdown_factor"]), float(refinement["inspection_fps"]) / float(package["timing"]["slowdown_factor"])
        ):
            raise ValueError("refinement timing binding changed; create and review the current excerpt")
        for source_media, digest in refinement["source_clips"].items():
            _media_coordinates(package_file, package, source_media)
            if _sha256(package_file.parent / source_media) != digest:
                raise ValueError("refinement source bytes changed")
        if refinement.get("sha256") != _sha256(path):
            raise ValueError("refinement media bytes changed")
        covered_duration = (float(refinement["overview_end_seconds"]) - float(refinement["overview_start_seconds"])) * float(refinement["slowdown_factor"])
        return (float(refinement["overview_start_seconds"]),
                1 / float(refinement["slowdown_factor"]), min(covered_duration, float(refinement["refined_duration_seconds"])))
    source_media = refinement.get("source_media", VIDEO_FILENAME)
    _media_coordinates(package_file, package, source_media)
    source_clip = next((row for row in clips if row["path"] == source_media), None)
    if (source_clip is None or refinement.get("source_video_sha256") != source_clip["sha256"]
            or refinement.get("sha256") != _sha256(path)):
        raise ValueError("refinement is stale or belongs to different source media")
    return (float(refinement.get("overview_start_seconds", refinement["start_seconds"])),
            1 / float(refinement["slowdown_factor"]), float(refinement["refined_duration_seconds"]))


def map_video_time(package_path: Path, video_seconds: float) -> dict[str, Any]:
    if not math.isfinite(video_seconds) or video_seconds < 0:
        raise ValueError("video_seconds must be a non-negative finite number")
    _package_file, package = _load_package(package_path)
    video = package.get("video") or {}
    duration = float((package.get("timing") or {}).get("review_duration_seconds") or video.get("duration_seconds") or 0.0)
    fps = float(video.get("fps") or 0.0)
    tolerance = 1.0 / fps if fps > 0 else 0.001
    if duration > 0 and video_seconds > duration + tolerance:
        raise ValueError(f"video_seconds {video_seconds:.6f} exceeds review duration {duration:.6f}")
    nearest_frame = None
    if fps > 0:
        frame_count = int(video.get("frame_count") or 0)
        nearest_frame = max(0, int(round(video_seconds * fps)))
        if frame_count > 0:
            nearest_frame = min(frame_count - 1, nearest_frame)
    timing = package.get("timing") or {}
    factor = float(timing.get("slowdown_factor", 1))
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError("invalid review slowdown factor")
    segments = timing.get("segments") or [{"video_start_seconds": 0, "video_end_seconds": duration, "session_start_seconds": 0}]
    session_seconds = None
    for segment in segments:
        if (segment["video_start_seconds"] <= video_seconds < segment["video_end_seconds"]
                or (segment is segments[-1] and video_seconds >= segment["video_end_seconds"])):
            session_seconds = segment["session_start_seconds"] + (video_seconds - segment["video_start_seconds"]) / factor
            break
    if session_seconds is None:
        raise ValueError("review timestamp has no source segment")
    source = (package.get("sources") or {}).get("inside") or {}
    if source.get("fps"):
        nearest_frame = min(int(source["frame_count"]) - 1, round(session_seconds * float(source["fps"])))
    return {
        "session_id": package.get("session_id"),
        "video_seconds": round(video_seconds, 6),
        "session_seconds": round(session_seconds, 6),
        "timing_quality": "paired_media_time",
        "nearest_frame": nearest_frame,
        "source_timing_index_present": timing.get("source_timing_index_present"),
        "max_pair_skew_ms": timing.get("max_pair_skew_ms"),
    }


def _review_header_height(package: Mapping[str, Any]) -> int:
    source = package["sources"]["inside"]
    camera_width = package["video"]["width"] / 2
    picture_height = round(source["height"] * camera_width / source["width"] / 2) * 2
    return int(package["video"]["height"]) - picture_height


def _validated_crop(crop: Sequence[float] | None) -> list[float] | None:
    if crop is None:
        return None
    values = list(map(float, crop))
    if (len(values) != 4 or not all(math.isfinite(value) for value in values)
            or not (0 <= values[0] < 1 and 0 <= values[1] < 1
                    and 0 < values[2] <= 1 - values[0] and 0 < values[3] <= 1 - values[1])):
        raise ValueError("crop requires normalized X Y WIDTH HEIGHT inside the paired picture")
    return values


def refine_review_video(
    package_path: Path,
    *,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
    inspection_fps: float = 4.0,
    overwrite: bool = False,
    media: str | None = None,
    crop: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Cut/replay source-bound footage, optionally adding an enlarged detail view."""
    if not math.isfinite(start_seconds):
        raise ValueError("start_seconds must be finite")
    if end_seconds is not None and (not math.isfinite(end_seconds) or end_seconds <= start_seconds):
        raise ValueError("end_seconds must be greater than start_seconds")
    if inspection_fps not in (1, 4, 8):
        raise ValueError("inspection_fps must be 1, 4 or 8")
    crop = _validated_crop(crop)
    package_file, package = _load_package(package_path)
    package["last_used_unix"] = time.time()
    _write_json(package_file, package)
    source_media = media or (package.get("clips") or [package["video"]])[0]["path"]
    overview_offset, input_density, _ = _media_coordinates(package_file, package, source_media)
    if end_seconds is None:
        end_seconds = (float(package["timing"]["review_duration_seconds"]) - overview_offset) / input_density
    global_start = max(0.0, overview_offset + start_seconds * input_density)
    global_end = min(float(package["timing"]["review_duration_seconds"]), overview_offset + end_seconds * input_density)
    if global_end <= global_start:
        raise ValueError("refinement interval is outside the review footage")
    sources = []
    for clip in package.get("clips") or [package["video"]]:
        left = max(global_start, float(clip.get("overview_start_seconds", 0)))
        right = min(global_end, float(clip.get("overview_start_seconds", 0)) + float(clip["duration_seconds"]))
        if right - left > 1e-6:
            _media_coordinates(package_file, package, clip["path"])
            sources.append((clip, left - float(clip.get("overview_start_seconds", 0)), right - left))
    source_clips = {clip["path"]: clip["sha256"] for clip, _, _ in sources}
    filename = _refinement_filename({"source_clips": source_clips, "overview_start_seconds": global_start,
                                     "overview_end_seconds": global_end, "inspection_fps": inspection_fps, "crop": crop})
    output_path = package_file.parent / "refinements" / filename
    metadata_path = output_path.with_suffix(".json")
    if output_path.is_file() and metadata_path.is_file() and not overwrite:
        prior = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
        if (
            prior.get("kind") == "passage_video_refinement"
            and prior.get("source_clips") == source_clips
            and float(prior.get("start_seconds", -1)) == start_seconds
            and float(prior.get("end_seconds", -1)) == end_seconds
            and float(prior.get("inspection_fps", -1)) == inspection_fps
            and prior.get("crop") == crop
        ):
            prior["cache_reused"] = True
            return prior
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.stem + ".tmp.mp4")
    overview_slowdown = inspection_fps / float(package["timing"].get("slowdown_factor", 1))
    command = [_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error"]
    filters = []
    for i, (clip, start, duration) in enumerate(sources):
        command += ["-i", str(package_file.parent / clip["path"])]
        filters.append(f"[{i}:v]trim=start={start:.9f}:duration={duration:.9f},setpts=PTS-STARTPTS[part{i}]")
    labels = "".join(f"[part{i}]" for i in range(len(sources)))
    filters.append(f"{labels}concat=n={len(sources)}:v=1:a=0,fps={overview_slowdown:g}:round=up:eof_action=pass,setpts=N/(1*TB)[selected]")
    if crop is not None:
        width, height = int(package["video"]["width"]), int(package["video"]["height"])
        band = _review_header_height(package)
        x, y, w, h = crop
        crop_width = max(2, round(width * w / 2) * 2)
        crop_height = max(2, round((height - band) * h / 2) * 2)
        left = min(round(width * x / 2) * 2, width - crop_width)
        top = band + min(round((height - band) * y / 2) * 2, height - band - crop_height)
        filters += ["[selected]split=2[context][detail]",
                    f"[detail]crop={crop_width}:{crop_height}:{left}:{top},scale={width}:-2[zoom]",
                    "[context][zoom]vstack=inputs=2[refined]"]
    else:
        filters.append("[selected]null[refined]")
    command += [
        "-filter_complex_threads", "1", "-filter_complex", ";".join(filters), "-map", "[refined]", "-an",
        "-r", "1", "-vsync", "cfr",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary),
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg refinement encode failed: {completed.stderr.strip()}")
    temporary.replace(output_path)
    refined_meta = _probe(output_path)
    canonical_start = map_video_time(package_file, global_start)
    canonical_end = map_video_time(package_file, global_end)
    result = {
        "schema_version": REFINEMENT_SCHEMA_VERSION,
        "kind": "passage_video_refinement",
        "session_id": package.get("session_id"),
        "source_package": str(package_file),
        "source_clips": source_clips,
        "source_media": source_media,
        "overview_start_seconds": global_start,
        "overview_end_seconds": global_end,
        "path": str(output_path),
        "sha256": refined_meta["sha256"],
        "start_seconds": start_seconds,
        "end_seconds": end_seconds,
        "inspection_fps": inspection_fps,
        "crop": crop,
        "slowdown_factor": overview_slowdown,
        "refined_duration_seconds": refined_meta["duration_seconds"],
        "refined_bytes": refined_meta["bytes"],
        "mapping": {
            "overview_video_seconds_formula": f"{global_start:.6f} + refine_seconds / {overview_slowdown:g}",
            "canonical_session_start_seconds": canonical_start["session_seconds"],
            "canonical_session_end_seconds": canonical_end["session_seconds"],
            "timing_quality": canonical_start["timing_quality"],
        },
        "cache_reused": False,
    }
    _write_json(metadata_path, result)
    return result


def map_refinement_time(refinement_path: Path, refine_seconds: float) -> dict[str, Any]:
    if not math.isfinite(refine_seconds) or refine_seconds < 0:
        raise ValueError("refine_seconds must be a non-negative finite number")
    metadata_path = refinement_path.resolve()
    if metadata_path.suffix.lower() == ".mp4":
        metadata_path = metadata_path.with_suffix(".json")
    refinement = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    if refinement.get("kind") != "passage_video_refinement":
        raise ValueError("not a Passage video refinement")
    package_file, package = _load_package(Path(refinement["source_package"]))
    _media_coordinates(package_file, package, metadata_path.with_suffix(".mp4").relative_to(package_file.parent).as_posix())
    factor = float(refinement["slowdown_factor"])
    duration = float(refinement["refined_duration_seconds"])
    if "overview_end_seconds" in refinement:
        duration = min(duration, (refinement["overview_end_seconds"] - refinement["overview_start_seconds"]) * factor)
    if refine_seconds > duration + 0.001:
        raise ValueError("refinement timestamp is outside the reviewed video")
    overview_start = float(refinement.get("overview_start_seconds", refinement["start_seconds"]))
    overview_seconds = overview_start + refine_seconds / factor
    mapped = map_video_time(Path(str(refinement["source_package"])), overview_seconds)
    return {
        "session_id": refinement.get("session_id"),
        "refine_seconds": round(refine_seconds, 6),
        "overview_video_seconds": round(overview_seconds, 6),
        "session_seconds": mapped["session_seconds"],
        "timing_quality": mapped["timing_quality"],
        "nearest_frame": mapped["nearest_frame"],
    }


def map_review_decisions(package_path: Path, payload: Any) -> dict[str, Any]:
    """Map reviewed spans without labeling gaps omitted from the video."""
    package_file, package = _load_package(package_path)
    rows = payload if isinstance(payload, list) else payload["decisions"]
    duration = float(package["timing"].get("review_duration_seconds") or package["video"]["duration_seconds"])
    segments = package["timing"].get("segments") or [{
        "video_start_seconds": 0.0, "video_end_seconds": duration, "session_start_seconds": 0.0,
    }]
    result = []
    coordinates = {}
    clock = None
    if package["timing"].get("source_clock"):
        clock_path = package_file.parent / package["timing"]["source_clock"]
        if _sha256(clock_path) != package["timing"]["source_clock_sha256"]:
            raise ValueError("recorded source clock changed; prepare and review again")
        clock = json.loads(clock_path.read_text())
    source_fps = float(package["sources"]["inside"]["fps"])
    clock_by_frame = {item["frame"]: item for item in clock or []}
    fragments = None
    expanded_rows = []
    for row in rows:
        media_list = row.get("media")
        if isinstance(media_list, list):
            if not media_list or row.get("whole_clip") is not True:
                raise ValueError("a media list needs whole_clip:true and at least one watched clip")
            expanded_rows.extend({**row, "media": media} for media in media_list)
        else:
            expanded_rows.append(row)
    rows = expanded_rows
    for decision_index, row in enumerate(rows, 1):
        row = dict(row)
        media = row.get("media") or (payload.get("media") if isinstance(payload, dict) else None)
        if media not in coordinates:
            coordinates[media] = _media_coordinates(package_file, package, media)
        offset, density, media_duration = coordinates[media]
        whole_clip = row.pop("whole_clip", False) is True
        if whole_clip:
            if row.get("truth") in {"entry", "exit"}:
                raise ValueError("crossings need printed timestamps or source frames; whole_clip is for no_crossing or defer")
            if any(key in row for key in ("start_seconds", "end_seconds", "start_frame", "end_frame", "start_at", "end_at")):
                raise ValueError("whole_clip already supplies the bounds; omit other time fields")
            clip = next((clip for clip in package.get("clips", []) if clip["path"] == media), None)
            if clip is not None and clip.get("source_start_frame") is not None:
                row["start_frame"], row["end_frame"] = clip["source_start_frame"], clip["source_end_frame"]
            else:
                row["start_seconds"], row["end_seconds"] = 0.0, media_duration
        input_clock = "whole_clip" if whole_clip else "player_seconds"
        source_frames = None
        supplied = sum(any(key in row for key in keys) for keys in (("start_seconds", "end_seconds"), ("start_frame", "end_frame"), ("start_at", "end_at")))
        if supplied != 1:
            raise ValueError("use exactly one clock: player seconds, printed source frames, or recorded timestamps")
        keys = next(keys for keys in (("start_seconds", "end_seconds"), ("start_frame", "end_frame"), ("start_at", "end_at")) if any(key in row for key in keys))
        if not all(key in row for key in keys):
            raise ValueError("provide both start and end bounds for the chosen clock")
        if "start_frame" in row or "end_frame" in row:
            input_clock = "whole_clip" if whole_clip else "source_frames"
            source_frames = (row["start_frame"], row["end_frame"])
            if any(not isinstance(value, int) or isinstance(value, bool) for value in source_frames):
                raise ValueError("source frame bounds must be integers")
        elif "start_at" in row or "end_at" in row:
            input_clock = "recorded_timestamps"
            source_frames = _recorded_frames(clock or [], row["start_at"], row["end_at"])
        if source_frames is not None:
            first, last = source_frames
            if first > last or first not in clock_by_frame or last not in clock_by_frame:
                raise ValueError("source frame interval is outside the selected review footage")
            def local_frame(index: int, *, after: bool = False) -> float:
                source_at = index / source_fps
                segment = next(part for part in segments if part["session_start_seconds"] <= source_at < part["session_end_seconds"])
                overview = segment["video_start_seconds"] + (source_at - segment["session_start_seconds"] + (1 / source_fps if after else 0)) * float(package["timing"]["slowdown_factor"])
                return round((overview - offset) / density, 9)
            row["start_seconds"], row["end_seconds"] = local_frame(first), local_frame(last, after=True)
        for key in ("start_frame", "end_frame", "start_at", "end_at"):
            row.pop(key, None)
        local_start, local_end = float(row["start_seconds"]), float(row["end_seconds"])
        if not (math.isfinite(local_start) and math.isfinite(local_end) and 0 <= local_start < local_end <= media_duration + 0.001):
            raise ValueError("decision interval is outside the reviewed video")
        start, end = offset + local_start * density, offset + local_end * density
        if "tracks" in row:
            if not isinstance(row["tracks"], list):
                raise ValueError("tracks must be a list of {ref,start_frame,end_frame} segments")
            if fragments is None:
                observations = []
                if package.get("observations"):
                    with gzip.open(package_file.parent / package["observations"], "rb") as stream:
                        data = stream.read()
                    if hashlib.sha256(data).hexdigest() != package["timing"]["observations_sha256"]:
                        raise ValueError("recorded observations changed; prepare and review again")
                    observations = [json.loads(line) for line in data.splitlines()]
                fragments = {item["ref"]: item for item in _track_fragments(observations, clock or [])}
            resolved = []
            for bounded in row.pop("tracks"):
                if not isinstance(bounded, dict) or not all(key in bounded for key in ("ref", "start_frame", "end_frame")):
                    raise ValueError(f"decision {decision_index}: each track needs {{ref,start_frame,end_frame}}; bare IDs cannot define person ownership. See pipeline/passage/passage.md#labels-and-saving")
                fragment = fragments.get(bounded.get("ref"))
                if fragment is None:
                    raise ValueError(f"decision {decision_index}: unknown printed track reference {bounded['ref']!r}")
                # Bind membership to the reviewed media, not an entire recording.
                slot = "A" if fragment["camera"] == "inside" else "B"
                observed = [observation["sample_index"] for observation in observations
                            if (observation["tracks"].get(slot) or {}).get("engine_run_id") == fragment["engine_run_id"]
                            and any(track["track_id"] == fragment["track_id"] for track in (observation["tracks"].get(slot) or {}).get("tracks", []))]
                visible = [index for index in observed if any(
                    offset <= part["video_start_seconds"] + (index / source_fps - part["session_start_seconds"]) * float(package["timing"]["slowdown_factor"]) < offset + media_duration * density
                    for part in segments if part["session_start_seconds"] <= index / source_fps < part["session_end_seconds"])]
                if not visible:
                    raise ValueError(f"decision {decision_index}, track {bounded['ref']}: track reference is outside the specified reviewed media {media}")
                first, last = bounded["start_frame"], bounded["end_frame"]
                if not (type(first) is int and type(last) is int
                        and visible[0] <= first <= last <= visible[-1]
                        and first in clock_by_frame and last in clock_by_frame):
                    raise ValueError(f"decision {decision_index}, track {bounded['ref']}: track membership bounds are outside the visible fragment; submitted {first}..{last}, visible {visible[0]}..{visible[-1]} in {media}")
                resolved.append({**fragment, "start_frame": first, "end_frame": last,
                                 "start_at": clock_by_frame[first]["recorded_at"], "end_at": clock_by_frame[last]["recorded_at"]})
            if resolved:
                row["details"] = {**row.get("details", {}), "track_fragments": resolved,
                                  "track_membership": "same_person" if row.get("count", 1) == 1 else "group_support"}
        pieces = []
        for segment in segments:
            left = max(start, float(segment["video_start_seconds"]))
            right = min(end, float(segment["video_end_seconds"]))
            if right - left > 1e-8:
                factor = float(package["timing"].get("slowdown_factor", 1))
                origin = float(segment["session_start_seconds"])
                video_origin = float(segment["video_start_seconds"])
                def map_details(value: Any) -> Any:
                    if isinstance(value, list):
                        return [map_details(item) for item in value]
                    if not isinstance(value, dict):
                        return value
                    mapped = {}
                    for key, item in value.items():
                        if key in {"start_seconds", "end_seconds", "at_seconds"}:
                            at = float(item)
                            if not math.isfinite(at) or not local_start <= at <= local_end:
                                raise ValueError("detail timestamp is outside its decision interval")
                            global_at = offset + at * density
                            if left <= global_at <= right:
                                mapped[key] = origin + (global_at - video_origin) / factor
                        else:
                            mapped[key] = map_details(item)
                    return mapped
                piece = {**row, "start_seconds": origin + (left - video_origin) / factor,
                         "end_seconds": origin + (right - video_origin) / factor}
                piece.pop("media", None)
                if "details" in row:
                    # Frame-to-player conversion rounds to nanoseconds. That
                    # rounding must not turn the last valid frame into a gap.
                    if end > float(segment["video_end_seconds"]) + 1e-8 or start < float(segment["video_start_seconds"]) - 1e-8:
                        raise ValueError("a detailed decision spans an omitted gap; label each neighborhood separately")
                    piece["details"] = map_details(row["details"])
                if clock is not None:
                    first = math.floor(piece["start_seconds"] * source_fps + 1e-6)
                    last = math.ceil(piece["end_seconds"] * source_fps - 1e-6) - 1
                    piece["details"] = {**piece.get("details", {}), "review_timing": {
                        "input_clock": input_clock, "media": media,
                        "source_start_frame": first, "source_end_frame": last,
                        "recorded_start_at": clock_by_frame.get(first, {}).get("recorded_at"),
                        "recorded_end_at": clock_by_frame.get(last, {}).get("recorded_at"),
                    }}
                pieces.append(piece)
        if len(pieces) > 1 and row.get("truth") in {"entry", "exit"}:
            raise ValueError("crossing decision spans an omitted gap; review each neighborhood separately")
        if len(pieces) > 1 and row.get("case_id"):
            for index, piece in enumerate(pieces, 1):
                piece["case_id"] = f"{row['case_id']}:part{index}"
        result.extend(pieces)
    return {"decisions": result, "source_videos": {role: source["sha256"] for role, source in package["sources"].items()},
            **({"replace": payload["replace"]} if isinstance(payload, dict) and "replace" in payload else {})}


def map_saved_session(package_path: Path, payload: dict[str, Any], *, source_time: bool = False) -> dict[str, Any]:
    """Completing a multi-video item requires an explicit acknowledgement, not time arithmetic."""
    _, package = _load_package(package_path)
    if payload.get("reviewed_media") is not None:
        expected = {clip["path"] for clip in package.get("clips") or [package["video"]]}
        if set(payload["reviewed_media"]) != expected:
            raise ValueError("reviewed_media must acknowledge every package video before completing the session")
    elif len(package.get("clips", [])) > 1 and package.get("schema_version", 0) >= 10:
        raise ValueError("watch every listed clip, then include their filenames in reviewed_media")
    if not source_time:
        return map_review_decisions(package_path, payload)
    return {"decisions": payload["decisions"], "source_videos": {role: source["sha256"] for role, source in package["sources"].items()},
            **({"replace": payload["replace"]} if "replace" in payload else {})}


def _directory_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def inspect_tracks(package_path: Path, *, media: str | None, start: float, end: float, frames: int = 16) -> dict[str, Any]:
    """Read saved anonymous geometry for the same local player interval."""
    if not 1 <= frames <= 256:
        raise ValueError("frames must be between 1 and 256")
    package_file, package = _load_package(package_path)
    mapped = map_review_decisions(package_path, {"media": media, "decisions": [{"truth": "no_crossing", "start_seconds": start, "end_seconds": end}]})
    spans = mapped["decisions"]
    if not package.get("observations"):
        raise ValueError("this old package has no anonymous observations; prepare it again")
    selected = []
    with gzip.open(package_file.parent / package["observations"], "rt", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if any(span["start_seconds"] <= row["session_seconds"] < span["end_seconds"] for span in spans):
                selected.append(row)
    if len(selected) > frames:
        selected = [selected[round(index * (len(selected) - 1) / max(frames - 1, 1))] for index in range(frames)]
    return {"session_id": package["session_id"], "source_intervals": spans, "observations": selected,
            "note": "IDs are camera-local tracker fragments, not cross-camera identity. Pixels decide crossings; saved metadata describes the runtime input."}


def review_item(package_path: Path) -> dict[str, Any]:
    """One review task, with video and image views over the same source frames."""
    package_file, package = _load_package(package_path)
    source_fps = {
        str(role): float(source["fps"])
        for role, source in (package.get("sources") or {}).items()
        if isinstance(source, Mapping)
        and isinstance(source.get("fps"), (int, float))
        and math.isfinite(float(source["fps"]))
        and float(source["fps"]) > 0
    }
    minimum_source_fps = min(source_fps.values()) if source_fps else None
    cadence = (package.get("timing") or {}).get("source_cadence") or {}
    rates = measured_camera_rates(cadence)
    measured = {"inside": rates["A"], "outside": rates["B"]} if rates else {}
    measured_complete = bool(measured)
    minimum_measured_fps = min(measured.values()) if measured_complete else None
    gap_eligible = measured_complete and audit_source_gap_eligible(cadence)
    contract = package.get("review_contract") or {}
    audit_claimed = contract.get("audit_claimed") is True
    audit_marked = contract.get("audit_marked") is True
    is_audit = audit_claimed or audit_marked
    rate_eligible = (
        minimum_measured_fps >= 10.0 and gap_eligible if measured_complete
        else bool(not is_audit and minimum_source_fps is not None and minimum_source_fps >= 10.0)
    )
    clips = [{"media": clip["path"], "video": str(package_file.parent / clip["path"]),
              "duration_seconds": clip["duration_seconds"], "sha256": clip.get("sha256"),
              "bounds": {"start_frame": clip.get("source_start_frame"),
                         "end_frame": clip.get("source_end_frame")}}
             for clip in package.get("clips") or [package["video"]]]
    return {
        "session_id": package["session_id"], "media_type": "video",
        "session_dir": str(package_file.parent), "video": clips[0]["video"], "clips": clips,
        "inspect_all_clips": True, "reviewed_media": [clip["media"] for clip in clips],
        "boundary_context_required": bool((package.get("review_contract") or {}).get("boundary_context_required")),
        "source_fps": source_fps, "minimum_source_fps": minimum_source_fps,
        "measured_source_fps": measured if measured_complete else None,
        "minimum_measured_source_fps": minimum_measured_fps,
        "source_rate_basis": cadence.get("basis") if measured_complete else "encoded_video_header_only",
        "source_cadence": cadence,
        "source_gap_eligible": gap_eligible,
        "maximum_qualified_source_gap_ms": MAX_AUDIT_SOURCE_GAP_MS,
        "aggregate_rate_eligible": rate_eligible,
        "independent_audit_eligible": bool(audit_claimed and audit_marked and measured_complete and rate_eligible),
        "neighbor_sessions": package.get("neighbor_sessions", []), "label_hint": REVIEW_HINT,
        "image_command": f".\\dev.ps1 jetson passage-review inspect --session {package['session_id']} --format image",
    }


def inspect_images(
    package_path: Path, *, media: str | None = None, start: float = 0.0,
    end: float | None = None, inspection_fps: float = 4.0,
    offset: int = 0, frames: int = 12, crop: Sequence[float] | None = None,
    sheet: bool = False,
) -> dict[str, Any]:
    """Page through individual paired frames using the video's existing source clock."""
    if inspection_fps not in (1, 4, 8) or not 1 <= frames <= 24 or offset < 0:
        raise ValueError("image inspection needs 1|4|8 FPS, 1..24 frames per page and a non-negative offset")
    crop = _validated_crop(crop)
    package_file, package = _load_package(package_path)
    media = media or (package.get("clips") or [package["video"]])[0]["path"]
    _, density, duration = _media_coordinates(package_file, package, media)
    end = duration if end is None else end
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= duration + 1e-8):
        raise ValueError("image interval is outside the reviewed media")
    capture = cv2.VideoCapture(str(package_file.parent / media))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or fps <= 0 or count <= 0:
            raise ValueError("could not open review media for image inspection")
        rate = min(fps, inspection_fps * density / float(package["timing"]["slowdown_factor"]))
        first, last = math.ceil(start * fps - 1e-8), min(count - 1, math.ceil(end * fps - 1e-8) - 1)
        if first > last:
            raise ValueError("image interval contains no retained frame")
        indices = sorted({min(last, max(first, round((start + index / rate) * fps)))
                          for index in range(math.ceil((end - start) * rate))} | {last})
        if offset >= len(indices):
            raise ValueError("image offset is outside this interval")
        page = indices[offset:offset + frames]
        key = hashlib.sha256(json.dumps({"media": media, "crop": crop}, sort_keys=True).encode()).hexdigest()[:16]
        image_root = package_file.parent / "images" / key
        image_root.mkdir(parents=True, exist_ok=True)
        images = []
        for index in page:
            image_path = image_root / f"image-{index:07d}.jpg"
            if not image_path.is_file():
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f"could not decode review frame {index}")
                if crop is not None:
                    height, width = frame.shape[:2]
                    band = _review_header_height(package)
                    x, y, w, h = crop
                    left, top = round(x * width), band + round(y * (height - band))
                    detail = frame[top:top + max(1, round(h * (height - band))), left:left + max(1, round(w * width))]
                    zoom = cv2.resize(detail, (width, max(1, round(detail.shape[0] * width / detail.shape[1]))))
                    frame = cv2.vconcat([frame, zoom])
                if not cv2.imwrite(str(image_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                    raise RuntimeError(f"could not write review image {image_path}")
            images.append({"image": str(image_path.resolve())})
    finally:
        capture.release()

    sheet_path = None
    if sheet:
        sheet_key = hashlib.sha256(json.dumps({
            "media": media,
            "crop": crop,
            "page": page,
        }, sort_keys=True).encode()).hexdigest()[:16]
        sheet_file = package_file.parent / "images" / f"sheet-{sheet_key}.jpg"
        if not sheet_file.is_file():
            cells = [cv2.imread(row["image"]) for row in images]
            if any(cell is None for cell in cells):
                raise RuntimeError("could not read review images for contact sheet")
            width = max(cell.shape[1] for cell in cells)
            height = max(cell.shape[0] for cell in cells)
            normalized = [
                cv2.copyMakeBorder(
                    cell,
                    0,
                    height - cell.shape[0],
                    0,
                    width - cell.shape[1],
                    cv2.BORDER_CONSTANT,
                    value=(0, 0, 0),
                )
                for cell in cells
            ]
            columns = min(4, len(normalized))
            rows = []
            for index in range(0, len(normalized), columns):
                row = normalized[index:index + columns]
                while len(row) < columns:
                    row.append(row[0] * 0)
                rows.append(cv2.hconcat(row))
            contact_sheet = cv2.vconcat(rows)
            if not cv2.imwrite(str(sheet_file), contact_sheet, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                raise RuntimeError(f"could not write review contact sheet {sheet_file}")
        sheet_path = str(sheet_file.resolve())
    spans = map_review_decisions(package_file, {"media": media, "decisions": [{
        "truth": "no_crossing", "start_seconds": page[0] / fps,
        "end_seconds": min(duration, (page[-1] + 1) / fps),
    }]})["decisions"]
    bounds = []
    for span in spans:
        timing = span.get("details", {}).get("review_timing", {})
        if timing:
            bounds.append({"start_frame": timing["source_start_frame"], "end_frame": timing["source_end_frame"]})
        else:
            bounds.append({"start_seconds": page[0] / fps, "end_seconds": min(duration, (page[-1] + 1) / fps)})
    next_offset = offset + len(page) if offset + len(page) < len(indices) else None
    quoted_media = "'" + media.replace("'", "''") + "'"
    command = (f".\\dev.ps1 jetson passage-review inspect --session {package['session_id']} --format image"
               f" --media {quoted_media} --start {start:g} --end {end:.9f} --inspection-fps {inspection_fps:g}"
               f" --offset {next_offset} --frames {frames}") if next_offset is not None else None
    if command and crop is not None:
        command += " --crop " + " ".join(f"{value:g}" for value in crop)
    if command and sheet:
        command += " --sheet"
    return {"session_id": package["session_id"], "media_type": "image", "media": media,
            "video": str(package_file.parent / media),
            "images": images, "sheet": sheet_path, "bounds": bounds, "inspection_fps": inspection_fps,
            "offset": offset, "total_images": len(indices), "next": command,
            "label_hint": REVIEW_HINT}


def inspect_source_frames(package_path: Path, *, start_frame: int, end_frame: int,
                          media: str | None = None) -> dict[str, Any]:
    """Inspect every retained frame in a short inclusive source-clock interval.

    Original single-clip packages only. Do not substitute sampled or refined
    frames for an exact interval; the source clock must cover each frame.
    """
    return inspect_source_windows(package_path, windows=[(start_frame, end_frame)], media=media)[0]


def inspect_source_windows(package_path: Path, *, windows: Sequence[tuple[int, int]],
                           media: str | None = None) -> list[dict[str, Any]]:
    """Verify one original clip and clock once for a batch of exact intervals."""
    if not windows or any(type(a) is not int or type(b) is not int or not 0 <= a <= b
                          or b-a >= 24 for a,b in windows):
        raise ValueError("exact inspection requires 1..24 consecutive source frames per window")
    package_file, package = _load_package(package_path)
    clips = package.get("clips") or []
    if len(clips) != 1 or (media is not None and media != clips[0]["path"]):
        raise ValueError("exact inspection requires one original review clip, not a refinement")
    clip = clips[0]
    media = clip["path"]
    _media_coordinates(package_file, package, media)
    timing = package["timing"]
    clock_bytes = (package_file.parent / timing["source_clock"]).read_bytes()
    clock_digest = hashlib.sha256(clock_bytes).hexdigest()
    if clock_digest != timing["source_clock_sha256"]:
        raise ValueError("recorded source clock changed; prepare and review again")
    indices = [row["frame"] for row in json.loads(clock_bytes)]
    if (not indices or any(type(i) is not int for i in indices)
            or indices != sorted(set(indices)) or len(indices) != clip["frame_count"]
            or (indices[0], indices[-1]) != (clip["source_start_frame"], clip["source_end_frame"])):
        raise ValueError("source clock does not map one-to-one to original clip frames")
    positions = {i: pos for pos, i in enumerate(indices)}
    requests = []
    for start_frame, end_frame in windows:
        wanted = list(range(start_frame, end_frame + 1))
        if start_frame not in positions:
            raise ValueError("source frame interval is outside retained media")
        first = positions[start_frame]
        if indices[first:first + len(wanted)] != wanted:
            raise ValueError("source frame interval contains an omitted frame or is outside retained media")
        requests.append((first, wanted))

    path = package_file.parent / media
    root = package_file.parent / "images" / "source-frames"
    root.mkdir(parents=True, exist_ok=True)
    results = []
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened() or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != len(indices):
            raise ValueError("could not seek verified original clip")
        for first, wanted in requests:
            if capture.get(cv2.CAP_PROP_POS_FRAMES) != first and not capture.set(cv2.CAP_PROP_POS_FRAMES, first):
                raise ValueError("could not seek verified original clip")
            pages, frames, cells = [], [], []
            for pos, source_frame in enumerate(wanted, first):
                ok, frame = capture.read()
                if not ok or capture.get(cv2.CAP_PROP_POS_FRAMES) != pos + 1:
                    raise RuntimeError(f"could not decode exact source frame {source_frame}")
                frames.append({"source_frame": source_frame, "clip_frame": pos,
                               "pixel_sha256": hashlib.sha256(frame.tobytes()).hexdigest()})
                cell = cv2.copyMakeBorder(frame, 26, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                cv2.putText(cell, f"F{source_frame}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX,
                            .6, (255, 255, 255), 1)
                cells.append(cell)
                if len(cells) == 6 or source_frame == wanted[-1]:
                    ok, encoded = cv2.imencode(".jpg", cv2.vconcat(cells), [cv2.IMWRITE_JPEG_QUALITY, 96])
                    if not ok:
                        raise RuntimeError("could not encode exact source-frame sheet")
                    data = encoded.tobytes()
                    digest = hashlib.sha256(data).hexdigest()
                    page_start = source_frame - len(cells) + 1
                    sheet = root / f"F{page_start}-F{source_frame}-{digest}.jpg"
                    if sheet.exists():
                        if _sha256(sheet) != digest:
                            raise ValueError("cached exact-frame sheet changed")
                    else:
                        with sheet.open("xb") as stream:
                            stream.write(data)
                    pages.append({"sheet": str(sheet), "sha256": digest,
                                  "start_frame": page_start, "end_frame": source_frame})
                    cells.clear()
            results.append({"session_id": package["session_id"], "media_type": "exact_source_frames", "media": media,
                            "video": str(path), "media_sha256": clip["sha256"], "source_clock_sha256": clock_digest,
                            "bounds": {"start_frame": wanted[0], "end_frame": wanted[-1]}, "frames": frames,
                            "pages": pages, "label_hint": "Every requested retained source frame is present. Review pixels; this is not a truth decision or proof of optical coverage."})
    finally:
        capture.release()
    if _sha256(path) != clip["sha256"] or _sha256(package_file.parent / timing["source_clock"]) != clock_digest:
        raise ValueError("review media or clock changed during inspection")
    return results


def package_inventory(root: Path) -> dict[str, Any]:
    root = root.resolve()
    rows: list[dict[str, Any]] = []
    if root.is_dir():
        for package_path in sorted(root.rglob(PACKAGE_FILENAME)):
            try:
                package = json.loads(package_path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError, TypeError):
                continue
            if package.get("kind") != "passage_video_native_review_package":
                continue
            directory = package_path.parent
            last_used = float(package.get("last_used_unix") or package.get("created_unix") or 0.0)
            rows.append(
                {
                    "session_id": package.get("session_id"),
                    "package_dir": str(directory),
                    "created_unix": float(package.get("created_unix") or 0.0),
                    "last_used_unix": last_used,
                    "age_hours": round(max(0.0, time.time() - last_used) / 3600.0, 3),
                    "bytes": _directory_bytes(directory),
                    "video_present": all((directory / row["path"]).is_file() for row in package.get("clips") or [package["video"]]),
                    "timebase": (package.get("timing") or {}).get("mode"),
                }
            )
    return {
        "root": str(root),
        "package_count": len(rows),
        "total_bytes": sum(int(row["bytes"]) for row in rows),
        "packages": rows,
    }


def stage_agent_workspace(package_path: Path, workspace: Path, *, overwrite: bool = False) -> dict[str, Any]:
    package_file, package = _load_package(package_path)
    package["last_used_unix"] = time.time()
    _write_json(package_file, package)
    workspace = workspace.resolve()
    if workspace.exists() and any(workspace.iterdir()) and not overwrite:
        raise ValueError(f"review workspace is not empty: {workspace}")
    if overwrite and workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    visible_files = [row["path"] for row in package.get("clips") or [package["video"]]]
    if package.get("observations"):
        visible_files.append(package["observations"])
    transport = "hardlink"
    for name in visible_files:
        source = package_file.parent / name
        target = workspace / name
        try:
            target.hardlink_to(source)
        except OSError:
            shutil.copy2(source, target)
            transport = "copy"
    return {
        "session_id": package.get("session_id"),
        "workspace": str(workspace),
        "video": str(workspace / visible_files[0]),
        "clips": [str(workspace / row["path"]) for row in package.get("clips") or [package["video"]]],
        "bytes": sum((workspace / name).stat().st_size for name in visible_files),
        "transport": transport,
        "visible_files": visible_files,
        "package": str(package_file),
        "disposable_workspace": True,
    }


def clean_packages(
    root: Path,
    *,
    max_age_hours: float = 48.0,
    max_total_bytes: int = 4 * 1024 * 1024 * 1024,
    dry_run: bool = False,
) -> dict[str, Any]:
    if max_age_hours < 0 or max_total_bytes < 0:
        raise ValueError("cache limits must be non-negative")
    inventory = package_inventory(root)
    rows = sorted(inventory["packages"], key=lambda row: (float(row["last_used_unix"]), str(row["package_dir"])))
    total = sum(int(row["bytes"]) for row in rows)
    now = time.time()
    victims: list[dict[str, Any]] = []
    for row in rows:
        age = max(0.0, now - float(row["last_used_unix"])) / 3600.0
        if age > max_age_hours or total > max_total_bytes:
            victims.append(row)
            total -= int(row["bytes"])
    removed: list[str] = []
    removed_bytes = 0
    for row in victims:
        directory = Path(str(row["package_dir"]))
        package_path = directory / PACKAGE_FILENAME
        try:
            package = json.loads(package_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError, TypeError):
            continue
        if package.get("kind") != "passage_video_native_review_package" or package.get("disposable_review_cache") is not True:
            continue
        removed.append(str(directory))
        removed_bytes += int(row["bytes"])
        if not dry_run:
            shutil.rmtree(directory)
    return {
        "root": str(Path(root).resolve()),
        "dry_run": dry_run,
        "removed_count": len(removed),
        "removed_bytes": removed_bytes,
        "remaining_bytes": total,
        "removed": removed,
    }


def retire_package(root: Path, session_id: str, *, dry_run: bool = False) -> dict[str, Any]:
    """Remove exactly one marked disposable package after durable review/freeze."""
    if not session_id or any(
        ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
        for ch in session_id
    ):
        raise ValueError("session_id contains unsafe characters")
    root = root.resolve()
    directory = root / session_id
    package_path = directory / PACKAGE_FILENAME
    if not package_path.is_file():
        return {
            "root": str(root),
            "session_id": session_id,
            "dry_run": dry_run,
            "removed": False,
            "removed_bytes": 0,
            "reason": "package_not_present",
        }
    try:
        package = json.loads(package_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError(f"cannot retire invalid package metadata: {package_path}") from exc
    if (
        package.get("kind") != "passage_video_native_review_package"
        or package.get("disposable_review_cache") is not True
    ):
        raise ValueError(f"refusing to retire unmarked directory: {directory}")
    if str(package.get("session_id") or "") != session_id:
        raise ValueError(f"package session mismatch in {package_path}")
    removed_bytes = _directory_bytes(directory)
    if not dry_run:
        shutil.rmtree(directory)
    return {
        "root": str(root),
        "session_id": session_id,
        "dry_run": dry_run,
        "removed": True,
        "removed_bytes": removed_bytes,
        "reason": "durable_review_complete",
    }


def _compact_prepare(package: Mapping[str, Any]) -> dict[str, Any]:
    timing = package.get("timing") or {}
    return {
        "session_id": package.get("session_id"),
        "video": (package.get("video") or {}).get("path"),
        "clips": [{key: row[key] for key in ("path", "duration_seconds", "overview_start_seconds", "sha256")} for row in package.get("clips", [])],
        "observations": package.get("observations"),
        "track_reference_count": len(package.get("track_fragments", [])),
        "label_timebase": (package.get("review_contract") or {}).get("label_timebase"),
        "boundary_context_required": bool((package.get("review_contract") or {}).get("boundary_context_required")),
        "neighbor_sessions": package.get("neighbor_sessions", []),
        "video_bytes": (package.get("encode") or {}).get("transport_bytes"),
        "compression_ratio": (package.get("encode") or {}).get("compression_ratio"),
        "camera_width": (package.get("encode") or {}).get("camera_width"),
        "timebase": timing.get("mode"),
        "player_seconds_are_truth_seconds": timing.get("player_seconds_are_truth_seconds"),
        "max_pair_skew_ms": timing.get("max_pair_skew_ms"),
        "source_timing_index_present": timing.get("source_timing_index_present"),
        "package": PACKAGE_FILENAME,
        "cache_reused": package.get("cache_reused"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare source-bound Passage evidence for video or image review agents.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="build/reuse one compact side-by-side review video")
    p.add_argument("--session", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--camera-width", type=int, default=480)
    p.add_argument("--crf", type=int, default=24)
    p.add_argument("--inspection-fps", "--slowdown", dest="slowdown", type=float, choices=(1, 4, 8), default=4.0)
    p.add_argument("--preset", default="veryfast")
    p.add_argument("--encoder", choices=("auto", "libx264", "h264_nvenc"), default="auto")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--full-source", action="store_true", help="keep all source frames for requested context or re-review")
    p.add_argument("--selection-integrity")
    p.add_argument("--review-windows-base64", help=argparse.SUPPRESS)
    p.add_argument("--full", action="store_true")

    p = sub.add_parser("map-decisions", help="map reviewed intervals to source time without labeling omitted gaps")
    p.add_argument("--package", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--source-time", action="store_true")
    p.add_argument("--decisions-base64", required=True)

    p = sub.add_parser("map-time", help="validate review-player seconds on the paired-media truth clock")
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--video-time", type=float, required=True)
    p.add_argument("--video-end", type=float)
    p.add_argument("--media")

    p = sub.add_parser("inspect", help="Open one review task, view image pages or inspect saved observations")
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--media")
    p.add_argument("--format", choices=("image",))
    p.add_argument("--start", type=float)
    p.add_argument("--end", type=float)
    p.add_argument("--start-frame", type=int, help="inclusive original source frame for exact image inspection")
    p.add_argument("--end-frame", type=int, help="inclusive original source frame for exact image inspection")
    p.add_argument("--frames", type=int, default=12)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--inspection-fps", type=float, choices=(1, 4, 8), default=4.0)
    p.add_argument("--crop", type=float, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    p.add_argument("--sheet", action="store_true", help="also write one chronological contact sheet for this image page")

    p = sub.add_parser("refine", help="cut/replay footage at chosen density, optionally adding a zoomed detail")
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--end", type=float)
    p.add_argument("--inspection-fps", type=float, default=4.0)
    p.add_argument("--media")
    p.add_argument("--crop", type=float, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"),
                   help="normalized paired-picture rectangle; keeps original view/clock above enlarged detail")
    p.add_argument("--overwrite", action="store_true")

    p = sub.add_parser("map-refine-time", help="map slowed-refinement time back to canonical session time")
    p.add_argument("--refinement", type=Path, required=True)
    p.add_argument("--refine-time", type=float, required=True)
    p.add_argument("--refine-end", type=float)

    p = sub.add_parser("inventory", help="show local disposable video-review cache")
    p.add_argument("--root", type=Path, required=True)

    p = sub.add_parser("stage", help="expose review clips and anonymous recorded observations")
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--overwrite", action="store_true")

    p = sub.add_parser("clean", help="delete only marked disposable video-review packages")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--max-age-hours", type=float, default=48.0)
    p.add_argument("--max-total-gb", type=float, default=4.0)
    p.add_argument("--dry-run", action="store_true")

    p = sub.add_parser("retire", help="delete one marked disposable package after durable review/freeze")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--session", required=True)
    p.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()
    if args.command == "map-decisions":
        payload = json.loads(base64.b64decode(args.decisions_base64))
        if args.root:
            sessions = []
            for row in payload["sessions"]:
                session_id = str(row["session_id"])
                directory = (args.root / session_id).resolve()
                if directory.parent != args.root.resolve():
                    raise ValueError("unsafe session id")
                try:
                    mapped = map_saved_session(directory, row, source_time=args.source_time)
                except ValueError as error:
                    raise ValueError(f"session {session_id}: {error}") from None
                sessions.append({"session_id": session_id, **mapped})
            result = {"sessions": sessions}
        else:
            result = map_review_decisions(args.package, payload)
        print(json.dumps(result, indent=2))
    elif args.command == "prepare":
        result = prepare_review_video(
            args.session,
            args.output_dir,
            camera_width=args.camera_width,
            crf=args.crf, slowdown=args.slowdown,
            preset=args.preset,
            encoder=args.encoder,
            overwrite=args.overwrite,
            selection_integrity=args.selection_integrity,
            full_source=args.full_source,
            review_windows=(json.loads(base64.b64decode(args.review_windows_base64).decode("utf-8"))
                            if args.review_windows_base64 is not None else None),
        )
        print(json.dumps(result if args.full else _compact_prepare(result), indent=2))
    elif args.command == "inspect":
        if args.start_frame is not None or args.end_frame is not None:
            if (args.format != "image" or args.start_frame is None or args.end_frame is None
                    or args.start is not None or args.end is not None or args.crop is not None
                    or args.offset != 0 or args.frames != 12 or args.inspection_fps != 4):
                parser.error("exact inspection uses --format image --start-frame N --end-frame N without sampling, crop or player-time options")
            result = inspect_source_frames(args.package, media=args.media, start_frame=args.start_frame,
                                           end_frame=args.end_frame)
        elif args.format == "image":
            result = inspect_images(args.package, media=args.media, start=args.start or 0.0,
                                    end=args.end, inspection_fps=args.inspection_fps,
                                    offset=args.offset, frames=args.frames, crop=args.crop, sheet=args.sheet)
        elif args.start is None and args.end is None and args.media is None:
            result = review_item(args.package)
        else:
            if args.start is None or args.end is None:
                parser.error("saved observation inspection needs --start and --end; image inspection uses --format image")
            result = inspect_tracks(args.package, media=args.media, start=args.start, end=args.end, frames=args.frames)
        print(json.dumps(result, indent=2))
    elif args.command == "map-time":
        package_file, package = _load_package(args.package)
        offset, density, duration = _media_coordinates(package_file, package, args.media)
        if args.video_time > duration or (args.video_end is not None and args.video_end > duration):
            raise ValueError("timestamp is outside the specified media")
        result: dict[str, Any] = {"start": map_video_time(args.package, offset + args.video_time * density)}
        if args.video_end is not None:
            result["end"] = map_video_time(args.package, offset + args.video_end * density)
        print(json.dumps(result, indent=2))
    elif args.command == "refine":
        print(json.dumps(refine_review_video(
            args.package,
            start_seconds=args.start,
            end_seconds=args.end,
            inspection_fps=args.inspection_fps,
            overwrite=args.overwrite,
            media=args.media,
            crop=args.crop,
        ), indent=2))
    elif args.command == "map-refine-time":
        result = {"start": map_refinement_time(args.refinement, args.refine_time)}
        if args.refine_end is not None:
            result["end"] = map_refinement_time(args.refinement, args.refine_end)
        print(json.dumps(result, indent=2))
    elif args.command == "inventory":
        print(json.dumps(package_inventory(args.root), indent=2))
    elif args.command == "stage":
        print(json.dumps(stage_agent_workspace(args.package, args.workspace, overwrite=args.overwrite), indent=2))
    elif args.command == "clean":
        print(json.dumps(clean_packages(
            args.root,
            max_age_hours=args.max_age_hours,
            max_total_bytes=int(max(0.0, args.max_total_gb) * 1024 * 1024 * 1024),
            dry_run=args.dry_run,
        ), indent=2))
    else:
        print(json.dumps(retire_package(args.root, args.session, dry_run=args.dry_run), indent=2))


if __name__ == "__main__":
    main()
