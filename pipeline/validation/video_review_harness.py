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
import gzip
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping

import cv2

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PIPELINE_SRC = _REPO_ROOT / "pipeline" / "src"
if str(_PIPELINE_SRC) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_SRC))

from smartcampus.runtime.recording_sessions import REVIEW_SUMMARY_VERSION, build_recording_review_summary, passage_review_windows
from smartcampus.runtime.recording_sidecars import open_jsonl_text, samples_path


PACKAGE_FILENAME = "package.json"
VIDEO_FILENAME = "review.mp4"
PACKAGE_SCHEMA_VERSION = 8
REFINEMENT_SCHEMA_VERSION = 1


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
    token = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()[:16]
    return f"review-{index:03d}-{token}.mp4"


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


def _timing_rows(session: Path) -> list[dict[str, Any]]:
    path = session / "timing.jsonl"
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if not raw:
                continue
            try:
                value = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                if int(value.get("sample_index", len(rows))) != len(rows) or int(value.get("video_index", len(rows))) != len(rows):
                    raise ValueError("source timing index is not contiguous with the saved frames")
                rows.append(value)
    return rows


def _timing_summary(session: Path) -> dict[str, Any]:
    """Record source-timing diagnostics while keeping labels on media time."""
    raw_rows = _timing_rows(session)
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
        "max_pair_skew_ms": None if not skews else round(max(skews), 6),
        "p95_pair_skew_ms": None if p95 is None else round(p95, 6),
        "last_encoded_at_seconds": None if not encoded else round(max(encoded), 6),
        "note": (
            "Recorder timing is audit metadata only. Passage review labels use review.mp4 "
            "player seconds on the shared paired-media timeline."
        ),
    }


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
    timing = _timing_summary(session)
    timing_rows = int(timing.get("source_timing_row_count") or 0)
    if timing_rows and int(inside_meta["frame_count"]) != timing_rows:
        raise ValueError(
            "paired video frame count does not match the source timing index; "
            "refusing metadata/video-misaligned review media"
        )
    manifest_path = session / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    if (manifest_path.is_file() and samples_path(session).is_file()
            and (manifest.get("review_summary") or {}).get("version", 0) < REVIEW_SUMMARY_VERSION):
        manifest["review_summary"] = build_recording_review_summary(session)
    source_fps = float(inside_meta["fps"])
    source_duration = int(inside_meta["frame_count"]) / source_fps
    windows = passage_review_windows(
        manifest.get("review_summary") or {}, fps=float(inside_meta["fps"]),
        duration_seconds=source_duration,
    )
    if windows == []:
        raise ValueError("no paired doorway neighborhoods in this session")
    windows = windows or [{"start_seconds": 0.0, "end_seconds": source_duration}]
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
    if not overwrite and package_path.is_file():
        try:
            prior = json.loads(package_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            prior = None
        if isinstance(prior, dict) and prior.get("schema_version") == PACKAGE_SCHEMA_VERSION:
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
                and all((output_dir / row["path"]).is_file() for row in prior.get("clips", []))
            ):
                prior["cache_reused"] = True
                prior["last_used_unix"] = time.time()
                _write_json(package_path, prior)
                return prior

    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = output_dir / "review-tmp-%03d.mp4"
    # Both consumers share one scale/stack. Only selected neighborhoods are encoded.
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
    filter_graph = ";".join(parts)
    command = [
        _ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(inside), "-i", str(outside),
        "-filter_complex_threads", "1", "-filter_complex", filter_graph, "-map", "[v]", "-an",
    ]
    if selected_encoder == "h264_nvenc":
        command += [
            "-c:v", "h264_nvenc", "-preset", "p4", "-tune", "hq",
            "-rc", "vbr", "-cq", str(min(51, crf + 4)), "-b:v", "0",
        ]
    else:
        command += ["-c:v", "libx264", "-threads", "1", "-preset", preset, "-crf", str(crf)]
    output_fps = float(inside_meta['fps']) / slowdown
    mux_args = ["-r", f"{output_fps:.9f}", "-vsync", "cfr", "-pix_fmt", "yuv420p",
                "-force_key_frames", "expr:gte(t,n_forced*120)",
                "-f", "segment", "-segment_time", "120", "-reset_timestamps", "1",
                "-segment_format_options", "movflags=+faststart", str(temporary)]
    command += mux_args
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode and encoder == "auto" and selected_encoder == "h264_nvenc":
        selected_encoder = "libx264"
        command = [
            _ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(inside), "-i", str(outside),
            "-filter_complex_threads", "1", "-filter_complex", filter_graph, "-map", "[v]", "-an",
            "-c:v", "libx264", "-threads", "1", "-preset", preset, "-crf", str(crf),
        ]
        command += mux_args
        completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode:
        for path in output_dir.glob("review-tmp-*.mp4"):
            path.unlink()
        raise RuntimeError(f"ffmpeg review encode failed: {completed.stderr.strip()}")
    clips = []
    offset = 0.0
    for index, path in enumerate(sorted(output_dir.glob("review-tmp-*.mp4"))):
        metadata = _probe(path)
        name = _clip_filename(index, {"inside": inside_meta, "outside": outside_meta}, timing,
                              {**metadata, "overview_start_seconds": offset})
        path.replace(output_dir / name)
        clips.append({**metadata, "path": name, "overview_start_seconds": offset})
        offset += metadata["frame_count"] / output_fps
    if sum(row["frame_count"] for row in clips) != sum(round((w["end_seconds"] - w["start_seconds"]) * source_fps) for w in windows):
        raise ValueError("review encoding changed the selected frame count")
    review_meta = {**clips[0], "duration_seconds": round(offset, 6),
                   "bytes": sum(row["bytes"] for row in clips),
                   "frame_count": sum(row["frame_count"] for row in clips)}
    timing["review_duration_seconds"] = round(offset, 6)
    context_path = output_dir / "tracks.jsonl.gz"
    if samples_path(session).is_file():
        with open_jsonl_text(samples_path(session)) as source, gzip.open(context_path, "wt", encoding="utf-8") as target:
            for line in source:
                row = json.loads(line)
                frame_index = int(row["sample_index"])
                if not any(round(w["start_seconds"] * source_fps) <= frame_index < round(w["end_seconds"] * source_fps) for w in windows):
                    continue
                tracks = {}
                for slot, camera in (row.get("tracks") or {}).items():
                    tracks[slot] = {key: camera[key] for key in ("frame_size", "captured_at_ns", "engine_run_id", "tracker_lifecycle") if key in camera}
                    frame = row.get(slot) or {}
                    tracks[slot].update({key: frame[key] for key in ("frame_index", "captured_at_ns", "engine_run_id", "tracker_lifecycle", "recording_available") if key in frame})
                    tracks[slot]["tracks"] = [{key: track[key] for key in ("track_id", "bbox", "confidence", "pose_keypoints", "track_association") if key in track} for track in camera.get("tracks", [])]
                target.write(json.dumps({"sample_index": frame_index, "session_seconds": frame_index / source_fps, "tracks": tracks}, separators=(",", ":")) + "\n")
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
            "whole_video_first": False,
            "label_timebase": "specified media player seconds; save maps clips and refinements to source time",
            "crossing_requires": "coherent source-to-destination threshold traversal supported by both views",
            "brief_simultaneous_visibility_allowed": "camera fields can overlap and saved frames can be slightly skewed",
            "insufficient_alone": [
                "one-sided appearance/disappearance",
                "visual resemblance without motion continuity",
            ],
            "negative_truth_requires_reviewed_coverage": True,
            "boundary_context_required": bool((manifest.get("review_summary") or {}).get("boundary_context_required")),
            "ambiguous_or_unusable_evidence": "UNKNOWN/defer",
        },
        "agent_controls": {
            "refinement_optional": True,
            "inspection_fps_default": 4.0,
            "inspection_fps_min": 1.0,
            "inspection_fps_max": 8.0,
            "camera_width_default": 480,
            "camera_width_is_overrideable_at_prepare": True,
            "note": (
                "Use the default 4 FPS inspection density first. The reviewing agent "
                "chooses whether to refine, which window to inspect, and what temporal density is useful."
            ),
        },
        "cache_reused": False,
    }
    _write_json(package_path, package)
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


def refine_review_video(
    package_path: Path,
    *,
    start_seconds: float,
    end_seconds: float,
    inspection_fps: float = 4.0,
    output_path: Path | None = None,
    overwrite: bool = False,
    media: str | None = None,
) -> dict[str, Any]:
    """Slow one short overview window for denser temporal inspection."""
    if not math.isfinite(start_seconds) or start_seconds < 0:
        raise ValueError("start_seconds must be a non-negative finite number")
    if not math.isfinite(end_seconds) or end_seconds <= start_seconds:
        raise ValueError("end_seconds must be greater than start_seconds")
    if inspection_fps not in (1, 4, 8):
        raise ValueError("inspection_fps must be 1, 4 or 8")
    package_file, package = _load_package(package_path)
    if (end_seconds - start_seconds) * inspection_fps / float(package["timing"].get("slowdown_factor", 1)) > 120:
        raise ValueError("refined output would exceed 120 seconds; narrow the source window")
    package["last_used_unix"] = time.time()
    _write_json(package_file, package)
    overview_offset, _, _ = _media_coordinates(package_file, package, media)
    source_media = media or (package.get("clips") or [package["video"]])[0]["path"]
    source_video = package_file.parent / source_media
    source_meta = _probe(source_video)
    duration = float(source_meta["duration_seconds"])
    if start_seconds >= duration:
        raise ValueError("refinement start is outside the review video")
    end_seconds = min(end_seconds, duration)
    if output_path is None:
        token = f"{source_meta['sha256'][:12]}-{start_seconds:.3f}-{end_seconds:.3f}-{inspection_fps:g}x".replace(".", "p")
        output_path = package_file.parent / "refinements" / f"refine-{token}.mp4"
    else:
        output_path = output_path.resolve()
    metadata_path = output_path.with_suffix(".json")
    if output_path.is_file() and metadata_path.is_file() and not overwrite:
        prior = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
        if (
            prior.get("kind") == "passage_video_refinement"
            and prior.get("source_video_sha256") == source_meta["sha256"]
            and float(prior.get("start_seconds", -1)) == start_seconds
            and float(prior.get("end_seconds", -1)) == end_seconds
            and float(prior.get("inspection_fps", -1)) == inspection_fps
        ):
            prior["cache_reused"] = True
            return prior
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.stem + ".tmp.mp4")
    overview_slowdown = inspection_fps / float(package["timing"].get("slowdown_factor", 1))
    source_duration = end_seconds - start_seconds
    command = [
        _ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start_seconds:.6f}", "-i", str(source_video), "-an",
        "-vf", (
            f"trim=duration={source_duration:.6f},"
            f"setpts=PTS-STARTPTS,fps={overview_slowdown:g},"
            "setpts=N/(1*TB)"
        ),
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
    canonical_start = map_video_time(package_file, overview_offset + start_seconds)
    canonical_end = map_video_time(package_file, overview_offset + end_seconds)
    result = {
        "schema_version": REFINEMENT_SCHEMA_VERSION,
        "kind": "passage_video_refinement",
        "session_id": package.get("session_id"),
        "source_package": str(package_file),
        "source_video_sha256": source_meta["sha256"],
        "source_media": source_media,
        "overview_start_seconds": overview_offset + start_seconds,
        "path": str(output_path),
        "sha256": refined_meta["sha256"],
        "start_seconds": start_seconds,
        "end_seconds": end_seconds,
        "inspection_fps": inspection_fps,
        "slowdown_factor": overview_slowdown,
        "refined_duration_seconds": refined_meta["duration_seconds"],
        "refined_bytes": refined_meta["bytes"],
        "mapping": {
            "overview_video_seconds_formula": f"{start_seconds:.6f} + refine_seconds / {overview_slowdown:g}",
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
    factor = float(refinement["slowdown_factor"])
    if refine_seconds > float(refinement["refined_duration_seconds"]) + 0.001:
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
    for row in rows:
        media = row.get("media") or (payload.get("media") if isinstance(payload, dict) else None)
        if media not in coordinates:
            coordinates[media] = _media_coordinates(package_file, package, media)
        offset, density, media_duration = coordinates[media]
        local_start, local_end = float(row["start_seconds"]), float(row["end_seconds"])
        if not (math.isfinite(local_start) and math.isfinite(local_end) and 0 <= local_start < local_end <= media_duration + 0.001):
            raise ValueError("decision interval is outside the reviewed video")
        start, end = offset + local_start * density, offset + local_end * density
        pieces = []
        for segment in segments:
            left = max(start, float(segment["video_start_seconds"]))
            right = min(end, float(segment["video_end_seconds"]))
            if right > left:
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
                    if end > float(segment["video_end_seconds"]) or start < float(segment["video_start_seconds"]):
                        raise ValueError("a detailed decision spans an omitted gap; label each neighborhood separately")
                    piece["details"] = map_details(row["details"])
                pieces.append(piece)
        if len(pieces) > 1 and row.get("truth") in {"entry", "exit"}:
            raise ValueError("crossing decision spans an omitted gap; review each neighborhood separately")
        if len(pieces) > 1 and row.get("case_id"):
            for index, piece in enumerate(pieces, 1):
                piece["case_id"] = f"{row['case_id']}:part{index}"
        result.extend(pieces)
    return {"decisions": result, "source_videos": {role: source["sha256"] for role, source in package["sources"].items()}}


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
        "boundary_context_required": bool((package.get("review_contract") or {}).get("boundary_context_required")),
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


def agent_prompt() -> str:
    return (
        "Review the package clips directly as video. LEFT is outside and RIGHT is inside. "
        "Default slowdown is 4x for four source frames per second at 1 FPS intake; the package records the actual density. Refine at 8 inspection FPS when motion is unclear. "
        "Metadata chooses what is worth reviewing, but pixels decide truth. "
        "Record entry, exit, no_crossing, or defer when the evidence is ambiguous. "
        "Set media to the clip filename and use its player seconds; save also maps refinement seconds automatically. "
        "Label each person separately, or set count when a group shares one interval. "
        "Use details for anonymous camera-local track fragments, occlusion and scenario notes. "
        "Contact clipped by a physical recording boundary requires adjacent footage or defer; it cannot establish absence. "
        "Work candidate-blind and do not use real footage for training."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Passage video evidence for video-capable review agents.")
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
    p.add_argument("--selection-integrity")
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

    p = sub.add_parser("inspect", help="read saved anonymous tracks and pose for a clip interval")
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--media")
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--end", type=float, required=True)
    p.add_argument("--frames", type=int, default=16)

    p = sub.add_parser("refine", help="slow one short suspicious overview window for denser inspection")
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--end", type=float, required=True)
    p.add_argument("--inspection-fps", type=float, default=4.0)
    p.add_argument("--media")
    p.add_argument("--output", type=Path)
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

    sub.add_parser("prompt", help="print concise operating guidance for a video-capable review agent")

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
                if args.source_time:
                    _, package = _load_package(directory)
                    mapped = {"decisions": row["decisions"], "source_videos": {role: source["sha256"] for role, source in package["sources"].items()}}
                else:
                    mapped = map_review_decisions(directory, row)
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
        )
        print(json.dumps(result if args.full else _compact_prepare(result), indent=2))
    elif args.command == "inspect":
        print(json.dumps(inspect_tracks(args.package, media=args.media, start=args.start, end=args.end, frames=args.frames), indent=2))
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
            output_path=args.output,
            overwrite=args.overwrite,
            media=args.media,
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
    elif args.command == "prompt":
        print(agent_prompt())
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
