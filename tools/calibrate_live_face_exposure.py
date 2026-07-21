"""Guided physical-camera exposure sweep for face-crop lighting quality.

This utility is intentionally operator-driven. It evaluates the production
YOLO -> SCRFD -> quality -> AdaFace path at each camera's native capture
profile. Jetson defaults test brightness-matched shutter/gain pairs so motion
sharpness is measured instead of assuming the longest cadence-safe shutter is
best. Optional PAD scores are diagnostic only and never influence selection.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import statistics
import subprocess
import sys
import time
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.adaptive_exposure import _region_sample_stats  # noqa: E402
from smartcampus.backends import backend_id_for_name  # noqa: E402
from smartcampus.backends.factory import create_face_embedder  # noqa: E402
from smartcampus.backends.ultralytics_batched import UltralyticsBatchedByteTracker  # noqa: E402
from smartcampus.camera_controls import (  # noqa: E402
    camera_control_bounds,
    read_camera_control,
    write_camera_control,
)
from smartcampus.config import AppConfig, CameraConfig, CameraProfile, load_config  # noqa: E402
from smartcampus.face_quality import FaceQualityGate  # noqa: E402
from smartcampus.identity import EnrollmentRegistry, EnrollmentStore  # noqa: E402
from smartcampus.jetson_performance import JetsonPerformanceLease  # noqa: E402
from smartcampus.liveness import AntiSpoofModel  # noqa: E402
from smartcampus.pipeline import normalize_camera_frame, open_video_capture  # noqa: E402
from smartcampus.runtime import ENROLLMENT_REGISTRY_PATH, LEGACY_ACTIVE_ENROLLMENT_PATH  # noqa: E402
from smartcampus.utils import clamp_box, cosine_similarity  # noqa: E402


DEFAULT_CONFIG = ROOT_DIR / ".codex" / "jetson_runtime_config.json"
DEFAULT_OUTPUT_ROOT = ROOT_DIR / "output" / "face_exposure_calibration"
DESKTOP_SERVICE = "smartcampus-desktop.service"


@dataclass(frozen=True, slots=True)
class CameraTarget:
    index: int
    name: str
    camera_config: CameraConfig
    profile_id: str
    profile: CameraProfile
    gain_bounds: tuple[int, int]
    shutter_value: int


@dataclass(frozen=True, slots=True)
class ExposureCandidate:
    shutter: int
    gain: int


@dataclass(slots=True)
class FaceDetectionResult:
    detection: Any
    face_bbox: tuple[int, int, int, int]
    pad_bbox: tuple[int, int, int, int]
    landmarks: np.ndarray | None


class ManagedDesktopService(AbstractContextManager["ManagedDesktopService"]):
    """Stop the kiosk only when necessary and restore its prior state."""

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = bool(enabled and platform.system() == "Linux")
        self.was_active = False

    @staticmethod
    def _run(*args: str, check: bool = False) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["systemctl", "--user", *args],
            check=check,
            capture_output=True,
            text=True,
            timeout=30.0,
        )

    def __enter__(self) -> "ManagedDesktopService":
        if not self.enabled:
            return self
        status = self._run("is-active", "--quiet", DESKTOP_SERVICE)
        self.was_active = status.returncode == 0
        if self.was_active:
            print(f"Stopping {DESKTOP_SERVICE} so calibration owns the cameras and GPU...")
            self._run("stop", DESKTOP_SERVICE, check=True)
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        if self.enabled and self.was_active:
            print(f"Restarting {DESKTOP_SERVICE}...")
            result = self._run("start", DESKTOP_SERVICE)
            if result.returncode != 0:
                print(
                    f"WARNING: could not restart {DESKTOP_SERVICE}: "
                    f"{result.stderr.strip() or result.stdout.strip()}",
                    file=sys.stderr,
                )
        return False


def _looks_like_jetson() -> bool:
    return platform.machine().lower() in {"aarch64", "arm64"} and (
        Path("/etc/nv_tegra_release").exists() or Path("/proc/device-tree/model").exists()
    )


def _default_config_path() -> Path:
    return DEFAULT_CONFIG if _looks_like_jetson() and DEFAULT_CONFIG.exists() else ROOT_DIR / "config.json"


def _camera_name(index: int) -> str:
    path = Path(f"/sys/class/video4linux/video{index}/name")
    try:
        return path.read_text(encoding="utf-8").strip() or f"video{index}"
    except OSError:
        return f"video{index}"


def discover_camera_indices() -> list[int]:
    indices: list[int] = []
    for node in sorted(Path("/sys/class/video4linux").glob("video*")):
        suffix = node.name.removeprefix("video")
        if not suffix.isdigit():
            continue
        try:
            node_index = int((node / "index").read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
        if node_index == 0:
            indices.append(int(suffix))
    return sorted(indices)


def _resolve_camera_target(config: AppConfig, camera_index: int) -> CameraTarget:
    name = _camera_name(camera_index)
    camera_config = config.camera.resolved_for_device(name)
    profile = camera_config.active_profile()
    adaptive = profile.adaptive_exposure
    if adaptive.control_name != "gain":
        raise RuntimeError(
            f"Camera {camera_index} ({name}) profile '{camera_config.profile_id}' is not gain-owned"
        )
    bounds = camera_control_bounds(camera_index, "gain")
    if bounds is None:
        raise RuntimeError(f"Camera {camera_index} ({name}) does not report gain bounds")
    shutter_value = adaptive.target_shutter_exposure or adaptive.max_shutter_exposure
    if shutter_value is None:
        raise RuntimeError(
            f"Camera {camera_index} ({name}) has no cadence-safe target shutter in its profile"
        )
    return CameraTarget(
        index=int(camera_index),
        name=name,
        camera_config=camera_config,
        profile_id=camera_config.profile_id,
        profile=profile,
        gain_bounds=(int(bounds[0]), int(bounds[1])),
        shutter_value=int(shutter_value),
    )


def generate_gain_sweep(
    bounds: tuple[int, int],
    initial_gain: int,
    *,
    count: int = 9,
) -> list[int]:
    """Return a compact linear or logarithmic sweep including key endpoints."""
    minimum, maximum = (int(bounds[0]), int(bounds[1]))
    count = max(3, int(count))
    if minimum > maximum:
        raise ValueError("gain minimum must not exceed maximum")
    if minimum == maximum:
        return [minimum]

    if maximum - minimum <= 200:
        values = np.linspace(minimum, maximum, count)
    else:
        positive_minimum = max(1, minimum)
        values = np.geomspace(positive_minimum, maximum, count)
    sweep = {
        minimum,
        maximum,
        max(minimum, min(maximum, int(initial_gain))),
        *(int(round(float(value))) for value in values),
    }
    return sorted(value for value in sweep if minimum <= value <= maximum)


def _capture_controls(camera_index: int, names: Sequence[str]) -> dict[str, int]:
    controls: dict[str, int] = {}
    for name in names:
        try:
            controls[name] = int(round(float(read_camera_control(camera_index, name))))
        except Exception as exc:  # noqa: BLE001
            print(f"  control '{name}' unavailable: {exc}")
    return controls


def _restore_controls(camera_index: int, controls: dict[str, int]) -> None:
    # Enter manual mode before restoring shutter/gain, then restore the
    # original auto-exposure mode last.
    try:
        write_camera_control(camera_index, "auto_exposure", 1)
    except Exception:
        pass
    for name in ("exposure_time_absolute", "gain", "backlight_compensation"):
        if name not in controls:
            continue
        try:
            write_camera_control(camera_index, name, controls[name])
        except Exception as exc:  # noqa: BLE001
            print(f"WARNING: failed to restore {name}={controls[name]}: {exc}", file=sys.stderr)
    if "auto_exposure" in controls:
        try:
            write_camera_control(camera_index, "auto_exposure", controls["auto_exposure"])
        except Exception as exc:  # noqa: BLE001
            print(f"WARNING: failed to restore auto_exposure: {exc}", file=sys.stderr)


def _apply_calibration_controls(
    target: CameraTarget,
    candidate: ExposureCandidate,
) -> ExposureCandidate:
    write_camera_control(target.index, "auto_exposure", 1)
    write_camera_control(target.index, "backlight_compensation", 0)
    write_camera_control(target.index, "exposure_time_absolute", int(candidate.shutter))
    write_camera_control(target.index, "gain", int(candidate.gain))
    return ExposureCandidate(
        shutter=int(round(float(read_camera_control(target.index, "exposure_time_absolute")))),
        gain=int(round(float(read_camera_control(target.index, "gain")))),
    )


def generate_exposure_candidates(
    target: CameraTarget,
    *,
    gain_count: int = 9,
) -> list[ExposureCandidate]:
    """Return a compact real-scene sweep suited to each known Jetson camera."""
    minimum_gain, maximum_gain = target.gain_bounds

    def bounded(pairs: Sequence[tuple[int, int]]) -> list[ExposureCandidate]:
        seen: set[tuple[int, int]] = set()
        candidates: list[ExposureCandidate] = []
        for shutter, gain in pairs:
            key = (max(1, int(shutter)), max(minimum_gain, min(maximum_gain, int(gain))))
            if key not in seen:
                seen.add(key)
                candidates.append(ExposureCandidate(*key))
        return candidates

    if target.profile_id == "jetson_16mp_usb_720p25_mjpg" or "16MP" in target.name:
        # Interleaving the shutter groups reduces the chance that one period of
        # operator motion makes a whole shutter setting look artificially bad.
        return bounded(
            [
                (313, 12),
                (250, 25),
                (200, 38),
                (160, 50),
                (313, 25),
                (250, 12),
                (250, 38),
                (200, 25),
                (200, 50),
                (160, 38),
                (160, 62),
            ]
        )
    if target.profile_id == "jetson_arducam_b0497_1080p60_yuyv" or "Arducam" in target.name:
        # The first daylight run clipped at minimum gain, so shutter—not more
        # gain—is the useful dimension for this camera in the current scene.
        return bounded(
            [(shutter, minimum_gain) for shutter in (5, 10, 18, 25, 40, 60, 80, 100)]
        )
    return [
        ExposureCandidate(target.shutter_value, gain)
        for gain in generate_gain_sweep(
            target.gain_bounds,
            target.profile.adaptive_exposure.initial_exposure,
            count=gain_count,
        )
    ]


def _read_frame(capture: cv2.VideoCapture, camera_config: CameraConfig) -> np.ndarray | None:
    ok, frame = capture.read()
    if not ok or frame is None or frame.size == 0:
        return None
    return normalize_camera_frame(frame, camera_config)


def _settle_capture(
    capture: cv2.VideoCapture,
    camera_config: CameraConfig,
    *,
    minimum_frames: int,
    minimum_seconds: float,
    timeout_seconds: float,
) -> int:
    started = time.monotonic()
    frames = 0
    while time.monotonic() - started < timeout_seconds:
        if _read_frame(capture, camera_config) is not None:
            frames += 1
        elapsed = time.monotonic() - started
        if frames >= minimum_frames and elapsed >= minimum_seconds:
            break
    return frames


def _largest_person(result: Any) -> Any | None:
    tracks = list(getattr(result, "person_tracks", []) or [])
    if not tracks:
        return None
    return max(
        tracks,
        key=lambda track: max(0, track.bbox[2] - track.bbox[0]) * max(0, track.bbox[3] - track.bbox[1]),
    )


def _detect_face_in_person(
    embedder: Any,
    frame: np.ndarray,
    person_bbox: tuple[int, int, int, int],
    *,
    min_face_size: int,
) -> tuple[FaceDetectionResult | None, str | None]:
    frame_height, frame_width = frame.shape[:2]
    x1, y1, x2, y2 = clamp_box(person_bbox, frame_width, frame_height)
    width = x2 - x1
    height = y2 - y1
    if width <= 0 or height <= 0:
        return None, "Track crop unavailable"
    head_height = max(min_face_size, min(height, int(round(height * 0.72))))
    regions = [(x1, y1, x2, min(y2, y1 + head_height))]
    if regions[0] != (x1, y1, x2, y2):
        regions.append((x1, y1, x2, y2))

    last_rejection: str | None = None
    for rx1, ry1, rx2, ry2 in regions:
        crop = frame[ry1:ry2, rx1:rx2]
        if crop.size == 0:
            continue
        detection, rejection = embedder.detect_best(crop)
        if detection is None:
            last_rejection = rejection or last_rejection
            continue
        fx1, fy1, fx2, fy2 = detection.bbox
        face_bbox = (rx1 + fx1, ry1 + fy1, rx1 + fx2, ry1 + fy2)
        px1, py1, px2, py2 = detection.pad_bbox or detection.bbox
        pad_bbox = (rx1 + px1, ry1 + py1, rx1 + px2, ry1 + py2)
        landmarks = getattr(detection, "landmarks", None)
        if landmarks is not None:
            landmarks = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2).copy()
            landmarks[:, 0] += float(rx1)
            landmarks[:, 1] += float(ry1)
        return FaceDetectionResult(detection, face_bbox, pad_bbox, landmarks), None
    return None, last_rejection or "No face detected in track crop"


def _inset_bbox(
    bbox: tuple[int, int, int, int],
    ratio: float,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    dx = round((x2 - x1) * max(0.0, min(0.45, ratio)))
    dy = round((y2 - y1) * max(0.0, min(0.45, ratio)))
    return x1 + dx, y1 + dy, x2 - dx, y2 - dy


def _safe_median(values: Sequence[float | int | None]) -> float | None:
    usable = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return None if not usable else float(statistics.median(usable))


def _percentile(values: Sequence[float | int | None], percentile: float) -> float | None:
    usable = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return None if not usable else float(np.percentile(np.asarray(usable, dtype=np.float64), percentile))


def _rate(rows: Sequence[dict[str, Any]], predicate) -> float:
    return 0.0 if not rows else sum(1 for row in rows if predicate(row)) / len(rows)


def summarize_exposure_rows(
    requested_gain: int,
    readback_gain: int,
    rows: Sequence[dict[str, Any]],
    *,
    requested_shutter: int | None = None,
    readback_shutter: int | None = None,
    target_label: str | None,
    pad_threshold: float | None,
) -> dict[str, Any]:
    quality_rows = [row for row in rows if row.get("quality_score") is not None]
    pad_rows = [row for row in rows if row.get("pad_live_score") is not None]
    target_rows = [row for row in rows if row.get("target_score") is not None]
    summary: dict[str, Any] = {
        "requested_gain": int(requested_gain),
        "readback_gain": int(readback_gain),
        "requested_shutter": None if requested_shutter is None else int(requested_shutter),
        "readback_shutter": None if readback_shutter is None else int(readback_shutter),
        "samples": len(rows),
        "person_rate": round(_rate(rows, lambda row: bool(row.get("person_detected"))), 4),
        "face_rate": round(_rate(rows, lambda row: bool(row.get("face_detected"))), 4),
        "usable_face_id_rate": round(_rate(rows, lambda row: bool(row.get("usable_for_face_id"))), 4),
        "quality_score_median": _safe_median([row.get("quality_score") for row in quality_rows]),
        "metered_luma_median": _safe_median([row.get("metered_luma") for row in quality_rows]),
        "highlight_luma_p90": _percentile([row.get("highlight_luma") for row in quality_rows], 90.0),
        "white_clip_ratio_p90": _percentile([row.get("white_clip_ratio") for row in quality_rows], 90.0),
        "black_clip_ratio_p90": _percentile([row.get("black_clip_ratio") for row in quality_rows], 90.0),
        "blur_median": _safe_median([row.get("laplacian_var") for row in quality_rows]),
        "blur_p25": _percentile([row.get("laplacian_var") for row in quality_rows], 25.0),
        "target_label": target_label,
        "target_accept_rate": None,
        "target_score_median": _safe_median([row.get("target_score") for row in target_rows]),
        "target_score_p10": _percentile([row.get("target_score") for row in target_rows], 10.0),
        "match_margin_p10": _percentile([row.get("match_margin") for row in target_rows], 10.0),
        "pad_samples": len(pad_rows),
        "pad_live_rate": None,
        "pad_score_median": _safe_median([row.get("pad_live_score") for row in pad_rows]),
        "best_crop_path": None,
    }
    if target_label:
        summary["target_accept_rate"] = round(
            _rate(rows, lambda row: bool(row.get("target_accepted"))), 4
        )
    if pad_rows and pad_threshold is not None:
        summary["pad_live_rate"] = round(
            sum(float(row["pad_live_score"]) >= pad_threshold for row in pad_rows) / len(pad_rows),
            4,
        )

    identity_component = (
        float(summary["target_accept_rate"] or 0.0)
        if target_label
        else float(summary["usable_face_id_rate"])
    )
    quality_component = float(summary["quality_score_median"] or 0.0)
    sharpness_component = min(1.0, float(summary["blur_p25"] or 0.0) / 100.0)
    clip_penalty = min(0.20, float(summary["white_clip_ratio_p90"] or 0.0) * 0.8)
    highlight = float(summary["highlight_luma_p90"] or 0.0)
    if highlight >= 250.0:
        clip_penalty += 0.05
    summary["objective_score"] = round(
        (0.10 * float(summary["person_rate"]))
        + (0.20 * float(summary["face_rate"]))
        + (0.25 * float(summary["usable_face_id_rate"]))
        + (0.20 * quality_component)
        + (0.15 * identity_component)
        + (0.10 * sharpness_component)
        - clip_penalty,
        4,
    )
    return summary


def choose_recommended_summary(summaries: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    usable = [summary for summary in summaries if int(summary.get("samples") or 0) > 0]
    if not usable:
        return None
    best_score = max(float(summary.get("objective_score") or 0.0) for summary in usable)
    # Sharpness already contributes to the objective. Within measurement
    # noise, prefer lower gain to avoid paying for a shorter shutter with
    # needless sensor noise; use shutter only as the final tie-breaker.
    near_best = [
        summary
        for summary in usable
        if float(summary.get("objective_score") or 0.0) >= best_score - 0.015
    ]
    return min(
        near_best,
        key=lambda summary: (
            int(summary["readback_gain"]),
            int(summary.get("readback_shutter") or 2**31),
        ),
    )


def _recommendation_confidence(summary: dict[str, Any] | None, target_label: str | None) -> str:
    if summary is None:
        return "none"
    sufficient = (
        float(summary.get("face_rate") or 0.0) >= 0.75
        and float(summary.get("usable_face_id_rate") or 0.0) >= 0.60
    )
    if target_label:
        sufficient = sufficient and float(summary.get("target_accept_rate") or 0.0) >= 0.60
    return "high" if sufficient else "low"


def _best_crop_row(rows: Sequence[dict[str, Any]], target_label: str | None) -> dict[str, Any] | None:
    candidates = [row for row in rows if row.get("crop_path")]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda row: (
            int(bool(row.get("target_accepted"))) if target_label else int(bool(row.get("usable_for_face_id"))),
            float(row.get("quality_score") or 0.0),
            float(row.get("target_score") or 0.0),
            -float(row.get("white_clip_ratio") or 0.0),
        ),
    )


def _target_score(store: EnrollmentStore, label: str, embedding: np.ndarray) -> float | None:
    record = next((record for record in store.records if record.label == label), None)
    if record is None or not record.embeddings:
        return None
    vector = np.asarray(embedding, dtype=np.float32)
    return max(cosine_similarity(vector, np.asarray(candidate, dtype=np.float32)) for candidate in record.embeddings)


def _save_crop(path: Path, crop: np.ndarray) -> str | None:
    if crop.size == 0:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 94]):
        return None
    return str(path)


def _measure_sample(
    *,
    frame: np.ndarray,
    shutter: int,
    gain: int,
    sample_index: int,
    detector: UltralyticsBatchedByteTracker,
    embedder: Any,
    quality_gate: FaceQualityGate,
    config: AppConfig,
    store: EnrollmentStore,
    target_label: str | None,
    pad_model: AntiSpoofModel | None,
    crop_dir: Path,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "shutter": int(shutter),
        "gain": int(gain),
        "sample_index": int(sample_index),
        "person_detected": False,
        "face_detected": False,
        "usable_for_face_id": False,
        "target_accepted": False,
    }
    detection_result = detector.track_frames([frame], stream_indices=[0])[0]
    row["person_count"] = len(detection_result.person_tracks)
    person = _largest_person(detection_result)
    if person is None:
        row["rejection"] = "no_person"
        return row
    row["person_detected"] = True
    row["person_confidence"] = round(float(person.confidence), 5)
    row["person_bbox"] = list(person.bbox)

    found, rejection = _detect_face_in_person(
        embedder,
        frame,
        person.bbox,
        min_face_size=int(config.face.min_face_size),
    )
    if found is None:
        row["rejection"] = rejection or "no_face"
        return row
    row["face_detected"] = True
    row["face_bbox"] = list(found.face_bbox)
    row["face_confidence"] = round(float(found.detection.confidence), 5)

    quality = quality_gate.evaluate(
        frame=frame,
        face_bbox=found.face_bbox,
        face_crop=found.detection.crop,
        landmarks=found.landmarks,
    )
    row["quality_score"] = round(float(quality.quality_score), 5)
    row["quality_reasons"] = list(quality.reasons)
    row["usable_for_face_id"] = bool(quality.usable_for_face_id)
    row.update(quality.metrics)

    adaptive = config.camera.active_profile().adaptive_exposure
    meter_bbox = _inset_bbox(found.face_bbox, adaptive.face_meter_inset_ratio)
    meter = _region_sample_stats(
        frame,
        meter_bbox,
        adaptive.face_meter_percentile,
        gaussian_weighted=True,
        gaussian_sigma=0.45,
    )
    if meter is not None:
        row["metered_luma"] = round(float(meter.measured_luma), 4)
        row["highlight_luma"] = round(float(meter.highlight_luma), 4)
        row["meter_clipped_fraction"] = round(float(meter.clipped_fraction), 6)

    crop_path = (
        crop_dir
        / f"shutter_{shutter:04d}_gain_{gain:05d}"
        / f"sample_{sample_index:02d}.jpg"
    )
    row["crop_path"] = _save_crop(crop_path, found.detection.crop)

    if pad_model is not None and quality.usable_for_liveness:
        row["pad_live_score"] = pad_model.score(
            frame,
            found.pad_bbox,
            track_id=1,
            frame_counter=[sample_index],
        )

    observation = embedder.embed_detection(found.detection)
    row["embedding_norm"] = observation.embedding_norm
    match = store.match(
        observation.embedding,
        config.face.match_threshold,
        embedder.backend_id,
    )
    row["match_best_label"] = match.best_label
    row["match_best_score"] = match.best_score
    row["match_margin"] = match.score_margin
    if target_label:
        row["target_score"] = _target_score(store, target_label, observation.embedding)
        row["target_accepted"] = bool(
            quality.usable_for_face_id
            and match.best_label == target_label
            and match.best_score is not None
            and match.best_score >= config.face.match_threshold
            and (match.score_margin is None or match.score_margin >= config.face.match_margin)
        )
    return row


def _contact_sheet(target: CameraTarget, summaries: Sequence[dict[str, Any]], output_path: Path) -> None:
    tile_width, tile_height = 260, 310
    tiles: list[np.ndarray] = []
    for summary in summaries:
        tile = np.full((tile_height, tile_width, 3), 24, dtype=np.uint8)
        crop_path = summary.get("best_crop_path")
        crop = cv2.imread(str(crop_path)) if crop_path else None
        if crop is not None and crop.size > 0:
            scale = min(tile_width / crop.shape[1], 220 / crop.shape[0])
            resized = cv2.resize(
                crop,
                (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))),
                interpolation=cv2.INTER_AREA,
            )
            y = (220 - resized.shape[0]) // 2
            x = (tile_width - resized.shape[1]) // 2
            tile[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
        lines = [
            f"S {summary.get('readback_shutter')} G {summary['readback_gain']} "
            f"score {summary['objective_score']:.3f}",
            f"face {summary['face_rate']:.0%} usable {summary['usable_face_id_rate']:.0%}",
            f"luma {float(summary.get('metered_luma_median') or 0):.0f} "
            f"blur25 {float(summary.get('blur_p25') or 0):.0f}",
        ]
        if summary.get("target_accept_rate") is not None:
            lines.append(f"ID {float(summary['target_accept_rate']):.0%}")
        if summary.get("pad_live_rate") is not None:
            lines.append(f"PAD {float(summary['pad_live_rate']):.0%}")
        for line_index, line in enumerate(lines):
            cv2.putText(
                tile,
                line,
                (7, 241 + (line_index * 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )
        tiles.append(tile)
    if not tiles:
        return
    columns = min(4, len(tiles))
    rows = math.ceil(len(tiles) / columns)
    canvas = np.full((rows * tile_height, columns * tile_width, 3), 12, dtype=np.uint8)
    for index, tile in enumerate(tiles):
        y = (index // columns) * tile_height
        x = (index % columns) * tile_width
        canvas[y : y + tile_height, x : x + tile_width] = tile
    cv2.putText(
        canvas,
        f"{target.name} ({target.profile_id})",
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 94])


def _write_camera_report(
    *,
    target: CameraTarget,
    candidates: Sequence[ExposureCandidate],
    rows: Sequence[dict[str, Any]],
    summaries: Sequence[dict[str, Any]],
    recommended: dict[str, Any] | None,
    target_label: str | None,
    output_dir: Path,
    original_controls: dict[str, int],
    negotiation: Any,
) -> dict[str, Any]:
    recommended_rows = [] if recommended is None else [
        row
        for row in rows
        if int(row.get("gain", -1)) == int(recommended["readback_gain"])
        and int(row.get("shutter", -1)) == int(recommended["readback_shutter"])
        and bool(row.get("usable_for_face_id"))
        and (not target_label or bool(row.get("target_accepted")))
    ]
    suggested_target = _safe_median([row.get("metered_luma") for row in recommended_rows])
    if suggested_target is not None:
        suggested_target = float(round(suggested_target / 5.0) * 5)
    report = {
        "camera": {
            "index": target.index,
            "name": target.name,
            "profile_id": target.profile_id,
            "gain_bounds": list(target.gain_bounds),
            "cadence_safe_shutter": target.shutter_value,
            "original_controls": original_controls,
            "capture": None if negotiation is None else asdict(negotiation),
        },
        "target_label": target_label,
        "exposure_candidates": [asdict(candidate) for candidate in candidates],
        "samples": list(rows),
        "exposure_summaries": list(summaries),
        "recommendation": {
            "confidence": _recommendation_confidence(recommended, target_label),
            "reference_gain_for_current_lighting": None if recommended is None else recommended["readback_gain"],
            "reference_shutter_for_current_lighting": (
                None if recommended is None else recommended["readback_shutter"]
            ),
            "suggested_face_target_luma": suggested_target,
            "current_face_target_luma": target.profile.adaptive_exposure.face_target_luma,
            "basis": "face/quality/AdaFace; PAD is diagnostic only",
            "warning": "Repeat in materially different daytime/nighttime lighting before changing defaults.",
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        f"# Face exposure calibration: {target.name}",
        "",
        f"- Camera: `/dev/video{target.index}`",
        f"- Profile: `{target.profile_id}`",
        f"- Profile shutter ceiling: `{target.shutter_value}`",
        f"- Identity target: `{target_label or 'quality-only'}`",
        "- PAD: diagnostic only; never included in selection",
        "",
        "| Shutter | Gain | Score | Person | Face | Usable | ID target | Luma | Blur p25 | Highlight | White clip | Quality | PAD live |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for summary in summaries:
        def percent(value: Any) -> str:
            return "--" if value is None else f"{float(value):.0%}"

        def number(value: Any, digits: int = 1) -> str:
            return "--" if value is None else f"{float(value):.{digits}f}"

        lines.append(
            f"| {summary['readback_shutter']} | {summary['readback_gain']} | "
            f"{summary['objective_score']:.3f} | "
            f"{percent(summary['person_rate'])} | {percent(summary['face_rate'])} | "
            f"{percent(summary['usable_face_id_rate'])} | {percent(summary['target_accept_rate'])} | "
            f"{number(summary['metered_luma_median'])} | {number(summary['blur_p25'])} | "
            f"{number(summary['highlight_luma_p90'])} | "
            f"{percent(summary['white_clip_ratio_p90'])} | "
            f"{number(summary['quality_score_median'], 2)} | {percent(summary['pad_live_rate'])} |"
        )
    recommendation = report["recommendation"]
    lines.extend(
        [
            "",
            "## Recommendation",
            "",
            f"- Confidence: **{recommendation['confidence']}**",
            "- Reference shutter in this lighting: "
            f"`{recommendation['reference_shutter_for_current_lighting']}`",
            f"- Reference gain in this lighting: `{recommendation['reference_gain_for_current_lighting']}`",
            f"- Suggested face target luma: `{recommendation['suggested_face_target_luma']}` "
            f"(current `{recommendation['current_face_target_luma']}`)",
            "- Repeat under materially different lighting before applying a permanent target.",
        ]
    )
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def _run_camera_sweep(
    *,
    target: CameraTarget,
    base_config: AppConfig,
    detector: UltralyticsBatchedByteTracker,
    performance_lease: JetsonPerformanceLease,
    embedder: Any,
    quality_gate: FaceQualityGate,
    store: EnrollmentStore,
    target_label: str | None,
    pad_model: AntiSpoofModel | None,
    candidates: Sequence[ExposureCandidate],
    samples_per_candidate: int,
    settle_frames: int,
    settle_seconds: float,
    countdown_seconds: int,
    output_dir: Path,
    interactive: bool,
) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print(f"Camera /dev/video{target.index}: {target.name}")
    print(f"Profile: {target.profile_id}")
    print(
        "Exposure sweep (shutter/gain): "
        + ", ".join(f"{candidate.shutter}/{candidate.gain}" for candidate in candidates)
    )
    print("Stand at the real approach/recognition distance. Look forward, then")
    print("slowly turn about 20 degrees left/right and move slightly during the sweep.")
    if interactive:
        input("Press Enter when you are in position and ready...")
    for remaining in range(max(0, countdown_seconds), 0, -1):
        print(f"Starting in {remaining}...", flush=True)
        time.sleep(1.0)

    original_controls = _capture_controls(
        target.index,
        ("auto_exposure", "exposure_time_absolute", "gain", "backlight_compensation"),
    )
    capture: cv2.VideoCapture | None = None
    negotiation = None
    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    resolved_config = replace(base_config, camera=target.camera_config)
    detector.reset()
    try:
        capture, negotiation = open_video_capture(target.index, target.camera_config)
        if not capture.isOpened():
            raise RuntimeError(f"Unable to open /dev/video{target.index}")
        _settle_capture(
            capture,
            target.camera_config,
            minimum_frames=12,
            minimum_seconds=0.75,
            timeout_seconds=5.0,
        )
        for candidate_index, requested in enumerate(candidates, start=1):
            performance_lease.notify_person_activity(True)
            readback = _apply_calibration_controls(target, requested)
            _settle_capture(
                capture,
                target.camera_config,
                minimum_frames=max(3, int(settle_frames)),
                minimum_seconds=max(0.0, float(settle_seconds)),
                timeout_seconds=max(3.0, float(settle_seconds) + 2.0),
            )
            print(
                f"[{candidate_index}/{len(candidates)}] shutter/gain "
                f"{requested.shutter}/{requested.gain} "
                f"(readback {readback.shutter}/{readback.gain}) - "
                "keep looking/turning naturally",
                flush=True,
            )
            candidate_rows: list[dict[str, Any]] = []
            for sample_index in range(max(1, int(samples_per_candidate))):
                performance_lease.notify_person_activity(True)
                frame = _read_frame(capture, target.camera_config)
                if frame is None:
                    candidate_rows.append(
                        {
                            "shutter": readback.shutter,
                            "gain": readback.gain,
                            "sample_index": sample_index,
                            "person_detected": False,
                            "face_detected": False,
                            "usable_for_face_id": False,
                            "target_accepted": False,
                            "rejection": "capture_failed",
                        }
                    )
                    continue
                row = _measure_sample(
                    frame=frame,
                    shutter=readback.shutter,
                    gain=readback.gain,
                    sample_index=sample_index,
                    detector=detector,
                    embedder=embedder,
                    quality_gate=quality_gate,
                    config=resolved_config,
                    store=store,
                    target_label=target_label,
                    pad_model=pad_model,
                    crop_dir=output_dir / "crops",
                )
                candidate_rows.append(row)
            summary = summarize_exposure_rows(
                requested.gain,
                readback.gain,
                candidate_rows,
                requested_shutter=requested.shutter,
                readback_shutter=readback.shutter,
                target_label=target_label,
                pad_threshold=None if pad_model is None else resolved_config.liveness.antispoof_threshold,
            )
            best_row = _best_crop_row(candidate_rows, target_label)
            summary["best_crop_path"] = None if best_row is None else best_row.get("crop_path")
            summaries.append(summary)
            all_rows.extend(candidate_rows)
            id_text = (
                ""
                if summary["target_accept_rate"] is None
                else f" id={float(summary['target_accept_rate']):.0%}"
            )
            pad_text = (
                ""
                if summary["pad_live_rate"] is None
                else f" pad={float(summary['pad_live_rate']):.0%}"
            )
            print(
                f"    face={summary['face_rate']:.0%} usable={summary['usable_face_id_rate']:.0%} "
                f"luma={float(summary.get('metered_luma_median') or 0):.0f} "
                f"quality={float(summary.get('quality_score_median') or 0):.2f}"
                f"{id_text}{pad_text} score={summary['objective_score']:.3f}"
            )
    finally:
        if capture is not None:
            capture.release()
        _restore_controls(target.index, original_controls)

    recommended = choose_recommended_summary(summaries)
    report = _write_camera_report(
        target=target,
        candidates=candidates,
        rows=all_rows,
        summaries=summaries,
        recommended=recommended,
        target_label=target_label,
        output_dir=output_dir,
        original_controls=original_controls,
        negotiation=negotiation,
    )
    _contact_sheet(target, summaries, output_dir / "contact_sheet.jpg")
    recommendation = report["recommendation"]
    print("\nRecommendation for this lighting:")
    print(f"  confidence: {recommendation['confidence']}")
    print(
        "  reference shutter: "
        f"{recommendation['reference_shutter_for_current_lighting']}"
    )
    print(f"  reference gain: {recommendation['reference_gain_for_current_lighting']}")
    print(
        f"  suggested face target luma: {recommendation['suggested_face_target_luma']} "
        f"(current {recommendation['current_face_target_luma']})"
    )
    print(f"  report: {output_dir / 'report.md'}")
    print(f"  contact sheet: {output_dir / 'contact_sheet.jpg'}")
    return report


def _load_store(config: AppConfig) -> EnrollmentStore:
    registry = EnrollmentRegistry.load(
        ENROLLMENT_REGISTRY_PATH,
        legacy_path=LEGACY_ACTIVE_ENROLLMENT_PATH,
    )
    return registry.get_store(backend_id_for_name(config.model.face_backend))


def _resolve_target_label(store: EnrollmentStore, requested: str | None, interactive: bool) -> str | None:
    labels = [summary["label"] for summary in store.summaries()]
    if requested:
        if requested not in labels:
            raise RuntimeError(
                f"Enrollment label '{requested}' was not found. Available: {', '.join(labels) or 'none'}"
            )
        return requested
    if not labels:
        print("No compatible enrollment identities found; running quality-only calibration.")
        return None
    print("Available enrollment identities: " + ", ".join(labels))
    if not interactive:
        print("No --label supplied; running quality-only calibration.")
        return None
    selected = input("Identity to verify (blank for quality-only): ").strip()
    if not selected:
        return None
    if selected not in labels:
        raise RuntimeError(f"Unknown enrollment label '{selected}'")
    return selected


def _release_accelerator_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Guided Jetson face-lighting sweep. Auto-discovers primary cameras, tests "
            "camera-specific shutter/gain pairs, and scores production face crops."
        )
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--camera",
        type=int,
        action="append",
        help="Camera index; repeat for both cameras. Defaults to all primary Linux capture nodes.",
    )
    parser.add_argument("--label", help="Expected enrolled identity label for AdaFace scoring.")
    parser.add_argument("--with-pad", action="store_true", help="Record advisory PAD live scores.")
    parser.add_argument("--gain-count", type=int, default=9)
    parser.add_argument(
        "--gains",
        type=int,
        nargs="+",
        help="Explicit gains; only valid with exactly one --camera.",
    )
    parser.add_argument(
        "--samples-per-candidate",
        "--samples-per-gain",
        dest="samples_per_candidate",
        type=int,
        default=8,
        help="Frames scored for each shutter/gain pair (legacy alias: --samples-per-gain).",
    )
    parser.add_argument("--settle-frames", type=int, default=7)
    parser.add_argument("--settle-seconds", type=float, default=0.45)
    parser.add_argument("--countdown-seconds", type=int, default=3)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--yes", action="store_true", help="Skip positioning prompts.")
    parser.add_argument(
        "--no-manage-service",
        action="store_true",
        help="Do not stop/restart smartcampus-desktop.service; the caller must own the cameras/GPU.",
    )
    parser.add_argument("--list-cameras", action="store_true", help="List resolved cameras and exit.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = Path(args.config) if args.config is not None else _default_config_path()
    config = load_config(config_path)
    camera_indices = list(dict.fromkeys(args.camera or discover_camera_indices()))
    if not camera_indices:
        raise RuntimeError("No primary camera nodes found; pass --camera INDEX explicitly")
    targets = [_resolve_camera_target(config, index) for index in camera_indices]
    print(f"Config: {config_path}")
    print("Resolved cameras:")
    for target in targets:
        print(
            f"  /dev/video{target.index}: {target.name} | profile={target.profile_id} "
            f"gain={target.gain_bounds[0]}..{target.gain_bounds[1]} shutter={target.shutter_value}"
        )
    if args.list_cameras:
        return 0
    if args.gains and len(targets) != 1:
        raise RuntimeError("--gains requires exactly one --camera")

    interactive = not bool(args.yes)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.output_root) / timestamp
    store = _load_store(config)
    target_label = _resolve_target_label(store, args.label, interactive)
    print("\nThis calibration changes camera controls temporarily and restores them on exit.")
    print("Full frames are not saved. Face crops remain local under output/.")
    if args.with_pad:
        print("PAD scores are diagnostic only and cannot set a security threshold from live samples.")
    if interactive:
        input("Press Enter to initialize the production models and begin...")

    reports: list[dict[str, Any]] = []
    with ManagedDesktopService(enabled=not args.no_manage_service):
        lease = JetsonPerformanceLease(enabled=True)
        lease.acquire()
        lease.notify_person_activity(True)
        detector = None
        embedder = None
        pad_model = None
        try:
            print("Warming production YOLO before SCRFD/AdaFace...")
            detector = UltralyticsBatchedByteTracker(
                model_name=config.model.yolo_model,
                tracker_name=config.model.tracker,
                confidence=config.model.person_confidence,
                detector_max_side=config.model.detector_max_side,
                detector_iou=config.model.detector_iou,
                stream_count=1,
                frame_rate=30,
            )
            print("Loading SCRFD and AdaFace...")
            embedder = create_face_embedder(config)
            quality_gate = FaceQualityGate(config.face_quality)
            if args.with_pad:
                print("Loading advisory PAD model on its configured provider...")
                pad_model = AntiSpoofModel(config.liveness)
                pad_model._debug = False  # noqa: SLF001 - calibration never emits PAD debug crops

            for target in targets:
                if args.gains:
                    gains = sorted(
                        {
                            int(value)
                            for value in args.gains
                            if target.gain_bounds[0] <= int(value) <= target.gain_bounds[1]
                        }
                    )
                    if not gains:
                        raise RuntimeError("No explicit --gains fall inside the camera's driver bounds")
                    candidates = [ExposureCandidate(target.shutter_value, gain) for gain in gains]
                else:
                    candidates = generate_exposure_candidates(
                        target,
                        gain_count=int(args.gain_count),
                    )
                report = _run_camera_sweep(
                    target=target,
                    base_config=config,
                    detector=detector,
                    performance_lease=lease,
                    embedder=embedder,
                    quality_gate=quality_gate,
                    store=store,
                    target_label=target_label,
                    pad_model=pad_model,
                    candidates=candidates,
                    samples_per_candidate=max(1, int(args.samples_per_candidate)),
                    settle_frames=max(1, int(args.settle_frames)),
                    settle_seconds=max(0.0, float(args.settle_seconds)),
                    countdown_seconds=max(0, int(args.countdown_seconds)),
                    output_dir=run_dir / f"video{target.index}_{target.profile_id}",
                    interactive=interactive,
                )
                reports.append(report)
        finally:
            lease.notify_person_activity(False)
            lease.release()
            pad_model = None
            embedder = None
            detector = None
            _release_accelerator_cache()

    run_summary = {
        "created_at": datetime.now().astimezone().isoformat(),
        "config": str(config_path),
        "target_label": target_label,
        "with_pad": bool(args.with_pad),
        "camera_reports": [report["camera"] | {"recommendation": report["recommendation"]} for report in reports],
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    print("\nCalibration complete.")
    print(f"Run summary: {run_dir / 'summary.json'}")
    print("Review each contact sheet before changing any persistent setting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
