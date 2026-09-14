"""Measure production pipeline cost with deterministic synthetic inputs.

This tool intentionally uses no recorded video or identity dataset. It runs the
real production implementations with deterministic synthetic inputs, while
injecting synthetic outputs between stages when the upstream semantic result is
irrelevant to the cost being measured. The result is a reusable set of cost
curves for pipeline design rather than a recognition-accuracy benchmark.

Typical Jetson usage:

    python pipeline/validation/measure_pipeline_capacity.py benchmark \
        --config config.json \
        --counts 0,1,2,3,4,6,8,12,16,24,32,36 \
        --output output/validation/pipeline_capacity/curves.json

Then compose the measured pieces against a frame budget without re-running the
models:

    python pipeline/validation/measure_pipeline_capacity.py plan \
        output/validation/pipeline_capacity/curves.json \
        --budget-ms 33.333 --people 4 --pose-people 4 --face-candidates 4

For the rare overload boundary used during Jetson clock qualification:

    python pipeline/validation/measure_pipeline_capacity.py scenario \
        --preset hard-limit --gpu-profile turbo \
        --output output/validation/pipeline_capacity/hard-limit.json

`hard-limit` means 30 tracked people, 12 pose jobs, and 6 face/AdaFace jobs. It
is a stress/torture workload, not the normal 30-FPS production acceptance case.

The planner is deliberately a first-order serial cost model. Shared-GPU cache,
allocator, scheduling, and contention effects can make a real integrated tick
differ from the sum of isolated stage percentiles, so one final canonical replay
or live qualification is still required before changing production.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Callable, Iterable, Sequence

try:
    import resource
except ImportError:  # pragma: no cover - Jetson/Linux is the primary target
    resource = None

ROOT = Path(__file__).resolve().parents[2]
PIPELINE_ROOT = ROOT / "pipeline"
SRC = PIPELINE_ROOT / "src"
for path in (ROOT, PIPELINE_ROOT, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from smartcampus.runtime_env import configure_inference_process_environment  # noqa: E402

configure_inference_process_environment()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from validation.run_workload_profile import _EngineGuard  # noqa: E402
from smartcampus.face.adaface_embedder import AdaFaceEmbedder, _FaceDetection  # noqa: E402
from smartcampus.face.anti_spoof import MiniFasRunner  # noqa: E402
from smartcampus.face.pose_face_crop import (  # noqa: E402
    PoseFaceCalibration,
    pose_face_detection,
    pose_face_geometry,
)
from smartcampus.person.rtmpose_topdown import RTMPoseCudaRunner  # noqa: E402
from smartcampus.person.ultralytics_batched import UltralyticsBatchedByteTracker  # noqa: E402
from smartcampus.person.ultralytics_tracker import prepare_detector_frame  # noqa: E402
from smartcampus.config import (  # noqa: E402
    AppConfig,
    load_config,
    load_production_config,
    preferred_runtime_artifact,
)
from smartcampus.face.face_quality import FaceQualityGate  # noqa: E402
from smartcampus.face.identity import EnrollmentSnapshot  # noqa: E402
from smartcampus.jetson_performance import JetsonPerformanceLease, is_jetson  # noqa: E402
from smartcampus.types import PersonTrack  # noqa: E402


DEFAULT_COUNTS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 36)
DEFAULT_IDENTITY_COUNTS = (1, 8, 32, 64, 128, 256)
DEFAULT_STAGES = ("detector", "tracker", "pose", "face", "adaface", "match")
SUPPORTED_STAGES = DEFAULT_STAGES + ("anti_spoof", "camera_prepare", "recording_ipc", "recording_encode", "body_appearance")
STAGE_ALIASES = {
    "yolo": "detector",
    "fasttrack": "tracker",
    "rtmpose": "pose",
    "face_crop": "face",
    "face-crop": "face",
    "quality": "face",
    "pad": "anti_spoof",
    "liveness": "anti_spoof",
    "anti-spoof": "anti_spoof",
    "id": "match",
    "identity": "match",
}


def _build_pose_runner(config: AppConfig):
    """Build the configured production top-down pose backend.

    Capacity results must exercise the same pose implementation as the live
    engine, so the backend choice comes from config instead of being hardcoded.
    """
    if config.model.topdown_pose_backend == "yolo_pose_grid":
        from smartcampus.person.yolo_pose_grid import YoloPoseGridRunner

        return YoloPoseGridRunner(
            preferred_runtime_artifact(
                config.model.topdown_pose_model,
                config.model.topdown_pose_engine_path,
            ),
            input_size=config.model.topdown_pose_input,
        )
    if config.model.topdown_pose_backend == "yolo_pose_frame":
        from smartcampus.person.yolo_pose_frame import YoloPoseFrameRunner

        return YoloPoseFrameRunner(
            preferred_runtime_artifact(
                config.model.topdown_pose_model,
                config.model.topdown_pose_engine_path,
            ),
            input_size=config.model.topdown_pose_input,
        )
    return RTMPoseCudaRunner(
        config.model.topdown_pose_model,
        input_size=config.model.topdown_pose_input,
    )


def _pose_batch_plan(pose_runner: Any, count: int) -> list[int]:
    """Report how one pose workload is chunked into accelerator calls."""
    if isinstance(pose_runner, RTMPoseCudaRunner):
        return list(pose_runner._batch_plan(count))
    if getattr(pose_runner, "backend_name", None) == "yolo_pose_frame":
        return [] if count <= 0 else [min(2, int(count))]
    from smartcampus.person.yolo_pose_grid import GRID_MAX_PEOPLE

    full, remainder = divmod(max(0, int(count)), GRID_MAX_PEOPLE)
    plan = [GRID_MAX_PEOPLE] * full
    if remainder:
        plan.append(remainder)
    return plan


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = round((len(ordered) - 1) * percentile / 100.0)
    return float(ordered[max(0, min(len(ordered) - 1, index))])


def _summary(values: Iterable[float]) -> dict[str, float | int | None]:
    collected = [float(value) for value in values]
    return {
        "count": len(collected),
        "p50_ms": _percentile(collected, 50.0),
        "p95_ms": _percentile(collected, 95.0),
        "p99_ms": _percentile(collected, 99.0),
        "mean_ms": statistics.fmean(collected) if collected else None,
        "min_ms": min(collected) if collected else None,
        "max_ms": max(collected) if collected else None,
    }


def parse_counts(raw: str, *, minimum: int = 0) -> tuple[int, ...]:
    """Parse comma lists and inclusive ranges such as ``0,1,2,4`` or ``0:36``."""

    values: list[int] = []
    # PowerShell can forward an unquoted comma list as one space-separated
    # argument through the remote Jetson wrapper. Accept both spellings so the
    # same documented CLI works locally and over ``dev.ps1 jetson compute``.
    for token in str(raw).replace(",", " ").split():
        if ":" in token:
            parts = token.split(":")
            if len(parts) not in {2, 3}:
                raise ValueError(f"invalid count range: {token!r}")
            start = int(parts[0])
            stop = int(parts[1])
            step = int(parts[2]) if len(parts) == 3 else 1
            if step == 0:
                raise ValueError("count range step cannot be zero")
            if (stop - start) * step < 0:
                raise ValueError(f"count range step moves away from stop: {token!r}")
            inclusive_stop = stop + (1 if step > 0 else -1)
            values.extend(range(start, inclusive_stop, step))
        else:
            values.append(int(token))
    if not values:
        raise ValueError("at least one count is required")
    if any(value < minimum for value in values):
        raise ValueError(f"counts must be >= {minimum}")
    return tuple(sorted(set(values)))


def _parse_stages(raw: str) -> tuple[str, ...]:
    requested: list[str] = []
    for token in raw.split(","):
        name = token.strip().lower()
        if not name:
            continue
        name = STAGE_ALIASES.get(name, name)
        if name not in SUPPORTED_STAGES:
            raise ValueError(
                f"unknown stage {token!r}; choose from {', '.join(SUPPORTED_STAGES)}"
            )
        if name not in requested:
            requested.append(name)
    if not requested:
        raise ValueError("at least one benchmark stage is required")
    return tuple(requested)


def _parse_frame_size(raw: str) -> tuple[int, int]:
    normalized = raw.lower().replace("×", "x")
    parts = normalized.split("x")
    if len(parts) != 2:
        raise ValueError("frame size must look like WIDTHxHEIGHT")
    width, height = (int(part) for part in parts)
    if width < 64 or height < 64:
        raise ValueError("frame size must be at least 64x64")
    return width, height


def _synthetic_texture(width: int, height: int) -> np.ndarray:
    """High-detail deterministic BGR image for crop/quality CPU work."""

    y, x = np.indices((height, width), dtype=np.uint32)
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[..., 0] = ((x * 3 + y * 5) % 256).astype(np.uint8)
    image[..., 1] = ((x * 7 + y * 2 + 31) % 256).astype(np.uint8)
    image[..., 2] = ((x * 5 + y * 11 + 79) % 256).astype(np.uint8)
    return image


def _grid_boxes(count: int, width: int, height: int) -> list[tuple[int, int, int, int]]:
    if count <= 0:
        return []
    columns = max(1, math.ceil(math.sqrt(count * width / max(1, height))))
    rows = max(1, math.ceil(count / columns))
    cell_w = width / columns
    cell_h = height / rows
    boxes: list[tuple[int, int, int, int]] = []
    for index in range(count):
        row, column = divmod(index, columns)
        center_x = (column + 0.5) * cell_w
        center_y = (row + 0.56) * cell_h
        box_w = max(80.0, min(cell_w * 0.62, width * 0.22))
        box_h = max(180.0, min(cell_h * 0.88, height * 0.72))
        x1 = max(0, round(center_x - box_w * 0.5))
        x2 = min(width, round(center_x + box_w * 0.5))
        y1 = max(0, round(center_y - box_h * 0.5))
        y2 = min(height, round(center_y + box_h * 0.5))
        if x2 - x1 < 64:
            x2 = min(width, x1 + 64)
        if y2 - y1 < 128:
            y2 = min(height, y1 + 128)
        boxes.append((x1, y1, x2, y2))
    return boxes


def _distribute_boxes(
    count: int,
    streams: int,
    width: int,
    height: int,
) -> list[list[list[float]]]:
    per_stream = [0] * streams
    for index in range(count):
        per_stream[index % streams] += 1
    records: list[list[list[float]]] = []
    for stream_count in per_stream:
        boxes = _grid_boxes(stream_count, width, height)
        records.append(
            [[float(x1), float(y1), float(x2), float(y2), 0.95, 0.0] for x1, y1, x2, y2 in boxes]
        )
    return records


def _pose_track(track_id: int, bbox: tuple[int, int, int, int]) -> PersonTrack:
    x1, y1, x2, y2 = bbox
    width = max(1.0, float(x2 - x1))
    height = max(1.0, float(y2 - y1))
    center_x = (x1 + x2) * 0.5
    eye_y = y1 + height * 0.19
    eye_span = max(24.0, min(width * 0.24, 72.0))
    nose_y = eye_y + max(12.0, height * 0.065)
    points = [
        (center_x, nose_y, 0.95),
        (center_x - eye_span * 0.5, eye_y, 0.95),
        (center_x + eye_span * 0.5, eye_y, 0.95),
    ]
    points.extend((center_x, y1 + height * 0.45, 0.9) for _ in range(14))
    return PersonTrack(
        track_id=track_id,
        bbox=bbox,
        confidence=0.95,
        class_id=0,
        class_name="person",
        pose_keypoints=tuple(points),
    )


def _synthetic_face_detection(seed: int = 0) -> _FaceDetection:
    y, x = np.indices((112, 112), dtype=np.uint16)
    aligned = np.empty((112, 112, 3), dtype=np.uint8)
    aligned[..., 0] = ((x * 5 + y * 3 + seed * 13) % 256).astype(np.uint8)
    aligned[..., 1] = ((x * 2 + y * 7 + seed * 17) % 256).astype(np.uint8)
    aligned[..., 2] = ((x * 11 + y * 5 + seed * 19) % 256).astype(np.uint8)
    landmarks = np.asarray(
        (
            (38.2946, 51.6963),
            (73.5318, 51.5014),
            (56.0252, 71.7366),
            (41.5493, 92.3655),
            (70.7299, 92.2041),
        ),
        dtype=np.float32,
    )
    return _FaceDetection(
        bbox=(0, 0, 112, 112),
        confidence=0.95,
        blur_score=100.0,
        brightness_score=128.0,
        crop=aligned,
        aligned=aligned,
        pose=None,
        landmarks=landmarks,
    )


def adaface_chunk_plan(count: int, limit: int | None) -> tuple[int, ...]:
    if count <= 0:
        return ()
    if limit is None or limit <= 0 or count <= limit:
        return (count,)
    result: list[int] = []
    remaining = count
    while remaining:
        size = min(limit, remaining)
        result.append(size)
        remaining -= size
    return tuple(result)


def _measure(
    operation: Callable[[], dict[str, float] | None],
    *,
    warmup: int,
    iterations: int,
) -> dict[str, dict[str, float | int | None]]:
    for _ in range(max(0, warmup)):
        operation()
    samples: dict[str, list[float]] = {"wall_ms": []}
    for _ in range(max(1, iterations)):
        started = time.perf_counter()
        details = operation() or {}
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        samples.setdefault("wall_ms", []).append(elapsed_ms)
        for name, value in details.items():
            samples.setdefault(str(name), []).append(float(value))
    return {name: _summary(values) for name, values in samples.items()}


def _scaling(
    metrics: dict[str, dict[str, float | int | None]],
    item_count: int,
) -> dict[str, float | None]:
    wall = metrics.get("wall_ms", {})
    p50 = wall.get("p50_ms")
    p95 = wall.get("p95_ms")
    if item_count <= 0:
        return {
            "p50_ms_per_item": None,
            "p95_ms_per_item": None,
            "p50_items_per_second": None,
            "p95_items_per_second": None,
        }

    def per_item(value: object) -> float | None:
        return None if not isinstance(value, (int, float)) else float(value) / item_count

    def throughput(value: object) -> float | None:
        if not isinstance(value, (int, float)) or float(value) <= 0.0:
            return None
        return 1000.0 * item_count / float(value)

    return {
        "p50_ms_per_item": per_item(p50),
        "p95_ms_per_item": per_item(p95),
        "p50_items_per_second": throughput(p50),
        "p95_items_per_second": throughput(p95),
    }


def _override_model_paths(config: AppConfig, args: argparse.Namespace) -> None:
    overrides = {
        "yolo_model": args.yolo_model,
        "tracker": args.tracker_config,
        "topdown_pose_model": args.pose_model,
        "adaface_model_path": args.adaface_model,
        "adaface_engine_path": args.adaface_engine,
    }
    for attribute, raw in overrides.items():
        if raw is not None:
            setattr(config.model, attribute, str(Path(raw).expanduser().resolve()))


def _detector_engine_batch_range(
    base: UltralyticsBatchedByteTracker,
) -> tuple[int, int] | None:
    """Return the active TensorRT input profile batch range when available."""

    predictor = getattr(base.model, "predictor", None)
    auto_backend = getattr(predictor, "model", None)
    backend = getattr(auto_backend, "backend", None)
    engine = getattr(backend, "model", None)
    if engine is None:
        return None
    try:
        if hasattr(engine, "num_io_tensors") and hasattr(engine, "get_tensor_profile_shape"):
            for index in range(int(engine.num_io_tensors)):
                name = engine.get_tensor_name(index)
                shapes = engine.get_tensor_profile_shape(name, 0)
                if shapes:
                    minimum, _optimum, maximum = shapes
                    if len(minimum) >= 1 and len(maximum) >= 1:
                        return int(minimum[0]), int(maximum[0])
        if hasattr(engine, "num_bindings") and hasattr(engine, "get_profile_shape"):
            for index in range(int(engine.num_bindings)):
                if not engine.binding_is_input(index):
                    continue
                minimum, _optimum, maximum = engine.get_profile_shape(0, index)
                if len(minimum) >= 1 and len(maximum) >= 1:
                    return int(minimum[0]), int(maximum[0])
    except Exception:
        return None
    return None


def _benchmark_camera_prepare(
    frames: list[np.ndarray],
    max_side: int,
    warmup: int,
    iterations: int,
) -> list[dict[str, object]]:
    """Measure capture-side letterboxing, including simultaneous A/B workers.

    The reference retains the original resize-then-border implementation so
    production changes must preserve exact pixels before their cost is reported.
    No process-global OpenCV settings are changed.
    """
    import cv2
    import threading
    from smartcampus.person.ultralytics_tracker import detector_imgsz_for_shape

    def reference(frame: np.ndarray) -> np.ndarray:
        target = detector_imgsz_for_shape(frame.shape, max_side)
        if target is None or tuple(frame.shape[:2]) == tuple(target):
            return frame
        height, width = target
        gain = min(height / frame.shape[0], width / frame.shape[1])
        resized_width = round(frame.shape[1] * gain)
        resized_height = round(frame.shape[0] * gain)
        resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        pad_x, pad_y = (width - resized_width) / 2, (height - resized_height) / 2
        return cv2.copyMakeBorder(
            resized, round(pad_y - 0.1), round(pad_y + 0.1),
            round(pad_x - 0.1), round(pad_x + 0.1),
            cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )

    prepare_lock = threading.Lock()

    def serialized_reference(frame: np.ndarray) -> np.ndarray:
        with prepare_lock:
            return reference(frame)

    variants = {
        "reference": reference,
        "production": lambda frame: prepare_detector_frame(frame, max_side),
        "serialized_reference": serialized_reference,
    }
    for frame in frames:
        if not np.array_equal(reference(frame), variants["production"](frame)):
            raise RuntimeError("camera preparation differs from reference pixels")
    points = []
    for workers in sorted({1, len(frames)}):
        timings = {name: [] for name in variants}
        cpu_timings = {name: [] for name in variants}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for iteration in range(warmup + iterations):
                # Alternate order to reduce temperature/clock drift bias.
                order = list(variants) if iteration % 2 == 0 else list(reversed(variants))
                for name in order:
                    cpu_started = time.process_time()
                    started = time.perf_counter()
                    results = list(pool.map(variants[name], frames))
                    elapsed = (time.perf_counter() - started) * 1000.0
                    cpu_elapsed = (time.process_time() - cpu_started) * 1000.0
                    if iteration >= warmup:
                        timings[name].append(elapsed)
                        cpu_timings[name].append(cpu_elapsed)
                    del results
        for name in variants:
            points.append({
                "workers": workers, "runtime": name, "streams": len(frames),
                "opencv_threads": cv2.getNumThreads(), "pixel_parity": True,
                "metrics": {"wall_ms": _summary(timings[name]), "cpu_ms": _summary(cpu_timings[name])},
            })
    return points


def _benchmark_body_appearance(config_path: Path, warmup: int, iterations: int) -> list[dict[str, object]]:
    """Measure existing body cues and a pixel-identical crop reordering."""
    import cv2
    from smartcampus.passage.personvit_tensorrt import TensorRTPersonViT
    from smartcampus.runtime.appearance_identity import extract_body_appearance

    config = json.loads(Path(config_path).read_text(encoding="utf-8"))["passage"]
    frame = _synthetic_texture(1920, 1080)
    boxes = [(120, 50, 500, 1000), (650, 200, 850, 750)]

    def resize_first(box):
        x1, y1, x2, y2 = box
        return cv2.cvtColor(cv2.resize(frame[y1:y2, x1:x2], (128, 256), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)

    parity = all(np.array_equal(TensorRTPersonViT.crop(frame, box), resize_first(box)) for box in boxes)
    if not parity:
        raise RuntimeError("PersonViT crop reordering changed pixels")
    runner = TensorRTPersonViT(config["personvit_engine_path"], config["personvit_model_path"])
    try:
        variants = {
            "cheap_signatures_b2": lambda: [extract_body_appearance(frame, box) for box in boxes],
            "personvit_crop_b2": lambda: [runner.crop(frame, box) for box in boxes],
            "personvit_resize_first_crop_b2": lambda: [resize_first(box) for box in boxes],
            "personvit_full_b1": lambda: runner.embed(frame, boxes[:1]),
            "personvit_full_b2": lambda: runner.embed(frame, boxes),
            "personvit_resize_first_full_b2": lambda: runner.embed_crops([resize_first(box) for box in boxes]),
        }
        walls = {name: [] for name in variants}
        cpus = {name: [] for name in variants}
        for iteration in range(warmup + iterations):
            names = list(variants) if iteration % 2 else list(reversed(variants))
            for name in names:
                started_cpu = time.process_time()
                started = time.perf_counter()
                variants[name]()
                elapsed = (time.perf_counter() - started) * 1000
                cpu = (time.process_time() - started_cpu) * 1000
                if iteration >= warmup:
                    walls[name].append(elapsed)
                    cpus[name].append(cpu)
        return [{
            "runtime": name, "crop_pixel_parity": parity,
            "metrics": {"wall_ms": _summary(walls[name]), "cpu_ms": _summary(cpus[name])},
            "scope": "Fixed synthetic body crops; cheap CPU signatures versus installed PersonViT. Does not establish identity accuracy.",
        } for name in variants]
    finally:
        runner.close()


def _benchmark_recording_encode(warmup: int, iterations: int, videos: Sequence[Path] | None = None) -> list[dict[str, object]]:
    """Compare full-HD encoding against the production resize/encoder seam."""
    import cv2
    import tempfile

    from smartcampus.runtime.recording_ipc import RecordingFrame
    from smartcampus.runtime.recording_sessions import DualPreviewRecorder

    texture = _synthetic_texture(1920, 1080)
    sources = [np.roll(texture, shift, axis=1) for shift in (0, 7, 15, 24)]
    small = [cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA) for frame in sources]
    results = []
    with tempfile.TemporaryDirectory(prefix="smartcampus-encode-benchmark-") as directory:
        for name, size, frames in (
            ("existing_540p_encode", None, small),
            ("1080p_resize_then_540p_encode", (960, 540), sources),
            ("1080p_direct_encode", None, sources),
        ):
            root = Path(directory) / name
            root.mkdir()
            recorder = DualPreviewRecorder(root=root, fps=15.0)
            # Exercise the production writer factory and resize directly so
            # a bounded queue cannot hide encoder saturation in this cost curve.
            recorder._session_dir = root
            writers = []
            paths = []
            captures = [cv2.VideoCapture(str(path)) for path in videos] if videos else []
            wall, cpu = [], []
            try:
                for slot in ("A", "B"):
                    initial = cv2.resize(frames[0], size, interpolation=cv2.INTER_AREA) if size else frames[0]
                    item = RecordingFrame(slot, 2, 1, 1, 1, initial, {})
                    writer, path = recorder._open_writer(item)
                    writers.append(writer)
                    paths.append(path)
                for iteration in range(warmup + iterations):
                    iteration_frames = [frames[(iteration + index) % len(frames)] for index in range(2)]
                    if captures:
                        iteration_frames = []
                        for capture in captures:
                            ok, frame = capture.read()
                            if not ok or frame.shape[:2] != (1080, 1920):
                                raise RuntimeError("Recording benchmark requires enough paired 1920x1080 video frames")
                            for _ in range(max(1, round(capture.get(cv2.CAP_PROP_FPS) / 15.0)) - 1):
                                capture.grab()
                            if name == "existing_540p_encode":
                                frame = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
                            iteration_frames.append(frame)
                    cpu_started = time.process_time()
                    started = time.perf_counter()
                    for index, writer in enumerate(writers):
                        frame = iteration_frames[index]
                        saved = cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if size else frame
                        writer.write(saved)
                    elapsed = (time.perf_counter() - started) * 1000.0
                    cpu_elapsed = (time.process_time() - cpu_started) * 1000.0
                    if iteration >= warmup:
                        wall.append(elapsed)
                        cpu.append(cpu_elapsed)
            finally:
                for writer in writers:
                    writer.release()
                for capture in captures:
                    capture.release()
            decoded_counts = []
            dimensions = []
            for path in paths:
                capture = cv2.VideoCapture(str(path))
                count = 0
                try:
                    while True:
                        ok, frame = capture.read()
                        if not ok:
                            break
                        count += 1
                        if count == 1:
                            dimensions.append([frame.shape[1], frame.shape[0]])
                finally:
                    capture.release()
                decoded_counts.append(count)
            if decoded_counts != [warmup + iterations] * 2:
                raise RuntimeError(f"Encoder lost frames: {name}: {decoded_counts}")
            results.append({
                "runtime": name, "streams": 2, "saved_dimensions": dimensions,
                "decoded_frame_counts": decoded_counts,
                "input": "paired recorded camera video at 15 samples/s" if videos else "moving synthetic texture",
                "bytes_per_pair": sum(path.stat().st_size for path in paths) / (warmup + iterations),
                "metrics": {"wall_ms": _summary(wall), "cpu_ms": _summary(cpu)},
                "scope": "Production codec factory, paired resize/write only; excludes capture, IPC, metadata, fsync and decoder cost. Temporary videos removed.",
            })
    return results


def _benchmark_recording_ipc(warmup: int, iterations: int) -> list[dict[str, object]]:
    """Compare snapshot ownership without cameras or a second engine owner."""
    import tempfile
    from smartcampus.runtime.recording_ipc import RecordingStreamReader, RecordingStreamWriter

    with tempfile.TemporaryDirectory(prefix="smartcampus-ipc-") as directory:
        root = Path(directory)
        frame = _synthetic_texture(960, 540)
        writers = [RecordingStreamWriter(slot, ipc_dir=root, max_width=960, max_height=540) for slot in ("A", "B")]
        readers = [RecordingStreamReader(slot, ipc_dir=root) for slot in ("A", "B")]
        try:
            for writer in writers:
                writer.publish(frame, frame_index=1, captured_at_ns=1, metadata={"source_frame_size": [1920, 1080]})
            snapshots = [reader.read() for reader in readers]
            if any(item is None or not np.array_equal(item.frame, frame) for item in snapshots):
                raise RuntimeError("recording IPC pixel parity failed")
            for writer in writers:
                for index in range(2, 5):
                    writer.publish(np.zeros_like(frame), frame_index=index, captured_at_ns=index, metadata={})
            if any(not np.array_equal(item.frame, frame) for item in snapshots):
                raise RuntimeError("recording IPC snapshots changed after slot reuse")
            values = {"owned_snapshot": [], "snapshot_plus_copy": []}
            for iteration in range(warmup + iterations):
                order = list(values) if iteration % 2 == 0 else list(reversed(values))
                for name in order:
                    started = time.perf_counter()
                    items = [reader.read() for reader in readers]
                    if name == "snapshot_plus_copy":
                        tuple(item.frame.copy() for item in items)
                    elapsed = (time.perf_counter() - started) * 1000.0
                    if iteration >= warmup:
                        values[name].append(elapsed)
            return [{"runtime": name, "streams": 2, "pixel_parity": True, "snapshot_survives_slot_reuse": True, "metrics": {"wall_ms": _summary(samples)}} for name, samples in values.items()]
        finally:
            for reader in readers:
                reader.close()
            for writer in writers:
                writer.close()


def _check_graph_batch_switching(auto_backend: Any, graphs: Any) -> dict[str, object]:
    """Exercise new input addresses, B1 slices, and repeated B1/B2 switches."""
    backend = getattr(auto_backend, "backend", auto_backend)
    dtype = torch.float16 if backend.fp16 else torch.float32
    checks = []
    for seed, batch, offset in ((5, 2, 0), (6, 1, 1), (7, 2, 0), (8, 1, 0), (9, 1, 1), (10, 2, 0)):
        source = torch.from_numpy(np.random.default_rng(seed).random((2, 3, 384, 640)).astype(np.float32)).to(device=backend.device, dtype=dtype)
        tensor = source[offset:offset + batch]
        torch.cuda.synchronize()
        expected = [value.detach().cpu().clone() for value in backend.forward(tensor)]
        actual = graphs.forward(tensor)
        equal = actual is not None and all(torch.equal(a, b.cpu()) for a, b in zip(expected, actual, strict=True))
        checks.append({"batch": batch, "offset": offset, "exact_output_parity": equal})
        if not equal:
            raise RuntimeError(f"Graph batch-switch output mismatch: B{batch}, offset {offset}")
    return {"checks": checks, "workspace_mib": graphs._workspace.numel() / 1024**2}


def _benchmark_gpu_launch(
    auto_backend: Any,
    shape: tuple[int, ...],
    warmup: int,
    iterations: int,
    production_graphs: Any | None = None,
) -> dict[str, object]:
    """Compare identical TensorRT work with synchronous, async, and graph launch.

    Own one fixed-shape context and stable buffers for the graph. Never capture
    or mutate the production backend context, which may switch B1/B2 shapes.
    Timings include completion and the same compact CPU output transfer.
    """
    import tensorrt as trt

    backend = getattr(auto_backend, "backend", auto_backend)
    engine = backend.model
    context = engine.create_execution_context()
    stream = torch.cuda.Stream()
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    inputs = [name for name in names if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT]
    if len(inputs) != 1 or not context.set_input_shape(inputs[0], shape):
        raise RuntimeError("GPU launch probe requires one supported fixed input shape")
    buffers = {
        name: torch.empty(
            tuple(context.get_tensor_shape(name)),
            device="cuda",
            dtype=torch.from_numpy(np.empty((), dtype=trt.nptype(engine.get_tensor_dtype(name)))).dtype,
        )
        for name in names
    }
    for name, tensor in buffers.items():
        if not context.set_tensor_address(name, tensor.data_ptr()):
            raise RuntimeError(f"TensorRT rejected launch-probe address for {name}")
    model_input = buffers[inputs[0]]
    output_names = [name for name in names if name not in inputs]
    addresses = [buffers[name].data_ptr() for name in names]

    def sync_launch() -> None:
        if not context.execute_v2(addresses):
            raise RuntimeError("TensorRT synchronous launch failed")

    def async_launch() -> None:
        if not context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT asynchronous launch failed")

    model_input.zero_()
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        for _ in range(max(3, warmup)):
            async_launch()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        async_launch()
    variants = {"synchronous": sync_launch, "async_stream": async_launch, "cuda_graph": graph.replay}
    if production_graphs is not None:
        variants["production_graph"] = lambda: production_graphs.forward(model_input)

    def run(operation: Callable[[], None]) -> list[np.ndarray]:
        with torch.cuda.stream(stream):
            outputs = operation()
            result = [value.cpu().numpy() for value in outputs] if isinstance(outputs, list) else [buffers[name].cpu().numpy() for name in output_names]
        stream.synchronize()
        return result

    parity = []
    for seed in (31, 97, 0):
        pixels = np.random.default_rng(seed).random(shape).astype(np.float32) if seed else np.zeros(shape, np.float32)
        model_input.copy_(torch.from_numpy(pixels))
        torch.cuda.synchronize()
        expected = run(sync_launch)
        for name, operation in variants.items():
            actual = run(operation)
            equal = all(np.array_equal(a, b) for a, b in zip(expected, actual, strict=True))
            parity.append({"seed": seed, "runtime": name, "exact_output_parity": equal})
            if not equal:
                raise RuntimeError(f"GPU launch output changed for {name}, seed {seed}")

    wall = {name: [] for name in variants}
    cpu = {name: [] for name in variants}
    for iteration in range(warmup + iterations):
        order = list(variants) if iteration % 2 == 0 else list(reversed(variants))
        for name in order:
            cpu_started = time.process_time()
            started = time.perf_counter()
            run(variants[name])
            elapsed = (time.perf_counter() - started) * 1000.0
            cpu_elapsed = (time.process_time() - cpu_started) * 1000.0
            if iteration >= warmup:
                wall[name].append(elapsed)
                cpu[name].append(cpu_elapsed)
    return {
        "shape": list(shape), "parity": parity,
        "metrics": {name: {"wall_ms": _summary(wall[name]), "cpu_ms": _summary(cpu[name])} for name in variants},
        "scope": "Fixed-input TensorRT launch, completion, and CPU output transfer; excludes input preparation and other pipeline work.",
    }


def _benchmark_detector(
    base: UltralyticsBatchedByteTracker,
    black_frames: list[np.ndarray],
    detector_batches: tuple[int, ...],
    warmup: int,
    iterations: int,
) -> list[dict[str, object]]:
    """Measure the deployed YOLO owner independently of tracker scheduling.

    Production currently submits one synchronized two-camera batch, but model
    batch capability is a separate question. Calling ``predict_prepared_frames``
    keeps this curve on the canonical prepared detector seam while still letting
    the active TensorRT profile decide which batch shapes are supported.
    """

    prepared_frames = [
        prepare_detector_frame(frame, base.detector_max_side)
        for frame in black_frames
    ]

    def prepare_operation() -> None:
        prepare_detector_frame(black_frames[0], base.detector_max_side)
        return None

    capture_prepare_metrics = _measure(
        prepare_operation,
        warmup=warmup,
        iterations=iterations,
    )
    engine_batch_range = _detector_engine_batch_range(base)
    results: list[dict[str, object]] = []
    for batch_size in detector_batches:
        if batch_size < 1 or batch_size > len(prepared_frames):
            continue
        detector_frames = prepared_frames[:batch_size]
        def operation() -> dict[str, float]:
            base.predict_prepared_frames(detector_frames)
            return {
                f"yolo_{name}_ms": float(value)
                for name, value in base.last_predict_breakdown_ms.items()
                if name in {"preprocess", "inference", "postprocess"}
            }

        point: dict[str, object] = {
            "batch_size": batch_size,
            "input": "black synthetic frame through production prepared-detector seam",
            "prepared_shape": list(detector_frames[0].shape[:2]),
            "capture_prepare_one_frame_metrics": capture_prepare_metrics,
            "engine_batch_range": (
                None if engine_batch_range is None else list(engine_batch_range)
            ),
        }
        if engine_batch_range is not None and not (
            engine_batch_range[0] <= batch_size <= engine_batch_range[1]
        ):
            point["supported"] = False
            point["error"] = (
                f"active TensorRT profile supports batch "
                f"{engine_batch_range[0]}..{engine_batch_range[1]}"
            )
            results.append(point)
            continue
        try:
            point["metrics"] = _measure(
                operation,
                warmup=warmup,
                iterations=iterations,
            )
            point["scaling"] = _scaling(point["metrics"], batch_size)
            point["supported"] = True
        except Exception as exc:
            point["supported"] = False
            point["error"] = f"{type(exc).__name__}: {exc}"
        results.append(point)
    return results


def _measure_synchronized(
    operation: Callable[[], dict[str, float] | None],
    *,
    warmup: int,
    iterations: int,
    device: object | None = None,
) -> dict[str, dict[str, float | int | None]]:
    """Measure an operation with CUDA completion inside the wall-time boundary."""

    def synchronized() -> dict[str, float] | None:
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
        result = operation()
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
        return result

    return _measure(synchronized, warmup=warmup, iterations=iterations)


def _benchmark_detector_runtime_paths(
    base: UltralyticsBatchedByteTracker,
    black_frames: list[np.ndarray],
    *,
    batch_size: int,
    warmup: int,
    iterations: int,
) -> dict[str, object]:
    """Compare detector plumbing without changing the TensorRT engine.

    The variants answer recurring detector-plumbing questions: generic predictor
    overhead, CPU-vs-GPU compact result handling, host staging/allocation cost,
    reusable CUDA input buffers, and whether side-stream input staging overlaps
    TensorRT enough to justify another in-flight batch. All paths use the same
    engine and thresholds. End-to-end exports already emit compact detections;
    older exports still flow through Ultralytics NMS. The minimal paths return
    compact Nx6 box arrays instead of allocating Ultralytics ``Results`` objects.
    """

    from ultralytics.utils import nms, ops

    detector_frames = [
        prepare_detector_frame(frame, base.detector_max_side)
        for frame in black_frames[:batch_size]
    ]
    predict_kwargs: dict[str, Any] = {
        "conf": base.confidence,
        "classes": [0],
        "max_det": 50,
        "verbose": False,
        "imgsz": tuple(int(value) for value in detector_frames[0].shape[:2]),
    }
    if base.detector_iou is not None:
        predict_kwargs["iou"] = float(base.detector_iou)

    # Create and configure the persistent predictor exactly as the production
    # model.predict path does before benchmarking direct calls into it.
    baseline_result = base.model.predict(detector_frames, **predict_kwargs)
    predictor = getattr(base.model, "predictor", None)
    if predictor is None:
        raise RuntimeError("Ultralytics predictor was not initialized")
    predictor.batch = (
        [f"synthetic-{index}.jpg" for index in range(batch_size)],
        detector_frames,
        [""] * batch_size,
    )
    device = getattr(predictor, "device", None)
    end2end = bool(getattr(getattr(predictor, "model", None), "end2end", False))
    iou = float(base.detector_iou if base.detector_iou is not None else predictor.args.iou)

    def _cpu_prediction(prediction: object) -> object:
        if isinstance(prediction, torch.Tensor):
            return prediction.detach().cpu()
        if isinstance(prediction, list):
            return [_cpu_prediction(value) for value in prediction]
        if isinstance(prediction, tuple):
            return tuple(_cpu_prediction(value) for value in prediction)
        return prediction

    def _compact_postprocess(
        prediction: object,
        image_tensor: torch.Tensor,
        *,
        cpu: bool,
    ) -> list[np.ndarray]:
        working = _cpu_prediction(prediction) if cpu else prediction
        detections = nms.non_max_suppression(
            working,
            float(base.confidence),
            iou,
            [0],
            False,
            max_det=50,
            nc=0,
            end2end=end2end,
        )
        compact: list[np.ndarray] = []
        for prediction_rows, original in zip(detections, detector_frames, strict=True):
            if len(prediction_rows):
                ops.scale_boxes(
                    image_tensor.shape[2:],
                    prediction_rows[:, :4],
                    original.shape,
                )
                compact.append(
                    prediction_rows[:, :6].detach().cpu().numpy().astype(np.float32, copy=False)
                )
            else:
                compact.append(np.empty((0, 6), dtype=np.float32))
        return compact

    def generic_predict() -> None:
        base.model.predict(detector_frames, **predict_kwargs)
        return None

    def direct_results() -> None:
        image_tensor = predictor.preprocess(detector_frames)
        prediction = predictor.inference(image_tensor)
        predictor.postprocess(prediction, image_tensor, detector_frames)
        return None

    def direct_compact_gpu() -> None:
        image_tensor = predictor.preprocess(detector_frames)
        prediction = predictor.inference(image_tensor)
        _compact_postprocess(prediction, image_tensor, cpu=False)
        return None

    def direct_compact_cpu() -> None:
        image_tensor = predictor.preprocess(detector_frames)
        prediction = predictor.inference(image_tensor)
        _compact_postprocess(prediction, image_tensor, cpu=True)
        return None

    frame_tensors = [torch.from_numpy(frame) for frame in detector_frames]
    height, width = detector_frames[0].shape[:2]
    batch_shape = (batch_size, int(height), int(width), 3)
    fp16 = bool(getattr(predictor.model, "fp16", False))
    input_dtype = torch.float16 if fp16 else torch.float32
    persistent_numpy = np.empty(batch_shape, dtype=np.uint8)
    persistent_numpy_tensor = torch.from_numpy(persistent_numpy)
    persistent_cuda_uint8 = torch.empty(batch_shape, dtype=torch.uint8, device=device)
    persistent_cuda_rgb = torch.empty(
        (batch_size, 3, int(height), int(width)),
        dtype=torch.uint8,
        device=device,
    )
    persistent_cuda_input = torch.empty(
        (batch_size, 3, int(height), int(width)),
        dtype=input_dtype,
        device=device,
    )
    rgb_index = torch.tensor([2, 1, 0], dtype=torch.long, device=device)
    try:
        persistent_pinned = torch.empty(batch_shape, dtype=torch.uint8, pin_memory=True)
        pinned_error: str | None = None
    except RuntimeError as exc:
        persistent_pinned = None
        pinned_error = f"{type(exc).__name__}: {exc}"

    def _allocating_gpu_conversion(source: torch.Tensor) -> torch.Tensor:
        image_tensor = source.permute(0, 3, 1, 2)[:, [2, 1, 0], :, :].contiguous()
        image_tensor = image_tensor.half() if fp16 else image_tensor.float()
        image_tensor.div_(255.0)
        return image_tensor

    def _persistent_gpu_conversion(source: torch.Tensor) -> torch.Tensor:
        torch.index_select(
            source.permute(0, 3, 1, 2),
            1,
            rgb_index,
            out=persistent_cuda_rgb,
        )
        persistent_cuda_input.copy_(persistent_cuda_rgb)
        persistent_cuda_input.mul_(1.0 / 255.0)
        return persistent_cuda_input

    def _stack_input() -> torch.Tensor:
        batch = np.stack(detector_frames)
        return _allocating_gpu_conversion(torch.from_numpy(batch).to(device))

    def _preallocated_numpy_input() -> torch.Tensor:
        for index, frame in enumerate(detector_frames):
            np.copyto(persistent_numpy[index], frame)
        persistent_cuda_uint8.copy_(persistent_numpy_tensor, non_blocking=True)
        return _allocating_gpu_conversion(persistent_cuda_uint8)

    def _direct_cuda_slots_input() -> torch.Tensor:
        for index, frame_tensor in enumerate(frame_tensors):
            persistent_cuda_uint8[index].copy_(frame_tensor, non_blocking=True)
        return _allocating_gpu_conversion(persistent_cuda_uint8)

    def _direct_cuda_slots_persistent_input() -> torch.Tensor:
        for index, frame_tensor in enumerate(frame_tensors):
            persistent_cuda_uint8[index].copy_(frame_tensor, non_blocking=True)
        return _persistent_gpu_conversion(persistent_cuda_uint8)

    def _pinned_host_persistent_input() -> torch.Tensor:
        if persistent_pinned is None:
            raise RuntimeError(pinned_error or "pinned host staging is unavailable")
        for index, frame_tensor in enumerate(frame_tensors):
            persistent_pinned[index].copy_(frame_tensor)
        persistent_cuda_uint8.copy_(persistent_pinned, non_blocking=True)
        return _persistent_gpu_conversion(persistent_cuda_uint8)

    def _detector_with_input(input_fn: Callable[[], torch.Tensor]) -> None:
        image_tensor = input_fn()
        prediction = predictor.inference(image_tensor)
        _compact_postprocess(prediction, image_tensor, cpu=True)
        return None

    def uint8_gpu_compact() -> None:
        image_tensor = _stack_input()
        prediction = predictor.inference(image_tensor)
        _compact_postprocess(prediction, image_tensor, cpu=False)
        return None

    input_variants: dict[str, Callable[[], torch.Tensor]] = {
        "stack_allocating": _stack_input,
        "preallocated_numpy": _preallocated_numpy_input,
        "direct_cuda_slots": _direct_cuda_slots_input,
        "direct_cuda_slots_persistent_conversion": _direct_cuda_slots_persistent_input,
    }
    if persistent_pinned is not None:
        input_variants["pinned_host_persistent_conversion"] = _pinned_host_persistent_input
    def _measure_input(input_fn: Callable[[], torch.Tensor]) -> None:
        input_fn()
        return None

    input_metrics = {
        name: _measure_synchronized(
            lambda input_fn=operation: _measure_input(input_fn),
            warmup=warmup,
            iterations=iterations,
            device=device,
        )["wall_ms"]
        for name, operation in input_variants.items()
    }

    overlap_probe: dict[str, object] | None = None
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        def new_overlap_buffers() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return (
                torch.empty(batch_shape, dtype=torch.uint8, device=device),
                torch.empty(
                    (batch_size, 3, int(height), int(width)),
                    dtype=torch.uint8,
                    device=device,
                ),
                torch.empty(
                    (batch_size, 3, int(height), int(width)),
                    dtype=input_dtype,
                    device=device,
                ),
            )

        overlap_buffers = [new_overlap_buffers(), new_overlap_buffers()]
        overlap_events = [torch.cuda.Event(), torch.cuda.Event()]
        prep_stream = torch.cuda.Stream(device=device)

        def enqueue_overlap_input(slot: int) -> None:
            cuda_uint8, cuda_rgb, cuda_input = overlap_buffers[slot]
            with torch.cuda.stream(prep_stream):
                for index, frame_tensor in enumerate(frame_tensors):
                    cuda_uint8[index].copy_(frame_tensor, non_blocking=True)
                torch.index_select(
                    cuda_uint8.permute(0, 3, 1, 2),
                    1,
                    rgb_index,
                    out=cuda_rgb,
                )
                cuda_input.copy_(cuda_rgb)
                cuda_input.mul_(1.0 / 255.0)
                overlap_events[slot].record(prep_stream)

        def serial_input_inference() -> None:
            predictor.inference(_direct_cuda_slots_persistent_input())
            return None

        enqueue_overlap_input(0)
        overlap_events[0].synchronize()
        current_slot = 0

        def double_buffered_input_inference() -> None:
            nonlocal current_slot
            next_slot = 1 - current_slot
            enqueue_overlap_input(next_slot)
            predictor.inference(overlap_buffers[current_slot][2])
            overlap_events[next_slot].synchronize()
            current_slot = next_slot
            return None

        overlap_probe = {
            "serial_input_plus_inference": _measure_synchronized(
                serial_input_inference,
                warmup=warmup,
                iterations=iterations,
                device=device,
            )["wall_ms"],
            "double_buffered_side_stream_input_plus_inference": _measure(
                double_buffered_input_inference,
                warmup=warmup,
                iterations=iterations,
            )["wall_ms"],
            "scope": (
                "Best-case steady-state prepared-input + TensorRT inference only; "
                "postprocess/tracker/pose are excluded. The side-stream path keeps one "
                "additional prepared CUDA batch in flight."
            ),
        }

    variants: dict[str, Callable[[], None]] = {
        "generic_predict": generic_predict,
        "direct_results": direct_results,
        "direct_compact_gpu": direct_compact_gpu,
        "direct_compact_cpu": direct_compact_cpu,
        "uint8_gpu_compact": uint8_gpu_compact,
        "uint8_gpu_compact_cpu": lambda: _detector_with_input(_stack_input),
        "preallocated_numpy_compact_cpu": lambda: _detector_with_input(_preallocated_numpy_input),
        "direct_cuda_slots_compact_cpu": lambda: _detector_with_input(_direct_cuda_slots_input),
        "direct_cuda_slots_persistent_compact_cpu": lambda: _detector_with_input(
            _direct_cuda_slots_persistent_input
        ),
    }
    if persistent_pinned is not None:
        variants["pinned_host_persistent_compact_cpu"] = lambda: _detector_with_input(
            _pinned_host_persistent_input
        )
    metrics = {
        name: _measure_synchronized(
            operation,
            warmup=warmup,
            iterations=iterations,
            device=device,
        )["wall_ms"]
        for name, operation in variants.items()
    }

    baseline_arrays = [
        result.boxes.data.detach().cpu().numpy().astype(np.float32, copy=False)[:, :6]
        for result in baseline_result
    ]
    image_tensor = predictor.preprocess(detector_frames)
    prediction = predictor.inference(image_tensor)
    compact_gpu = _compact_postprocess(prediction, image_tensor, cpu=False)
    image_tensor_cpu = predictor.preprocess(detector_frames)
    prediction_cpu = predictor.inference(image_tensor_cpu)
    compact_cpu = _compact_postprocess(prediction_cpu, image_tensor_cpu, cpu=True)
    candidate_arrays: dict[str, list[np.ndarray]] = {}
    for name, input_fn in input_variants.items():
        candidate_tensor = input_fn()
        candidate_prediction = predictor.inference(candidate_tensor)
        candidate_arrays[name] = _compact_postprocess(
            candidate_prediction,
            candidate_tensor,
            cpu=True,
        )

    def _parity_summary(candidate: list[np.ndarray]) -> dict[str, object]:
        count_match = [len(rows) for rows in baseline_arrays] == [len(rows) for rows in candidate]
        deltas: list[float] = []
        if count_match:
            for expected, actual in zip(baseline_arrays, candidate, strict=True):
                if expected.size:
                    deltas.append(float(np.max(np.abs(expected - actual))))
        return {
            "detection_counts": [len(rows) for rows in candidate],
            "matching_detection_counts": count_match,
            "max_abs_box_score_class_delta": max(deltas, default=0.0) if count_match else None,
        }

    parity = {
        "baseline_detection_counts": [len(rows) for rows in baseline_arrays],
        "direct_compact_gpu": _parity_summary(compact_gpu),
        "direct_compact_cpu": _parity_summary(compact_cpu),
    }
    parity.update({name: _parity_summary(rows) for name, rows in candidate_arrays.items()})
    return {
        "batch_size": batch_size,
        "prepared_shape": list(detector_frames[0].shape[:2]),
        "end2end": end2end,
        "production_input_strategy": "direct_cuda_slots_persistent_conversion",
        "input_metrics": input_metrics,
        "metrics": metrics,
        "parity": parity,
        "pinned_host_available": persistent_pinned is not None,
        "pinned_host_error": pinned_error,
        "input_overlap_probe": overlap_probe,
        "notes": [
            "generic_predict is the generic Ultralytics reference seam; current production uses the prepared end-to-end path.",
            "stack_allocating is the pre-optimization production reference: np.stack, one host-to-device upload, then allocating GPU layout/color/fp conversion.",
            "preallocated_numpy removes the per-call host allocation but still copies both frames into one host B2 staging array.",
            "direct_cuda_slots removes np.stack by copying the two prepared camera arrays directly into persistent CUDA B2 slots.",
            "direct_cuda_slots_persistent_conversion is the qualified production input strategy: no host B2 stack and reusable CUDA RGB/model-input buffers.",
            "pinned_host_persistent_conversion measures a persistent page-locked host B2 staging buffer when the platform supports it.",
            "All compact CPU result paths use the same tiny end-to-end output transfer/filtering as production.",
            "input_overlap_probe is a best-case side-stream test; promote async staging only if it materially beats serial prep+inference without worsening tails.",
        ],
    }


def _benchmark_tracker(
    base: UltralyticsBatchedByteTracker,
    frames: list[np.ndarray],
    counts: tuple[int, ...],
    warmup: int,
    iterations: int,
) -> list[dict[str, object]]:
    height, width = frames[0].shape[:2]
    streams = len(frames)
    results: list[dict[str, object]] = []
    for count in counts:
        records = _distribute_boxes(count, streams, width, height)

        def operation() -> dict[str, float]:
            base.track_frames(
                frames,
                stream_indices=list(range(streams)),
                saved_detections=records,
            )
            return {
                "association_ms": float(base.last_tracking_ms),
                "decode_ms": float(base.last_pose_decode_ms),
            }

        base.reset()
        metrics = _measure(operation, warmup=warmup, iterations=iterations)
        results.append(
            {
                "people": count,
                "detections_by_stream": [len(item) for item in records],
                "metrics": metrics,
                "scaling": _scaling(metrics, count),
            }
        )
    return results


def _benchmark_pose(
    runner: RTMPoseCudaRunner,
    frame: np.ndarray,
    counts: tuple[int, ...],
    warmup: int,
    iterations: int,
) -> list[dict[str, object]]:
    height, width = frame.shape[:2]
    results: list[dict[str, object]] = []
    for count in counts:
        samples = [(frame, box) for box in _grid_boxes(count, width, height)]
        if not samples:
            zero = _summary([0.0] * max(1, iterations))
            results.append(
                {
                    "people": 0,
                    "batch_plan": [],
                    "metrics": {
                        "wall_ms": zero,
                        "preprocess_ms": zero,
                        "inference_ms": zero,
                        "postprocess_ms": zero,
                    },
                }
            )
            continue

        frame_pose = callable(getattr(runner, "infer_frames", None))
        pose_frames: list[np.ndarray] = []
        pose_input: Any | None = None
        if frame_pose:
            batch_size = min(2, count)
            detector_frame = prepare_detector_frame(frame, runner.input_size[0])
            pose_frames = [detector_frame] * batch_size
            host = np.stack(pose_frames, axis=0)
            pose_input = torch.from_numpy(host).to(device="cuda", dtype=torch.uint8)
            pose_input = pose_input.permute(0, 3, 1, 2)[:, [2, 1, 0], :, :]
            backend = getattr(getattr(runner.model, "predictor", None), "model", None)
            dtype = torch.float16 if bool(getattr(backend, "fp16", False)) else torch.float32
            pose_input = pose_input.to(dtype=dtype).mul_(1.0 / 255.0).contiguous()

        def operation() -> dict[str, float]:
            if frame_pose:
                _detections, preprocess_ms, inference_ms, postprocess_ms = runner.infer_frames(
                    pose_frames,
                    model_input=pose_input,
                )
            else:
                _keypoints, preprocess_ms, inference_ms, postprocess_ms = runner.infer_many(samples)
            return {
                "preprocess_ms": preprocess_ms,
                "inference_ms": inference_ms,
                "postprocess_ms": postprocess_ms,
            }

        metrics = _measure(operation, warmup=warmup, iterations=iterations)
        results.append(
            {
                "people": count,
                "batch_plan": _pose_batch_plan(runner, count),
                "metrics": metrics,
                "scaling": _scaling(metrics, count),
            }
        )
    return results


def _benchmark_face_harvest(
    config: AppConfig,
    frame: np.ndarray,
    counts: tuple[int, ...],
    warmup: int,
    iterations: int,
) -> list[dict[str, object]]:
    height, width = frame.shape[:2]
    gate = FaceQualityGate(config.face_quality)
    calibration = PoseFaceCalibration()
    results: list[dict[str, object]] = []
    for count in counts:
        tracks = [
            _pose_track(index + 1, box)
            for index, box in enumerate(_grid_boxes(count, width, height))
        ]

        def operation() -> dict[str, float]:
            align_ms = 0.0
            quality_ms = 0.0
            for track in tracks:
                started = time.perf_counter()
                detection, _rejection = pose_face_detection(
                    frame,
                    track,
                    config.face,
                    calibration,
                )
                align_ms += (time.perf_counter() - started) * 1000.0
                if detection is None:
                    continue
                started = time.perf_counter()
                quality = gate.evaluate(
                    frame=frame,
                    face_bbox=detection.bbox,
                    face_crop=detection.crop,
                    landmarks=detection.landmarks,
                    geometry_already_validated=True,
                )
                quality_ms += (time.perf_counter() - started) * 1000.0
                _ = quality.usable_for_face_id
            return {
                "pose_face_crop_ms": align_ms,
                "quality_ms": quality_ms,
            }

        accepted_candidates = 0
        for track in tracks:
            detection, _rejection = pose_face_detection(frame, track, config.face, calibration)
            if detection is None:
                continue
            quality = gate.evaluate(
                frame=frame,
                face_bbox=detection.bbox,
                face_crop=detection.crop,
                landmarks=detection.landmarks,
                geometry_already_validated=True,
            )
            accepted_candidates += int(quality.usable_for_face_id)
        metrics = _measure(operation, warmup=warmup, iterations=iterations)
        results.append(
            {
                "people": count,
                "synthetic_accepted_candidates": accepted_candidates,
                "metrics": metrics,
                "scaling": _scaling(metrics, count),
            }
        )
    return results


def _benchmark_adaface(
    embedder: AdaFaceEmbedder,
    counts: tuple[int, ...],
    warmup: int,
    iterations: int,
) -> list[dict[str, object]]:
    max_count = max(counts, default=0)
    detections = [_synthetic_face_detection(index) for index in range(max_count)]
    results: list[dict[str, object]] = []
    for count in counts:
        selected = detections[:count]
        if not selected:
            zero = _summary([0.0] * max(1, iterations))
            results.append(
                {
                    "faces": 0,
                    "chunk_plan": [],
                    "metrics": {"wall_ms": zero},
                }
            )
            continue

        def operation() -> None:
            embedder.embed_detections_batch(selected)
            return None

        metrics = _measure(operation, warmup=warmup, iterations=iterations)
        results.append(
            {
                "faces": count,
                "chunk_plan": list(adaface_chunk_plan(count, embedder.max_embedding_batch_size)),
                "runtime": embedder.embedding_runtime,
                "max_embedding_batch_size": embedder.max_embedding_batch_size,
                "metrics": metrics,
                "scaling": _scaling(metrics, count),
            }
        )
    return results


def _benchmark_anti_spoof(
    runner: MiniFasRunner,
    runtime: str,
    counts: tuple[int, ...],
    warmup: int,
    iterations: int,
) -> list[dict[str, object]]:
    y, x = np.indices((80, 80), dtype=np.uint16)
    crop = np.stack(
        [
            ((x * 3 + y * 5) % 256).astype(np.uint8),
            ((x * 7 + y * 2 + 31) % 256).astype(np.uint8),
            ((x * 5 + y * 11 + 79) % 256).astype(np.uint8),
        ],
        axis=2,
    )
    results: list[dict[str, object]] = []
    supported_counts = tuple(
        count
        for count in counts
        if 1 <= count <= runner.max_batch_size
    )
    if not supported_counts:
        supported_counts = tuple(range(1, runner.max_batch_size + 1))
    for count in supported_counts:
        crops = [crop] * count

        def operation() -> None:
            runner.predict_batch(crops)
            return None

        metrics = _measure(operation, warmup=warmup, iterations=iterations)
        results.append(
            {
                "faces": count,
                "runtime": runtime,
                "runtime_name": runner.runtime_name,
                "metrics": metrics,
                "scaling": _scaling(metrics, count),
            }
        )
    return results


def _normalized_vector(rng: np.random.Generator) -> np.ndarray:
    value = rng.standard_normal(512).astype(np.float32)
    norm = float(np.linalg.norm(value))
    return value if norm <= 1e-9 else value / norm


def _benchmark_match(
    config: AppConfig,
    identity_counts: tuple[int, ...],
    templates_per_identity: int,
    warmup: int,
    iterations: int,
) -> list[dict[str, object]]:
    rng = np.random.default_rng(20260819)
    max_identities = max(identity_counts, default=0)
    all_identities = tuple(
        (
            f"synthetic-{identity_index:04d}",
            tuple(_normalized_vector(rng) for _ in range(templates_per_identity)),
        )
        for identity_index in range(max_identities)
    )
    query = _normalized_vector(rng)
    backend = "synthetic-benchmark"
    results: list[dict[str, object]] = []
    for identity_count in identity_counts:
        identities = all_identities[:identity_count]
        template_matrix = np.ascontiguousarray(
            [embedding for _label, templates in identities for embedding in templates],
            dtype=np.float32,
        )
        if not len(template_matrix):
            template_matrix = np.empty((0, 0), dtype=np.float32)
        template_indices = np.repeat(
            np.arange(identity_count, dtype=np.intp),
            templates_per_identity,
        )
        snapshot = EnrollmentSnapshot(
            revision=0,
            embedding_backend=backend,
            identities=identities,
            template_matrix=template_matrix,
            template_identity_indices=template_indices,
        )

        def operation() -> None:
            snapshot.match(query, config.face.match_threshold, backend)
            return None

        results.append(
            {
                "identities": identity_count,
                "templates_per_identity": templates_per_identity,
                "metrics": _measure(operation, warmup=warmup, iterations=iterations),
            }
        )
    return results


def _scenario(args: argparse.Namespace) -> dict[str, object]:
    """Measure a realistic synthetic scene serially and with one-frame overlap.

    The overlap keeps a single GPU owner and one CPU worker. It does not run
    independent CUDA owners or add queues: current tracker work can overlap the
    next detector call, and in the recognition stress path current face prep can
    overlap the next detector while previous AdaFace overlaps current tracking.
    """

    config = load_config(args.config)
    _override_model_paths(config, args)
    pose_counts = parse_counts(args.pose_counts, minimum=0)
    people = max(0, int(args.people))
    face_candidates = max(0, int(args.face_candidates))
    requested_adaface_faces = max(0, int(args.adaface_faces))
    requested_anti_spoof_faces = max(0, int(args.anti_spoof_faces))
    requested_anti_spoof_batch_sizes = parse_counts(
        args.anti_spoof_batch_sizes,
        minimum=1,
    )
    width, height = _parse_frame_size(args.frame_size)
    streams = max(1, int(args.streams))
    if streams != 2:
        raise ValueError("scenario currently models the production two-camera batch")
    if not config.model.topdown_pose_model:
        raise ValueError("scenario requires a top-down pose model")

    black_frames = [np.zeros((height, width, 3), dtype=np.uint8) for _ in range(streams)]
    frame = _synthetic_texture(width, height)
    frames = [frame for _ in range(streams)]
    detector_frames = [prepare_detector_frame(item, config.model.detector_max_side) for item in black_frames]
    records = _distribute_boxes(people, streams, width, height)

    base: UltralyticsBatchedByteTracker | None = None
    pose_runner: Any = None
    embedder: AdaFaceEmbedder | None = None
    anti_spoof_runner: MiniFasRunner | None = None
    try:
        base = UltralyticsBatchedByteTracker(
            model_name=preferred_runtime_artifact(
                config.model.yolo_model,
                config.model.yolo_engine_path,
            ),
            tracker_name=config.model.tracker,
            confidence=config.model.person_confidence,
            task=config.model.yolo_task,
            detector_max_side=config.model.detector_max_side,
            detector_iou=config.model.detector_iou,
            stream_count=streams,
            frame_rate=30,
            frame_rates=[30] * streams,
        )
        pose_runner = _build_pose_runner(config)
        if requested_adaface_faces > 0:
            embedder = AdaFaceEmbedder(
                det_size=config.model.face_det_size,
                providers=config.model.face_providers,
                model_path=config.model.adaface_model_path,
                engine_path=config.model.adaface_engine_path,
                face_config=config.face,
            )
        if requested_anti_spoof_faces > 0:
            production_config = load_production_config(args.config)
            policy = production_config.anti_spoof
            anti_spoof_model = (
                Path(args.anti_spoof_model).expanduser().resolve()
                if args.anti_spoof_model is not None
                else Path(str(policy.model_path)).expanduser().resolve()
            )
            anti_spoof_engine = (
                Path(args.anti_spoof_engine).expanduser().resolve()
                if args.anti_spoof_engine is not None
                else (
                    None
                    if policy.engine_path is None
                    else Path(policy.engine_path).expanduser().resolve()
                )
            )
            anti_spoof_runner = MiniFasRunner(
                anti_spoof_model,
                runtime=str(args.anti_spoof_runtime),
                engine_path=anti_spoof_engine,
            )

        gate = FaceQualityGate(config.face_quality)
        calibration = PoseFaceCalibration()
        fixed_detections = [
            _synthetic_face_detection(index)
            for index in range(requested_adaface_faces)
        ]
        anti_spoof_crop = _synthetic_texture(80, 80)

        detector_input = None

        def detector_once() -> None:
            nonlocal detector_input
            base.predict_prepared_frames(detector_frames)
            # The synthetic saved-detection tracker hook clears the adapter's
            # last input. Keep the real detector tensor for pose, as the live
            # combined detector/tracker call does, including overlap trials.
            if detector_input is None:
                # The scenario has one fixed batch shape and persistent input
                # storage. Capture it before tracker overlap can clear metadata.
                detector_input = getattr(base, "last_prepared_model_input", None)

        def tracker_once() -> None:
            base.track_frames(
                frames,
                stream_indices=list(range(streams)),
                saved_detections=records,
            )

        points: list[dict[str, object]] = []
        for pose_count in pose_counts:
            pose_shared_input_calls = 0
            pose_fallback_input_calls = 0
            pose_samples = [(frame, box) for box in _grid_boxes(pose_count, width, height)]
            frame_pose = callable(getattr(pose_runner, "infer_frames", None))
            pose_stream_count = min(streams, max(1, min(2, pose_count))) if pose_count else 0
            pose_frames = detector_frames[:pose_stream_count]
            active_faces = min(face_candidates, pose_count)
            face_tracks = [
                _pose_track(index + 1, box)
                for index, box in enumerate(_grid_boxes(active_faces, width, height))
            ]
            adaface_faces = min(requested_adaface_faces, active_faces)
            selected_detections = fixed_detections[:adaface_faces]
            anti_spoof_faces = min(requested_anti_spoof_faces, active_faces)

            def pose_once() -> None:
                nonlocal pose_shared_input_calls, pose_fallback_input_calls
                if frame_pose and pose_frames:
                    shared_input = detector_input
                    if shared_input is None:
                        pose_fallback_input_calls += 1
                    else:
                        pose_shared_input_calls += 1
                    pose_runner.infer_frames(
                        pose_frames,
                        model_input=(
                            None
                            if shared_input is None
                            else shared_input[:pose_stream_count]
                        ),
                    )
                elif pose_samples:
                    pose_runner.infer_many(pose_samples)

            def face_once() -> None:
                for track in face_tracks:
                    detection, _rejection = pose_face_detection(
                        frame,
                        track,
                        config.face,
                        calibration,
                    )
                    if detection is None:
                        continue
                    gate.evaluate(
                        frame=frame,
                        face_bbox=detection.bbox,
                        face_crop=detection.crop,
                        landmarks=detection.landmarks,
                        geometry_already_validated=True,
                    )

            def face_harvest_once() -> None:
                for track in face_tracks:
                    geometry, _rejection = pose_face_geometry(
                        track,
                        frame.shape,
                        config.face,
                        calibration,
                    )
                    if geometry is None:
                        continue
                    x1, y1, x2, y2 = geometry.bbox
                    _ = frame[y1:y2, x1:x2].copy()

            def adaface_once() -> None:
                if selected_detections:
                    assert embedder is not None
                    embedder.embed_detections_batch(selected_detections)

            def serial_core() -> dict[str, float]:
                started = time.perf_counter()
                detector_once()
                detector_ms = (time.perf_counter() - started) * 1000.0
                started = time.perf_counter()
                tracker_once()
                tracker_ms = (time.perf_counter() - started) * 1000.0
                started = time.perf_counter()
                pose_once()
                pose_ms = (time.perf_counter() - started) * 1000.0
                return {
                    "detector_ms": detector_ms,
                    "tracker_ms": tracker_ms,
                    "pose_ms": pose_ms,
                }

            base.reset()
            serial_core_metrics = _measure(
                serial_core,
                warmup=args.warmup,
                iterations=args.iterations,
            )

            def serial_core_with_harvest() -> dict[str, float]:
                metrics = serial_core()
                started = time.perf_counter()
                face_harvest_once()
                metrics["face_harvest_ms"] = (time.perf_counter() - started) * 1000.0
                return metrics

            base.reset()
            serial_core_harvest_metrics = _measure(
                serial_core_with_harvest,
                warmup=args.warmup,
                iterations=args.iterations,
            )

            base.reset()
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="synthetic-cpu") as worker:
                detector_once()  # current detections are ready before steady-state timing

                def overlap_core() -> dict[str, float]:
                    started = time.perf_counter()
                    tracker_future = worker.submit(tracker_once)
                    detector_once()  # prepare the next camera pair while current tracking runs
                    tracker_future.result()
                    overlap_ms = (time.perf_counter() - started) * 1000.0
                    started = time.perf_counter()
                    pose_once()
                    pose_ms = (time.perf_counter() - started) * 1000.0
                    return {
                        "tracker_plus_next_detector_ms": overlap_ms,
                        "pose_ms": pose_ms,
                    }

                overlap_core_metrics = _measure(
                    overlap_core,
                    warmup=args.warmup,
                    iterations=args.iterations,
                )

            def measure_background_face(operation: Callable[[], None]) -> dict[str, object]:
                """Keep observation timing independent from one bounded face worker."""

                base.reset()
                timed: list[float] = []
                skipped = 0
                with (
                    ThreadPoolExecutor(max_workers=1, thread_name_prefix="synthetic-track") as tracker_worker,
                    ThreadPoolExecutor(max_workers=1, thread_name_prefix="synthetic-face") as face_worker,
                ):
                    detector_once()
                    face_future = None

                    def cycle(*, record: bool) -> None:
                        nonlocal face_future, skipped
                        started = time.perf_counter()
                        tracker_future = tracker_worker.submit(tracker_once)
                        detector_once()
                        tracker_future.result()
                        pose_once()
                        elapsed_ms = (time.perf_counter() - started) * 1000.0
                        if record:
                            timed.append(elapsed_ms)
                        if not face_tracks:
                            return
                        if face_future is not None and not face_future.done():
                            if record:
                                skipped += 1
                            return
                        if face_future is not None:
                            face_future.result()
                        face_future = face_worker.submit(operation)

                    for _ in range(max(0, int(args.warmup))):
                        cycle(record=False)
                    if face_future is not None:
                        face_future.result()
                    face_future = None
                    for _ in range(max(1, int(args.iterations))):
                        cycle(record=True)
                    if face_future is not None:
                        face_future.result()

                return {
                    "wall_ms": _summary(timed),
                    "face_jobs_submitted": len(timed) - skipped,
                    "face_jobs_skipped_busy": skipped,
                }

            overlap_background_face_metrics = measure_background_face(face_once)
            overlap_background_harvest_metrics = measure_background_face(face_harvest_once)

            anti_spoof_batch_results: list[dict[str, object]] = []
            if anti_spoof_runner is not None and anti_spoof_faces > 0:
                for requested_batch_size in requested_anti_spoof_batch_sizes:
                    batch_size = min(
                        int(requested_batch_size),
                        anti_spoof_faces,
                        anti_spoof_runner.max_batch_size,
                    )
                    if batch_size < 1:
                        continue
                    if any(
                        int(item["batch_size"]) == batch_size
                        for item in anti_spoof_batch_results
                    ):
                        continue
                    selected_pad_crops = [anti_spoof_crop] * batch_size
                    base.reset()
                    with ThreadPoolExecutor(
                        max_workers=1,
                        thread_name_prefix="synthetic-pad-core",
                    ) as worker:
                        detector_once()

                        def overlap_core_with_pad() -> dict[str, float]:
                            started = time.perf_counter()
                            tracker_future = worker.submit(tracker_once)
                            detector_once()
                            tracker_future.result()
                            pose_once()
                            face_harvest_once()
                            core_ms = (time.perf_counter() - started) * 1000.0

                            pad_started = time.perf_counter()
                            anti_spoof_runner.predict_batch(selected_pad_crops)
                            pad_ms = (time.perf_counter() - pad_started) * 1000.0
                            return {
                                "core_with_face_harvest_ms": core_ms,
                                "anti_spoof_ms": pad_ms,
                            }

                        pad_metrics = _measure(
                            overlap_core_with_pad,
                            warmup=args.warmup,
                            iterations=args.iterations,
                        )
                    anti_spoof_batch_results.append(
                        {
                            "batch_size": batch_size,
                            "pending_faces": anti_spoof_faces,
                            "calls_to_drain": math.ceil(anti_spoof_faces / batch_size),
                            "metrics": pad_metrics,
                        }
                    )

            def serial_full() -> dict[str, float]:
                started = time.perf_counter()
                detector_once()
                detector_ms = (time.perf_counter() - started) * 1000.0
                started = time.perf_counter()
                tracker_once()
                tracker_ms = (time.perf_counter() - started) * 1000.0
                started = time.perf_counter()
                pose_once()
                pose_ms = (time.perf_counter() - started) * 1000.0
                started = time.perf_counter()
                face_once()
                face_ms = (time.perf_counter() - started) * 1000.0
                started = time.perf_counter()
                adaface_once()
                adaface_ms = (time.perf_counter() - started) * 1000.0
                return {
                    "detector_ms": detector_ms,
                    "tracker_ms": tracker_ms,
                    "pose_ms": pose_ms,
                    "face_ms": face_ms,
                    "adaface_ms": adaface_ms,
                }

            base.reset()
            serial_full_metrics = _measure(
                serial_full,
                warmup=args.warmup,
                iterations=args.iterations,
            )

            base.reset()
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="synthetic-cpu") as worker:
                detector_once()  # current detections ready
                face_once()  # previous face opportunity ready for delayed AdaFace

                def overlap_full() -> dict[str, float]:
                    started = time.perf_counter()
                    tracker_future = worker.submit(tracker_once)
                    adaface_once()  # previous frame's saved face may lag one frame
                    tracker_future.result()
                    first_overlap_ms = (time.perf_counter() - started) * 1000.0

                    started = time.perf_counter()
                    pose_once()
                    pose_ms = (time.perf_counter() - started) * 1000.0

                    started = time.perf_counter()
                    face_future = worker.submit(face_once)
                    detector_once()  # next frame while current face evidence is prepared
                    face_future.result()
                    second_overlap_ms = (time.perf_counter() - started) * 1000.0
                    return {
                        "tracker_plus_previous_adaface_ms": first_overlap_ms,
                        "pose_ms": pose_ms,
                        "face_plus_next_detector_ms": second_overlap_ms,
                    }

                overlap_full_metrics = _measure(
                    overlap_full,
                    warmup=args.warmup,
                    iterations=args.iterations,
                )

            points.append(
                {
                    "people": people,
                    "pose_people": pose_count,
                    "pose_batch_plan": _pose_batch_plan(pose_runner, pose_count),
                    "face_candidates": active_faces,
                    "adaface_faces": adaface_faces,
                    "serial_core": serial_core_metrics,
                    "serial_core_with_face_harvest": serial_core_harvest_metrics,
                    "overlap_core": overlap_core_metrics,
                    "pose_input_calls": {
                        "shared_detector_tensor": pose_shared_input_calls,
                        "fallback": pose_fallback_input_calls,
                    },
                    "overlap_core_with_background_face_prep": overlap_background_face_metrics,
                    "overlap_core_with_background_face_harvest": overlap_background_harvest_metrics,
                    "overlap_core_with_anti_spoof": anti_spoof_batch_results,
                    "serial_with_recognition_stress": serial_full_metrics,
                    "overlap_with_recognition_stress": overlap_full_metrics,
                }
            )

        return {
            "schema_version": 1,
            "benchmark": "synthetic_full_frame_scenario",
            "config": str(Path(args.config).expanduser().resolve()),
            "scenario": {
                "streams": streams,
                "people": people,
                "pose_counts": list(pose_counts),
                "face_candidates": face_candidates,
                "requested_adaface_faces": requested_adaface_faces,
                "requested_anti_spoof_faces": requested_anti_spoof_faces,
                "requested_anti_spoof_batch_sizes": list(requested_anti_spoof_batch_sizes),
                "frame_size": [width, height],
            },
            "method": {
                "warmup": int(args.warmup),
                "iterations": int(args.iterations),
                "real_video_or_identity_data": False,
                "production_model_owners": True,
                "tracker_input": "injected synthetic detections distributed across both cameras",
                "overlap": "one CPU worker plus one GPU-owner calling thread; one-frame bounded lead/lag only",
            },
            "points": points,
            "resources": {
                "process_max_rss_mib": _process_rss_mib(),
                "cuda": _cuda_memory(),
            },
            "limitations": [
                "This is a compute/throughput benchmark, not an accuracy benchmark.",
                "YOLO runs on synthetic empty frames, so object-dependent NMS/postprocess cost is not represented by the detector result itself; tracker load is injected separately.",
                "The recognition-stress path intentionally prepares every requested face candidate and embeds the requested AdaFace batch every cycle; current production recognition is usually lighter.",
                "The PAD stress path runs one immediate MiniFAS batch after the hard core and face-harvest work, then reports how many scheduler opportunities are needed to drain the requested pending faces; it never waits to fill a batch.",
                "The overlap path is benchmark-only and does not change production scheduling.",
            ],
        }
    finally:
        if anti_spoof_runner is not None:
            anti_spoof_runner.close()
        if pose_runner is not None:
            pose_runner.close()
        if embedder is not None:
            embedder.close()
        if base is not None:
            base.reset()


def _process_rss_mib() -> float | None:
    if resource is None:
        return None
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # Linux reports KiB, macOS bytes. The supported hardware path is Linux.
    divisor = 1024.0 if sys.platform != "darwin" else 1024.0**2
    return round(value / divisor, 3)


def _cuda_memory() -> dict[str, float] | None:
    if not torch.cuda.is_available():
        return None
    return {
        "allocated_mib": round(torch.cuda.memory_allocated() / 2**20, 3),
        "reserved_mib": round(torch.cuda.memory_reserved() / 2**20, 3),
        "max_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 3),
        "max_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 3),
    }


def _benchmark(args: argparse.Namespace) -> dict[str, object]:
    config = load_config(args.config)
    _override_model_paths(config, args)
    stages = _parse_stages(args.stages)
    counts = parse_counts(args.counts, minimum=0)
    identity_counts = parse_counts(args.identity_counts, minimum=1)
    detector_batches = parse_counts(args.detector_batches, minimum=1)
    width, height = _parse_frame_size(args.frame_size)
    streams = max(1, int(args.streams))
    detector_frame_count = max(streams, max(detector_batches, default=streams))
    black_frames = [
        np.zeros((height, width, 3), dtype=np.uint8)
        for _ in range(detector_frame_count)
    ]
    textured_frame = _synthetic_texture(width, height)
    textured_frames = [textured_frame for _ in range(streams)]

    base: UltralyticsBatchedByteTracker | None = None
    pose_runner: Any = None
    embedder: AdaFaceEmbedder | None = None
    anti_spoof_runners: list[MiniFasRunner] = []
    output: dict[str, object] = {}
    initialization_ms: dict[str, float] = {}

    try:
        if "detector" in stages or "tracker" in stages:
            started = time.perf_counter()
            base = UltralyticsBatchedByteTracker(
                model_name=preferred_runtime_artifact(
                config.model.yolo_model,
                config.model.yolo_engine_path,
            ),
                tracker_name=config.model.tracker,
                confidence=config.model.person_confidence,
                task=config.model.yolo_task,
                detector_max_side=config.model.detector_max_side,
                detector_iou=config.model.detector_iou,
                stream_count=streams,
                frame_rate=30,
                frame_rates=[30] * streams,
            )
            initialization_ms["detector_tracker"] = (time.perf_counter() - started) * 1000.0
        if "pose" in stages:
            if not config.model.topdown_pose_model:
                raise ValueError("pose stage requested but config has no top-down pose model")
            started = time.perf_counter()
            pose_runner = _build_pose_runner(config)
            initialization_ms["pose_backend"] = (time.perf_counter() - started) * 1000.0
        if "adaface" in stages:
            started = time.perf_counter()
            embedder = AdaFaceEmbedder(
                det_size=config.model.face_det_size,
                providers=config.model.face_providers,
                model_path=config.model.adaface_model_path,
                engine_path=config.model.adaface_engine_path,
                face_config=config.face,
            )
            initialization_ms["adaface_owner"] = (time.perf_counter() - started) * 1000.0
        if "anti_spoof" in stages:
            production_config = load_production_config(args.config)
            policy = production_config.anti_spoof
            model_path = (
                Path(args.anti_spoof_model).expanduser().resolve()
                if args.anti_spoof_model is not None
                else Path(str(policy.model_path)).expanduser().resolve()
            )
            engine_path = (
                Path(args.anti_spoof_engine).expanduser().resolve()
                if args.anti_spoof_engine is not None
                else (
                    None
                    if policy.engine_path is None
                    else Path(policy.engine_path).expanduser().resolve()
                )
            )
            anti_spoof_points: list[dict[str, object]] = []
            for runtime in tuple(
                token.strip().lower()
                for token in str(args.anti_spoof_runtimes).split(",")
                if token.strip()
            ):
                if runtime not in {"cpu", "tensorrt"}:
                    raise ValueError("--anti-spoof-runtimes supports cpu,tensorrt only")
                started = time.perf_counter()
                try:
                    runner = MiniFasRunner(
                        model_path,
                        runtime=runtime,
                        engine_path=engine_path,
                    )
                except Exception as exc:
                    anti_spoof_points.append(
                        {
                            "faces": None,
                            "runtime": runtime,
                            "supported": False,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    continue
                anti_spoof_runners.append(runner)
                initialization_ms[f"anti_spoof_{runtime}"] = (
                    time.perf_counter() - started
                ) * 1000.0
                anti_spoof_points.extend(
                    _benchmark_anti_spoof(
                        runner,
                        runtime,
                        counts,
                        args.warmup,
                        args.iterations,
                    )
                )
            output["anti_spoof"] = anti_spoof_points

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        if "recording_ipc" in stages:
            output["recording_ipc"] = _benchmark_recording_ipc(args.warmup, args.iterations)
        if "recording_encode" in stages:
            output["recording_encode"] = _benchmark_recording_encode(args.warmup, args.iterations, getattr(args, "recording_videos", None))
        if "body_appearance" in stages:
            output["body_appearance"] = _benchmark_body_appearance(args.config, args.warmup, args.iterations)
        if args.gpu_launch_probe:
            output["gpu_launch"] = {}
            if base is not None:
                prepared = [prepare_detector_frame(frame, config.model.detector_max_side) for frame in textured_frames]
                base.predict_prepared_frames(prepared)
                output["gpu_launch"]["detector"] = _benchmark_gpu_launch(
                    base.model.predictor.model, (streams, 3, *prepared[0].shape[:2]), args.warmup, args.iterations, base._cuda_graphs,
                )
                output["gpu_launch"]["detector_switching"] = _check_graph_batch_switching(base.model.predictor.model, base._cuda_graphs)
            if pose_runner is not None and getattr(pose_runner, "model", None) is not None:
                output["gpu_launch"]["pose_switching"] = _check_graph_batch_switching(pose_runner.model.predictor.model, pose_runner._cuda_graphs)
                for batch in (1, 2):
                    output["gpu_launch"][f"pose_b{batch}"] = _benchmark_gpu_launch(
                        pose_runner.model.predictor.model,
                        (batch, 3, pose_runner.input_size[1], pose_runner.input_size[0]), args.warmup, args.iterations, pose_runner._cuda_graphs,
                    )
        if "camera_prepare" in stages:
            output["camera_prepare"] = _benchmark_camera_prepare(
                textured_frames, config.model.detector_max_side, args.warmup, args.iterations,
            )
        if "detector" in stages:
            assert base is not None
            output["detector"] = _benchmark_detector(
                base,
                black_frames,
                detector_batches,
                args.warmup,
                args.iterations,
            )
            if bool(args.detector_runtime_paths):
                runtime_batch = min(streams, max(detector_batches, default=streams))
                output["detector_runtime_paths"] = _benchmark_detector_runtime_paths(
                    base,
                    black_frames,
                    batch_size=runtime_batch,
                    warmup=args.warmup,
                    iterations=args.iterations,
                )
        if "tracker" in stages:
            assert base is not None
            output["tracker"] = _benchmark_tracker(
                base,
                textured_frames,
                counts,
                args.warmup,
                args.iterations,
            )
        if "pose" in stages:
            assert pose_runner is not None
            output["pose"] = _benchmark_pose(
                pose_runner,
                textured_frame,
                counts,
                args.warmup,
                args.iterations,
            )
        if "face" in stages:
            output["face"] = _benchmark_face_harvest(
                config,
                textured_frame,
                counts,
                args.warmup,
                args.iterations,
            )
        if "adaface" in stages:
            assert embedder is not None
            output["adaface"] = _benchmark_adaface(
                embedder,
                counts,
                args.warmup,
                args.iterations,
            )
        # Anti-spoof is measured during runner initialization above so CPU and
        # TensorRT can be compared in one exclusive model-owner benchmark.
        if "match" in stages:
            output["match"] = _benchmark_match(
                config,
                identity_counts,
                max(1, int(args.templates_per_identity)),
                args.warmup,
                args.iterations,
            )

        return {
            "schema_version": 1,
            "benchmark": "synthetic_production_compute_curves",
            "config": str(Path(args.config).expanduser().resolve()),
            "models": {
                "yolo": config.model.yolo_model,
                "tracker": config.model.tracker,
                "rtmpose": config.model.topdown_pose_model,
                "adaface_model": config.model.adaface_model_path,
                "adaface_engine": config.model.adaface_engine_path,
                "anti_spoof_model": (
                    None
                    if "anti_spoof" not in stages
                    else str(load_production_config(args.config).anti_spoof.model_path)
                ),
            },
            "inputs": {
                "real_video_or_identity_data": False,
                "frame_size": [width, height],
                "streams": streams,
                "counts": list(counts),
                "identity_counts": list(identity_counts),
                "detector_batches": list(detector_batches),
                "detector_frame": "all-zero BGR, prepared with production letterbox seam before engine timing",
                "other_frames": "deterministic high-detail synthetic BGR texture",
                "synthetic_boxes": True,
                "synthetic_pose_keypoints": True,
                "synthetic_aligned_faces": True,
            },
            "method": {
                "warmup": int(args.warmup),
                "iterations": int(args.iterations),
                "stages": list(stages),
                "production_implementations": True,
                "stage_isolation": True,
                "percentiles": [50, 95, 99],
            },
            "initialization_ms": initialization_ms,
            "stages": output,
            "resources": {
                "process_max_rss_mib": _process_rss_mib(),
                "cuda": _cuda_memory(),
            },
            "limitations": [
                "These curves measure compute/runtime behavior, not detection, pose, face-quality, or identity accuracy.",
                "YOLO uses the exact production pre-letterboxed detector-input seam. Its model kernel cost is representative, but object-dependent postprocessing/NMS cost can still differ on real content.",
                "Synthetic boxes isolate tracker association scaling without requiring detector semantics.",
                "Pose, MiniFAS PAD, and AdaFace use the real production runners; synthetic pixel content is used only because semantic correctness is irrelevant to timing.",
                "The planner adds isolated stage percentiles as a conservative first-order serial model; final production changes still require one integrated replay/live qualification.",
            ],
        }
    finally:
        if pose_runner is not None:
            pose_runner.close()
        if embedder is not None:
            embedder.close()
        for anti_spoof_runner in anti_spoof_runners:
            anti_spoof_runner.close()
        if base is not None:
            base.reset()


def _metric_value(point: dict[str, object], metric_name: str, summary_name: str) -> float:
    metrics = point.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("benchmark point has no metrics")
    summary = metrics.get(metric_name)
    if not isinstance(summary, dict):
        raise ValueError(f"benchmark point has no metric {metric_name!r}")
    value = summary.get(summary_name)
    if not isinstance(value, (int, float)):
        raise ValueError(f"benchmark metric {metric_name}.{summary_name} is unavailable")
    return float(value)


def _find_point(points: object, key: str, value: int) -> dict[str, object]:
    if not isinstance(points, list):
        raise ValueError("benchmark stage is unavailable")
    for point in points:
        if isinstance(point, dict) and int(point.get(key, -1)) == int(value):
            return point
    available = [
        int(point[key])
        for point in points
        if isinstance(point, dict) and isinstance(point.get(key), (int, float))
    ]
    raise ValueError(f"no measured {key}={value}; available values: {available}")


def compose_cost(
    report: dict[str, object],
    *,
    detector_batch: int,
    people: int,
    pose_people: int,
    face_candidates: int,
    adaface_faces: int,
    identities: int,
    include_detector: bool,
    percentile: str,
) -> dict[str, float]:
    stages = report.get("stages")
    if not isinstance(stages, dict):
        raise ValueError("report does not contain stage curves")
    pieces: dict[str, float] = {}
    if include_detector:
        pieces["detector"] = _metric_value(
            _find_point(stages.get("detector"), "batch_size", detector_batch),
            "wall_ms",
            percentile,
        )
    pieces["tracker"] = _metric_value(
        _find_point(stages.get("tracker"), "people", people),
        "wall_ms",
        percentile,
    )
    pieces["pose"] = _metric_value(
        _find_point(stages.get("pose"), "people", pose_people),
        "wall_ms",
        percentile,
    )
    pieces["face_harvest"] = _metric_value(
        _find_point(stages.get("face"), "people", face_candidates),
        "wall_ms",
        percentile,
    )
    if adaface_faces > 0:
        pieces["adaface"] = _metric_value(
            _find_point(stages.get("adaface"), "faces", adaface_faces),
            "wall_ms",
            percentile,
        )
        match_per_face = _metric_value(
            _find_point(stages.get("match"), "identities", identities),
            "wall_ms",
            percentile,
        )
        pieces["identity_match"] = match_per_face * adaface_faces
    else:
        pieces["adaface"] = 0.0
        pieces["identity_match"] = 0.0
    pieces["estimated_total"] = sum(pieces.values())
    return pieces


def _plan(args: argparse.Namespace) -> dict[str, object]:
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    percentile = args.percentile
    max_faces = max(0, int(args.max_adaface_faces))
    stages = report.get("stages")
    if not isinstance(stages, dict):
        raise ValueError("report does not contain stage curves")
    adaface_points = stages.get("adaface")
    if not isinstance(adaface_points, list):
        raise ValueError("report does not contain AdaFace curves")
    measured_face_counts = sorted(
        {
            int(point["faces"])
            for point in adaface_points
            if isinstance(point, dict)
            and isinstance(point.get("faces"), (int, float))
            and 0 <= int(point["faces"]) <= max_faces
        }
    )
    if 0 not in measured_face_counts:
        measured_face_counts.insert(0, 0)
    candidates: list[dict[str, object]] = []
    for face_count in measured_face_counts:
        pieces = compose_cost(
            report,
            detector_batch=args.detector_batch,
            people=args.people,
            pose_people=args.pose_people,
            face_candidates=args.face_candidates,
            adaface_faces=face_count,
            identities=args.identities,
            include_detector=args.include_detector,
            percentile=percentile,
        )
        total = pieces["estimated_total"]
        candidates.append(
            {
                "adaface_faces": face_count,
                "estimated_ms": round(total, 3),
                "headroom_ms": round(float(args.budget_ms) - total, 3),
                "fits_budget": total <= float(args.budget_ms),
                "pieces_ms": {name: round(value, 3) for name, value in pieces.items() if name != "estimated_total"},
            }
        )
    best = next(
        (
            candidate
            for candidate in reversed(candidates)
            if bool(candidate["fits_budget"])
        ),
        None,
    )
    return {
        "budget_ms": float(args.budget_ms),
        "percentile": percentile,
        "scenario": {
            "detector_batch": int(args.detector_batch),
            "include_detector": bool(args.include_detector),
            "people": int(args.people),
            "pose_people": int(args.pose_people),
            "face_candidates": int(args.face_candidates),
            "identities": int(args.identities),
        },
        "candidates": candidates,
        "largest_measured_adaface_count_within_budget": (
            None if best is None else int(best["adaface_faces"])
        ),
        "warning": (
            "Isolated percentile sums are a design estimate, not a replacement for final integrated replay/live validation."
        ),
    }


def _benchmark_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "benchmark",
        help="Measure synthetic cost curves using the real production implementations.",
    )
    default_config = Path("config.json")
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--cpu-max-khz", type=int, default=1_497_600)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/validation/pipeline_capacity/curves.json"),
    )
    parser.add_argument("--stages", default=",".join(DEFAULT_STAGES))
    parser.add_argument("--counts", default=",".join(str(value) for value in DEFAULT_COUNTS))
    parser.add_argument(
        "--identity-counts",
        default=",".join(str(value) for value in DEFAULT_IDENTITY_COUNTS),
    )
    parser.add_argument("--detector-batches", default="1,2,3,4,6,8")
    parser.add_argument("--gpu-launch-probe", action="store_true", help="Compare synchronous/async/CUDA-graph GPU launches with exact output parity on separate fixed-shape contexts.")
    parser.add_argument("--recording-videos", type=Path, nargs=2, help="Optional paired 1080p videos for recording_encode; decoding stays outside encoder timing.")
    parser.add_argument(
        "--detector-runtime-paths",
        action="store_true",
        help="Also compare generic/direct detector plumbing, input staging/allocation strategies, compact result paths, and a best-case input-overlap probe.",
    )
    parser.add_argument("--streams", type=int, default=2)
    parser.add_argument("--frame-size", default="1920x1080")
    parser.add_argument("--templates-per-identity", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="Also print the full JSON report; the default console output is a compact curve summary.",
    )
    parser.add_argument(
        "--manage-engine",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stop and restore smartcampus-engine.service automatically on Jetson.",
    )
    parser.add_argument(
        "--performance-profile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Hold the qualified Jetson benchmark clock profile while measuring.",
    )
    parser.add_argument(
        "--gpu-profile",
        choices=(
            "balanced", "boosted", "adaptive", "adaptive-wmark",
            "adaptive-ondemand", "turbo", "maxn-gpu",
        ),
        default="turbo",
        help=(
            "Jetson GPU profile used while the synthetic benchmark owns the performance lease. "
            "maxn-gpu requires MAXN_SUPER to have been selected explicitly."
        ),
    )
    parser.add_argument("--yolo-model", type=Path)
    parser.add_argument("--tracker-config", type=Path)
    parser.add_argument("--pose-model", type=Path)
    parser.add_argument("--adaface-model", type=Path)
    parser.add_argument("--adaface-engine", type=Path)
    parser.add_argument("--anti-spoof-model", type=Path)
    parser.add_argument("--anti-spoof-engine", type=Path)
    parser.add_argument(
        "--anti-spoof-runtimes",
        default="cpu,tensorrt",
        help="Comma-separated MiniFAS runtimes to compare when --stages includes anti_spoof.",
    )
    parser.set_defaults(command="benchmark")


def _scenario_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "scenario",
        help="Benchmark one synthetic full-frame scene serially and with minimal CPU/GPU overlap.",
    )
    default_config = Path("config.json")
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--cpu-max-khz", type=int, default=1_497_600)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/validation/pipeline_capacity/scenario.json"),
    )
    parser.add_argument(
        "--preset",
        choices=("standard", "hard-limit"),
        default="standard",
        help=(
            "Scenario defaults. hard-limit models the rare pathological doorway load: "
            "30 tracked people, 12 pose jobs, and 6 face/AdaFace jobs."
        ),
    )
    parser.add_argument("--people", type=int)
    parser.add_argument("--pose-counts")
    parser.add_argument("--face-candidates", type=int)
    parser.add_argument("--adaface-faces", type=int)
    parser.add_argument(
        "--anti-spoof-faces",
        type=int,
        default=0,
        help=(
            "Pending PAD candidates to model after the hard core. Zero preserves the "
            "historical scenario; use six with hard-limit to stress the PAD drain."
        ),
    )
    parser.add_argument(
        "--anti-spoof-batch-sizes",
        default="1,2,3,4",
        help="Immediate no-wait PAD batch caps to compare when --anti-spoof-faces is nonzero.",
    )
    parser.add_argument(
        "--anti-spoof-runtime",
        choices=("cpu", "tensorrt"),
        default="tensorrt",
    )
    parser.add_argument("--streams", type=int, default=2)
    parser.add_argument("--frame-size", default="1920x1080")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="Also print the full JSON report.",
    )
    parser.add_argument(
        "--manage-engine",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stop and restore smartcampus-engine.service automatically on Jetson.",
    )
    parser.add_argument(
        "--performance-profile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Hold the qualified Jetson benchmark clock profile while measuring.",
    )
    parser.add_argument(
        "--gpu-profile",
        choices=(
            "balanced", "boosted", "adaptive", "adaptive-wmark", "adaptive-ondemand", "turbo",
            "maxn-gpu",
        ),
        default="turbo",
        help=(
            "Jetson GPU profile used while the synthetic scenario owns the performance lease. "
            "maxn-gpu requires MAXN_SUPER to have been selected explicitly."
        ),
    )
    parser.add_argument("--yolo-model", type=Path)
    parser.add_argument("--tracker-config", type=Path)
    parser.add_argument("--pose-model", type=Path)
    parser.add_argument("--adaface-model", type=Path)
    parser.add_argument("--adaface-engine", type=Path)
    parser.add_argument("--anti-spoof-model", type=Path)
    parser.add_argument("--anti-spoof-engine", type=Path)
    parser.set_defaults(command="scenario")


def _plan_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "plan",
        help="Compose measured stage curves against a per-tick compute budget.",
    )
    parser.add_argument("report", type=Path)
    parser.add_argument("--budget-ms", type=float, default=33.333)
    parser.add_argument("--percentile", choices=("p50_ms", "p95_ms", "p99_ms"), default="p95_ms")
    parser.add_argument("--detector-batch", type=int, default=2)
    parser.add_argument(
        "--include-detector",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include a detector call in this tick. Use --no-include-detector for a detector-skip tick.",
    )
    parser.add_argument("--people", type=int, default=4)
    parser.add_argument("--pose-people", type=int, default=4)
    parser.add_argument("--face-candidates", type=int, default=4)
    parser.add_argument("--identities", type=int, default=8)
    parser.add_argument("--max-adaface-faces", type=int, default=8)
    parser.set_defaults(command="plan")


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark and compose SmartCampus production compute using synthetic inputs."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    _benchmark_parser(subparsers)
    _scenario_parser(subparsers)
    _plan_parser(subparsers)
    args = parser.parse_args()
    if args.command == "scenario":
        presets = {
            "standard": {
                "people": 20,
                "pose_counts": "4,6,8,10",
                "face_candidates": 4,
                "adaface_faces": 2,
            },
            "hard-limit": {
                "people": 30,
                "pose_counts": "12",
                "face_candidates": 6,
                "adaface_faces": 6,
            },
        }
        selected = presets[str(args.preset)]
        for name, value in selected.items():
            if getattr(args, name) is None:
                setattr(args, name, value)
    return args


def _print_benchmark_summary(result: dict[str, object]) -> None:
    stages = result.get("stages")
    if not isinstance(stages, dict):
        return
    definitions = (
        ("camera_prepare", "workers", "workers"),
        ("recording_ipc", "streams", "streams"),
        ("detector", "batch_size", "B"),
        ("tracker", "people", "people"),
        ("pose", "people", "people"),
        ("face", "people", "candidates"),
        ("adaface", "faces", "faces"),
        ("anti_spoof", "faces", "faces"),
        ("match", "identities", "identities"),
    )
    print("\nSynthetic production compute curves (wall time)")
    for stage_name, count_key, count_label in definitions:
        points = stages.get(stage_name)
        if not isinstance(points, list):
            continue
        print(f"\n{stage_name}:")
        for point in points:
            if not isinstance(point, dict):
                continue
            count = point.get(count_key)
            runtime = point.get("runtime")
            runtime_prefix = "" if runtime is None else f"{runtime} "
            if point.get("supported") is False:
                print(
                    f"  {runtime_prefix}{count_label}={count}: "
                    f"unsupported ({point.get('error')})"
                )
                continue
            metrics = point.get("metrics")
            wall = metrics.get("wall_ms") if isinstance(metrics, dict) else None
            if not isinstance(wall, dict):
                continue
            p50 = wall.get("p50_ms")
            p95 = wall.get("p95_ms")
            p99 = wall.get("p99_ms")
            if not all(isinstance(value, (int, float)) for value in (p50, p95, p99)):
                continue
            print(
                f"  {runtime_prefix}{count_label}={count}: "
                f"p50={float(p50):.3f} ms  "
                f"p95={float(p95):.3f} ms  "
                f"p99={float(p99):.3f} ms"
            )


def _print_scenario_summary(result: dict[str, object]) -> None:
    points = result.get("points")
    if not isinstance(points, list):
        return
    print("\nSynthetic full-frame scenario")
    for point in points:
        if not isinstance(point, dict):
            continue
        pose_people = point.get("pose_people")
        plan = point.get("pose_batch_plan")
        print(f"\npose_people={pose_people} plan={plan}")
        for name in (
            "serial_core",
            "overlap_core",
            "overlap_core_with_background_face_prep",
            "overlap_core_with_background_face_harvest",
            "serial_with_recognition_stress",
            "overlap_with_recognition_stress",
        ):
            metrics = point.get(name)
            wall = metrics.get("wall_ms") if isinstance(metrics, dict) else None
            if not isinstance(wall, dict):
                continue
            p50 = wall.get("p50_ms")
            p95 = wall.get("p95_ms")
            p99 = wall.get("p99_ms")
            mean = wall.get("mean_ms")
            if not all(isinstance(value, (int, float)) for value in (p50, p95, p99, mean)):
                continue
            capacity = 1000.0 / float(mean) if float(mean) > 0.0 else 0.0
            suffix = ""
            if name in {
                "overlap_core_with_background_face_prep",
                "overlap_core_with_background_face_harvest",
            }:
                suffix = (
                    f"  face_jobs_skipped={int(metrics.get('face_jobs_skipped_busy', 0))}"
                )
            print(
                f"  {name}: p50={float(p50):.3f} ms  "
                f"p95={float(p95):.3f} ms  p99={float(p99):.3f} ms  "
                f"mean_capacity={capacity:.2f} pairs/s{suffix}"
            )
        pad_points = point.get("overlap_core_with_anti_spoof")
        if isinstance(pad_points, list) and pad_points:
            print("  PAD no-wait drain:")
            for pad_point in pad_points:
                if not isinstance(pad_point, dict):
                    continue
                metrics = pad_point.get("metrics")
                wall = metrics.get("wall_ms") if isinstance(metrics, dict) else None
                pad = metrics.get("anti_spoof_ms") if isinstance(metrics, dict) else None
                if not isinstance(wall, dict) or not isinstance(pad, dict):
                    continue
                print(
                    f"    B{int(pad_point['batch_size'])}: "
                    f"cycle_p95={float(wall['p95_ms']):.3f} ms  "
                    f"pad_p95={float(pad['p95_ms']):.3f} ms  "
                    f"drain_calls={int(pad_point['calls_to_drain'])}"
                )


def _run_benchmark_command(args: argparse.Namespace) -> int:
    lease = JetsonPerformanceLease(
        enabled=bool(args.performance_profile),
        initial_gpu_profile=str(args.gpu_profile),
        cpu_max_khz=args.cpu_max_khz,
    )
    acquired = False
    guard = _EngineGuard(manage_engine=bool(args.manage_engine)) if is_jetson() else nullcontext()
    try:
        with guard:
            if is_jetson() and args.performance_profile:
                acquired = lease.acquire()
                if not acquired:
                    raise RuntimeError("unable to acquire Jetson performance profile")
            result = _scenario(args) if args.command == "scenario" else _benchmark(args)
            result["performance_profile"] = {
                "requested": bool(args.performance_profile),
                "acquired": acquired,
                "boosted": bool(lease.boosted),
                "gpu_profile": str(args.gpu_profile),
                "cpu_max_khz": args.cpu_max_khz,
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
            if args.command == "scenario":
                _print_scenario_summary(result)
            else:
                _print_benchmark_summary(result)
            if args.print_json:
                print("\nFull JSON:")
                print(json.dumps(result, indent=2))
            print(f"\nSaved {args.output}")
            return 0
    finally:
        if acquired:
            lease.release()


def _run_plan_command(args: argparse.Namespace) -> int:
    result = _plan(args)
    print(json.dumps(result, indent=2))
    return 0


def main() -> int:
    args = _arguments()
    if args.command in {"benchmark", "scenario"}:
        return _run_benchmark_command(args)
    if args.command == "plan":
        return _run_plan_command(args)
    raise RuntimeError(f"unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
