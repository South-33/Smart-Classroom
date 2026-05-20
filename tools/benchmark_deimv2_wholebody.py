from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
import tarfile
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import cv2


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_PATH = ROOT_DIR / "output" / "deimv2_wholebody_benchmark.json"
DEFAULT_MODEL_DIR = ROOT_DIR / "models" / "deimv2_wholebody34"
DEFAULT_DEMO_PATH = DEFAULT_MODEL_DIR / "demo_deimv2_onnx_wholebody34_with_edges.py"
DEMO_URL = (
    "https://raw.githubusercontent.com/PINTO0309/PINTO_model_zoo/main/"
    "472_DEIMv2-Wholebody34/demo/demo_deimv2_onnx_wholebody34_with_edges.py"
)
RESOURCES_URL = "https://s3.ap-northeast-2.wasabisys.com/pinto-model-zoo/472_DEIMv2-Wholebody34/resources.tar.gz"

DEFAULT_VIDEOS = (
    ROOT_DIR / "Liveness test" / "phone_indoor_fullbody_walk.MOV",
    ROOT_DIR / "Liveness test" / "phone_backlit_close_walk.MOV",
)

CLASS_NAMES = {
    0: "body",
    1: "adult",
    2: "child",
    3: "male",
    4: "female",
    5: "body_with_wheelchair",
    6: "body_with_crutches",
    7: "head",
    8: "front",
    9: "right_front",
    10: "right_side",
    11: "right_back",
    12: "back",
    13: "left_back",
    14: "left_side",
    15: "left_front",
    16: "face",
    17: "eye",
    18: "nose",
    19: "mouth",
    20: "ear",
    21: "collarbone",
    22: "shoulder",
    23: "solar_plexus",
    24: "elbow",
    25: "wrist",
    26: "hand",
    27: "hand_left",
    28: "hand_right",
    29: "abdomen",
    30: "hip_joint",
    31: "knee",
    32: "ankle",
    33: "foot",
}

HEAD_POSE_NAMES = {
    -1: "unknown",
    0: "front",
    1: "right_front",
    2: "right_side",
    3: "right_back",
    4: "back",
    5: "left_back",
    6: "left_side",
    7: "left_front",
}


def _default_videos() -> list[Path]:
    videos = [path for path in DEFAULT_VIDEOS if path.exists()]
    if videos:
        return videos
    fallbacks = sorted(
        (
            path
            for path in (ROOT_DIR / "Liveness test").glob("*")
            if path.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}
        ),
        key=lambda path: path.stat().st_size,
        reverse=True,
    )
    if fallbacks:
        return fallbacks
    raise FileNotFoundError("No local benchmark videos were found.")


def _percentile(samples: list[float], percentile: float) -> float | None:
    if not samples:
        return None
    if len(samples) == 1:
        return samples[0]
    ordered = sorted(samples)
    index = max(0, min(len(ordered) - 1, round((percentile / 100.0) * (len(ordered) - 1))))
    return ordered[index]


def _format_float(value: float | None, decimals: int = 2) -> str:
    if value is None:
        return "--"
    return f"{value:.{decimals}f}"


def _download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as response, path.open("wb") as handle:
        block_size = 1024 * 1024
        while True:
            chunk = response.read(block_size)
            if not chunk:
                break
            handle.write(chunk)


def ensure_demo(demo_path: Path) -> Path:
    if not demo_path.exists():
        print(f"Downloading PINTO demo inference code to {demo_path}...")
        _download(DEMO_URL, demo_path)
    patch_demo_compatibility(demo_path)
    return demo_path


def patch_demo_compatibility(demo_path: Path) -> None:
    text = demo_path.read_text(encoding="utf-8")
    patched = text.replace("score=float(score),", "score=float(score[0]),")
    if patched != text:
        demo_path.write_text(patched, encoding="utf-8")


def download_resources(model_dir: Path) -> None:
    archive_path = model_dir / "resources.tar.gz"
    if not archive_path.exists():
        print(f"Downloading DEIMv2-Wholebody34 resources to {archive_path}...")
        _download(RESOURCES_URL, archive_path)
    print(f"Extracting {archive_path}...")
    with tarfile.open(archive_path, "r:gz") as archive:
        archive.extractall(model_dir)


def discover_models(model_dir: Path) -> list[Path]:
    patterns = (
        "*wholebody34*340query*n_batch*640x640.onnx",
        "*wholebody34*680query*n_batch*640x640.onnx",
        "*wholebody34*1750query*n_batch*640x640.onnx",
        "*wholebody34*.onnx",
    )
    ordered: list[Path] = []
    for pattern in patterns:
        for path in sorted(model_dir.rglob(pattern)):
            if path.name.startswith(("preprocess_", "postprocess_", "bboxes_processor")):
                continue
            if path not in ordered:
                ordered.append(path)
    return ordered


def load_deimv2_class(demo_path: Path) -> type:
    spec = importlib.util.spec_from_file_location("pinto_deimv2_wholebody_demo", demo_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import demo module: {demo_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.DEIMv2


def providers_for(name: str) -> list[Any]:
    if name == "cpu":
        return ["CPUExecutionProvider"]
    if name == "cuda":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if name == "tensorrt":
        return [
            (
                "TensorrtExecutionProvider",
                {
                    "trt_engine_cache_enable": True,
                    "trt_fp16_enable": True,
                    "trt_op_types_to_exclude": "NonMaxSuppression,NonZero,RoiAlign",
                },
            ),
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]
    raise ValueError(f"Unsupported provider: {name}")


def _synchronize_cuda() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _box_counts(boxes: list[Any]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for box in boxes:
        counts[CLASS_NAMES.get(int(box.classid), str(box.classid))] += 1
    return counts


def _head_pose_counts(boxes: list[Any]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for box in boxes:
        if int(box.classid) == 7:
            counts[HEAD_POSE_NAMES.get(int(box.head_pose), str(box.head_pose))] += 1
    return counts


def _draw_overlay(frame, boxes: list[Any], label: str) -> Any:
    output = frame.copy()
    for box in boxes:
        classid = int(box.classid)
        if classid not in {0, 7, 16, 21, 22, 24, 25, 30, 31, 32, 33}:
            continue
        color = (0, 200, 255) if classid == 0 else (0, 255, 0) if classid == 7 else (255, 0, 255)
        cv2.rectangle(output, (box.x1, box.y1), (box.x2, box.y2), color, 2)
        text = CLASS_NAMES.get(classid, str(classid))
        if classid == 7:
            text = f"head:{HEAD_POSE_NAMES.get(int(box.head_pose), 'unknown')}"
        cv2.putText(output, text, (box.x1, max(20, box.y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    cv2.putText(output, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(output, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 1, cv2.LINE_AA)
    return output


def run_case(
    *,
    deimv2_class: type,
    model_path: Path,
    video_path: Path,
    provider: str,
    object_threshold: float,
    attribute_threshold: float,
    keypoint_threshold: float,
    warmup_frames: int,
    max_frames: int | None,
    sample_dir: Path | None,
) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    model = deimv2_class(
        runtime="onnx",
        model_path=str(model_path),
        obj_class_score_th=object_threshold,
        attr_class_score_th=attribute_threshold,
        keypoint_th=keypoint_threshold,
        providers=providers_for(provider),
    )

    frame_times_ms: list[float] = []
    class_totals: Counter[str] = Counter()
    head_pose_totals: Counter[str] = Counter()
    body_frames = 0
    head_frames = 0
    face_frames = 0
    timed_frames = 0
    seen_frames = 0
    sample_written = False

    try:
        while capture.isOpened():
            ok, frame = capture.read()
            if not ok:
                break
            seen_frames += 1

            _synchronize_cuda()
            started = time.perf_counter()
            boxes = model(
                image=frame,
                disable_generation_identification_mode=False,
                disable_gender_identification_mode=False,
                disable_left_and_right_hand_identification_mode=False,
                disable_headpose_identification_mode=False,
            )
            _synchronize_cuda()
            elapsed_ms = (time.perf_counter() - started) * 1000.0

            if seen_frames <= warmup_frames:
                continue

            timed_frames += 1
            frame_times_ms.append(elapsed_ms)
            frame_counts = _box_counts(boxes)
            class_totals.update(frame_counts)
            head_pose_totals.update(_head_pose_counts(boxes))
            if frame_counts["body"] > 0:
                body_frames += 1
            if frame_counts["head"] > 0:
                head_frames += 1
            if frame_counts["face"] > 0:
                face_frames += 1

            if sample_dir is not None and not sample_written:
                sample_dir.mkdir(parents=True, exist_ok=True)
                label = f"{model_path.stem} {video_path.name} {elapsed_ms:.1f}ms"
                sample_path = sample_dir / f"{video_path.stem}_{model_path.stem}.jpg"
                cv2.imwrite(str(sample_path), _draw_overlay(frame, boxes, label))
                sample_written = True

            if max_frames is not None and timed_frames >= max_frames:
                break
    finally:
        capture.release()

    if not frame_times_ms:
        raise RuntimeError(f"{video_path.name} with {model_path.name} produced no timed frames.")

    average_ms = statistics.fmean(frame_times_ms)
    return {
        "video": video_path.name,
        "source_path": str(video_path),
        "model": str(model_path),
        "provider": provider,
        "frame_count": timed_frames,
        "warmup_frames": warmup_frames,
        "object_threshold": object_threshold,
        "attribute_threshold": attribute_threshold,
        "keypoint_threshold": keypoint_threshold,
        "average_ms": average_ms,
        "p50_ms": _percentile(frame_times_ms, 50.0),
        "p95_ms": _percentile(frame_times_ms, 95.0),
        "pipeline_fps": (1000.0 / average_ms) if average_ms > 0 else None,
        "body_frame_rate": body_frames / timed_frames,
        "head_frame_rate": head_frames / timed_frames,
        "face_frame_rate": face_frames / timed_frames,
        "average_classes_per_frame": {key: value / timed_frames for key, value in sorted(class_totals.items())},
        "head_pose_totals": dict(sorted(head_pose_totals.items())),
    }


def print_summary(results: list[dict[str, Any]]) -> None:
    header = (
        f"{'Video':24} {'Model':36} {'EP':>8} {'FPS':>8} {'Avg ms':>9} "
        f"{'P95 ms':>9} {'Body%':>7} {'Head%':>7} {'Face%':>7}"
    )
    print(header)
    print("-" * len(header))
    for row in results:
        print(
            f"{row['video'][:24]:24} "
            f"{Path(row['model']).stem[:36]:36} "
            f"{row['provider']:>8} "
            f"{_format_float(row['pipeline_fps']):>8} "
            f"{_format_float(row['average_ms']):>9} "
            f"{_format_float(row['p95_ms']):>9} "
            f"{row['body_frame_rate'] * 100:>6.1f}% "
            f"{row['head_frame_rate'] * 100:>6.1f}% "
            f"{row['face_frame_rate'] * 100:>6.1f}%"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark PINTO DEIMv2-Wholebody34 ONNX models on local SmartCampus clips.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--model", dest="models", action="append", type=Path, help="ONNX model path. Can be passed multiple times.")
    parser.add_argument("--demo-path", type=Path, default=DEFAULT_DEMO_PATH)
    parser.add_argument("--download-demo", action="store_true", help="Download PINTO's demo inference code if missing.")
    parser.add_argument("--download-resources", action="store_true", help="Download and extract the full 2.49 GB model resource bundle if missing.")
    parser.add_argument("--provider", choices=("cpu", "cuda", "tensorrt"), default="cuda")
    parser.add_argument("--video", dest="videos", action="append", type=Path, help="Benchmark video. Defaults to local Liveness test clips.")
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--warmup-frames", type=int, default=5)
    parser.add_argument("--object-threshold", type=float, default=0.35)
    parser.add_argument("--attribute-threshold", type=float, default=0.70)
    parser.add_argument("--keypoint-threshold", type=float, default=0.25)
    parser.add_argument("--samples-dir", type=Path, default=ROOT_DIR / "output" / "deimv2_wholebody_samples")
    parser.add_argument("--no-samples", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS_PATH)
    args = parser.parse_args()

    if args.download_resources:
        download_resources(args.model_dir)
    demo_path = ensure_demo(args.demo_path) if args.download_demo else args.demo_path
    if not demo_path.exists():
        raise FileNotFoundError(f"Missing demo inference code: {demo_path}. Re-run with --download-demo.")
    patch_demo_compatibility(demo_path)

    models = args.models if args.models else discover_models(args.model_dir)
    if not models:
        raise FileNotFoundError(
            f"No DEIMv2-Wholebody34 ONNX models found under {args.model_dir}. "
            "Pass --model or re-run with --download-resources."
        )
    videos = args.videos if args.videos else _default_videos()
    deimv2_class = load_deimv2_class(demo_path)

    results: list[dict[str, Any]] = []
    for model_path in models:
        for video_path in videos:
            print(f"Running {model_path.name} on {video_path.name}...")
            results.append(
                run_case(
                    deimv2_class=deimv2_class,
                    model_path=model_path,
                    video_path=video_path,
                    provider=args.provider,
                    object_threshold=args.object_threshold,
                    attribute_threshold=args.attribute_threshold,
                    keypoint_threshold=args.keypoint_threshold,
                    warmup_frames=args.warmup_frames,
                    max_frames=args.max_frames,
                    sample_dir=None if args.no_samples else args.samples_dir,
                )
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print_summary(results)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
