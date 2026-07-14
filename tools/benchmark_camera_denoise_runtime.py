from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smartcampus.camera_denoise import ConditionalLowLightDenoiser  # noqa: E402
from smartcampus.config import CameraProfile, load_config  # noqa: E402


def _load_frames(path: Path, max_frames: int) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open {path}")
    frames: list[np.ndarray] = []
    while len(frames) < max_frames:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if not frames:
        raise RuntimeError(f"No frames read from {path}")
    return frames


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * percentile))))
    return float(ordered[index])


def _frame_delta(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(cv2.absdiff(a, b)))


def _bench_path(
    frames: list[np.ndarray],
    *,
    profile: CameraProfile,
    include_trigger: bool,
    warmup: int,
    label: str,
) -> dict[str, float | int | str | bool]:
    denoiser = ConditionalLowLightDenoiser(profile)
    active_frames = 0
    deltas: list[float] = []
    times_ms: list[float] = []
    outputs: list[np.ndarray] = []

    # Seed the accumulator for temporal strategies before the timed loop
    if not include_trigger and frames:
        denoiser._accum = frames[0].astype("float32")

    for index, frame in enumerate(frames):
        started = time.perf_counter()
        if include_trigger:
            result = denoiser.process(frame)
            output = result.frame
            active = result.active
        else:
            # Route through _apply_denoise so the configured strategy (e.g. temporal_iir) is used
            output = denoiser._apply_denoise(frame)
            active = True
        if denoiser._torch is not None:
            denoiser._torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if index >= warmup:
            times_ms.append(elapsed_ms)
            active_frames += int(active)
            deltas.append(_frame_delta(frame, output))
            outputs.append(output)

    temporal_deltas = [
        _frame_delta(outputs[index - 1], outputs[index])
        for index in range(1, len(outputs))
    ]
    backend = "opencv-cpu"
    if profile.low_light_denoise_strategy == "dark_chroma" and denoiser._torch is not None:
        backend = "torch-cuda"
    return {
        "label": label,
        "strategy": profile.low_light_denoise_strategy,
        "backend": backend,
        "metric_interval": profile.low_light_denoise_metric_interval,
        "include_trigger": include_trigger,
        "frames": len(times_ms),
        "active_frames": active_frames,
        "avg_ms": statistics.fmean(times_ms) if times_ms else 0.0,
        "p50_ms": statistics.median(times_ms) if times_ms else 0.0,
        "p95_ms": _percentile(times_ms, 0.95),
        "avg_delta": statistics.fmean(deltas) if deltas else 0.0,
        "temporal_delta": statistics.fmean(temporal_deltas) if temporal_deltas else 0.0,
    }


def _print_table(rows: list[dict[str, float | int | str | bool]]) -> None:
    print(
        f"{'Clip':<34} {'Strategy':<14} {'Backend':<12} {'Mode':<15} {'Every':>5} "
        f"{'Frames':>6} {'Active':>6} {'Avg ms':>8} {'P50':>8} {'P95':>8} {'Delta':>8} {'Temp':>8}"
    )
    print("-" * 143)
    for row in rows:
        mode = "trigger+filter" if row["include_trigger"] else "filter-only"
        print(
            f"{str(row['label']):<34} {str(row['strategy']):<14} {str(row['backend']):<12} "
            f"{mode:<15} {int(row['metric_interval']):>5} {int(row['frames']):>6} "
            f"{int(row['active_frames']):>6} {float(row['avg_ms']):>8.2f} "
            f"{float(row['p50_ms']):>8.2f} {float(row['p95_ms']):>8.2f} "
            f"{float(row['avg_delta']):>8.3f} {float(row['temporal_delta']):>8.3f}"
        )


def _resolve_profile(config_path: Path | None, profile_id: str | None) -> tuple[CameraProfile, str]:
    if config_path is None:
        from smartcampus.desktop import resolve_desktop_config_path

        config_path = resolve_desktop_config_path()
    config = load_config(config_path)
    if profile_id:
        profile = config.camera.profiles.get(profile_id)
        if profile is None:
            available = ", ".join(sorted(config.camera.profiles)) or "none"
            raise ValueError(f"Unknown camera profile {profile_id!r}; available: {available}")
        return profile, profile_id
    return config.camera.active_profile(), config.camera.profile_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the configured SmartCampus low-light denoise path.")
    parser.add_argument(
        "--video",
        action="append",
        default=[],
        help="Video path to benchmark. May be supplied multiple times.",
    )
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--config", type=Path, help="Defaults to the same effective config as the desktop app.")
    parser.add_argument("--profile-id")
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    profile, resolved_profile_id = _resolve_profile(args.config, args.profile_id)

    videos = [Path(item) for item in args.video] or [
        Path("Liveness test/arducam noise.mkv"),
        Path("Liveness test/ardu cam low light.mkv"),
        Path("Liveness test/2026-04-25 07-36-50.mkv"),
    ]
    rows: list[dict[str, float | int | str | bool]] = []
    for video in videos:
        frames = _load_frames(video, args.frames)
        label = video.name[:34]
        for include_trigger in (True, False):
            rows.append(
                _bench_path(
                    frames,
                    profile=profile,
                    include_trigger=include_trigger,
                    warmup=args.warmup,
                    label=label,
                )
            )
    _print_table(rows)
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(
            json.dumps({"camera_profile_id": resolved_profile_id, "results": rows}, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
