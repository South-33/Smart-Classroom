"""Exercise the exact isolated capture path used by the production engine."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

import cv2


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "pipeline" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from smartcampus.camera_reader_process import CameraReaderProcess  # noqa: E402
from smartcampus.config import load_config  # noqa: E402
from smartcampus.edge.cameras import discover_linux_cameras  # noqa: E402
from smartcampus.edge.config import load_production_config  # noqa: E402


def _summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p95": None, "max": None}
    ordered = sorted(values)
    return {
        "p50": round(statistics.median(ordered), 3),
        "p95": round(ordered[round((len(ordered) - 1) * 0.95)], 3),
        "max": round(ordered[-1], 3),
    }


def _load(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    config = (
        load_production_config(path).app
        if int(payload.get("version") or 0) == 1
        else load_config(path)
    )
    return payload, config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / ".codex" / "jetson_production_config.json",
    )
    parser.add_argument("--camera", type=int, nargs="*")
    parser.add_argument("--preview-frames", type=int, default=120)
    parser.add_argument("--warmup-frames", type=int, default=20)
    parser.add_argument("--log-every", type=int, default=30)
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--fail-on-error", action="store_true")
    args = parser.parse_args()

    config_path = args.config.expanduser().resolve()
    payload, config = _load(config_path)
    devices = discover_linux_cameras(config.camera)
    print(
        "cameras:",
        ", ".join(f"{item.index}:{item.name} [{item.profile_id}]" for item in devices)
        or "none",
    )
    indices = args.camera if args.camera is not None else [item.index for item in devices]
    results: list[dict] = []
    failures = 0
    for index in indices:
        device = next((item for item in devices if item.index == index), None)
        if device is None:
            print(f"camera {index}: not discovered")
            failures += 1
            continue
        camera_payload = dict(payload)
        camera_payload["camera"] = dict(payload.get("camera") or {})
        camera_payload["camera"]["profile_id"] = device.profile_id
        camera_payload["camera"]["camera_name"] = device.name
        started = time.monotonic()
        read_ms: list[float] = []
        copy_ms: list[float] = []
        frame_times: list[float] = []
        sequence = -1
        error = None
        info: dict = {}
        reader = CameraReaderProcess(index, camera_payload)
        try:
            info = reader.start()
            for frame_number in range(args.preview_frames):
                before = time.perf_counter()
                frame, sequence, captured_at = reader.wait_frame(sequence, timeout=1.0)
                elapsed = (time.perf_counter() - before) * 1000.0
                if frame is None:
                    raise RuntimeError("timed out waiting for a fresh frame")
                if frame_number >= args.warmup_frames:
                    read_ms.append(elapsed)
                    copy_ms.append(reader.last_copy_ms)
                    frame_times.append(captured_at)
                if args.save_dir is not None and frame_number in {
                    args.warmup_frames,
                    args.preview_frames - 1,
                }:
                    args.save_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(args.save_dir / f"camera_{index}_{frame_number}.jpg"), frame)
                if args.log_every and (frame_number + 1) % args.log_every == 0:
                    print(
                        f"camera {index}: {frame_number + 1}/{args.preview_frames} "
                        f"copy={reader.last_copy_ms:.2f}ms seq={sequence}"
                    )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            failures += 1
            print(f"camera {index}: {error}")
        finally:
            reader.stop()
        elapsed = time.monotonic() - started
        fps = (
            None
            if len(frame_times) < 2
            else (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])
        )
        result = {
            "index": index,
            "name": device.name,
            "profile_id": device.profile_id,
            "capture_info": info,
            "fresh_fps": None if fps is None else round(fps, 3),
            "wait_ms": _summary(read_ms),
            "copy_ms": _summary(copy_ms),
            "elapsed_seconds": round(elapsed, 3),
            "error": error,
        }
        results.append(result)
        print(json.dumps(result, indent=2))

    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(
            json.dumps({"cameras": results}, indent=2) + "\n",
            encoding="utf-8",
        )
    return 1 if failures and args.fail_on_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
