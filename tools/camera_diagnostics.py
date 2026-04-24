from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from smartcampus.runtime import SmartCampusRuntime


def _timestamp() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _log(message: str) -> None:
    print(f"[{_timestamp()}] {message}")


def _decode_frame(frame_bytes: bytes) -> np.ndarray:
    frame = cv2.imdecode(np.frombuffer(frame_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError("Unable to decode preview JPEG")
    return frame


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Desktop camera diagnostics harness")
    parser.add_argument(
        "--max-index",
        type=int,
        default=4,
        help="Maximum number of camera slots to enumerate",
    )
    parser.add_argument(
        "--camera",
        type=int,
        nargs="*",
        default=None,
        help="Specific camera indices to probe after enumeration",
    )
    parser.add_argument(
        "--preview-frames",
        type=int,
        default=3,
        help="Number of preview frames to pull per selected camera",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help="Optional directory to save decoded preview JPEGs",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    runtime = SmartCampusRuntime()

    _log("Enumerating camera list via runtime_cameras()")
    refresh_started = time.perf_counter()
    cameras = runtime.runtime_cameras(max_index=args.max_index)["cameras"]
    refresh_elapsed = time.perf_counter() - refresh_started
    _log(f"Found {len(cameras)} camera candidate(s) in {refresh_elapsed:.2f}s")
    for camera in cameras:
        _log(
            "camera "
            f"index={camera['index']} "
            f"name={camera['name']} "
            f"hint={camera.get('system_name_hint')!r} "
            f"profile={camera.get('profile_id')!r}"
        )

    selected_indices = args.camera
    if selected_indices is None:
        selected_indices = [int(camera["index"]) for camera in cameras]

    if args.save_dir is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)

    for camera_index in selected_indices:
        _log(f"Preview probe start index={camera_index}")
        try:
            for frame_number in range(args.preview_frames):
                started = time.perf_counter()
                payload = runtime.preview_camera(camera_index)
                elapsed = time.perf_counter() - started
                _log(
                    f"preview index={camera_index} frame={frame_number + 1}/{args.preview_frames} "
                    f"elapsed={elapsed:.2f}s "
                    f"size={payload['width']}x{payload['height']} "
                    f"backend={payload.get('backend')} "
                    f"fourcc={payload.get('fourcc')} "
                    f"req={payload.get('requested_width')}x{payload.get('requested_height')}@{payload.get('requested_fps')} "
                    f"exposure={payload.get('exposure')} "
                    f"auto_exposure={payload.get('auto_exposure')}"
                )
                if args.save_dir is not None:
                    frame = _decode_frame(payload["frame_bytes"])
                    output_path = args.save_dir / f"camera_{camera_index}_frame_{frame_number + 1}.jpg"
                    if not cv2.imwrite(str(output_path), frame):
                        raise RuntimeError(f"Unable to save preview frame to {output_path}")
                    _log(f"saved {output_path}")
        except Exception as exc:  # noqa: BLE001
            _log(f"preview index={camera_index} ERROR {exc!r}")
        finally:
            runtime.stop_camera_preview()
            _log(f"Preview probe stop index={camera_index}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
