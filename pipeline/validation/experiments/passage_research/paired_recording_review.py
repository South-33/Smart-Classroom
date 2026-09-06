from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def _open_video(path: Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"could not open saved recording video: {path}")
    return capture


def _read_frame(capture: cv2.VideoCapture, frame_index: int) -> np.ndarray:
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = capture.read()
    if not ok or frame is None:
        raise RuntimeError(f"could not decode saved frame {frame_index}")
    return frame


def _pair_tile(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    *,
    at_seconds: float,
    tile_width: int = 320,
) -> np.ndarray:
    tile_height = round(tile_width * frame_a.shape[0] / frame_a.shape[1])
    a = cv2.resize(frame_a, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
    b = cv2.resize(frame_b, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
    pair = np.concatenate((a, b), axis=1)
    cv2.rectangle(pair, (0, 0), (pair.shape[1] - 1, 24), (0, 0, 0), -1)
    cv2.putText(
        pair,
        f"A inside | B outside | t={at_seconds:05.1f}s",
        (7, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return pair


def build_contact_sheets(
    session_dir: Path,
    output_dir: Path,
    *,
    interval_seconds: float = 0.5,
    page_seconds: float = 20.0,
    columns: int = 4,
) -> list[Path]:
    if interval_seconds <= 0 or page_seconds <= 0 or columns <= 0:
        raise ValueError("review interval/page/columns must be positive")
    manifest = json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))
    videos = manifest.get("videos") or {}
    path_a = session_dir / str(videos.get("A") or "camera_a.mp4")
    path_b = session_dir / str(videos.get("B") or "camera_b.mp4")
    capture_a = _open_video(path_a)
    capture_b = _open_video(path_b)
    try:
        fps_a = float(capture_a.get(cv2.CAP_PROP_FPS))
        fps_b = float(capture_b.get(cv2.CAP_PROP_FPS))
        count_a = int(capture_a.get(cv2.CAP_PROP_FRAME_COUNT))
        count_b = int(capture_b.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps_a <= 0 or fps_b <= 0:
            raise RuntimeError("saved recording has invalid fps")
        if abs(fps_a - fps_b) > 0.01 or count_a != count_b:
            raise RuntimeError(
                f"saved pair is not frame-aligned: A={count_a}@{fps_a}, B={count_b}@{fps_b}"
            )
        duration = count_a / fps_a
        output_dir.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []
        page_count = max(1, math.ceil(duration / page_seconds))
        for page_index in range(page_count):
            start = page_index * page_seconds
            stop = min(duration, (page_index + 1) * page_seconds)
            times = list(np.arange(start, stop, interval_seconds, dtype=np.float64))
            if not times:
                times = [min(start, max(0.0, duration - 1.0 / fps_a))]
            tiles: list[np.ndarray] = []
            for at_seconds in times:
                frame_index = min(count_a - 1, max(0, int(round(float(at_seconds) * fps_a))))
                tiles.append(
                    _pair_tile(
                        _read_frame(capture_a, frame_index),
                        _read_frame(capture_b, frame_index),
                        at_seconds=float(frame_index) / fps_a,
                    )
                )
            rows = math.ceil(len(tiles) / columns)
            tile_h, tile_w = tiles[0].shape[:2]
            sheet = np.zeros((rows * tile_h, columns * tile_w, 3), dtype=np.uint8)
            for index, tile in enumerate(tiles):
                row, column = divmod(index, columns)
                sheet[
                    row * tile_h : (row + 1) * tile_h,
                    column * tile_w : (column + 1) * tile_w,
                ] = tile
            path = output_dir / f"{session_dir.name}_page_{page_index + 1:02d}.jpg"
            if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88]):
                raise RuntimeError(f"could not write contact sheet: {path}")
            paths.append(path)
        return paths
    finally:
        capture_a.release()
        capture_b.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean synchronized A/B review sheets.")
    parser.add_argument("session_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--interval-seconds", type=float, default=0.5)
    parser.add_argument("--page-seconds", type=float, default=20.0)
    parser.add_argument("--columns", type=int, default=4)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    paths = build_contact_sheets(
        args.session_dir,
        args.output_dir,
        interval_seconds=args.interval_seconds,
        page_seconds=args.page_seconds,
        columns=args.columns,
    )
    print(json.dumps({"session_id": args.session_dir.name, "pages": [str(path) for path in paths]}, indent=2))


if __name__ == "__main__":
    main()
