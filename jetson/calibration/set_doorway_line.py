"""Set the visible doorway line in one camera image.

This writes only a normalized image-plane line to the production config.  It
does not estimate a floor map, open a camera, or touch a running engine.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[2]


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="Still frame from the target camera")
    parser.add_argument("--role", choices=("inside", "outside"), required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "pipeline/production/config.json")
    return parser.parse_args()


def _atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def select_doorway_line(image) -> tuple[float, float, float, float]:
    """Let an operator click the left then right doorway edge in one view."""
    height, width = image.shape[:2]
    window = "Passage doorway calibration"
    points: list[tuple[int, int]] = []

    def redraw() -> None:
        canvas = image.copy()
        for point in points:
            cv2.circle(canvas, point, 7, (0, 220, 0), -1)
        if len(points) == 2:
            cv2.line(canvas, points[0], points[1], (0, 220, 0), 3)
        cv2.putText(
            canvas,
            "Click left and right doorway edge | R reset | Enter save | Esc cancel",
            (18, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(window, canvas)

    def click(event, x, y, _flags, _param) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if len(points) == 2:
            points.clear()
        points.append((x, y))
        redraw()

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, click)
    redraw()
    try:
        while True:
            key = cv2.waitKey(50) & 0xFF
            if key in (27, ord("q")):
                raise RuntimeError("Calibration cancelled")
            if key in (ord("r"), ord("R")):
                points.clear()
                redraw()
            if key in (13, 10) and len(points) == 2:
                return (
                    points[0][0] / width,
                    points[0][1] / height,
                    points[1][0] / width,
                    points[1][1] / height,
                )
    finally:
        cv2.destroyWindow(window)


def main() -> None:
    args = _arguments()
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Could not decode {args.image}")
    line = select_doorway_line(image)
    config_path = args.config.expanduser().resolve()
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    passage = payload.setdefault("passage", {})
    lines = passage.setdefault("doorway_lines", {})
    lines[args.role] = [round(value, 6) for value in line]
    _atomic_json(config_path, payload)
    print(f"Saved {args.role} image-plane doorway line to {config_path}")


if __name__ == "__main__":
    main()
