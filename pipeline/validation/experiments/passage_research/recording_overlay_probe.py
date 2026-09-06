from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def overlay_change_bounds(
    clean_path: Path,
    overlay_path: Path,
    *,
    difference_threshold: int = 45,
) -> dict[str, object]:
    """Recover the changed image region from paired saved-recording renders.

    The recording browser can render the exact same decoded saved frame with
    and without boxes. Comparing those two read-only renders avoids depending
    on scene colours when auditing a historical track box. This is a research
    helper only; it does not reconstruct unsaved tracker metadata.
    """

    clean = cv2.imread(str(clean_path), cv2.IMREAD_COLOR)
    overlay = cv2.imread(str(overlay_path), cv2.IMREAD_COLOR)
    if clean is None or overlay is None:
        raise FileNotFoundError("paired recording render could not be read")
    if clean.shape != overlay.shape:
        raise ValueError("paired recording renders have different shapes")

    cv2.setNumThreads(1)
    difference = cv2.absdiff(clean, overlay).max(axis=2)
    mask = difference > int(difference_threshold)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return {
            "width": int(clean.shape[1]),
            "height": int(clean.shape[0]),
            "changed_pixels": 0,
            "bounds": None,
        }

    return {
        "width": int(clean.shape[1]),
        "height": int(clean.shape[0]),
        "changed_pixels": int(len(xs)),
        "bounds": [
            int(xs.min()),
            int(ys.min()),
            int(xs.max()),
            int(ys.max()),
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("clean", type=Path)
    parser.add_argument("overlay", type=Path)
    parser.add_argument("--difference-threshold", type=int, default=45)
    args = parser.parse_args()
    result = overlay_change_bounds(
        args.clean,
        args.overlay,
        difference_threshold=args.difference_threshold,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
