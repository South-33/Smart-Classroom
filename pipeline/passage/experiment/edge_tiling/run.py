"""Offline source-verified partial-person ROI detection before production TrackTrack.

Full-frame production detector remains the primary proposal source. Two fixed
overlapping horizontal crops use the SAME detector weights to seek edge-clipped
people. Only distinct, non-seam-clipped person proposals enter the single
unchanged camera-local tracker. No identity matching or live deployment.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pipeline.passage.experiment.detector_scale import run as baseline
from pipeline.passage.training import rendered_observation as ro
from pipeline.runtime.backends import create_person_tracker


OUTPUT = Path(__file__).with_name("output")
CROP_WIDTH_FRACTION = 0.60
DUPLICATE_COVERAGE = 0.75
SEAM_MARGIN_FRACTION = 0.02


def added_distinct_proposals(
    originals: np.ndarray,
    tiles: list[tuple[str, np.ndarray, int, int]],
    *,
    full_width: int,
    overlap: float = DUPLICATE_COVERAGE,
    seam_margin: float = SEAM_MARGIN_FRACTION,
) -> tuple[np.ndarray, int]:
    """Deduplicate by smaller-box coverage and reject artificial crop seams.

    Original detections cannot be displaced. Suppress crop boxes truncated by
    an *internal* crop boundary. A frame's true outer edge is not such a seam.
    """
    if full_width <= 0:
        raise ValueError("full image width must be positive")
    accepted = [row.copy() for row in originals]
    added = 0
    for name, proposals, x0, width in tiles:
        if name not in ("left", "right") or width <= 0 or x0 < 0 or x0 + width > full_width:
            raise ValueError("invalid crop")
        for candidate in sorted(proposals, key=lambda row: -float(row[4])):
            if int(round(candidate[5])) != 0:
                continue
            coords = candidate.copy()
            margin = width * seam_margin
            if name == "left" and x0 + width < full_width and candidate[2] >= width - margin:
                continue
            if name == "right" and x0 > 0 and candidate[0] <= margin:
                continue
            coords[[0, 2]] += x0
            area = float(np.prod(np.maximum(coords[2:4] - coords[:2], 0)))
            if area <= 1e-6:
                continue
            duplicate = False
            for existing in accepted:
                intersection = np.prod(np.maximum(
                    np.minimum(coords[2:4], existing[2:4])
                    - np.maximum(coords[:2], existing[:2]), 0,
                ))
                area_existing = float(np.prod(np.maximum(existing[2:4] - existing[:2], 0)))
                coverage = float(intersection) / max(min(area, area_existing), 1e-6)
                if coverage >= overlap:
                    duplicate = True
                    break
            if not duplicate:
                accepted.append(coords)
                added += 1
    return np.asarray(accepted, dtype=np.float32).reshape(-1, 6), added


def _tile_tracker(config, *, frame_rates):
    from ultralytics.engine.results import Boxes

    stack = create_person_tracker(config, frame_rates=frame_rates)
    tracker = stack.base
    predict_original = tracker.predict_prepared_frames
    tracker.edge_tile_seen = 0
    tracker.edge_tile_added = 0

    def predict_with_tiles(frames):
        originals = predict_original(frames)
        if not frames:
            return originals
        cropped = []
        descriptors = []
        for frame_index, frame in enumerate(frames):
            width = frame.shape[1]
            crop_width = int(round(width * CROP_WIDTH_FRACTION))
            for name, x0 in (("left", 0), ("right", width - crop_width)):
                cropped.append(frame[:, x0:x0 + crop_width])
                descriptors.append((frame_index, name, x0, crop_width))
        alternatives = tracker.model.predict(
            cropped,
            conf=tracker.tracking_confidence,
            classes=[0],
            max_det=50,
            imgsz=640,
            verbose=False,
        )
        if len(alternatives) != len(descriptors):
            raise RuntimeError("cropped detector returned wrong number of frames")
        by_frame = [[] for _ in frames]
        for (index, name, x0, crop_width), alternative in zip(
            descriptors, alternatives, strict=True,
        ):
            rows = baseline._person_rows(alternative.boxes)
            by_frame[index].append((name, rows, x0, crop_width))
            tracker.edge_tile_seen += len(rows)
        combined = []
        for frame, original, tiles in zip(frames, originals, by_frame, strict=True):
            full_rows = baseline._person_rows(original.boxes)
            merged, added = added_distinct_proposals(
                full_rows, tiles, full_width=frame.shape[1],
            )
            tracker.edge_tile_added += added
            combined.append(SimpleNamespace(
                boxes=Boxes(merged, orig_shape=frame.shape[:2]),
                keypoints=None,
                names=original.names,
                auxiliary_rows=getattr(original, "auxiliary_rows", np.empty((0, 6))),
                speed=getattr(original, "speed", {}),
            ))
        return combined

    tracker.predict_prepared_frames = predict_with_tiles
    return stack


def replay_selected_pair(case: str) -> dict:
    production, detector, pose, passage, _ = ro._model_paths()
    receipt, sources = baseline._preflight_case(case)
    rows = []
    with patch.object(ro, "create_person_tracker", _tile_tracker):
        for arm, source in sources.items():
            rows.append(baseline._replay_one(
                production, passage, pose,
                case=case, arm=arm,
                variant="edge_tile_same_detector_before_tracker",
                weights=detector, sources=source,
            ))
    return {
        "case": case,
        "receipt_sha256": sha256(
            (baseline.RECEIPTS / baseline.PAIRS[case][0]).read_bytes()
        ).hexdigest(),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", choices=sorted(baseline.PAIRS),
                        required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    variants = [replay_selected_pair(case) for case in args.case]
    report = {
        "kind": "synthetic_edge_crop_original_YOLO_before_production_TrackTrack_P065",
        "source": "source-hash-verified previously consumed synthetic positives and controls",
        "model": "same production person detector weights, full image plus two fixed cropped detections",
        "crop_fraction": CROP_WIDTH_FRACTION,
        "duplicate_coverage": DUPLICATE_COVERAGE,
        "seam_margin_fraction": SEAM_MARGIN_FRACTION,
        "cases": variants,
        "caveat": "Unqualified exploratory laptop replay; extra detection in each camera is not demonstrated to meet Jetson FPS. Physical actor credit is 250 ms and does not link identities across cameras.",
        "production_action": "none_keep_P065",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    print(json.dumps({"output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
