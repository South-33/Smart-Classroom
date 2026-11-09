"""Compare detector person proposals against renderer-owned visible pixels.

An offline *perception-only* diagnostic on predeclared synthetic validation
frames. This is not settled-event credit or independent real accuracy.
"""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from pipeline.passage.training import rendered_observation as ro


IOU_THRESHOLD = 0.5
CONFIDENCE = 0.1  # Same low-confidence proposal range as TrackTrack.


def greedy_credit(truth: np.ndarray, predictions: np.ndarray) -> tuple[int, int, int]:
    """One-to-one visible-box matching, not track or physical-crossing credit."""
    possible = []
    for i, gt in enumerate(truth):
        for j, box in enumerate(predictions):
            intersection = np.maximum(np.minimum(gt[2:], box[2:])
                                      - np.maximum(gt[:2], box[:2]), 0)
            area = float(intersection[0] * intersection[1])
            gt_area = float(np.prod(np.maximum(gt[2:] - gt[:2], 0)))
            box_area = float(np.prod(np.maximum(box[2:] - box[:2], 0)))
            iou = area / max(gt_area + box_area - area, 1e-9)
            if iou >= IOU_THRESHOLD:
                possible.append((iou, i, j))
    used_truth, used_predictions = set(), set()
    for _, i, j in sorted(possible, reverse=True):
        if i not in used_truth and j not in used_predictions:
            used_truth.add(i)
            used_predictions.add(j)
    return len(used_truth), len(predictions) - len(used_predictions), len(truth) - len(used_truth)


def parse_truth(path: Path, *, width: int, height: int) -> np.ndarray:
    boxes = []
    for line in path.read_text(encoding="ascii").splitlines():
        cls, cx, cy, w, h = map(float, line.split())
        if cls != 0:
            raise ValueError("unexpected non-person label")
        boxes.append([(cx - w / 2) * width, (cy - h / 2) * height,
                      (cx + w / 2) * width, (cy + h / 2) * height])
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def run(dataset: Path, challenger: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    manifest = dataset / "dataset-manifest.json"
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    if metadata.get("real_training_data") is not False:
        raise ValueError("synthetic-only source required")
    _, original_path, _, _, _ = ro._model_paths()
    refs = {"original": original_path, "challenger": challenger}
    entries = sorted((dataset / "images" / "val").glob("*.png"))
    if len(entries) != metadata["image_counts"]["val"]:
        raise AssertionError("validation images changed")
    data = {}
    for name, path in refs.items():
        model = YOLO(str(path), task="detect")
        if name == "original" and len(model.names) < 3:
            raise AssertionError("original detector lost non-person auxiliary classes")
        metrics = Counter()
        rows = []
        for start in range(0, len(entries), 16):
            batch = entries[start:start + 16]
            frames = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in batch]
            result = model.predict(frames, conf=CONFIDENCE, imgsz=640,
                                   classes=[0], max_det=50, verbose=False)
            for source, image, prediction in zip(batch, frames, result, strict=True):
                if image is None:
                    raise ValueError(f"image missing: {source}")
                h, w = image.shape[:2]
                truth = parse_truth(dataset / "labels" / "val" / (source.stem + ".txt"),
                                    width=w, height=h)
                boxes = prediction.boxes.xyxy.cpu().numpy().astype(np.float32)
                tp, fp, fn = greedy_credit(truth, boxes)
                metrics.update(tp=tp, fp=fp, fn=fn, frames=1)
                if len(truth) == 0:
                    metrics.update(empty_frames=1, empty_with_proposal=int(len(boxes) > 0))
                edge = int(np.any((truth[:, 0] <= 1.0) | (truth[:, 1] <= 1.0)
                                  | (truth[:, 2] >= w - 1.0) | (truth[:, 3] >= h - 1.0)))
                metrics.update(frames_with_edge_clipped_truth=edge)
                rows.append({"name": source.name, "tp": tp, "fp": fp, "fn": fn,
                             "truth_count": len(truth), "proposal_count": len(boxes),
                             "has_edge_clipped_truth": bool(edge)})
        data[name] = {
            "weights_sha256": sha256(path.read_bytes()).hexdigest(),
            "classes_in_model": len(model.names),
            "counts": dict(metrics),
            "rows": rows,
        }
        print(name, dict(metrics), flush=True)
    report = {
        "kind": "visible_actor_detector_synthetic_mask_box_proposal_census",
        "dataset_manifest_sha256": sha256(manifest.read_bytes()).hexdigest(),
        "split": "val",
        "confidence": CONFIDENCE,
        "iou_threshold": IOU_THRESHOLD,
        "results": data,
        "scope": "synthetic validation only; no P065 event inference and no real-school qualification",
        "production_action": "none_keep_P065",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--challenger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.dataset, args.challenger, args.output)


if __name__ == "__main__":
    main()
