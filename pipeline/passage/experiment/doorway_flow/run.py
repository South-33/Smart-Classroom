"""Can anonymous signed RGB flow distinguish a physical exit from a retreat?

This is an offline, synthetic-only information/transfer test. It does not
replace P065, route identities between cameras, or score reviewed school truth.
The paired source freeze precedes all descriptor/scoring results.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.training.rendered_observation import (
    physical_crossing, passage_evaluation_coverage, rendered_frame_set_sha256,
)


ROOT = Path(__file__).resolve().parents[4]
RENDERS = ROOT / "pipeline/passage/training/output/rendered-observation"
OUTPUT = Path(__file__).parent / "output"
# All pairs were chosen from physical geometry, not RGB-flow predictions.
PAIRS = (
    ("tangential-r100", "tangential-edge-r100-exit-full",
     "tangential-edge-r100-retreat-control-full"),
    ("body-clear", "rendered-body-clear-tangential-requalification-v1-scientific-positive",
     "rendered-body-clear-tangential-requalification-v1-scientific-control"),
    ("left-jamb", "left-jamb-diagonal-owned-full",
     "left-jamb-diagonal-control-owned-full"),
    ("tangential-r200", "tangential-r200-selected-exit-full",
     "tangential-r200-selected-retreat-control-full"),
    ("tangential-edge", "tangential-edge-exit-full",
     "tangential-edge-retreat-control-full"),
)

FLOW_SHAPE = (160, 90)
GRID = (3, 3)
# Fixed event-relative windows. Each window is a causal two-frame comparison.
# The latest pair ends at t+1.2 s, which is an *offline* delayed decision.
WINDOW_EDGES_MS = (-1200.0, -800.0, -400.0, 0.0, 400.0, 800.0, 1200.0)
RIDGE_ALPHA = 5.0
STD_FLOOR = 0.02


def _read_source(name: str) -> tuple[dict, str, str]:
    folder = RENDERS / name
    source = (folder / "render-manifest.json").read_bytes()
    manifest = json.loads(source)
    pixels = rendered_frame_set_sha256(folder, manifest)
    if int(manifest["source_frames"]) * 2 != len(manifest["images"]):
        raise AssertionError(f"source is not a complete two-camera render: {name}")
    return manifest, sha256(source).hexdigest(), pixels


def freeze_sources(path: Path) -> dict:
    if path.exists():
        raise FileExistsError(path)
    groups = []
    for group, positive, control in PAIRS:
        arms = {}
        for label, name in (("positive", positive), ("control", control)):
            manifest, source_hash, frame_hash = _read_source(name)
            try:
                crossing = physical_crossing(manifest, "exit")
            except RuntimeError as exc:
                if "did not cross" not in str(exc):
                    raise
                crossing = None
            if bool(crossing) != (label == "positive"):
                raise AssertionError(f"unmatched physical truth: {name}")
            if crossing and not passage_evaluation_coverage(
                manifest, crossing,
            )["decision_tail_complete"]:
                raise AssertionError(f"incomplete true-event tail: {name}")
            arms[label] = {
                "scene": name,
                "manifest_sha256": source_hash,
                "frames_sha256": frame_hash,
                "source_frames": int(manifest["source_frames"]),
                "fps": float(manifest["fps"]),
                "truth": crossing,
            }
        if arms["positive"]["fps"] != arms["control"]["fps"]:
            raise AssertionError(f"mismatched physical pair cadence: {group}")
        groups.append({"name": group, "arms": arms})
    result = {
        "kind": "synthetic_doorway_flow_source_freeze_v1",
        "groups": groups,
        "selection": "Five pre-existing physical exit/retreat pairs; previously consumed for other trials; source selected before this feature's score",
        "scope": "synthetic only, production P065 retained",
        "feature_policy": {
            "flow_shape": list(FLOW_SHAPE),
            "grid": list(GRID),
            "window_edges_ms": list(WINDOW_EDGES_MS),
            "ridge_alpha": RIDGE_ALPHA,
            "std_floor": STD_FLOOR,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def signed_tile_flow(previous: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Signed motion and magnitude, per fixed image tile, no object detector."""
    if previous.shape != (FLOW_SHAPE[1], FLOW_SHAPE[0]):
        raise ValueError("flow frames must be fixed grayscale thumbnails")
    if current.shape != previous.shape:
        raise ValueError("flow frames differ")
    flow = cv2.calcOpticalFlowFarneback(
        previous, current, None, pyr_scale=0.5, levels=2,
        winsize=13, iterations=2, poly_n=5, poly_sigma=1.2, flags=0,
    )
    speed = cv2.magnitude(flow[..., 0], flow[..., 1])
    tiles = np.empty((*GRID, 3), dtype=np.float64)
    for y in range(GRID[0]):
        for x in range(GRID[1]):
            sy = slice(y * flow.shape[0] // GRID[0],
                       (y + 1) * flow.shape[0] // GRID[0])
            sx = slice(x * flow.shape[1] // GRID[1],
                       (x + 1) * flow.shape[1] // GRID[1])
            tiles[y, x] = (
                float(flow[sy, sx, 0].mean()),
                float(flow[sy, sx, 1].mean()),
                float(speed[sy, sx].mean()),
            )
    return tiles.ravel()


def source_features(scene: str, manifest: dict, *, crossing_ms: float,
                    direction: str = "exit") -> np.ndarray:
    """Build an event-relative anonymous image field, ordered inside/outside."""
    if direction not in ("entry", "exit"):
        raise ValueError(f"invalid direction: {direction}")
    fps = float(manifest["fps"])
    first_frame = max(0, int(np.floor((crossing_ms + WINDOW_EDGES_MS[0]) * fps / 1000.0)) - 1)
    last_frame = min(
        int(manifest["source_frames"]) - 1,
        int(np.ceil((crossing_ms + WINDOW_EDGES_MS[-1]) * fps / 1000.0)) + 1,
    )
    paths = {
        (row["role"], int(row["source_frame"])): RENDERS / scene / row["path"]
        for row in manifest["images"]
    }
    per_role = []
    for role in (("inside", "outside") if direction == "exit"
                 else ("outside", "inside")):
        samples = [[] for _ in range(len(WINDOW_EDGES_MS) - 1)]
        previous = None
        for frame_index in range(first_frame, last_frame + 1):
            frame = cv2.imread(str(paths[(role, frame_index)]), cv2.IMREAD_GRAYSCALE)
            if frame is None:
                raise RuntimeError(f"RGB source absent: {scene}/{role}/{frame_index}")
            thumb = cv2.resize(frame, FLOW_SHAPE, interpolation=cv2.INTER_AREA)
            if previous is not None:
                # Use the latest frame's timestamp: motion needs both frames.
                relative_ms = frame_index * 1000.0 / fps - crossing_ms
                for index, (start, end) in enumerate(
                    zip(WINDOW_EDGES_MS[:-1], WINDOW_EDGES_MS[1:], strict=True)
                ):
                    if start <= relative_ms < end:
                        samples[index].append(signed_tile_flow(previous, thumb))
                        break
            previous = thumb
        if any(not bucket for bucket in samples):
            raise AssertionError(f"window without source frames: {scene}/{role}")
        per_role.extend(np.mean(bucket, axis=0) for bucket in samples)
    return np.concatenate(per_role).astype(np.float32)


def ridge_scores(train: np.ndarray, labels: np.ndarray,
                 held: np.ndarray) -> np.ndarray:
    """Deterministic fixed-regularization linear probe, no threshold search."""
    mean = train.mean(axis=0)
    scale = np.maximum(train.std(axis=0), STD_FLOOR)
    centered = (train - mean) / scale
    incoming = (held - mean) / scale
    gram = centered @ centered.T
    weights = centered.T @ np.linalg.solve(
        gram + RIDGE_ALPHA * np.eye(len(train)), labels,
    )
    return incoming @ weights


def score_pairs_without_split_leakage(rows: list[tuple[str, str, np.ndarray]],
                                      splits: dict[str, str]) -> list[dict]:
    """Never train on the reserved synthetic check or the evaluated family."""
    known = {"development", "untouched_synthetic_check"}
    if set(splits.values()) - known:
        raise ValueError("unsupported source split")
    tests = []
    for group_name, split in splits.items():
        training = [
            (label, vector) for name, label, vector in rows
            if name != group_name and splits[name] == "development"
        ]
        if not training or {label for label, _ in training} != {"positive", "control"}:
            raise AssertionError("training needs both physical classes")
        xtrain = np.array([vector for _, vector in training])
        ytrain = np.array([1.0 if label == "positive" else -1.0
                           for label, _ in training])
        held = [(label, vector) for name, label, vector in rows if name == group_name]
        if [label for label, _ in held] != ["positive", "control"]:
            raise AssertionError("each physical pair needs one positive and one control")
        xheld = np.array([vector for _, vector in held])
        scores = ridge_scores(xtrain, ytrain, xheld)
        tests.append({
            "family": group_name, "split": split,
            "training_families": sorted({
                name for name, _, _ in rows
                if name != group_name and splits[name] == "development"
            }),
            "arms": [
                {"truth": label, "score": round(float(score), 6),
                 "predicted_crossing": bool(score > 0)}
                for (label, _), score in zip(held, scores, strict=True)
            ],
            "both_correct": bool(scores[0] > 0 and scores[1] < 0),
            "paired_signed_margin": round(float(scores[0] - scores[1]), 6),
            "feature_euclidean_distance": round(
                float(np.linalg.norm(xheld[0] - xheld[1])), 6,
            ),
        })
    return tests


def evaluate(freeze_path: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    source = freeze_path.read_bytes()
    freeze = json.loads(source)
    if freeze.get("kind") != "synthetic_doorway_flow_source_freeze_v1":
        raise ValueError("invalid source freeze")
    if freeze["feature_policy"] != {
        "flow_shape": list(FLOW_SHAPE), "grid": list(GRID),
        "window_edges_ms": list(WINDOW_EDGES_MS),
        "ridge_alpha": RIDGE_ALPHA, "std_floor": STD_FLOOR,
    }:
        raise ValueError("frozen feature policy changed")
    rows = []
    for group in freeze["groups"]:
        crossing_ms = group["arms"]["positive"]["truth"]["timestamp_ms"]
        direction = group.get("direction", "exit")
        if group["arms"]["positive"]["truth"]["direction"] != direction:
            raise AssertionError(f"frozen crossing direction mismatch: {group['name']}")
        for label in ("positive", "control"):
            arm = group["arms"][label]
            manifest, manifest_hash, frame_hash = _read_source(arm["scene"])
            if manifest_hash != arm["manifest_sha256"] or frame_hash != arm["frames_sha256"]:
                raise AssertionError(f"source RGB changed: {arm['scene']}")
            vector = source_features(arm["scene"], manifest, crossing_ms=crossing_ms,
                                     direction=direction)
            rows.append((group["name"], label, vector))
        print(f"feature_group: {group['name']}", flush=True)

    splits = {group["name"]: group.get("split", "development")
              for group in freeze["groups"]}
    tests = score_pairs_without_split_leakage(rows, splits)
    for test in tests:
        test["direction"] = next(group.get("direction", "exit")
                                 for group in freeze["groups"]
                                 if group["name"] == test["family"])
        print(json.dumps(test), flush=True)
    tp = sum(arm["predicted_crossing"] for row in tests for arm in row["arms"]
             if arm["truth"] == "positive")
    fp = sum(arm["predicted_crossing"] for row in tests for arm in row["arms"]
             if arm["truth"] == "control")
    counts_by_split = {}
    for split in sorted(set(splits.values())):
        subset = [item for item in tests if item["split"] == split]
        p = sum(item["arms"][0]["predicted_crossing"] for item in subset)
        f = sum(item["arms"][1]["predicted_crossing"] for item in subset)
        counts_by_split[split] = {"tp": p, "fp": f, "fn": len(subset) - p,
                                  "tn": len(subset) - f}
    result = {
        "kind": "synthetic_doorway_signed_flow_leave_pair_out_probe_v1",
        "source_freeze_sha256": sha256(source).hexdigest(),
        "design": "Camera-local unsigned magnitude + signed x/y tile flow in six event-relative bins, concatenated without identities; fixed ridge, leave-one-physical-pair-out.",
        "selection": "No feature or regularization selection on held-out pairs. Existing renders are previously consumed synthetic evidence.",
        "groups": tests,
        "counts": {"tp": tp, "fp": fp, "fn": len(tests) - tp,
                   "tn": len(tests) - fp},
        "counts_by_split": counts_by_split,
        "production_action": "none_P065_retained",
        "limitations": "Offline event-centered windows use synthetic physical timestamp and wait 1.2 s after it; not a causal event-proposal system, not a loaded Jetson benchmark, not school footage and not accuracy qualification.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path,
                        help="Write paired source freeze only; no prediction or feature extraction")
    parser.add_argument("--source-freeze", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT / "signed-flow-lofo-v1.json")
    args = parser.parse_args()
    if bool(args.freeze) == bool(args.source_freeze):
        parser.error("choose exactly one of --freeze and --source-freeze")
    if args.freeze:
        result = freeze_sources(args.freeze)
        print(json.dumps({"source_freeze": str(args.freeze),
                          "groups": len(result["groups"])}), flush=True)
    else:
        result = evaluate(args.source_freeze, args.output)
        print(json.dumps({"output": str(args.output),
                          "counts": result["counts"]}), flush=True)


if __name__ == "__main__":
    main()
