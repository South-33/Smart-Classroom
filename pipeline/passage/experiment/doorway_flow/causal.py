"""Offline synthetic test of a causal, clock-scanned RGB crossing proposer.

Unlike the earlier event-centered information probe, inference receives NO
physical event time. It computes per-camera motion once per source frame, then
scans event candidates from past image history only. Ground-truth event time
is used solely to fit synthetic training labels and score emitted events.

The method is a scientific candidate, not part of production inference.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import time

import cv2
import numpy as np

from pipeline.passage.experiment.doorway_flow.run import (
    FLOW_SHAPE, GRID, OUTPUT, RENDERS, WINDOW_EDGES_MS,
    _read_source, signed_tile_flow,
)


STEP_FRAMES = 2                       # 133 ms at source 15 FPS
LABEL_SIGMA_MS = 160.0                # full soft event-time target
POSITIVE_WEIGHT = 5.0                 # per training event-near candidate
RIDGE_ALPHA = 5.0
STD_FLOOR = 0.02
EMISSION_THRESHOLD = 0.35            # frozen before source replay
REFRACTORY_MS = 1400.0
MATCH_TOLERANCE_MS = 250.0


@dataclass(frozen=True)
class FlowTape:
    """One camera-local signed flow sequence per role on a shared source clock."""

    frame_times_ms: np.ndarray
    by_role: dict[str, np.ndarray]


def build_flow_tape(scene: str, manifest: dict) -> FlowTape:
    """Process images in acquisition order, never reading future for one frame."""
    n = int(manifest["source_frames"])
    if n < 3:
        raise ValueError("need at least three frames")
    fps = float(manifest["fps"])
    paths = {
        (str(row["role"]), int(row["source_frame"])): RENDERS / scene / row["path"]
        for row in manifest["images"]
    }
    by_role = {}
    for role in ("inside", "outside"):
        previous = None
        frames = np.zeros((n, GRID[0] * GRID[1] * 3), dtype=np.float32)
        for index in range(n):
            frame = cv2.imread(str(paths[(role, index)]), cv2.IMREAD_GRAYSCALE)
            if frame is None:
                raise RuntimeError(f"source image is absent: {scene}/{role}/{index}")
            thumbnail = cv2.resize(frame, FLOW_SHAPE, interpolation=cv2.INTER_AREA)
            if previous is not None:
                frames[index] = signed_tile_flow(previous, thumbnail)
            previous = thumbnail
        by_role[role] = frames
    return FlowTape(
        frame_times_ms=np.arange(n, dtype=np.float64) * (1000.0 / fps),
        by_role=by_role,
    )


def candidate_centers(tape: FlowTape, *, step_frames: int = STEP_FRAMES) -> np.ndarray:
    """A full causal history must fit before emission is possible."""
    if step_frames < 1:
        raise ValueError("step_frames must be positive")
    frame_times = tape.frame_times_ms
    start_ms = max(0.0, -WINDOW_EDGES_MS[0])
    tail_ms = max(0.0, WINDOW_EDGES_MS[-1])
    return np.array([
        float(frame_times[i])
        for i in range(0, len(frame_times), step_frames)
        if frame_times[i] >= start_ms
        and frame_times[i] + tail_ms <= frame_times[-1] + 1e-6
    ], dtype=np.float64)


def candidate_features(tape: FlowTape, *, candidate_ms: float,
                       direction: str) -> np.ndarray:
    """Source→destination order; each bin sees only frames in its own past.

    At wall time candidate_ms+1200, all six bins are historical. The model
    does not use event truth, person IDs or cross-camera matching.
    """
    if direction not in ("entry", "exit"):
        raise ValueError("invalid direction")
    frame_ms = tape.frame_times_ms
    if candidate_ms < -WINDOW_EDGES_MS[0] - 1e-6:
        raise ValueError("insufficient preceding frames")
    if candidate_ms + WINDOW_EDGES_MS[-1] > frame_ms[-1] + 1e-6:
        raise ValueError("candidate needs unobserved future frames")
    order = ("inside", "outside") if direction == "exit" else ("outside", "inside")
    features = []
    for role in order:
        rows = tape.by_role[role]
        for left, right in zip(WINDOW_EDGES_MS[:-1], WINDOW_EDGES_MS[1:], strict=True):
            mask = ((frame_ms >= candidate_ms + left - 1e-6)
                    & (frame_ms < candidate_ms + right - 1e-6)
                    & (frame_ms > 0))
            if not np.any(mask):
                raise AssertionError("time window has no causal optical flow")
            features.append(rows[mask].mean(axis=0))
    return np.concatenate(features).astype(np.float32)


def grid_features(tape: FlowTape, direction: str) -> tuple[np.ndarray, np.ndarray]:
    centers = candidate_centers(tape)
    rows = np.stack([
        candidate_features(tape, candidate_ms=center, direction=direction)
        for center in centers
    ])
    return centers, rows


@dataclass(frozen=True)
class Ridge:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    def score(self, features: np.ndarray) -> np.ndarray:
        return ((features - self.mean) / self.scale) @ self.weights


def fit_event_head(features: np.ndarray, targets: np.ndarray) -> Ridge:
    """Linear temporal head, event-near samples upweighted; fixed ridge."""
    if features.ndim != 2 or targets.ndim != 1 or len(features) != len(targets):
        raise ValueError("train dimensions differ")
    if not np.all(np.isfinite(features)) or not np.all(np.isfinite(targets)):
        raise ValueError("nonfinite train data")
    if not np.any(targets > 0.5) or not np.any(targets < -0.5):
        raise ValueError("need positive and negative synthetic training targets")
    # A Gaussian event-time bump makes incorrectly timed emissions negative.
    strength = np.clip((targets + 1.0) / 2.0, 0.0, 1.0)
    sample_weight = 1.0 + POSITIVE_WEIGHT * strength
    mean = np.average(features, axis=0, weights=sample_weight)
    scale = np.maximum(np.sqrt(np.average(
        (features - mean) ** 2, axis=0, weights=sample_weight,
    )), STD_FLOOR)
    normalized = (features - mean) / scale
    weighted = normalized * np.sqrt(sample_weight)[:, None]
    values = targets * np.sqrt(sample_weight)
    coefficients = weighted.T @ np.linalg.solve(
        weighted @ weighted.T + RIDGE_ALPHA * np.eye(len(weighted)), values,
    )
    return Ridge(mean, scale, coefficients)


def event_time_targets(centers: np.ndarray, truth_ms: float | None) -> np.ndarray:
    if truth_ms is None:
        return np.full(len(centers), -1.0, dtype=np.float64)
    signal = np.exp(-0.5 * ((centers - truth_ms) / LABEL_SIGMA_MS) ** 2)
    return 2.0 * signal - 1.0


def emit_causal_events(centers: np.ndarray, scores: np.ndarray,
                       *, threshold: float = EMISSION_THRESHOLD,
                       refractory_ms: float = REFRACTORY_MS) -> list[dict]:
    """One streaming threshold-and-refractory event gate, no future peak search."""
    if len(centers) != len(scores) or np.any(np.diff(centers) <= 0):
        raise ValueError("candidate timestamps must increase")
    events = []
    last_event_ms = float("-inf")
    for candidate_ms, score in zip(centers, scores, strict=True):
        if float(score) <= threshold or candidate_ms < last_event_ms + refractory_ms:
            continue
        events.append({
            "direction": None,             # assigned by the evaluated stream
            "timestamp_ms": round(float(candidate_ms), 3),
            "emitted_at_ms": round(float(candidate_ms + WINDOW_EDGES_MS[-1]), 3),
            "score": round(float(score), 6),
        })
        last_event_ms = float(candidate_ms)
    return events


def event_credit(events: list[dict], truth_ms: float | None) -> dict[str, int]:
    """Physical event-time matching: never credit a late/early wrong event."""
    distances = ([] if truth_ms is None else [
        abs(float(event["timestamp_ms"]) - float(truth_ms))
        for event in events
    ])
    matched = bool(distances and min(distances) <= MATCH_TOLERANCE_MS)
    return {
        "tp": int(matched),
        "fp": len(events) - int(matched),
        "fn": int(truth_ms is not None and not matched),
    }


def evaluate(source_freeze: Path, output: Path, *,
             cache_root: Path | None = None) -> dict:
    if output.exists():
        raise FileExistsError(output)
    source = source_freeze.read_bytes()
    freeze = json.loads(source)
    if freeze.get("kind") != "synthetic_doorway_flow_source_freeze_v1":
        raise ValueError("invalid synthetic source")
    cache_root = OUTPUT / "causal_flow_cache" if cache_root is None else cache_root
    rows = []
    for group in freeze["groups"]:
        direction = group.get("direction", "exit")
        for arm in ("positive", "control"):
            spec = group["arms"][arm]
            manifest, mhash, phash = _read_source(spec["scene"])
            if mhash != spec["manifest_sha256"] or phash != spec["frames_sha256"]:
                raise AssertionError(f"frozen source changed: {spec['scene']}")
            # Exact pixel and feature-policy fingerprints; never cache stale rows.
            cache_key = sha256((
                mhash + phash + str(FLOW_SHAPE) + str(GRID) + "farneback-v1"
            ).encode("ascii")).hexdigest()
            cache_file = cache_root / (cache_key + ".npz")
            if cache_file.is_file():
                with np.load(cache_file) as archive:
                    tape = FlowTape(
                        archive["frame_times_ms"],
                        {"inside": archive["inside"], "outside": archive["outside"]},
                    )
            else:
                before = time.perf_counter()
                tape = build_flow_tape(spec["scene"], manifest)
                cache_root.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    cache_file,
                    frame_times_ms=tape.frame_times_ms,
                    inside=tape.by_role["inside"],
                    outside=tape.by_role["outside"],
                )
                print(f"optical_flow {spec['scene']} {time.perf_counter()-before:.2f}s",
                      flush=True)
            centers, features = grid_features(tape, direction)
            # Physical crossing time enters the supervised *training target* and
            # final scorer only, NEVER grid extraction or model inference.
            truth_ms = (
                float(spec["truth"]["timestamp_ms"])
                if spec["truth"] is not None else None
            )
            rows.append({
                "family": group["name"], "split": group.get("split", "development"),
                "arm": arm, "scene": spec["scene"], "direction": direction,
                "manifest_sha256": mhash, "pixel_sha256": phash,
                "truth_ms": truth_ms, "centers": centers, "features": features,
            })
        print(f"source_group {group['name']}", flush=True)
    splits = {row["family"]: row["split"] for row in rows}
    if not set(splits.values()) <= {"development", "untouched_synthetic_check"}:
        raise ValueError("invalid split policy")
    by_group = {}
    for family, split in splits.items():
        training = [
            row for row in rows
            if row["family"] != family and row["split"] == "development"
        ]
        if not training:
            raise AssertionError("empty development train")
        labels = np.concatenate([
            event_time_targets(row["centers"], row["truth_ms"])
            for row in training
        ])
        features = np.vstack([row["features"] for row in training])
        head = fit_event_head(features, labels)
        results = []
        for row in (item for item in rows if item["family"] == family):
            scores = head.score(row["features"])
            events = emit_causal_events(row["centers"], scores)
            for event in events:
                event["direction"] = row["direction"]
            result = {
                "arm": row["arm"],
                "scene": row["scene"],
                "manifest_sha256": row["manifest_sha256"],
                "source_rgb_sha256": row["pixel_sha256"],
                "direction": row["direction"],
                "truth_ms": row["truth_ms"],
                "events": events,
                "credit": event_credit(events, row["truth_ms"]),
                "score_tape": [
                    {"candidate_ms": round(float(t), 3),
                     "available_at_ms": round(float(t + WINDOW_EDGES_MS[-1]), 3),
                     "score": round(float(value), 6)}
                    for t, value in zip(row["centers"], scores, strict=True)
                ],
            }
            results.append(result)
        counts = {key: sum(row["credit"][key] for row in results)
                  for key in ("tp", "fp", "fn")}
        by_group[family] = {
            "split": split,
            "training_groups": sorted({row["family"] for row in training}),
            "results": results,
            "counts": counts,
        }
        print(json.dumps({"group": family, "counts": counts}), flush=True)
    totals = {
        split: {
            key: sum(row["counts"][key] for row in by_group.values()
                     if row["split"] == split)
            for key in ("tp", "fp", "fn")
        }
        for split in sorted(set(splits.values()))
    }
    result = {
        "kind": "synthetic_causal_signed_RGB_frame_scanning_linear_event_head_v1",
        "source_freeze_sha256": sha256(source).hexdigest(),
        "method": {
            "step_frames": STEP_FRAMES,
            "flow_shape": FLOW_SHAPE, "grid": GRID,
            "window_edges_ms": WINDOW_EDGES_MS,
            "label_sigma_ms": LABEL_SIGMA_MS,
            "positive_weight": POSITIVE_WEIGHT,
            "ridge_alpha": RIDGE_ALPHA, "std_floor": STD_FLOOR,
            "emission_threshold": EMISSION_THRESHOLD,
            "refractory_ms": REFRACTORY_MS,
            "event_match_tolerance_ms": MATCH_TOLERANCE_MS,
            "emission_delay_ms": WINDOW_EDGES_MS[-1],
            "source": "anonymous camera-local per-frame optical flow",
            "inference": "causal scan, first above-threshold score then refractory",
        },
        "groups": by_group, "counts_by_split": totals,
        "note": "The same per-frame flow tape is used for all candidate times; event truth is unavailable to the inference method.",
        "limitations": "Synthetic replay only; holdout is only a frozen synthetic split, not independent real accuracy or deployed Jetson FPS.",
        "production_action": "none_keep_P065",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-freeze", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = evaluate(args.source_freeze, args.output)
    print(json.dumps({
        "output": str(args.output),
        "counts_by_split": result["counts_by_split"],
    }), flush=True)


if __name__ == "__main__":
    main()
