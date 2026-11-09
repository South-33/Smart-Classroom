"""Causal anonymous silhouette occupancy experiment (synthetic oracle only).

Only the union of visible-person mask pixels enters the features. Instance
labels, trajectories and physical truth are never model inputs. Source truth
is used to construct synthetic training targets and score settled events.
The required instance masks are an *oracle*, not a deployable RGB model.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark.synthetic_actor_credit import credit_events
from pipeline.passage.training.actor_masks import validate_visible_actor_masks


ROOT = Path(__file__).resolve().parents[4]
RENDERS = ROOT / "pipeline/passage/training/output/rendered-observation"
OUTPUT = Path(__file__).with_name("output")
STRIDE = 2
HISTORY = 24  # 1.6 seconds at 15 source FPS
SETTLEMENT_DELAY_MS = 400.0
EVENT_TOLERANCE_MS = 250.0
REFRACTORY_MS = 1400.0
TRAIN_TARGET_RADIUS_MS = 200.0
GRID_SHAPE = (3, 3)
L2_PENALTY = 5.0
THRESHOLDS = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.98)


def _hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def anonymous_occupancy(folder: Path, manifest: dict) -> np.ndarray:
    """Per-camera 3x3 visible area, never actor identities or cross-camera IDs."""
    n = int(manifest["source_frames"])
    by_camera_frame = {(role, frame): [] for role in ("inside", "outside")
                       for frame in range(n)}
    for record in manifest["actor_masks"]:
        by_camera_frame[record["role"], record["source_frame"]].append(record["path"])
    if len(manifest["actor_masks"]) != n * 2 * manifest["actor_count"]:
        raise ValueError(f"incomplete oracle mask source: {folder}")
    values = np.zeros((n, 2, *GRID_SHAPE), dtype=np.float64)
    for frame in range(n):
        for ci, role in enumerate(("inside", "outside")):
            masks = by_camera_frame[role, frame]
            if len(masks) != manifest["actor_count"]:
                raise ValueError(f"incomplete oracle masks at {role} frame {frame}")
            union = None
            for path in masks:
                mask = cv2.imread(str(folder / path), cv2.IMREAD_GRAYSCALE)
                if mask is None or mask.ndim != 2:
                    raise ValueError(f"unreadable mask: {folder / path}")
                if union is None:
                    union = (mask > 0).astype(np.float32)
                else:
                    union = np.maximum(union, mask > 0)
            # Area-normalized foreground; no person-count oracle leakage.
            values[frame, ci] = cv2.resize(
                union, GRID_SHAPE[::-1], interpolation=cv2.INTER_AREA,
            )
    return values


def causal_features(occupancy: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Emit past-only 1.6-s three-phase silhouette histories every two frames."""
    if occupancy.ndim != 4 or occupancy.shape[1:] != (2, *GRID_SHAPE):
        raise ValueError("expected frame x camera x 3 x 3 anonymous occupancy")
    if fps < 10:
        raise ValueError("source cadence is too low for the declared feature clock")
    if len(occupancy) <= HISTORY:
        raise ValueError("source is shorter than causal history")
    vectors, timestamps = [], []
    for i in range(HISTORY, len(occupancy), STRIDE):
        # Disjoint older, middle and recent bins. Do not read i+1 or later.
        phases = [occupancy[i-23:i-15].mean(axis=0),
                  occupancy[i-15:i-7].mean(axis=0),
                  occupancy[i-7:i+1].mean(axis=0)]
        vectors.append(np.stack(phases).flatten())
        timestamps.append(i * 1000.0 / fps - SETTLEMENT_DELAY_MS)
    return np.asarray(vectors), np.asarray(timestamps)


def propose_events(times: np.ndarray, scores: np.ndarray, threshold: float) -> list[dict]:
    """Onset-based event output with source-time refractory, no future peek."""
    events = []
    for timestamp, score in zip(times, scores, strict=True):
        if score >= threshold and (not events or
            timestamp - events[-1]["timestamp_ms"] > REFRACTORY_MS):
            events.append({"direction": "entry", "timestamp_ms": float(timestamp)})
    return events


def _load(source: dict, *, split: str) -> list[dict]:
    selected = [group for group in source["groups"] if group["split"] == split]
    if not selected:
        raise ValueError(f"source has no {split} scenes")
    scenes = []
    for group in selected:
        for arm in ("positive", "control"):
            binding = group["arms"][arm]
            folder = RENDERS / binding["scene"]
            manifest_path = folder / "render-manifest.json"
            if _hash(manifest_path) != binding["manifest_sha256"]:
                raise AssertionError("source manifest hash changed")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["fps"] != binding["fps"] or (
                manifest["source_frames"] != binding["source_frames"]
            ):
                raise AssertionError("source cadence or length changed")
            validity = validate_visible_actor_masks(folder, manifest)
            pixels = validity["decoded_visible_mask_sha256"]
            if pixels != binding["visible_mask_sha256"]:
                raise AssertionError("source visible-person pixels changed after freeze")
            occ = anonymous_occupancy(folder, manifest)
            features, times = causal_features(occ, float(manifest["fps"]))
            truth = [binding["truth"]] if binding["truth"] else []
            targets = np.array([
                int(bool(truth) and abs(time - truth[0]["timestamp_ms"]) <=
                    TRAIN_TARGET_RADIUS_MS) for time in times
            ])
            scenes.append(dict(name=group["name"], arm=arm, split=split,
                               features=features, times=times,
                               truth=truth, targets=targets,
                               mask_sha256=pixels))
    return scenes


def _fit(scenes: list[dict]):
    x = np.concatenate([scene["features"] for scene in scenes])
    y = np.concatenate([scene["targets"] for scene in scenes])
    if len(np.unique(y)) != 2:
        raise ValueError("no positive and negative training candidates")
    mean = x.mean(axis=0)
    std = np.maximum(x.std(axis=0), 1e-6)
    matrix = np.column_stack((np.ones(len(x)), (x - mean) / std))
    # Weighted, regularized logistic Newton steps; avoids adding another ML
    # dependency for a synthetic information-upper-bound experiment.
    positives = np.count_nonzero(y)
    sample_weights = np.where(
        y == 1, len(y) / (2 * positives),
        len(y) / (2 * (len(y) - positives)),
    )
    penalty = np.eye(matrix.shape[1]) * L2_PENALTY
    penalty[0, 0] = 0  # the prevalence intercept is not regularized
    coeffs = np.zeros(matrix.shape[1], dtype=np.float64)
    for _ in range(30):
        p = 1.0 / (1.0 + np.exp(-np.clip(matrix @ coeffs, -35, 35)))
        gradient = matrix.T @ (sample_weights * (p - y)) + penalty @ coeffs
        curvature = sample_weights * p * (1.0 - p)
        hessian = matrix.T @ (curvature[:, None] * matrix) + penalty
        step = np.linalg.solve(hessian, gradient)
        coeffs -= step
        if np.max(np.abs(step)) < 1e-7:
            break
    return mean, std, coeffs


def _predict(features: np.ndarray, fitted: tuple) -> np.ndarray:
    mean, std, coeffs = fitted
    matrix = np.column_stack((np.ones(len(features)), (features - mean) / std))
    return 1.0 / (1.0 + np.exp(-np.clip(matrix @ coeffs, -35, 35)))


def _score(scenes: list[dict], fitted: tuple, threshold: float) -> dict:
    tallies = dict(tp=0, fp=0, fn=0)
    details = []
    for scene in scenes:
        scores = _predict(scene["features"], fitted)
        events = propose_events(scene["times"], scores, threshold)
        credited = credit_events(events, scene["truth"], tolerance_ms=EVENT_TOLERANCE_MS)
        for metric in tallies:
            tallies[metric] += credited[metric]
        details.append(dict(family=scene["name"], arm=scene["arm"],
                            source_mask_sha256=scene["mask_sha256"],
                            max_score=round(float(scores.max()), 6),
                            emitted=events, actor_credit=credited))
    return dict(counts=tallies, scenes=details)


def development(source: dict) -> dict:
    train = _load(source, split="train")
    names = sorted({s["name"] for s in train})
    folds = []
    for name in names:
        fit = [scene for scene in train if scene["name"] != name]
        reserved = [scene for scene in train if scene["name"] == name]
        fitted = _fit(fit)
        folds.append((reserved, fitted))
    policies = []
    for threshold in THRESHOLDS:
        counts = dict(tp=0, fp=0, fn=0)
        for reserved, fitted in folds:
            score = _score(reserved, fitted, threshold)["counts"]
            for key in counts:
                counts[key] += score[key]
        policies.append(dict(threshold=threshold, counts=counts))
    # Select only on development folds: minimize false alarms first, then
    # maximize true-event recall; prevent an all-negative trivial winner.
    eligible = [p for p in policies if p["counts"]["tp"] > 0]
    winner = min(eligible, key=lambda p: (
        p["counts"]["fp"], -p["counts"]["tp"], p["threshold"],
    )) if eligible else None
    return dict(kind="anonymous_silhouette_causal_development_v1",
                source="ideal synthetic visible-person masks, not RGB inference",
                folds=len(folds), thresholds=policies, selected=winner,
                holdout_opened=False,
                gate_passed=bool(winner and winner["counts"]["fp"] == 0 and
                                 winner["counts"]["tp"] >= 4),
                limitation="Single-entry physical pairs; no crowd multi-transfer gate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--holdout", type=Path)
    args = parser.parse_args()
    source_bytes = args.source.read_bytes()
    source = json.loads(source_bytes)
    if source.get("kind") != "synthetic_doorway_flow_source_freeze_v1":
        parser.error("unrecognized synthetic source freeze")
    if args.holdout is None:
        if args.development.exists():
            parser.error("development result is immutable")
        result = development(source)
        result["source_sha256"] = sha256(source_bytes).hexdigest()
        args.development.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    else:
        if args.holdout.exists():
            parser.error("holdout result is immutable")
        dev = json.loads(args.development.read_text())
        if not dev["gate_passed"] or dev["source_sha256"] != sha256(source_bytes).hexdigest():
            parser.error("failed development gate or source binding; holdout must remain sealed")
        train = _load(source, split="train")
        held = _load(source, split="holdout")
        fitted = _fit(train)
        result = _score(held, fitted, dev["selected"]["threshold"])
        result.update(kind="anonymous_silhouette_causal_holdout_v1",
                      source_sha256=sha256(source_bytes).hexdigest(),
                      development_sha256=_hash(args.development),
                      threshold=dev["selected"]["threshold"],
                      real_school_accuracy_claim_allowed=False)
        args.holdout.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("scenes", "thresholds")},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
