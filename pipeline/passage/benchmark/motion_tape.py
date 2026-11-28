"""Cache causal, camera-local RGB motion fields without person detectors.

Only fixed-camera RGB is read. Actor masks, synthetic truth, track IDs and
cross-camera correspondence never enter the optical-flow feature extractor.
Frozen source and feature hashes bind subsequent synthetic event studies.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.training.rendered_observation import rendered_frame_set_sha256


ROOT = Path(__file__).resolve().parents[3]
RENDERS = ROOT / "pipeline/passage/training/output/rendered-observation"
WIDTH, HEIGHT = 160, 120
GRID = (8, 8)
MIN_MOTION_PX = 0.13
ROLES = ("outside", "inside")


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _gray(image: np.ndarray) -> np.ndarray:
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("expected an RGB camera frame")
    return cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
                      (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)


def pair_flow_features(previous: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Return 8x8x6: independently signed horizontal/vertical motion, mean
    magnitude and moving-pixel support. Positives and negatives never cancel.
    Every feature depends only on the two supplied camera-local RGB frames.
    """
    earlier, now = _gray(previous), _gray(current)
    flow = cv2.calcOpticalFlowFarneback(
        earlier, now, None, pyr_scale=.5, levels=2, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
    )
    vx, vy = flow[..., 0], flow[..., 1]
    magnitude = cv2.magnitude(vx, vy)
    moving = magnitude > MIN_MOTION_PX
    fields = np.stack((np.maximum(vx, 0), np.maximum(-vx, 0),
                       np.maximum(vy, 0), np.maximum(-vy, 0),
                       magnitude, moving.astype(np.float32)), axis=-1)
    fields *= moving[..., None]
    return fields.reshape(GRID[0], HEIGHT // GRID[0],
                          GRID[1], WIDTH // GRID[1], 6).mean(axis=(1, 3))


def camera_tape(folder: Path, manifest: dict) -> np.ndarray:
    """Per-tick flow at each actual source clock, with zero at initial frame."""
    n = int(manifest["source_frames"])
    paths = {}
    for row in manifest["images"]:
        key = str(row["role"]), int(row["source_frame"])
        if key in paths:
            raise ValueError("duplicate camera frame")
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe camera image path")
        paths[key] = folder / relative
    if len(paths) != 2 * n:
        raise ValueError("incomplete synchronized camera image set")
    result = np.zeros((n, len(ROLES), *GRID, 6), dtype=np.float32)
    for role_index, role in enumerate(ROLES):
        previous = cv2.imread(str(paths[role, 0]), cv2.IMREAD_COLOR)
        if previous is None:
            raise ValueError("source initial camera frame missing")
        for i in range(1, n):
            current = cv2.imread(str(paths[role, i]), cv2.IMREAD_COLOR)
            if current is None:
                raise ValueError("source camera frame missing")
            result[i, role_index] = pair_flow_features(previous, current)
            previous = current
    return result


def extract(source_path: Path, split: str, output: Path) -> dict:
    if output.exists():
        raise FileExistsError("motion cache is immutable")
    data = source_path.read_bytes()
    frozen = json.loads(data)
    if frozen.get("kind") != "synthetic_doorway_flow_source_freeze_v1":
        raise ValueError("unknown source freeze")
    if split not in ("train", "holdout"):
        raise ValueError("unknown split")
    output.mkdir(parents=True)
    records = []
    for group in frozen["groups"]:
        if group["split"] != split:
            continue
        for arm in ("positive", "control"):
            bound = group["arms"][arm]
            folder = RENDERS / bound["scene"]
            raw = (folder / "render-manifest.json").read_bytes()
            if sha256(raw).hexdigest() != bound["manifest_sha256"]:
                raise AssertionError(f"source manifest differs from freeze: {folder}")
            manifest = json.loads(raw)
            if rendered_frame_set_sha256(folder, manifest) != bound["frames_sha256"]:
                raise AssertionError(f"RGB source changed after freeze: {folder}")
            features = camera_tape(folder, manifest)
            if features.shape[0] != bound["source_frames"]:
                raise AssertionError("source time count changed")
            relative = f"{group['name']}-{arm}.npz"
            outfile = output / relative
            np.savez_compressed(outfile, flow=features)
            records.append(dict(family=group["name"], arm=arm, file=relative,
                                sha256=digest(outfile),
                                frames=int(features.shape[0]),
                                rgb_sha256=bound["frames_sha256"]))
            print(f"flow cached {relative}", flush=True)
    manifest = dict(kind="causal_camera_local_rgb_motion_tape_v1", split=split,
                    source_sha256=sha256(data).hexdigest(),
                    feature_code_sha256=digest(Path(__file__)),
                    flow_resolution=[WIDTH, HEIGHT], grid=list(GRID),
                    channels=["right", "left", "down", "up", "magnitude", "motion_fraction"],
                    actor_identifiers_used=False,
                    paired_camera_identity_matching=False,
                    records=records)
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--split", choices=("train", "holdout"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = extract(args.source, args.split, args.output)
    print(f"cached {len(result['records'])} anonymous camera motion scenes")


if __name__ == "__main__":
    main()
