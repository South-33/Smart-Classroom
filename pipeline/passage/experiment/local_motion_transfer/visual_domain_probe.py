"""Measure whether static scene appearance destabilizes synthetic doorway events.

This is a source-bound, mask-assisted *diagnostic*: actor-visible pixels stay
unchanged while a fixed, entirely procedural classroom/outdoor background
replaces the plain rendered surfaces. The model receives ONLY RGB optical
flow, never masks, actor IDs, labels or cross-camera matches. All families
here were previously consumed for synthetic development; the independent
gate is not touched. Do not select a model using these measurements.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.passage.benchmark.synthetic_actor_credit import credit_events
from pipeline.passage.experiment.local_motion_transfer import (
    edge_camera_fit, edge_camera_gate, fine_motion_head as fine,
    fine_settlement, motion_tape, spatial_tape,
)
from pipeline.passage.training.actor_masks import validate_visible_actor_masks
from pipeline.passage.training.rendered_observation import rendered_frame_set_sha256


ROOT = Path(__file__).resolve().parents[4]
SELECTED = frozenset({
    "geometry-occlusion-2026118107",
    "geometry-occlusion-2026118307",
    "edge-camera-2026119107",
})
SIZE = (320, 240)
FPS = 15.


def procedural_background(role: str) -> np.ndarray:
    """Fixed handcrafted geometry/photometry, not a real camera frame."""
    if role not in motion_tape.ROLES:
        raise ValueError("expected a known camera role")
    w, h = SIZE
    rng = np.random.default_rng(20261150 + (role == "inside"))
    background = np.full((h, w, 3), (222, 222, 215), dtype=np.uint8)
    if role == "inside":
        # Approximate stable classroom surfaces and benches. The geometry is
        # deliberately 2D to isolate *background* influence on Farneback.
        background[:] = (206, 221, 225)
        cv2.rectangle(background, (0, 0), (w, 47), (240, 242, 240), -1)
        cv2.line(background, (0, 47), (w, 47), (156, 168, 167), 2)
        cv2.rectangle(background, (215, 45), (318, 137), (247, 250, 248), -1)
        cv2.rectangle(background, (215, 45), (318, 137), (162, 171, 170), 2)
        for j, y in enumerate((132, 174, 215)):
            dx = 4 + j * 14
            cv2.rectangle(background, (dx, y), (w - 24, y + 12), (232, 236, 231), -1)
            cv2.rectangle(background, (dx, y + 12), (w - 24, y + 14), (91, 105, 109), -1)
            for x in range(58 + j * 12, w - 55, 85):
                cv2.rectangle(background, (x, y - 18), (x + 21, y - 1),
                              (31, 38, 40), -1)
                cv2.rectangle(background, (x + 6, y - 21), (x + 23, y - 3),
                              (73, 79, 85), -1)
        # Static seated activity is only schematic occlusion/texture.
        for x, y in ((58, 112), (108, 123), (155, 103), (205, 126), (270, 114)):
            cv2.circle(background, (x, y), 7, (72, 94, 142), -1)
            cv2.ellipse(background, (x, y + 13), (13, 9), 0, 0, 360,
                        (91, 109, 115), -1)
        for x in range(20, 320, 64):
            cv2.line(background, (x, 10), (x + 21, 28), (190, 192, 185), 2)
    else:
        # Strongly exposed balcony/trees rather than the original plain wall.
        background[:157] = (244, 248, 250)
        background[157:] = (157, 176, 187)
        for _ in range(105):
            x = int(rng.integers(-15, w + 15))
            y = int(rng.integers(93, 185))
            radius = int(rng.integers(5, 19))
            color = (
                int(rng.integers(42, 109)), int(rng.integers(66, 151)),
                int(rng.integers(35, 103)),
            )
            cv2.circle(background, (x, y), radius, color, -1)
        cv2.rectangle(background, (0, 189), (w, 240), (132, 154, 164), -1)
        cv2.rectangle(background, (0, 186), (w, 192), (85, 98, 109), -1)
        cv2.rectangle(background, (2, 0), (17, h), (85, 89, 106), -1)
    return background


def source_image_paths(manifest: dict) -> tuple[dict, dict]:
    images = {(row["role"], int(row["source_frame"])): row["path"]
              for row in manifest["images"]}
    masks = {}
    for row in manifest["actor_masks"]:
        key = (row["role"], int(row["source_frame"]))
        masks.setdefault(key, []).append(row["path"])
    expected = {(role, frame) for role in motion_tape.ROLES
                for frame in range(int(manifest["source_frames"]))}
    if set(images) != expected or set(masks) != expected:
        raise ValueError("missing or extra synchronized source frames")
    return images, masks


def perturbed_flow(source: dict) -> tuple[np.ndarray, str]:
    folder = motion_tape.RENDERS / source["scene"]
    manifest_file = folder / "render-manifest.json"
    if motion_tape.digest(manifest_file) != source["manifest_sha256"]:
        raise AssertionError("synthetic source changed")
    manifest = json.loads(manifest_file.read_bytes())
    if rendered_frame_set_sha256(folder, manifest) != source["frames_sha256"]:
        raise AssertionError("synthetic RGB changed since the physical source freeze")
    mask_audit = validate_visible_actor_masks(folder, manifest)
    images, masks = source_image_paths(manifest)
    clock = int(source["source_frames"])
    if clock != int(manifest["source_frames"]):
        raise AssertionError("source clock changed")
    fine_flow = np.zeros((clock, 2, *spatial_tape.FINE_GRID, 6), dtype=np.float32)
    for camera, role in enumerate(motion_tape.ROLES):
        background = procedural_background(role)
        previous = None
        for frame in range(clock):
            image = cv2.imread(str(folder / images[role, frame]))
            if image is None or image.shape[:2] != background.shape[:2]:
                raise ValueError("missing RGB or wrong dimensions")
            # OR masks before compositing. No actor identity is exposed to
            # optical flow, settlement or classifier input.
            foreground = np.zeros(background.shape[:2], dtype=bool)
            for relative in masks[role, frame]:
                m = cv2.imread(str(folder / relative), cv2.IMREAD_GRAYSCALE)
                if m is None or m.shape != background.shape[:2]:
                    raise ValueError("incomplete synthetic source masks")
                foreground |= m == 255
            composite = background.copy()
            composite[foreground] = image[foreground]
            if previous is not None:
                _, pooled = spatial_tape.fields_on_grids(previous, composite)
                fine_flow[frame, camera] = pooled
            previous = composite
    return fine_flow, mask_audit["decoded_visible_mask_sha256"]


def run(result_path: Path) -> dict:
    if result_path.exists():
        raise FileExistsError("diagnostic result already recorded")
    _, geometry, edge, _ = edge_camera_fit.load_consumed()
    selected = [scene for scene in [*geometry, *edge]
                if scene.family in SELECTED]
    if (len(selected) != 6 or len({scene.family for scene in selected}) != 3
        or sum(len(scene.truth) for scene in selected) != 6):
        raise ValueError("complete consumed development pairs required")
    sources = {}
    frozen_sources = {}
    for source_path in (
        fine.RECEIPTS / "geometry-occlusion-independent-source-20261110.json",
        fine.RECEIPTS / "geometry-adaptive-successor-source-20261110.json",
        fine.RECEIPTS / "camera-edge-training-source-20261110.json",
    ):
        source = json.loads(source_path.read_bytes())
        frozen_sources[source_path.name] = motion_tape.digest(source_path)
        for group in source["groups"]:
            for arm, bound in group["arms"].items():
                sources[group["name"], arm] = bound
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, meta, _ = edge_camera_gate._frozen_candidate(
        edge_camera_fit.FUTURE_PLAN, device)
    rows = []
    for scene in selected:
        bound = sources[scene.family, scene.arm]
        altered, mask_hash = perturbed_flow(bound)
        window, times, _ = fine.make_fine_windows(altered, FPS, scene.truth)
        if not np.array_equal(times, scene.times):
            raise AssertionError("procedural appearance changed the physical clock")
        new_scene = replace(scene, window=window)
        per_variant = {}
        for label, item in (("original", scene), ("procedural", new_scene)):
            predictions = {d: fine.predict(model, item, device)
                           for d, model in models.items()}
            events = fine_settlement.settle_both(
                item.times, predictions["entry"], predictions["exit"],
                item.fps, entry_threshold=.95, exit_threshold=.95)
            per_variant[label] = dict(
                credit=credit_events(events, item.truth),
                events=events,
                max_scores={d: round(float(x.max()), 6)
                            for d, x in predictions.items()},
            )
        rows.append(dict(
            family=scene.family, arm=scene.arm,
            physical_truth=scene.truth, masks_sha256=mask_hash,
            frozen_source_rgb_sha256=bound["frames_sha256"],
            perturbed_features_sha256=hashlib.sha256(
                altered.tobytes()).hexdigest(),
            **per_variant,
        ))
        print(f"{scene.family}/{scene.arm}: "
              f"original={per_variant['original']['credit']['tp']}/"
              f"{per_variant['original']['credit']['fp']}/"
              f"{per_variant['original']['credit']['fn']} -> "
              f"procedural={per_variant['procedural']['credit']['tp']}/"
              f"{per_variant['procedural']['credit']['fp']}/"
              f"{per_variant['procedural']['credit']['fn']}", flush=True)
    totals = {
        key: {metric: sum(row[key]["credit"][metric] for row in rows)
              for metric in ("tp", "fp", "fn")}
        for key in ("original", "procedural")
    }
    report = dict(
        kind="consumed_synthetic_static_background_sensitivity_v1",
        code_sha256=motion_tape.digest(Path(__file__)),
        model_weight_sha256s=meta["new_weights_sha256s"],
        source_families=sorted(SELECTED), clips=len(rows),
        frozen_source_shas=frozen_sources,
        physical_truth_count=6,
        procedural_background_shas={role: hashlib.sha256(
            procedural_background(role).tobytes()).hexdigest()
            for role in motion_tape.ROLES},
        totals=totals, rows=rows,
        evaluation_stage="consumed_synthetic_diagnostic_only",
        no_real_pixels_used=True, no_real_training=True,
        physical_truth_frozen_before_prediction=True,
        valid_independent_generalization_claim=False,
        real_precision_recall_claim_allowed=False,
        production_action="none_keep_P065",
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n",
                           encoding="utf-8", newline="\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True, type=Path)
    args = parser.parse_args()
    print(run(args.result)["totals"])
