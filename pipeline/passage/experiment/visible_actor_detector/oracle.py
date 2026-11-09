"""Measure the P065 upper bound with perfect *visible* synthetic person boxes.

Synthetic actor IDs are used exclusively to render independently labeled
camera-local visible pixels. The tracker receives only unlabelled person boxes
from the image, not synthetic IDs, person identities, or cross-camera links.
Original detector auxiliary proposals and all production tracking/P065 weights
remain unchanged. This is diagnostic, not a deployable perception method.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from pipeline.passage.experiment.detector_scale import run as baseline
from pipeline.passage.training import rendered_observation as ro
from pipeline.passage.training.actor_masks import validate_visible_actor_masks
from pipeline.runtime.backends import create_person_tracker


MIN_VISIBLE_PIXELS = 64
MIN_BOX_SIDE = 8
ORACLE_CONFIDENCE = 0.99


def mask_person_rows(masks: list[np.ndarray], *, prepared_shape: tuple[int, int],
                     source_shape: tuple[int, int]) -> np.ndarray:
    """Only visible image-local boxes; no physical actor IDs leave this function."""
    sh, sw = source_shape
    ph, pw = prepared_shape
    if min(sh, sw, ph, pw) <= 0:
        raise ValueError("invalid frame shape")
    result = []
    for mask in masks:
        if mask.shape != (sh, sw) or mask.dtype != np.uint8:
            raise ValueError("mask is not an 8-bit source-size image")
        y, x = np.nonzero(mask == 255)
        if len(x) < MIN_VISIBLE_PIXELS:
            continue
        x1, x2 = int(x.min()), int(x.max()) + 1
        y1, y2 = int(y.min()), int(y.max()) + 1
        if min(x2-x1, y2-y1) < MIN_BOX_SIDE:
            continue
        result.append([
            x1 * pw / sw, y1 * ph / sh, x2 * pw / sw, y2 * ph / sh,
            ORACLE_CONFIDENCE, 0.0,
        ])
    # Object order is a purely spatial order, never the synthetic actor ID.
    result.sort(key=lambda box: (box[0], box[1]))
    return np.asarray(result, dtype=np.float32).reshape(-1, 6)


def render_oracle_masks(frozen: dict, *, arm: str, render_root: Path) -> dict:
    """Rerender exactly the frozen RGB with optional one-hot visible masks."""
    if arm not in ("positive", "control"):
        raise ValueError("unknown physical control arm")
    source = frozen["arms"][arm]
    folder = baseline.RENDERS / source["scene"]
    source_spec = folder / "render-spec.json"
    original_spec = json.loads(source_spec.read_text(encoding="utf-8"))
    original_manifest = folder / "render-manifest.json"
    if sha256(original_manifest.read_bytes()).hexdigest() != source["manifest_sha256"]:
        raise AssertionError("original manifest changed")
    raw = json.loads(original_manifest.read_text(encoding="utf-8"))
    if ro.rendered_frame_set_sha256(folder, raw) != source["frames_sha256"]:
        raise AssertionError("original RGB changed")
    destination = render_root / arm
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    original_spec["output_dir"] = str(destination.resolve())
    original_spec["render_options"] = {"actor_instance_masks": True}
    spec_path = destination / "render-spec.json"
    spec_path.write_text(json.dumps(original_spec, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    ro._run_blender(ro.discover_blender(), spec_path)
    manifest = json.loads((destination / "render-manifest.json").read_text(encoding="utf-8"))
    validation = validate_visible_actor_masks(destination, manifest)
    if ro.rendered_frame_set_sha256(destination, manifest) != source["frames_sha256"]:
        raise AssertionError("mask rendering changed the frozen RGB pixels")
    if manifest["source_frames"] != raw["source_frames"]:
        raise AssertionError("source frame count changed")
    return {"arm": arm, "folder": str(destination),
            "mask_manifest_sha256": sha256((destination / "render-manifest.json").read_bytes()).hexdigest(),
            "visible_instances": validation["visible_actor_camera_frames"],
            "visible_mask_digest": validation["decoded_visible_mask_sha256"],
            "source_rgb_identical": True}


def _oracle_factory(mask_dir: Path, mask_manifest: dict):
    actor_count = int(mask_manifest["actor_count"])
    mask_spec = json.loads((mask_dir / "render-spec.json").read_text(encoding="utf-8"))
    source_shape = (int(mask_spec["height"]), int(mask_spec["width"]))

    def create(config, *, frame_rates):
        from ultralytics.engine.results import Boxes

        stack = create_person_tracker(config, frame_rates=frame_rates)
        tracker = stack.base
        predict_original = tracker.predict_prepared_frames
        index = 0

        def predict(frames):
            nonlocal index
            if len(frames) != 2:
                raise AssertionError("oracle replay requires two camera-local streams")
            if index >= int(mask_manifest["source_frames"]):
                raise AssertionError("model read beyond frozen source")
            originals = predict_original(frames)
            combined = []
            for role, frame, original in zip(
                ("inside", "outside"), frames, originals, strict=True,
            ):
                masks = []
                for actor_index in range(actor_count):
                    path = mask_dir / (
                        f"actor-masks/{role}-{index:04d}-actor-{actor_index:02d}.png"
                    )
                    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                    if mask is None:
                        raise FileNotFoundError(path)
                    masks.append(mask)
                proposals = mask_person_rows(
                    masks, prepared_shape=frame.shape[:2], source_shape=source_shape,
                )
                combined.append(SimpleNamespace(
                    boxes=Boxes(proposals, orig_shape=frame.shape[:2]),
                    auxiliary_rows=getattr(original, "auxiliary_rows", np.empty((0, 6))),
                    names=original.names,
                    keypoints=None,
                    speed=getattr(original, "speed", {}),
                ))
            index += 1
            return combined

        tracker.predict_prepared_frames = predict
        return stack

    return create


def evaluate(source_freeze: Path, family: str, masks_root: Path, result_path: Path) -> dict:
    if result_path.exists():
        raise FileExistsError(result_path)
    source_bytes = source_freeze.read_bytes()
    freeze = json.loads(source_bytes)
    family_rows = [row for row in freeze["groups"] if row["name"] == family]
    if len(family_rows) != 1:
        raise ValueError("unknown frozen physical family")
    family_row = family_rows[0]
    production, detector, pose, passage, _ = ro._model_paths()
    compared = []
    for arm, spec in family_row["arms"].items():
        source_folder = baseline.RENDERS / spec["scene"]
        source_manifest_bytes = (source_folder / "render-manifest.json").read_bytes()
        if sha256(source_manifest_bytes).hexdigest() != spec["manifest_sha256"]:
            raise AssertionError("physical source manifest changed")
        mask_folder = masks_root / arm
        mask_manifest = json.loads((mask_folder / "render-manifest.json").read_text())
        validate_visible_actor_masks(mask_folder, mask_manifest)
        if ro.rendered_frame_set_sha256(mask_folder, mask_manifest) != spec["frames_sha256"]:
            raise AssertionError("oracle masks do not match frozen input RGB")
        truth = [] if spec["truth"] is None else [spec["truth"]]
        sources = {
            "folder": source_folder,
            "manifest": json.loads(source_manifest_bytes),
            "manifest_sha256": spec["manifest_sha256"],
            "pixels_sha256": spec["frames_sha256"],
            "truth": truth,
        }
        original = baseline._replay_one(
            production, passage, pose, case=family, arm=arm,
            variant="p065_original_detector", weights=detector, sources=sources,
        )
        with patch.object(ro, "create_person_tracker", _oracle_factory(mask_folder, mask_manifest)):
            oracle = baseline._replay_one(
                production, passage, pose, case=family, arm=arm,
                variant="perfect_visible_camera_local_boxes", weights=detector,
                sources=sources,
            )
        for field in ("source_rgb_sha256", "source_manifest_sha256", "actor_truth"):
            if original[field] != oracle[field]:
                raise AssertionError(f"oracle comparison changed {field}")
        compared.append({"arm": arm, "original": original, "oracle_visible_person": oracle})
    totals = {
        name: {key: sum(row[name]["actor_credit"][key] for row in compared)
               for key in ("tp", "fp", "fn")}
        for name in ("original", "oracle_visible_person")
    }
    result = {
        "kind": "synthetic_perfect_visible_person_detector_upper_bound_for_unchanged_P065",
        "source_freeze_sha256": sha256(source_bytes).hexdigest(),
        "family": family,
        "min_visible_pixels": MIN_VISIBLE_PIXELS,
        "min_box_side": MIN_BOX_SIDE,
        "oracle_confidence": ORACLE_CONFIDENCE,
        "one_camera_only": True,
        "camera_cross_identity_link": False,
        "physical_actor_id_passed_to_tracker": False,
        "original_auxiliary_proposals_preserved": True,
        "counts": totals,
        "rows": compared,
        "production_action": "none_keep_P065",
        "limitations": "Synthetic perfect segmentation-derived detector boxes; unreachable with real perception and not school accuracy. Intended to locate the remaining tracking/event bottleneck.",
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-freeze", type=Path, required=True)
    parser.add_argument("--family", type=str, required=True)
    parser.add_argument("--mask-root", type=Path, required=True)
    parser.add_argument("--render-masks", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    frozen = json.loads(args.source_freeze.read_text(encoding="utf-8"))
    group = next((item for item in frozen["groups"] if item["name"] == args.family), None)
    if group is None:
        parser.error("unknown family")
    if args.render_masks:
        for arm in ("positive", "control"):
            print(json.dumps(render_oracle_masks(group, arm=arm,
                                                 render_root=args.mask_root)), flush=True)
    else:
        if args.output is None:
            parser.error("evaluation requires --output")
        print(json.dumps(evaluate(args.source_freeze, args.family,
                                  args.mask_root, args.output)["counts"]), flush=True)


if __name__ == "__main__":
    main()
