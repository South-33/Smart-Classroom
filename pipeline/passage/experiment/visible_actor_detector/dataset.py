"""Synthetic-only partial-person detector dataset from actor-owned RGB masks.

Train/validation families and source manifests are bound before rendering; no
reviewed school pixels, labels, camera identities or production services are
used for fitting. The target is a single per-camera person class.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import cv2

from pipeline.passage.training.actor_masks import validate_visible_actor_masks
from pipeline.passage.training.rendered_observation import (
    _run_blender, discover_blender, rendered_frame_set_sha256,
)


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/training/output/rendered-observation"
OUTPUT = Path(__file__).with_name("output")
SELECTION = (
    ("crowded", "rendered-crowded-close-edge-fidelity-v3-scientific-2026119251", "train"),
    ("p034-near", "doorway-flow-alias-v2-2026111917", "train"),
    ("p034-sweep", "doorway-flow-alias-v2-2026111929", "train"),
    ("p034-route1", "doorway-causal-fresh-2026112101", "train"),
    ("p034-route2", "doorway-causal-fresh-2026112117", "val"),
)
MIN_VISIBLE_PIXELS = 64
MIN_BOX_SIDE_PIXELS = 8
TRAIN_WIDTH, TRAIN_HEIGHT = 640, 360


def _hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def freeze(path: Path) -> dict:
    if path.exists():
        raise FileExistsError(path)
    rows = []
    for family, source_root, split in SELECTION:
        for arm in ("positive", "control"):
            folder = SOURCE / f"{source_root}-{arm}" if source_root.startswith("rendered-") else SOURCE / source_root / arm
            source = folder / "render-spec.json"
            manifest_path = folder / "render-manifest.json"
            data = json.loads(source.read_text(encoding="utf-8"))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if data.get("schema_version") != 2 or len(data.get("actors") or ()) < 2:
                raise ValueError(f"training source is not a multi-actor world: {folder}")
            if manifest["spec_sha256"] != _hash(source):
                raise AssertionError(f"source spec hash changed: {folder}")
            rows.append({
                "family": family, "arm": arm, "split": split,
                "source_name": str(folder.relative_to(SOURCE)).replace("\\", "/"),
                "source_spec_sha256": _hash(source),
                "source_manifest_sha256": _hash(manifest_path),
                "source_rgb_sha256": rendered_frame_set_sha256(folder, manifest),
                "source_frames": manifest["source_frames"],
                "actor_count": len(data["actors"]),
            })
    report = {
        "kind": "synthetic_visible_person_mask_detector_train_val_freeze_v1",
        "source_selection": "Four training physical families plus one disjoint validation family, each with a matched positive/control arm; selected before detector fine-tuning or validation predictions",
        "class_names": ["person"],
        "source_rgb_size": [TRAIN_WIDTH, TRAIN_HEIGHT],
        "min_visible_pixels": MIN_VISIBLE_PIXELS,
        "min_box_side_pixels": MIN_BOX_SIDE_PIXELS,
        "source_renderer_sha256": _hash(ROOT / "pipeline/passage/training/rendered_observation_blender.py"),
        "actor_mask_validator_sha256": _hash(ROOT / "pipeline/passage/training/actor_masks.py"),
        "sources": rows,
        "production_action": "none_keep_P065",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def _source_folder(item: dict) -> Path:
    folder = SOURCE / item["source_name"]
    if _hash(folder / "render-spec.json") != item["source_spec_sha256"]:
        raise AssertionError(f"source spec changed: {folder}")
    if _hash(folder / "render-manifest.json") != item["source_manifest_sha256"]:
        raise AssertionError(f"source manifest changed: {folder}")
    return folder


def render_and_assemble(freeze_path: Path, target: Path) -> dict:
    if target.exists():
        raise FileExistsError(target)
    before = freeze_path.read_bytes()
    frozen = json.loads(before)
    if frozen.get("kind") != "synthetic_visible_person_mask_detector_train_val_freeze_v1":
        raise ValueError("invalid dataset source freeze")
    if _hash(ROOT / "pipeline/passage/training/rendered_observation_blender.py") != frozen["source_renderer_sha256"]:
        raise AssertionError("mask renderer changed after selection freeze")
    if _hash(ROOT / "pipeline/passage/training/actor_masks.py") != frozen["actor_mask_validator_sha256"]:
        raise AssertionError("mask validator changed after selection freeze")
    blender = discover_blender()
    target.mkdir(parents=True, exist_ok=False)
    count = {"train": 0, "val": 0}
    labels_written = 0
    retained = []
    for item in frozen["sources"]:
        source = _source_folder(item)
        new_scene = target / "renders" / item["family"] / item["arm"]
        new_scene.mkdir(parents=True, exist_ok=False)
        spec = json.loads((source / "render-spec.json").read_text(encoding="utf-8"))
        spec["output_dir"] = str(new_scene.resolve())
        spec["width"] = TRAIN_WIDTH
        spec["height"] = TRAIN_HEIGHT
        spec["render_options"] = {"actor_instance_masks": True}
        mask_spec = new_scene / "render-spec.json"
        mask_spec.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _run_blender(blender, mask_spec)
        manifest = json.loads((new_scene / "render-manifest.json").read_text(encoding="utf-8"))
        validation = validate_visible_actor_masks(new_scene, manifest)
        if validation["source_frames"] != item["source_frames"]:
            raise AssertionError("render changed source-frame count")
        if tuple((TRAIN_WIDTH, TRAIN_HEIGHT)) == tuple(
            [int(json.loads((source / "render-spec.json").read_text())["width"]),
             int(json.loads((source / "render-spec.json").read_text())["height"])]
        ):
            if rendered_frame_set_sha256(new_scene, manifest) != item["source_rgb_sha256"]:
                raise AssertionError("mask compositor altered original RGB source pixels")
        by_image = {}
        for row in validation["visible_boxes"]:
            if (row["visible_pixels"] < MIN_VISIBLE_PIXELS
                or min(row["bbox_xyxy_exclusive"][2] - row["bbox_xyxy_exclusive"][0],
                       row["bbox_xyxy_exclusive"][3] - row["bbox_xyxy_exclusive"][1])
                    < MIN_BOX_SIDE_PIXELS):
                continue
            by_image.setdefault((row["role"], row["source_frame"]), []).append(row)
        split = item["split"]
        img_dir = target / "images" / split
        labels = target / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for image in manifest["images"]:
            role, frame = image["role"], int(image["source_frame"])
            name = f"{item['family']}-{item['arm']}-{role}-{frame:04d}"
            origin = new_scene / image["path"]
            destination = img_dir / f"{name}.png"
            os.link(origin, destination)
            lines = []
            for row in by_image.get((role, frame), ()):
                x1, y1, x2, y2 = row["bbox_xyxy_exclusive"]
                center_x = (x1 + x2) / (2.0 * TRAIN_WIDTH)
                center_y = (y1 + y2) / (2.0 * TRAIN_HEIGHT)
                box_width = (x2 - x1) / TRAIN_WIDTH
                box_height = (y2 - y1) / TRAIN_HEIGHT
                lines.append(f"0 {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f}")
            (labels / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="ascii")
            count[split] += 1
            labels_written += len(lines)
        retained.append({
            "family": item["family"], "split": split, "arm": item["arm"],
            "source_manifest_sha256": item["source_manifest_sha256"],
            "mask_spec_sha256": _hash(mask_spec),
            "source_rgb_sha256": rendered_frame_set_sha256(new_scene, manifest),
            "visible_mask_digest": validation["decoded_visible_mask_sha256"],
            "visible_labels_written": sum(
                len(by_image.get((row["role"], int(row["source_frame"])), ()))
                for row in manifest["images"]
            ),
        })
        print(f"rendered_dataset {item['family']}/{item['arm']} {validation['actor_mask_files']} masks", flush=True)
    yaml_path = target / "data.yaml"
    yaml_path.write_text(
        f"path: {target.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n",
        encoding="utf-8",
    )
    report = {
        "kind": "synthetic_visible_actor_person_detector_dataset_v1",
        "source_freeze_sha256": sha256(before).hexdigest(),
        "image_counts": count,
        "person_labels": labels_written,
        "source_rows": retained,
        "real_training_data": False,
        "identity_matching": False,
        "production_action": "none_keep_P065",
    }
    (target / "dataset-manifest.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--source-freeze", type=Path)
    parser.add_argument("--dataset", type=Path, default=OUTPUT / "dataset")
    args = parser.parse_args()
    if bool(args.freeze) == bool(args.source_freeze):
        parser.error("choose either --freeze or --source-freeze")
    if args.freeze:
        report = freeze(args.freeze)
    else:
        report = render_and_assemble(args.source_freeze, args.dataset)
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("sources", "source_rows")}), flush=True)


if __name__ == "__main__":
    main()
