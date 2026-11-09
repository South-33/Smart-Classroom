"""Validate renderer-owned visible-person masks before synthetic fitting.

The actor ID exists only in synthetic render truth. Production Passage never
matches a real identity across cameras. A mask records pixels actually visible
in one camera, not an imagined amodal person behind walls or other people.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np


def validate_visible_actor_masks(folder: Path, manifest: Mapping[str, Any]) -> dict:
    """Fail closed for missing, overlapping, mislabeled or unowned pixels."""
    if manifest.get("mask_semantics") != "visible_actor_one_hot_aov_threshold_without_amodal_fill":
        raise ValueError("source has no declared visible-actor mask semantics")
    actor_rows = list(manifest.get("actors") or ())
    actors = [str(row["actor_id"]) for row in actor_rows]
    frames = int(manifest.get("source_frames") or 0)
    if not actors or len(set(actors)) != len(actors) or frames < 2:
        raise ValueError("invalid actors or source clock")
    expected = {
        (role, frame, index)
        for role in ("inside", "outside")
        for frame in range(frames)
        for index in range(len(actors))
    }
    masks = {}
    for row in manifest.get("actor_masks") or ():
        role = str(row.get("role"))
        frame = int(row["source_frame"])
        actor_index = int(row["actor_index"])
        key = role, frame, actor_index
        if key not in expected or key in masks or row.get("actor_id") != actors[actor_index]:
            raise ValueError(f"invalid actor mask binding: {key}")
        path = Path(str(row["path"]))
        if path.is_absolute() or ".." in path.parts or path.suffix.lower() != ".png":
            raise ValueError("mask path must stay inside the rendered source")
        masks[key] = path
    if set(masks) != expected:
        raise ValueError(f"missing actor masks: {len(expected - set(masks))}")

    image_paths = {}
    for row in manifest.get("images") or ():
        key = str(row["role"]), int(row["source_frame"])
        if key in image_paths:
            raise ValueError(f"duplicate RGB frame: {key}")
        path = Path(str(row["path"]))
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("RGB path must stay inside the rendered source")
        image_paths[key] = path
    if len(image_paths) != 2 * frames:
        raise ValueError("incomplete paired RGB source")
    timeline = list(manifest.get("samples") or ())
    if len(timeline) != frames:
        raise ValueError("mask physical timeline does not match RGB frames")

    digest = sha256()
    visible = clipped = foreground_pixels = 0
    boxes = []
    for frame in range(frames):
        sample = timeline[frame]
        presence = {str(item["actor_id"]): bool(item["actor_present"])
                    for item in sample["actors"]}
        if set(presence) != set(actors):
            raise ValueError("actor-presence truth is incomplete")
        for role in ("inside", "outside"):
            image = cv2.imread(str(folder / image_paths[(role, frame)]), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"RGB frame missing: {role}/{frame}")
            occupancy = np.zeros(image.shape[:2], dtype=np.uint8)
            for index, actor_id in enumerate(actors):
                mask = cv2.imread(str(folder / masks[(role, frame, index)]), cv2.IMREAD_GRAYSCALE)
                if mask is None or mask.shape != occupancy.shape:
                    raise ValueError(f"mask absent or shape differs: {role}/{frame}/{actor_id}")
                if np.any((mask != 0) & (mask != 255)):
                    raise ValueError("actor mask must be a binary visible-pixel mask")
                foreground = mask == 255
                if np.any(foreground & (occupancy > 0)):
                    raise ValueError("multiple physical actors own the same visible pixel")
                if not presence[actor_id] and foreground.any():
                    raise ValueError("absent physical actor produced foreground pixels")
                occupancy[foreground] = 1
                digest.update(f"{frame}:{role}:{index}:{actor_id}:".encode("utf-8"))
                digest.update(mask.tobytes())
                y, x = np.nonzero(foreground)
                if len(x) == 0:
                    continue
                visible += 1
                foreground_pixels += len(x)
                x1, x2 = int(x.min()), int(x.max()) + 1
                y1, y2 = int(y.min()), int(y.max()) + 1
                edge = (x1 == 0 or y1 == 0 or x2 == occupancy.shape[1]
                        or y2 == occupancy.shape[0])
                clipped += int(edge)
                boxes.append({
                    "role": role, "source_frame": frame, "actor_index": index,
                    "bbox_xyxy_exclusive": [x1, y1, x2, y2],
                    "visible_pixels": len(x), "image_edge_clipped": edge,
                })
    return {
        "kind": "renderer_visible_instance_mask_integrity_v1",
        "actor_count": len(actors),
        "source_frames": frames,
        "paired_rgb_frames": 2 * frames,
        "actor_mask_files": len(expected),
        "visible_actor_camera_frames": visible,
        "edge_clipped_visible_instances": clipped,
        "foreground_pixels": foreground_pixels,
        "decoded_visible_mask_sha256": digest.hexdigest(),
        "visible_boxes": boxes,
    }
