"""Build deterministic real-image appearance caches for passage transfer tests.

This module is research-only. It never changes production recognition or
tracking. The output deliberately carries the exact source-image manifest so a
passage evaluation cannot silently change its appearance identities or camera
views between runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from smartcampus.person.archive.personvit_encoder import PersonViTEncoder


_MARKET_NAME = re.compile(r"^(?P<pid>-?\d+)_c(?P<camera>\d+)")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_market_identities(
    root: Path,
    *,
    skip_positive_identities: int,
    eligible_offset: int = 0,
    count: int,
    frames_per_camera: int,
) -> list[dict[str, Any]]:
    """Select deterministic post-prefix Market identities with two rich views."""

    by_identity: dict[int, dict[int, list[Path]]] = defaultdict(lambda: defaultdict(list))
    for path in sorted(root.glob("*.jpg")):
        match = _MARKET_NAME.match(path.name)
        if match is None:
            continue
        person_id = int(match.group("pid"))
        if person_id <= 0:
            continue
        camera_id = int(match.group("camera"))
        by_identity[person_id][camera_id].append(path)

    positive_ids = sorted(by_identity)
    if skip_positive_identities < 0 or skip_positive_identities >= len(positive_ids):
        raise ValueError("skip_positive_identities is outside the available Market IDs")
    eligible: list[dict[str, Any]] = []
    for person_id in positive_ids[skip_positive_identities:]:
        cameras = [
            camera_id
            for camera_id, paths in sorted(by_identity[person_id].items())
            if len(paths) >= frames_per_camera
        ]
        if len(cameras) < 2:
            continue
        chosen = cameras[:2]
        eligible.append(
            {
                "person_id": person_id,
                "camera_ids": chosen,
                "images": [
                    [path.name for path in sorted(by_identity[person_id][camera_id])[:frames_per_camera]]
                    for camera_id in chosen
                ],
            }
        )
    selected = eligible[eligible_offset : eligible_offset + count]
    if len(selected) != count:
        raise RuntimeError(
            f"requested {count} identities at eligible offset {eligible_offset} but only found "
            f"{len(selected)} after the skipped prefix"
        )
    return selected


def _embed_full_person_crop(encoder: PersonViTEncoder, path: Path) -> np.ndarray:
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        raise RuntimeError(f"could not read Market image {path}")
    height, width = frame.shape[:2]
    detection = np.asarray([[width / 2.0, height / 2.0, width, height]], dtype=np.float32)
    return encoder(frame, detection)[0]


def build_market_cache(
    *,
    root: Path,
    model_path: Path,
    output_npz: Path,
    output_manifest: Path,
    skip_positive_identities: int,
    eligible_offset: int,
    count: int,
    frames_per_camera: int,
) -> dict[str, Any]:
    selection = select_market_identities(
        root,
        skip_positive_identities=skip_positive_identities,
        eligible_offset=eligible_offset,
        count=count,
        frames_per_camera=frames_per_camera,
    )
    encoder = PersonViTEncoder(model_path)
    embeddings = np.empty((count, 2, frames_per_camera, 384), dtype=np.float32)
    for identity_index, item in enumerate(selection):
        for camera_index, image_names in enumerate(item["images"]):
            for frame_index, image_name in enumerate(image_names):
                embeddings[identity_index, camera_index, frame_index] = _embed_full_person_crop(
                    encoder, root / image_name
                )

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        embeddings=embeddings,
        person_ids=np.asarray([item["person_id"] for item in selection], dtype=np.int32),
        camera_ids=np.asarray([item["camera_ids"] for item in selection], dtype=np.int16),
    )
    manifest = {
        "schema_version": 1,
        "dataset": "Market-1501 bounding_box_test",
        "dataset_root": str(root),
        "selection_rule": {
            "positive_ids_sorted_ascending": True,
            "skip_positive_identities": skip_positive_identities,
            "eligible_offset": eligible_offset,
            "require_frames_per_camera": frames_per_camera,
            "choose_first_two_eligible_camera_ids": True,
            "choose_first_frames_sorted_by_filename": True,
        },
        "identity_count": count,
        "frames_per_camera": frames_per_camera,
        "embedding_shape": list(embeddings.shape),
        "model": encoder.metadata,
        "model_sha256": _sha256(model_path),
        "npz_sha256": _sha256(output_npz),
        "identities": selection,
    }
    output_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--market-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-npz", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--skip-positive-identities", type=int, default=200)
    parser.add_argument("--eligible-offset", type=int, default=0)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--frames-per-camera", type=int, default=5)
    args = parser.parse_args()
    manifest = build_market_cache(
        root=args.market_root,
        model_path=args.model,
        output_npz=args.output_npz,
        output_manifest=args.output_manifest,
        skip_positive_identities=args.skip_positive_identities,
        eligible_offset=args.eligible_offset,
        count=args.count,
        frames_per_camera=args.frames_per_camera,
    )
    print(
        json.dumps(
            {
                "identity_count": manifest["identity_count"],
                "embedding_shape": manifest["embedding_shape"],
                "model_sha256": manifest["model_sha256"],
                "npz_sha256": manifest["npz_sha256"],
                "first_person_id": manifest["identities"][0]["person_id"],
                "last_person_id": manifest["identities"][-1]["person_id"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
