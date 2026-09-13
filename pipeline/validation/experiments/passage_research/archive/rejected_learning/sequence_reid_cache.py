"""Build deterministic PersonViT caches from two-camera re-ID sequences.

This is a research-only bridge from preregistered sequence datasets such as
i-LIDS-VID into the appearance-cache contract consumed by passage transfer
evaluation. Selection is fixed by a JSON plan before embeddings are computed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from smartcampus.person.archive.personvit_encoder import PersonViTEncoder


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sample_evenly(paths: Sequence[Path], count: int) -> list[Path]:
    if count <= 0:
        raise ValueError("frame count must be positive")
    if len(paths) < count:
        raise ValueError(f"need {count} frames, found {len(paths)}")
    if count == 1:
        return [paths[len(paths) // 2]]
    indices = np.linspace(0, len(paths) - 1, count).round().astype(int)
    return [paths[int(index)] for index in indices]


def select_two_camera_sequence_identities(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Select exact two-camera sequence frames from a frozen plan."""

    root = Path(plan["dataset_root"])
    cameras = [str(value) for value in plan["camera_dirs"]]
    if len(cameras) != 2 or cameras[0] == cameras[1]:
        raise RuntimeError("sequence re-ID cache requires exactly two distinct camera_dirs")
    rule = dict(plan["selection_rule"])
    identity_pattern = re.compile(str(rule.get("identity_regex") or r"^person(?P<id>\d+)$"))
    image_glob = str(rule.get("image_glob") or "*.png")
    frames_per_camera = int(rule["frames_per_camera"])
    identity_count = int(rule["identity_count"])
    minimum_person_id = int(rule.get("minimum_person_id", 1))
    maximum_person_id = (
        None if rule.get("maximum_person_id") is None else int(rule["maximum_person_id"])
    )
    if minimum_person_id <= 0:
        raise RuntimeError("minimum_person_id must be positive")
    if maximum_person_id is not None and maximum_person_id < minimum_person_id:
        raise RuntimeError("maximum_person_id must be >= minimum_person_id")
    if str(rule.get("frame_sampling") or "") != "evenly_spaced_filename_order":
        raise RuntimeError("unsupported sequence frame_sampling rule")

    excluded = {int(value) for value in rule.get("exclude_person_ids", ())}
    identities_by_id: dict[int, str] = {}
    first_camera = root / cameras[0]
    if not first_camera.is_dir():
        raise RuntimeError(f"sequence camera directory is missing: {first_camera}")
    for path in first_camera.iterdir():
        if not path.is_dir():
            continue
        match = identity_pattern.match(path.name)
        if match is None or match.end() != len(path.name):
            continue
        person_id = int(match.group("id"))
        if (
            person_id >= minimum_person_id
            and (maximum_person_id is None or person_id <= maximum_person_id)
            and person_id not in excluded
        ):
            identities_by_id[person_id] = path.name

    selected: list[dict[str, Any]] = []
    for person_id, identity_dir in sorted(identities_by_id.items()):
        camera_images: list[list[str]] = []
        eligible = True
        for camera in cameras:
            sequence_dir = root / camera / identity_dir
            paths = sorted(path for path in sequence_dir.glob(image_glob) if path.is_file())
            if len(paths) < frames_per_camera:
                eligible = False
                break
            sampled = _sample_evenly(paths, frames_per_camera)
            camera_images.append([str(path.relative_to(root)) for path in sampled])
        if not eligible:
            continue
        selected.append(
            {
                "person_id": person_id,
                "identity_dir": identity_dir,
                "camera_ids": [1, 2],
                "camera_dirs": cameras,
                "images": camera_images,
            }
        )
        if len(selected) == identity_count:
            break
    if len(selected) != identity_count:
        raise RuntimeError(
            f"preregistered sequence selection requires {identity_count} identities, "
            f"found {len(selected)}"
        )
    return selected


def _preprocess(path: Path) -> np.ndarray:
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        raise RuntimeError(f"could not read sequence re-ID image {path}")
    crop = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    crop = cv2.resize(crop, (128, 256), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    crop = (crop / 255.0 - 0.5) / 0.5
    return np.transpose(crop, (2, 0, 1))


def _embed_paths(
    encoder: PersonViTEncoder,
    paths: Sequence[Path],
    *,
    batch_size: int,
) -> np.ndarray:
    result = np.empty((len(paths), 384), dtype=np.float32)
    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start : start + batch_size]
        batch = np.asarray([_preprocess(path) for path in batch_paths], dtype=np.float32)
        embedded = np.asarray(
            encoder.session.run(["embeddings"], {"images": batch})[0],
            dtype=np.float32,
        )
        embedded /= np.maximum(np.linalg.norm(embedded, axis=1, keepdims=True), 1e-12)
        result[start : start + len(batch_paths)] = embedded
    return result


def build(
    *,
    plan_path: Path,
    model_path: Path,
    output_npz: Path,
    output_manifest: Path,
    batch_size: int,
) -> dict[str, Any]:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    selected = select_two_camera_sequence_identities(plan)
    root = Path(plan["dataset_root"])
    frames_per_camera = int(plan["selection_rule"]["frames_per_camera"])
    ordered_paths = [
        root / image_name
        for item in selected
        for images in item["images"]
        for image_name in images
    ]
    encoder = PersonViTEncoder(model_path)
    flat = _embed_paths(encoder, ordered_paths, batch_size=batch_size)
    embeddings = flat.reshape(len(selected), 2, frames_per_camera, 384)

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        embeddings=embeddings,
        person_ids=np.asarray([item["person_id"] for item in selected], dtype=np.int32),
        camera_ids=np.asarray([item["camera_ids"] for item in selected], dtype=np.int16),
    )
    manifest_identities = []
    for item in selected:
        manifest_item = dict(item)
        manifest_item["image_sha256"] = [
            [_sha256(root / image_name) for image_name in images]
            for images in item["images"]
        ]
        manifest_identities.append(manifest_item)
    manifest = {
        "schema_version": 1,
        "builder": {
            "path": str(Path(__file__)),
            "sha256": _sha256(Path(__file__)),
        },
        "selection_plan": str(plan_path),
        "selection_plan_sha256": _sha256(plan_path),
        "dataset": str(plan["dataset_name"]),
        "dataset_root": str(root),
        "identity_count": len(selected),
        "frames_per_camera": frames_per_camera,
        "embedding_shape": list(embeddings.shape),
        "model": encoder.metadata,
        "model_sha256": _sha256(model_path),
        "npz_sha256": _sha256(output_npz),
        "identities": manifest_identities,
        "batch_size": batch_size,
    }
    output_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-npz", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    report = build(
        plan_path=args.plan,
        model_path=args.model,
        output_npz=args.output_npz,
        output_manifest=args.output_manifest,
        batch_size=args.batch_size,
    )
    print(
        json.dumps(
            {
                "identity_count": report["identity_count"],
                "embedding_shape": report["embedding_shape"],
                "first_person_id": report["identities"][0]["person_id"],
                "last_person_id": report["identities"][-1]["person_id"],
                "npz_sha256": report["npz_sha256"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
