"""Build a preregistered Market-1501 appearance cache excluding prior transfer IDs."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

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


def _excluded_person_ids(plan: dict[str, Any]) -> set[int]:
    excluded: set[int] = set()
    for source in plan["exclude_manifests"]:
        path = Path(source["path"])
        if _sha256(path) != str(source["sha256"]):
            raise RuntimeError(f"exclusion manifest hash changed: {path}")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        excluded.update(int(item["person_id"]) for item in manifest["identities"])
    return excluded


def _select(plan: dict[str, Any]) -> list[dict[str, Any]]:
    root = Path(plan["dataset_root"])
    rule = plan["selection_rule"]
    frames_per_camera = int(rule["require_frames_per_camera"])
    count = int(rule["take_first_n_eligible_after_exclusion"])
    excluded = _excluded_person_ids(plan)

    by_identity: dict[int, dict[int, list[Path]]] = defaultdict(lambda: defaultdict(list))
    for path in sorted(root.glob("*.jpg")):
        match = _MARKET_NAME.match(path.name)
        if match is None:
            continue
        person_id = int(match.group("pid"))
        if person_id <= 0 or person_id in excluded:
            continue
        camera_id = int(match.group("camera"))
        by_identity[person_id][camera_id].append(path)

    selected: list[dict[str, Any]] = []
    for person_id, camera_map in sorted(by_identity.items()):
        cameras = [
            camera_id
            for camera_id, paths in sorted(camera_map.items())
            if len(paths) >= frames_per_camera
        ]
        if len(cameras) < 2:
            continue
        chosen = cameras[:2]
        selected.append(
            {
                "person_id": person_id,
                "camera_ids": chosen,
                "images": [
                    [path.name for path in sorted(camera_map[camera_id])[:frames_per_camera]]
                    for camera_id in chosen
                ],
            }
        )
        if len(selected) == count:
            break
    if len(selected) != count:
        raise RuntimeError(f"preregistered selection requires {count} identities, found {len(selected)}")
    return selected


def _preprocess(path: Path) -> np.ndarray:
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        raise RuntimeError(f"could not read Market image {path}")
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
    selected = _select(plan)
    root = Path(plan["dataset_root"])
    frames_per_camera = int(plan["selection_rule"]["require_frames_per_camera"])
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
    np.savez_compressed(
        output_npz,
        embeddings=embeddings,
        person_ids=np.asarray([item["person_id"] for item in selected], dtype=np.int32),
        camera_ids=np.asarray([item["camera_ids"] for item in selected], dtype=np.int16),
    )
    manifest = {
        "schema_version": 1,
        "selection_plan": str(plan_path),
        "selection_plan_sha256": _sha256(plan_path),
        "dataset": "Market-1501 bounding_box_test",
        "dataset_root": str(root),
        "identity_count": len(selected),
        "frames_per_camera": frames_per_camera,
        "embedding_shape": list(embeddings.shape),
        "model": encoder.metadata,
        "model_sha256": _sha256(model_path),
        "npz_sha256": _sha256(output_npz),
        "identities": selected,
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
