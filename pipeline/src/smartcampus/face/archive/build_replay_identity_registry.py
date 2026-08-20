"""Archived helper for building a disposable replay identity registry.

This is intentionally an offline/replay helper. It never touches the production
registry and is useful when a local checkout contains enrollment source images
but not the Jetson runtime registry.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import cv2

from smartcampus.runtime.backends import create_face_embedder
from smartcampus.config import load_config
from smartcampus.face.identity import (
    EnrollmentRegistry,
    EnrollmentSample,
    EnrollmentStore,
    build_embedding_model_manifest,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_manifest_hash(paths: list[Path]) -> str:
    payload = "\n".join(f"{path.name}:{_sha256(path)}" for path in paths)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    paths = sorted(args.images.glob("*.jpg"))
    if not paths:
        raise RuntimeError(f"No .jpg enrollment images found in {args.images}")

    embedder = create_face_embedder(config)
    samples: list[EnrollmentSample] = []
    source_manifest_hash = _source_manifest_hash(paths)
    try:
        for frame_index, path in enumerate(paths):
            image = cv2.imread(str(path))
            if image is None:
                raise RuntimeError(f"Unable to read enrollment image: {path}")
            result = embedder.best_face(image)
            if result.observation is None:
                raise RuntimeError(
                    f"No usable face in {path.name}: {result.rejection_reason}"
                )
            observation = result.observation
            samples.append(
                EnrollmentSample(
                    embedding=observation.embedding,
                    quality_score=None,
                    embedding_norm=observation.embedding_norm,
                    pose_bucket=(
                        None
                        if observation.pose is None
                        else getattr(observation.pose, "bucket", None)
                    ),
                    face_size=max(
                        observation.bbox[2] - observation.bbox[0],
                        observation.bbox[3] - observation.bbox[1],
                    ),
                    frame_index=frame_index,
                    face_confidence=observation.confidence,
                    blur_score=observation.blur_score,
                    brightness_score=observation.brightness_score,
                    bucket=(
                        None
                        if observation.pose is None
                        else getattr(observation.pose, "bucket", None)
                    ),
                    source_session_id=args.images.name,
                    source_object_key=path.name,
                    source_sha256=_sha256(path),
                    source_media_manifest_hash=source_manifest_hash,
                )
            )
    finally:
        embedder.close()

    model_manifest = build_embedding_model_manifest(
        backend_namespace=embedder.backend_id,
        model_path=embedder.model_path,
        embedding_dimension=int(samples[0].embedding.shape[0]),
        source_media_manifest_hash=source_manifest_hash,
    )
    store = EnrollmentStore(
        embedding_backend=embedder.backend_id,
        model_manifest=model_manifest,
    )
    store.upsert_samples(args.label, samples, embedder.backend_id)
    registry = EnrollmentRegistry({embedder.backend_id: store})
    registry.save(args.output)
    print(f"wrote {args.output} ({len(samples)} samples, label={args.label})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
