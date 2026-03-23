from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .backends import backend_id_for_name
from .backends.insightface_embedder import InsightFaceEmbedder
from .backends.opencv_sface_embedder import OpenCvSFaceEmbedder
from .config import load_config
from .identity import EnrollmentStore
from .pipeline import DoorwayPipeline
from .utils import cosine_similarity, l2_normalize


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DIRECTORY_ENROLLMENT_DUPLICATE_SIMILARITY = 0.985
DIRECTORY_ENROLLMENT_MAX_SAMPLES = 8


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Doorway access prototype")
    subparsers = parser.add_subparsers(dest="command", required=True)

    enroll = subparsers.add_parser("enroll", help="Create an enrollment file from labeled image folders")
    enroll.add_argument("--input", required=True, help="Folder with one subfolder per identity")
    enroll.add_argument("--output", required=True, help="Output enrollment JSON path")
    enroll.add_argument("--config", default="config.example.json", help="Config JSON path")

    run = subparsers.add_parser("run", help="Run the video or webcam prototype")
    run.add_argument("--source", required=True, help="Video path or webcam index")
    run.add_argument("--config", default="config.example.json", help="Config JSON path")
    run.add_argument("--enrollment", default=None, help="Enrollment JSON path")
    run.add_argument("--output-video", default=None, help="Optional output video path")
    run.add_argument("--events", default=None, help="Optional JSONL event output")
    run.add_argument("--display", action="store_true", help="Display the annotated live view")
    return parser


def enrollment_quality_score(observation) -> float:
    x1, y1, x2, y2 = observation.bbox
    face_size = max(0, min(x2 - x1, y2 - y1))
    size_score = min(1.0, face_size / 140.0)
    confidence_score = max(0.0, min(1.0, (observation.confidence - 0.6) / 0.4))
    blur_score = max(0.0, min(1.0, (observation.blur_score - 60.0) / 120.0))
    brightness_score = max(0.0, 1.0 - (abs(observation.brightness_score - 135.0) / 135.0))
    return confidence_score * 0.3 + blur_score * 0.25 + size_score * 0.25 + brightness_score * 0.2


def curate_directory_embeddings(embeddings: list[tuple[np.ndarray, float]]) -> list[np.ndarray]:
    selected: list[tuple[np.ndarray, float]] = []
    for embedding, quality_score in sorted(embeddings, key=lambda item: item[1], reverse=True):
        if any(cosine_similarity(embedding, existing) >= DIRECTORY_ENROLLMENT_DUPLICATE_SIMILARITY for existing, _ in selected):
            continue
        selected.append((embedding, quality_score))
        if len(selected) >= DIRECTORY_ENROLLMENT_MAX_SAMPLES:
            break

    curated = [np.asarray(embedding, dtype=np.float32) for embedding, _score in selected]
    if len(curated) > 1:
        curated.append(np.asarray(l2_normalize(np.mean(np.stack(curated), axis=0)), dtype=np.float32))
    return curated


def enroll_from_directory(input_dir: str, output_path: str, config_path: str) -> None:
    config = load_config(config_path)
    embedder = (
        OpenCvSFaceEmbedder(
            detector_model=config.model.opencv_face_detector,
            recognizer_model=config.model.opencv_face_recognizer,
            face_config=config.face
        )
        if config.model.face_backend == "opencv_sface"
        else InsightFaceEmbedder(
            det_size=config.model.face_det_size,
            providers=config.model.face_providers,
            face_config=config.face
        )
    )
    store = EnrollmentStore([])

    root = Path(input_dir)
    if not root.exists():
        raise RuntimeError(f"Enrollment directory does not exist: {input_dir}")

    for person_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        embeddings: list[tuple[np.ndarray, float]] = []
        for image_path in sorted(person_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            search_result = embedder.best_face(image)
            observation = search_result.observation
            if observation is None:
                continue
            embeddings.append((observation.embedding, enrollment_quality_score(observation)))

        if embeddings:
            store.add(person_dir.name, curate_directory_embeddings(embeddings), embedder.backend_id)

    if not store.records:
        raise RuntimeError("No valid enrollment faces were found.")

    store.save(output_path)
    print(f"Saved enrollment file to {output_path} with {len(store.records)} identities.")


def run_pipeline(
    source: str,
    config_path: str,
    enrollment_path: str | None,
    output_video: str | None,
    events_path: str | None,
    display: bool
) -> None:
    config = load_config(config_path)
    enrollment_store = EnrollmentStore.load(enrollment_path)
    selected_backend = backend_id_for_name(config.model.face_backend)
    if enrollment_store.records and not enrollment_store.is_compatible_with(selected_backend):
        raise RuntimeError(
            f"Enrollment embeddings use backend '{enrollment_store.embedding_backend}', not '{selected_backend}'"
        )
    pipeline = DoorwayPipeline(config, enrollment_store)
    pipeline.process_source(source, output_video=output_video, events_path=events_path, display=display)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "enroll":
        enroll_from_directory(args.input, args.output, args.config)
        return

    if args.command == "run":
        run_pipeline(
            source=args.source,
            config_path=args.config,
            enrollment_path=args.enrollment,
            output_video=args.output_video,
            events_path=args.events,
            display=args.display
        )
        return

    raise RuntimeError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
