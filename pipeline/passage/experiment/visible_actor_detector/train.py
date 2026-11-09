"""Synthetic-only YOLO person-detector fine-tuning from renderer-owned masks."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from ultralytics import YOLO

from pipeline.passage.training import rendered_observation as ro


EPOCHS = 22
BATCH = 16
IMAGE_SIDE = 640
LEARNING_RATE = 0.0003
PATIENCE = 8
SEED = 20261109


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    args = parser.parse_args()
    dataset = args.dataset / "dataset-manifest.json"
    expected = json.loads(dataset.read_text(encoding="utf-8"))
    if expected.get("kind") != "synthetic_visible_actor_person_detector_dataset_v1":
        raise ValueError("not a source-bound synthetic actor-mask dataset")
    if expected.get("real_training_data") is not False:
        raise AssertionError("refuse to fit on reviewed real data")
    if args.project.exists():
        raise FileExistsError(args.project)
    _, detector, _, _, _ = ro._model_paths()
    print(json.dumps({
        "dataset_sha256": sha256(dataset.read_bytes()).hexdigest(),
        "detector_sha256": sha256(detector.read_bytes()).hexdigest(),
        "epochs": EPOCHS, "batch": BATCH, "image_side": IMAGE_SIDE,
        "learning_rate": LEARNING_RATE, "patience": PATIENCE, "seed": SEED,
    }), flush=True)
    model = YOLO(str(detector), task="detect")
    model.train(
        data=str((args.dataset / "data.yaml").resolve()),
        epochs=EPOCHS,
        imgsz=IMAGE_SIDE,
        batch=BATCH,
        device=0,
        workers=2,
        optimizer="AdamW",
        lr0=LEARNING_RATE,
        lrf=0.10,
        cos_lr=True,
        patience=PATIENCE,
        seed=SEED,
        deterministic=True,
        mosaic=0.5,
        close_mosaic=5,
        project=str(args.project.parent.resolve()),
        name=args.project.name,
        exist_ok=False,
        cache=False,
        plots=False,
        verbose=False,
    )
    best = args.project / "weights" / "best.pt"
    if not best.is_file():
        raise RuntimeError("training did not produce a best checkpoint")
    print(json.dumps({
        "best": str(best),
        "best_sha256": sha256(best.read_bytes()).hexdigest(),
        "scope": "synthetic_only_production_P065_unchanged",
    }), flush=True)


if __name__ == "__main__":
    main()
