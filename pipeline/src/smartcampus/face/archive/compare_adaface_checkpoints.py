"""Archived checkpoint comparison kept for reproducing old AdaFace decisions."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import statistics

import cv2
import numpy as np
import torch

from smartcampus.face.adaface_embedder import AdaFaceEmbedder
from smartcampus.face.adaface_net import build_model
from smartcampus.config import load_config


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_MODELS = {
    "ms1mv2": ROOT / "pipeline/src/smartcampus/face/models/adaface_ir101_ms1mv2.pt",
    "webface12m": ROOT / "pipeline/src/smartcampus/face/models/adaface_ir101_webface12m.pt",
}


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare compatible AdaFace IR101 checkpoints on identical SCRFD-aligned crops."
    )
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "output/adaface_checkpoint_comparison.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--model", action="append", metavar="NAME=PATH")
    return parser.parse_args()


def _fixtures() -> list[dict[str, str]]:
    fixtures: list[dict[str, str]] = []
    smey_dir = ROOT / "output/smey_enrollment_debug"
    for image_path in sorted(smey_dir.glob("frame_*.jpg")):
        fixtures.append(
            {
                "subject": "smey",
                "role": "gallery" if image_path.name == "frame_00.jpg" else "probe",
                "path": str(image_path),
                "scenario": image_path.stem,
            }
        )

    manifest_path = ROOT / "data/evaluation/liveness/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for item in manifest["fixtures"]:
        subject = item.get("subject")
        if item.get("label") != "live" or subject not in {"operator", "reference"}:
            continue
        filename = item["file"]
        if subject == "operator":
            role = "gallery" if filename in {
                "real webcam frontal neutral.png",
                "real human frontal screenshot.png",
            } else "probe"
        else:
            role = "gallery"
        fixtures.append(
            {
                "subject": subject,
                "role": role,
                "path": str(manifest_path.parent / filename),
                "scenario": item.get("pose", item.get("scenario", filename)),
            }
        )
    return fixtures


def _aligned_crops(fixtures: list[dict[str, str]], config_path: Path) -> tuple[list[dict], list[dict]]:
    config = load_config(config_path)
    detector = AdaFaceEmbedder(
        det_size=config.model.face_det_size,
        providers=config.model.face_providers,
        model_path=str(DEFAULT_MODELS["ms1mv2"]),
        face_config=config.face,
    )
    accepted: list[dict] = []
    rejected: list[dict] = []
    try:
        for fixture in fixtures:
            frame = cv2.imread(fixture["path"], cv2.IMREAD_COLOR)
            if frame is None:
                rejected.append({**fixture, "reason": "image could not be decoded"})
                continue
            detection, reason = detector.detect_best(frame)
            if detection is None:
                rejected.append({**fixture, "reason": reason or "no usable face"})
                continue
            accepted.append({**fixture, "aligned": detection.aligned.copy()})
    finally:
        detector.close()
        del detector
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return accepted, rejected


def _load_checkpoint(path: Path, device: torch.device) -> torch.nn.Module:
    state = torch.load(path, map_location="cpu", weights_only=True)
    model_state = {key[4:]: value for key, value in state.items() if key.startswith("net.")}
    if not model_state:
        model_state = state
    model = build_model("ir_101")
    missing, unexpected = model.load_state_dict(model_state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"{path} is not a compatible IR101 checkpoint "
            f"(missing={len(missing)}, unexpected={len(unexpected)})"
        )
    return model.eval().to(device)


def _embed(model: torch.nn.Module, crops: list[np.ndarray], device: torch.device) -> np.ndarray:
    batch = torch.stack(
        [torch.from_numpy(np.ascontiguousarray(crop.transpose(2, 0, 1))) for crop in crops]
    ).to(device=device, dtype=torch.float32)
    batch = (batch / 255.0 - 0.5) / 0.5
    for _ in range(2):
        with torch.inference_mode(), torch.autocast("cuda", enabled=device.type == "cuda"):
            model(batch)
    with torch.inference_mode(), torch.autocast("cuda", enabled=device.type == "cuda"):
        embeddings, _ = model(batch)
    values = embeddings.detach().cpu().float().numpy()
    values /= np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)
    return values


def _percentile(values: list[float], percentile: float) -> float | None:
    return None if not values else float(np.percentile(values, percentile))


def _evaluate(fixtures: list[dict], embeddings: np.ndarray) -> dict:
    subjects = [item["subject"] for item in fixtures]
    roles = [item["role"] for item in fixtures]
    genuine: list[float] = []
    impostor: list[float] = []
    for left in range(len(fixtures)):
        for right in range(left + 1, len(fixtures)):
            score = float(embeddings[left] @ embeddings[right])
            (genuine if subjects[left] == subjects[right] else impostor).append(score)

    galleries: dict[str, np.ndarray] = {}
    for subject in sorted(set(subjects)):
        indices = [i for i, value in enumerate(subjects) if value == subject and roles[i] == "gallery"]
        if not indices:
            continue
        galleries[subject] = embeddings[indices]

    probes: list[dict] = []
    for index, fixture in enumerate(fixtures):
        if fixture["role"] != "probe":
            continue
        scores = {
            subject: float(np.max(gallery @ embeddings[index]))
            for subject, gallery in galleries.items()
        }
        ranking = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        margin = ranking[0][1] - ranking[1][1]
        probes.append(
            {
                "subject": fixture["subject"],
                "scenario": fixture["scenario"],
                "predicted": ranking[0][0],
                "correct": ranking[0][0] == fixture["subject"],
                "accepted_current_policy": ranking[0][1] >= 0.5 and margin >= 0.06,
                "correct_score": scores[fixture["subject"]],
                "best_impostor_score": max(
                    score for subject, score in scores.items() if subject != fixture["subject"]
                ),
                "margin": scores[fixture["subject"]]
                - max(score for subject, score in scores.items() if subject != fixture["subject"]),
            }
        )

    thresholds = np.linspace(-0.25, 0.95, 1201)
    best = None
    for threshold in thresholds:
        tar = sum(score >= threshold for score in genuine) / max(len(genuine), 1)
        far = sum(score >= threshold for score in impostor) / max(len(impostor), 1)
        balanced = (tar + (1.0 - far)) / 2.0
        candidate = (balanced, -far, tar, float(threshold))
        if best is None or candidate > best:
            best = candidate

    assert best is not None
    return {
        "pair_verification": {
            "genuine_pairs": len(genuine),
            "impostor_pairs": len(impostor),
            "genuine_min": min(genuine) if genuine else None,
            "genuine_median": statistics.median(genuine) if genuine else None,
            "impostor_p95": _percentile(impostor, 95),
            "impostor_max": max(impostor) if impostor else None,
            "strict_separation_gap": (
                min(genuine) - max(impostor) if genuine and impostor else None
            ),
            "best_small_set_threshold": best[3],
            "best_small_set_tar": best[2],
            "best_small_set_far": -best[1],
            "at_current_threshold_0_5": {
                "tar": sum(score >= 0.5 for score in genuine) / max(len(genuine), 1),
                "far": sum(score >= 0.5 for score in impostor) / max(len(impostor), 1),
            },
        },
        "frontal_gallery_challenge": {
            "correct": sum(item["correct"] for item in probes),
            "total": len(probes),
            "rank1": sum(item["correct"] for item in probes) / max(len(probes), 1),
            "correctly_accepted_current_policy": sum(
                item["correct"] and item["accepted_current_policy"] for item in probes
            ),
            "median_margin": statistics.median(item["margin"] for item in probes) if probes else None,
            "probes": probes,
        },
    }


def main() -> None:
    args = _arguments()
    models = dict(DEFAULT_MODELS)
    if args.model:
        models = {}
        for value in args.model:
            name, separator, path = value.partition("=")
            if not separator:
                raise SystemExit(f"Invalid --model {value!r}; expected NAME=PATH")
            models[name] = Path(path)
    for path in models.values():
        if not path.exists():
            raise SystemExit(f"Missing checkpoint: {path}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    fixtures, rejected = _aligned_crops(_fixtures(), args.config)
    if len({item["subject"] for item in fixtures}) < 2:
        raise SystemExit("Need at least two subjects with detected faces")
    crops = [item.pop("aligned") for item in fixtures]
    results = {}
    for name, path in models.items():
        model = _load_checkpoint(path, device)
        embeddings = _embed(model, crops, device)
        results[name] = {
            "checkpoint": str(path),
            "batch_size": len(crops),
            **_evaluate(fixtures, embeddings),
        }
        del model, embeddings
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    payload = {
        "device": str(device),
        "accepted_fixtures": fixtures,
        "rejected_fixtures": rejected,
        "limitations": [
            "This is a small directional test, not a production FAR calibration.",
            "Smey images share one enrollment session and may overstate generalization.",
            "SCRFD detection and alignment are held identical across checkpoints.",
        ],
        "models": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
