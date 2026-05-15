from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.backends.factory import create_face_embedder  # noqa: E402
from smartcampus.config import load_config_payload  # noqa: E402
from smartcampus.face_quality import FaceQualityGate  # noqa: E402


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _iter_sources(paths: list[Path]) -> Iterable[Path]:
    for path in paths:
        if path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.suffix.lower() in IMAGE_SUFFIXES or child.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}:
                    yield child
        else:
            yield path


def _iter_frames(path: Path, *, every: int, max_frames: int | None) -> Iterable[tuple[int, np.ndarray]]:
    if path.suffix.lower() in IMAGE_SUFFIXES:
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is not None:
            yield 0, frame
        return

    cap = cv2.VideoCapture(str(path))
    try:
        index = 0
        emitted = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if index % every == 0:
                yield index, frame
                emitted += 1
                if max_frames is not None and emitted >= max_frames:
                    break
            index += 1
    finally:
        cap.release()


def _full_landmarks(det: object) -> np.ndarray | None:
    landmarks = getattr(det, "landmarks", None)
    if landmarks is None:
        return None
    return np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)


def _safe_name(path: Path, frame_index: int) -> str:
    return f"{path.stem}_f{frame_index:06d}"


def _write_crop(out_dir: Path, name: str, crop: np.ndarray) -> str | None:
    if crop.size == 0:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{name}.jpg"
    cv2.imwrite(str(target), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return str(target)


def _row_from_result(
    *,
    source: Path,
    frame_index: int,
    stage: str,
    rejection: str | None,
    quality: object | None,
    crop_path: str | None,
    embedding_norm: float | None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "source": str(source),
        "frame_index": frame_index,
        "stage": stage,
        "det_rejection": rejection,
        "crop_path": crop_path,
        "embedding_norm": embedding_norm,
    }
    if quality is None:
        row.update(
            {
                "quality_passed": False,
                "usable_for_liveness": False,
                "usable_for_face_id": False,
                "quality_score": None,
                "quality_reasons": rejection or "detect_failed",
            }
        )
        return row
    row.update(
        {
            "quality_passed": bool(quality.passed),
            "usable_for_liveness": bool(quality.usable_for_liveness),
            "usable_for_face_id": bool(quality.usable_for_face_id),
            "quality_score": quality.quality_score,
            "quality_reasons": "|".join(quality.reasons),
        }
    )
    row.update(quality.metrics)
    return row


def run(
    *,
    inputs: list[Path],
    config_path: Path,
    output_dir: Path,
    every: int,
    max_frames_per_source: int | None,
    export_crops: bool,
    embed_accepted: bool,
) -> dict[str, Any]:
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    config = load_config_payload(payload)
    embedder = create_face_embedder(config)
    if not hasattr(embedder, "detect_best"):
        raise RuntimeError("Face quality calibration currently requires a detect_best()-capable face backend.")
    gate = FaceQualityGate(config.face_quality)

    rows: list[dict[str, Any]] = []
    source_stats: dict[str, Counter[str]] = defaultdict(Counter)
    reason_counts: Counter[str] = Counter()

    crops_root = output_dir / "crops"
    for source in _iter_sources(inputs):
        source_key = str(source)
        for frame_index, frame in _iter_frames(source, every=every, max_frames=max_frames_per_source):
            source_stats[source_key]["frames"] += 1
            det, rejection = embedder.detect_best(frame)
            if det is None:
                source_stats[source_key]["detect_failed"] += 1
                rows.append(
                    _row_from_result(
                        source=source,
                        frame_index=frame_index,
                        stage="detect_failed",
                        rejection=rejection,
                        quality=None,
                        crop_path=None,
                        embedding_norm=None,
                    )
                )
                reason_counts[rejection or "detect_failed"] += 1
                continue

            quality = gate.evaluate(
                frame=frame,
                face_bbox=det.bbox,
                face_crop=det.crop,
                landmarks=_full_landmarks(det),
            )
            source_stats[source_key]["quality_runs"] += 1
            if quality.usable_for_face_id:
                source_stats[source_key]["accepted"] += 1
                bucket = Path("accepted")
            else:
                source_stats[source_key]["rejected"] += 1
                bucket = Path("rejected") / Path(quality.reasons[0] if quality.reasons else "low_quality_score")
                for reason in quality.reasons or ["low_quality_score"]:
                    reason_counts[reason] += 1

            name = _safe_name(source, frame_index)
            crop_path = None
            if export_crops:
                crop_path = _write_crop(crops_root / bucket, name, det.crop)

            embedding_norm = None
            if embed_accepted and quality.usable_for_face_id:
                observation = embedder.embed_detection(det)
                embedding_norm = float(np.linalg.norm(observation.embedding))

            rows.append(
                _row_from_result(
                    source=source,
                    frame_index=frame_index,
                    stage="accepted" if quality.usable_for_face_id else "quality_rejected",
                    rejection=None,
                    quality=quality,
                    crop_path=crop_path,
                    embedding_norm=embedding_norm,
                )
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "face_quality_metrics.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    csv_path = output_dir / "face_quality_metrics.csv"
    fieldnames = sorted({key for row in rows for key in row})
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    total_quality = sum(counter["quality_runs"] for counter in source_stats.values())
    total_accepted = sum(counter["accepted"] for counter in source_stats.values())
    total_rejected = sum(counter["rejected"] for counter in source_stats.values())
    summary = {
        "config": {
            "face_quality": asdict(config.face_quality),
        },
        "totals": {
            "sources": len(source_stats),
            "frames": sum(counter["frames"] for counter in source_stats.values()),
            "quality_runs": total_quality,
            "accepted": total_accepted,
            "rejected": total_rejected,
            "pass_rate": None if total_quality == 0 else round(total_accepted / total_quality, 4),
        },
        "reason_counts": dict(reason_counts.most_common()),
        "per_source": {
            source: {
                **dict(counter),
                "pass_rate": None if counter["quality_runs"] == 0 else round(counter["accepted"] / counter["quality_runs"], 4),
            }
            for source, counter in source_stats.items()
        },
        "outputs": {
            "jsonl": str(jsonl_path),
            "csv": str(csv_path),
            "crops": str(crops_root) if export_crops else None,
        },
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export face crop quality metrics and accepted/rejected examples for threshold tuning."
    )
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "config.json")
    parser.add_argument("--input", type=Path, action="append", required=True, help="Image/video/folder to sample.")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "output" / "face_quality_calibration")
    parser.add_argument("--every", type=int, default=15, help="Sample every Nth video frame.")
    parser.add_argument("--max-frames-per-source", type=int, default=300)
    parser.add_argument("--no-crops", action="store_true", help="Do not export accepted/rejected crop images.")
    parser.add_argument("--embed-accepted", action="store_true", help="Run AdaFace on accepted crops and record embedding norm.")
    args = parser.parse_args()

    summary = run(
        inputs=args.input,
        config_path=args.config,
        output_dir=args.output_dir,
        every=max(1, int(args.every)),
        max_frames_per_source=max(1, int(args.max_frames_per_source)) if args.max_frames_per_source else None,
        export_crops=not args.no_crops,
        embed_accepted=bool(args.embed_accepted),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
