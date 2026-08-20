"""Archived face-quality threshold measurement tool."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[5]
SRC_DIR = ROOT_DIR / "pipeline" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.runtime.backends import create_face_embedder  # noqa: E402
from smartcampus.config import load_config_payload  # noqa: E402
from smartcampus.face.face_quality import FaceQualityGate  # noqa: E402
from smartcampus.face.identity import EnrollmentRegistry  # noqa: E402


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
    match: object | None = None,
    target_label: str | None = None,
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
                "usable_for_face_id": False,
                "quality_score": None,
                "quality_reasons": rejection or "detect_failed",
            }
        )
        return row
    row.update(
        {
            "quality_passed": bool(quality.passed),
            "usable_for_face_id": bool(quality.usable_for_face_id),
            "quality_score": quality.quality_score,
            "quality_reasons": "|".join(quality.reasons),
        }
    )
    row.update(quality.metrics)
    if match is not None:
        accepted_label = getattr(match, "accepted_label", None)
        best_label = getattr(match, "best_label", None)
        row.update(
            {
                "match_status": getattr(match, "status", None),
                "match_best_label": best_label,
                "match_best_score": getattr(match, "best_score", None),
                "match_second_label": getattr(match, "second_label", None),
                "match_second_score": getattr(match, "second_score", None),
                "match_score_margin": getattr(match, "score_margin", None),
                "match_accepted_label": accepted_label,
                "target_label": target_label,
                "target_match": bool(target_label and accepted_label == target_label),
                "wrong_match": bool(accepted_label and target_label and accepted_label != target_label),
            }
        )
    return row


def _metric_quality_decision(row: dict[str, Any], config: object) -> tuple[bool, list[str], float]:
    def ramp(value: float, reject: float, good: float) -> float:
        if good <= reject:
            return 1.0 if value >= good else 0.0
        return max(0.0, min(1.0, (value - reject) / (good - reject)))

    def inverse_ramp(value: float, good_max: float, reject: float) -> float:
        if reject <= good_max:
            return 1.0 if value <= good_max else 0.0
        return max(0.0, min(1.0, 1.0 - ((value - good_max) / (reject - good_max))))

    def exposure_score(mean_luma: float, low: float, high: float) -> float:
        if mean_luma < low:
            return ramp(mean_luma, 0.0, low)
        if mean_luma > high:
            return inverse_ramp(mean_luma, high, 255.0)
        center = (low + high) / 2.0
        half = max(1.0, (high - low) / 2.0)
        return max(0.0, min(1.0, 1.0 - (abs(mean_luma - center) / (half * 1.4))))

    reasons: list[str] = []
    min_face_side = float(row.get("min_face_side_px") or 0.0)
    eye_distance = row.get("inter_eye_distance_px")
    eye_distance = None if eye_distance in {None, ""} else float(eye_distance)
    nose_offset_ratio = row.get("nose_offset_ratio")
    nose_offset_ratio = None if nose_offset_ratio in {None, ""} else float(nose_offset_ratio)
    landmark_spread_ratio = row.get("landmark_spread_ratio")
    landmark_spread_ratio = None if landmark_spread_ratio in {None, ""} else float(landmark_spread_ratio)
    edge_touch_ratio = float(row.get("edge_touch_ratio") or 0.0)
    laplacian_var = float(row.get("laplacian_var") or 0.0)
    mean_luma = float(row.get("mean_luma") or 0.0)
    contrast_std = float(row.get("contrast_std") or 0.0)
    black_clip_ratio = float(row.get("black_clip_ratio") or 0.0)
    white_clip_ratio = float(row.get("white_clip_ratio") or 0.0)
    entropy = float(row.get("entropy") or 0.0)

    if min_face_side < config.min_face_box_px:
        reasons.append("face_too_small")
    if eye_distance is None or eye_distance < config.min_inter_eye_distance_px:
        reasons.append("eyes_too_close")
    if landmark_spread_ratio is None or landmark_spread_ratio < 0.16:
        reasons.append("bad_landmarks")
    if nose_offset_ratio is not None and nose_offset_ratio > config.max_nose_offset_ratio:
        reasons.append("profile_or_cheek")
    if edge_touch_ratio > config.max_crop_edge_touch_ratio:
        reasons.append("crop_cut_off")
    if laplacian_var < config.blur_laplacian_reject_below:
        reasons.append("blurry")
    if mean_luma > config.mean_luma_reject_above or white_clip_ratio > config.white_clip_ratio_reject_above:
        reasons.append("overexposed")
    if contrast_std < config.contrast_std_reject_below:
        reasons.append("low_contrast")
    if entropy < config.entropy_reject_below:
        reasons.append("low_entropy")
    if (
        mean_luma < config.mean_luma_reject_below
        and contrast_std < config.contrast_std_reject_below
        and entropy < config.entropy_reject_below
    ) or (
        black_clip_ratio > config.black_clip_ratio_reject_above
        and contrast_std < config.contrast_std_good_above
    ):
        reasons.append("too_dark_flat")

    scores = [
        ramp(min_face_side, config.min_face_box_px, config.min_face_box_px * 2.0),
        ramp(float(eye_distance or 0.0), config.min_inter_eye_distance_px, config.min_inter_eye_distance_px * 2.0),
        inverse_ramp(float(nose_offset_ratio or 0.0), config.max_nose_offset_ratio, config.max_nose_offset_ratio * 1.7),
        inverse_ramp(edge_touch_ratio, config.max_crop_edge_touch_ratio, min(1.0, config.max_crop_edge_touch_ratio * 3.0 + 0.02)),
        ramp(laplacian_var, config.blur_laplacian_reject_below, config.blur_laplacian_good_above),
        exposure_score(mean_luma, config.mean_luma_reject_below, config.mean_luma_reject_above),
        ramp(contrast_std, config.contrast_std_reject_below, config.contrast_std_good_above),
        ramp(entropy, config.entropy_reject_below, config.entropy_good_above),
        inverse_ramp(black_clip_ratio, config.black_clip_ratio_reject_above, 1.0),
        inverse_ramp(white_clip_ratio, config.white_clip_ratio_reject_above, 1.0),
    ]
    quality_score = round(float(sum(scores) / len(scores)), 4)
    hard_reasons = {
        "face_too_small",
        "eyes_too_close",
        "bad_landmarks",
        "profile_or_cheek",
        "crop_cut_off",
        "blurry",
        "too_dark_flat",
        "overexposed",
    }
    passed = not any(reason in hard_reasons for reason in reasons)
    passed = passed and quality_score >= config.min_quality_score_for_face_id
    if not passed and not reasons:
        reasons.append("low_quality_score")
    return passed, reasons, quality_score


def _sweep_thresholds(rows: list[dict[str, Any]], base_config: object, target_label: str | None) -> list[dict[str, Any]]:
    matched_rows = [row for row in rows if row.get("quality_score") is not None and row.get("match_status")]
    if not matched_rows:
        return []
    total_target = sum(1 for row in matched_rows if row.get("match_accepted_label") == target_label) if target_label else 0
    total_non_target = len(matched_rows) - total_target if target_label else 0
    candidates: list[dict[str, Any]] = []
    for blur_reject in (3.0, 3.5, 4.0, 5.0, 8.0, 12.0):
        for blur_good in (35.0, 45.0, 60.0, 80.0):
            if blur_good < blur_reject:
                continue
            for nose_ratio in (0.58, 0.75, 0.9, 1.2):
                for min_eye in (16.0, 20.0, 24.0):
                    for min_score in (0.45, 0.5, 0.55, 0.6):
                        cfg = replace(
                            base_config,
                            blur_laplacian_reject_below=blur_reject,
                            blur_laplacian_good_above=blur_good,
                            max_nose_offset_ratio=nose_ratio,
                            min_inter_eye_distance_px=min_eye,
                            min_quality_score_for_face_id=min_score,
                        )
                        pass_rows = []
                        reject_rows = []
                        reasons = Counter()
                        for row in matched_rows:
                            passed, row_reasons, _score = _metric_quality_decision(row, cfg)
                            if passed:
                                pass_rows.append(row)
                            else:
                                reject_rows.append(row)
                                for reason in row_reasons:
                                    reasons[reason] += 1
                        kept_target = sum(1 for row in pass_rows if row.get("match_accepted_label") == target_label) if target_label else 0
                        kept_wrong = sum(1 for row in pass_rows if row.get("wrong_match")) if target_label else 0
                        kept_non_target = len(pass_rows) - kept_target if target_label else 0
                        target_recall = None if not total_target else kept_target / total_target
                        non_target_reject_rate = None if not total_non_target else (total_non_target - kept_non_target) / total_non_target
                        call_reduction = len(reject_rows) / len(matched_rows)
                        objective = call_reduction
                        if target_label and target_recall is not None:
                            objective = (target_recall * 2.0) + (non_target_reject_rate or 0.0) - (kept_wrong * 0.25)
                        candidates.append(
                            {
                                "blur_laplacian_reject_below": blur_reject,
                                "blur_laplacian_good_above": blur_good,
                                "max_nose_offset_ratio": nose_ratio,
                                "min_inter_eye_distance_px": min_eye,
                                "min_quality_score_for_face_id": min_score,
                                "passed": len(pass_rows),
                                "rejected": len(reject_rows),
                                "call_reduction": round(call_reduction, 4),
                                "kept_target": kept_target if target_label else None,
                                "target_recall": None if target_recall is None else round(target_recall, 4),
                                "kept_wrong": kept_wrong if target_label else None,
                                "non_target_reject_rate": None if non_target_reject_rate is None else round(non_target_reject_rate, 4),
                                "top_reject_reasons": dict(reasons.most_common(5)),
                                "objective": round(objective, 4),
                            }
                        )
    return sorted(candidates, key=lambda item: item["objective"], reverse=True)[:20]


def run(
    *,
    inputs: list[Path],
    config_path: Path,
    output_dir: Path,
    every: int,
    max_frames_per_source: int | None,
    export_crops: bool,
    embed_accepted: bool,
    match_all: bool,
    target_label: str | None,
) -> dict[str, Any]:
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    config = load_config_payload(payload)
    embedder = create_face_embedder(config)
    if not hasattr(embedder, "detect_best"):
        raise RuntimeError("Face quality calibration currently requires a detect_best()-capable face backend.")
    gate = FaceQualityGate(config.face_quality)
    store = None
    if match_all:
        registry = EnrollmentRegistry.load(
            ROOT_DIR / "data" / "runtime" / "enrollment_registry.json"
        )
        store = registry.get_store(embedder.backend_id)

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
            match = None
            if match_all or (embed_accepted and quality.usable_for_face_id):
                observation = embedder.embed_detection(det)
                embedding_norm = float(np.linalg.norm(observation.embedding))
                if store is not None:
                    match = store.match(
                        observation.embedding,
                        config.face.match_threshold,
                        getattr(embedder, "backend_id", config.model.face_backend),
                    )

            rows.append(
                _row_from_result(
                    source=source,
                    frame_index=frame_index,
                    stage="accepted" if quality.usable_for_face_id else "quality_rejected",
                    rejection=None,
                    quality=quality,
                    crop_path=crop_path,
                    embedding_norm=embedding_norm,
                    match=match,
                    target_label=target_label,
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
    matched_rows = [row for row in rows if row.get("match_status")]
    target_rows = [row for row in matched_rows if target_label and row.get("match_accepted_label") == target_label]
    wrong_rows = [row for row in matched_rows if row.get("wrong_match")]
    current_pass_matched = [row for row in matched_rows if row.get("usable_for_face_id")]
    current_reject_matched = [row for row in matched_rows if not row.get("usable_for_face_id")]
    threshold_sweep = _sweep_thresholds(rows, config.face_quality, target_label) if match_all else []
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
        "match_summary": {
            "enabled": bool(match_all),
            "target_label": target_label,
            "embedded": len(matched_rows),
            "target_matches": len(target_rows),
            "wrong_matches": len(wrong_rows),
            "current_gate_passed_embedded": len(current_pass_matched),
            "current_gate_rejected_embedded": len(current_reject_matched),
            "current_gate_kept_target": sum(1 for row in current_pass_matched if target_label and row.get("match_accepted_label") == target_label),
            "current_gate_rejected_target": sum(1 for row in current_reject_matched if target_label and row.get("match_accepted_label") == target_label),
            "current_gate_kept_wrong": sum(1 for row in current_pass_matched if row.get("wrong_match")),
        },
        "threshold_sweep_top": threshold_sweep,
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
    parser.add_argument("--match-all", action="store_true", help="Run embedding + enrollment match on every detected crop, including quality rejects.")
    parser.add_argument("--target-label", default=None, help="Expected identity label for this calibration run, e.g. South.")
    args = parser.parse_args()

    summary = run(
        inputs=args.input,
        config_path=args.config,
        output_dir=args.output_dir,
        every=max(1, int(args.every)),
        max_frames_per_source=max(1, int(args.max_frames_per_source)) if args.max_frames_per_source else None,
        export_crops=not args.no_crops,
        embed_accepted=bool(args.embed_accepted),
        match_all=bool(args.match_all),
        target_label=args.target_label,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
