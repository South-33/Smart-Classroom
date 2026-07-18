from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Iterable

import joblib
import numpy as np
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from smartcampus.entry_classifier import (  # noqa: E402
    FEATURE_NAMES,
    POLICY_PARAM_NAMES,
    default_hybrid_policy,
    features_from_sample,
    hybrid_policy_report,
    load_samples_jsonl,
    matrix_from_samples,
    policy_from_payload,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate the entry classifier decision policy for zero-error committed decisions."
    )
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "output" / "entry_classifier" / "entry_classifier.joblib")
    parser.add_argument("--calibration-samples", type=Path, required=True)
    parser.add_argument("--eval-samples", type=Path)
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "output" / "entry_classifier" / "policy_tune_report.json")
    parser.add_argument("--updated-model", type=Path, help="Optional output model payload with the selected recommended policy.")
    parser.add_argument("--max-errors", type=int, default=0)
    parser.add_argument("--holdout-fraction", type=float, default=0.25)
    parser.add_argument("--split-seed", type=int, default=301)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--latency-samples", type=int, default=96)
    parser.add_argument("--entry-thresholds", default="0.97,0.98,0.985,0.99,0.992,0.995,0.997,0.998,0.999")
    parser.add_argument("--not-entry-thresholds", default="0.001,0.003,0.005,0.01,0.02,0.03,0.05,0.07")
    parser.add_argument("--min-visible-ratios", default="0.10,0.20,0.30")
    parser.add_argument("--entry-min-visible-tail-ratios", default="0.10,0.20,0.30")
    parser.add_argument("--entry-min-peak-areas", default="0.05,0.08,0.10,0.12,0.15,0.20")
    parser.add_argument("--entry-floor-margins", default="-1.80,-1.50,-1.20,-1.00,-0.80,-0.60,-0.40")
    parser.add_argument("--not-entry-visible-ratios", default="0.90,0.95,0.98")
    parser.add_argument("--not-entry-tail-areas", default="0.03,0.05,0.08")
    parser.add_argument("--not-entry-peak-retentions", default="0.75,0.85,0.90")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_payload = joblib.load(args.model)
    frame_width = int(model_payload.get("frame_width") or 1280)
    frame_height = int(model_payload.get("frame_height") or 720)

    calibration_samples = load_samples_jsonl(args.calibration_samples)
    calibration_features, calibration_labels = matrix_from_samples(
        calibration_samples,
        frame_width=frame_width,
        frame_height=frame_height,
    )
    calibration_features, calibration_labels = _holdout_slice(
        calibration_features,
        calibration_labels,
        holdout_fraction=args.holdout_fraction,
        seed=args.split_seed,
    )
    calibration_probabilities = model_payload["model"].predict_proba(calibration_features)[:, 1]

    eval_features = eval_labels = eval_probabilities = None
    if args.eval_samples:
        eval_samples = load_samples_jsonl(args.eval_samples)
        eval_features, eval_labels = matrix_from_samples(
            eval_samples,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        eval_probabilities = model_payload["model"].predict_proba(eval_features)[:, 1]
    else:
        eval_samples = []

    base_policy = policy_from_payload(model_payload)
    base_calibration_report = hybrid_policy_report(
        calibration_labels,
        calibration_probabilities,
        calibration_features,
        **base_policy,
    )
    base_eval_report = (
        None
        if eval_features is None or eval_labels is None or eval_probabilities is None
        else hybrid_policy_report(eval_labels, eval_probabilities, eval_features, **base_policy)
    )

    search_started = time.perf_counter()
    candidates = list(_iter_policy_grid(args))
    top, selected = _search_policies(
        labels=calibration_labels,
        probabilities=calibration_probabilities,
        features=calibration_features,
        policies=candidates,
        max_errors=args.max_errors,
        top_k=max(1, args.top_k),
    )
    search_seconds = time.perf_counter() - search_started

    selected_policy = selected["policy"]
    selected_calibration_report = _without_policy(selected)
    selected_eval_report = (
        None
        if eval_features is None or eval_labels is None or eval_probabilities is None
        else hybrid_policy_report(eval_labels, eval_probabilities, eval_features, **selected_policy)
    )
    top_with_eval = []
    for row in top:
        policy = row["policy"]
        eval_report = (
            None
            if eval_features is None or eval_labels is None or eval_probabilities is None
            else hybrid_policy_report(eval_labels, eval_probabilities, eval_features, **policy)
        )
        top_with_eval.append({**_without_policy(row), "policy": policy, "eval_report": eval_report})

    latency_report = _latency_report(
        model_payload=model_payload,
        samples=calibration_samples,
        features=calibration_features,
        policy=selected_policy,
        frame_width=frame_width,
        frame_height=frame_height,
        limit=max(1, args.latency_samples),
    )

    report = {
        "goalpost": {
            "false_entry_decisions": 0,
            "false_not_entry_decisions": 0,
            "minimum_decided_coverage": 0.80,
            "max_classifier_ms_per_completed_track": 1.0,
            "fallback": "return unknown and reconcile with inside-camera evidence",
        },
        "model": str(args.model),
        "calibration_samples": str(args.calibration_samples),
        "eval_samples": None if not args.eval_samples else str(args.eval_samples),
        "calibration_count": int(calibration_labels.shape[0]),
        "eval_count": None if eval_labels is None else int(eval_labels.shape[0]),
        "holdout_fraction": args.holdout_fraction,
        "split_seed": args.split_seed,
        "max_errors": args.max_errors,
        "searched_policy_count": len(candidates),
        "search_seconds": round(search_seconds, 4),
        "base_policy": base_policy,
        "base_calibration_report": base_calibration_report,
        "base_eval_report": base_eval_report,
        "selected_policy": selected_policy,
        "selected_calibration_report": selected_calibration_report,
        "selected_eval_report": selected_eval_report,
        "production_ready": _production_ready(selected_eval_report, latency_report),
        "latency": latency_report,
        "top_calibration_policies": top_with_eval,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.updated_model:
        updated_payload = dict(model_payload)
        for name, value in selected_policy.items():
            updated_payload[f"recommended_{name}"] = float(value)
        updated_payload["policy_calibration_report"] = {
            "report": str(args.report),
            "selected_calibration_report": selected_calibration_report,
            "selected_eval_report": selected_eval_report,
            "production_ready": report["production_ready"],
        }
        args.updated_model.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(updated_payload, args.updated_model)

    print(
        "selected "
        f"coverage={selected_calibration_report['coverage']} errors={selected_calibration_report['errors']} "
        f"eval={None if selected_eval_report is None else selected_eval_report} "
        f"latency_single_ms={latency_report['single_predict_policy_ms_per_track']}"
    )


def _holdout_slice(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    holdout_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if holdout_fraction <= 0.0 or holdout_fraction >= 1.0:
        return features, labels
    indices = np.arange(labels.shape[0])
    _, holdout_indices = train_test_split(
        indices,
        test_size=holdout_fraction,
        random_state=seed,
        stratify=labels,
    )
    return features[holdout_indices], labels[holdout_indices]


def _float_values(raw: str) -> list[float]:
    return [float(value.strip()) for value in raw.split(",") if value.strip()]


def _iter_policy_grid(args: argparse.Namespace) -> Iterable[dict[str, float]]:
    for entry_threshold in _float_values(args.entry_thresholds):
        for not_entry_threshold in _float_values(args.not_entry_thresholds):
            if not_entry_threshold >= entry_threshold:
                continue
            for min_visible_ratio in _float_values(args.min_visible_ratios):
                for entry_min_visible_tail_ratio in _float_values(args.entry_min_visible_tail_ratios):
                    for entry_min_peak_area in _float_values(args.entry_min_peak_areas):
                        for entry_min_floor_commit_margin in _float_values(args.entry_floor_margins):
                            for not_entry_visible_ratio in _float_values(args.not_entry_visible_ratios):
                                for not_entry_tail_area in _float_values(args.not_entry_tail_areas):
                                    for not_entry_peak_retention in _float_values(args.not_entry_peak_retentions):
                                        yield {
                                            "entry_threshold": entry_threshold,
                                            "not_entry_threshold": not_entry_threshold,
                                            "min_visible_ratio": min_visible_ratio,
                                            "entry_min_visible_tail_ratio": entry_min_visible_tail_ratio,
                                            "entry_min_peak_area": entry_min_peak_area,
                                            "entry_min_floor_commit_margin": entry_min_floor_commit_margin,
                                            "not_entry_visible_ratio": not_entry_visible_ratio,
                                            "not_entry_tail_area": not_entry_tail_area,
                                            "not_entry_peak_retention": not_entry_peak_retention,
                                        }


def _search_policies(
    *,
    labels: np.ndarray,
    probabilities: np.ndarray,
    features: np.ndarray,
    policies: list[dict[str, float]],
    max_errors: int,
    top_k: int,
) -> tuple[list[dict], dict]:
    cols = _feature_columns(features)
    best_allowed: dict | None = None
    best_any: dict | None = None
    top: list[dict] = []
    for policy in policies:
        report = _policy_report_fast(labels, probabilities, cols, policy)
        row = {"policy": policy, **report}
        if best_any is None or _is_better_any(row, best_any):
            best_any = row
        if report["errors"] <= max_errors:
            if best_allowed is None or _is_better_allowed(row, best_allowed):
                best_allowed = row
            top.append(row)
            top.sort(key=lambda item: (float(item["coverage"]), -int(item["errors"]), int(item["entry_predictions"])), reverse=True)
            del top[top_k:]
    if best_allowed is None:
        best_allowed = best_any
    if best_allowed is None:
        fallback = default_hybrid_policy()
        best_allowed = {"policy": fallback, **_policy_report_fast(labels, probabilities, cols, fallback)}
    return top, best_allowed


def _feature_columns(features: np.ndarray) -> dict[str, np.ndarray]:
    indices = {name: index for index, name in enumerate(FEATURE_NAMES)}
    return {
        "visible_ratio": features[:, indices["visible_ratio"]],
        "visible_tail_ratio": features[:, indices["visible_tail_ratio"]],
        "max_area": features[:, indices["max_area"]],
        "floor_max_commit_margin": features[:, indices["floor_max_commit_margin"]],
        "floor_tail_commit_ratio": features[:, indices["floor_tail_commit_ratio"]],
        "floor_last_committed": features[:, indices["floor_last_committed"]],
        "area_tail_mean": features[:, indices["area_tail_mean"]],
        "area_peak_to_last": features[:, indices["area_peak_to_last"]],
    }


def _policy_report_fast(
    labels: np.ndarray,
    probabilities: np.ndarray,
    cols: dict[str, np.ndarray],
    policy: dict[str, float],
) -> dict[str, float | int]:
    enough_visible = cols["visible_ratio"] >= policy["min_visible_ratio"]
    entry_mask = (
        (probabilities >= policy["entry_threshold"])
        & (cols["visible_tail_ratio"] >= policy["entry_min_visible_tail_ratio"])
        & (cols["max_area"] >= policy["entry_min_peak_area"])
        & (cols["floor_max_commit_margin"] > policy["entry_min_floor_commit_margin"])
    )
    not_entry_domain_mask = (
        (cols["visible_ratio"] >= policy["not_entry_visible_ratio"])
        & (cols["floor_tail_commit_ratio"] <= 0.0)
        & (cols["floor_last_committed"] <= 0.0)
        & (
            (cols["area_tail_mean"] >= policy["not_entry_tail_area"])
            | (cols["area_peak_to_last"] <= policy["not_entry_peak_retention"])
        )
    )
    not_entry_mask = (probabilities <= policy["not_entry_threshold"]) | not_entry_domain_mask
    conflict = entry_mask & not_entry_mask
    entry_decided = enough_visible & entry_mask & ~conflict
    not_entry_decided = enough_visible & not_entry_mask & ~conflict
    decided = entry_decided | not_entry_decided
    entry_false = int((entry_decided & (labels == 0)).sum())
    not_entry_false = int((not_entry_decided & (labels == 1)).sum())
    errors = entry_false + not_entry_false
    total = int(labels.shape[0])
    return {
        "coverage": round(float(decided.sum()) / max(1, total), 6),
        "errors": errors,
        "entry_predictions": int(entry_decided.sum()),
        "entry_false": entry_false,
        "not_entry_predictions": int(not_entry_decided.sum()),
        "not_entry_false": not_entry_false,
        "unknown": int((~decided).sum()),
    }


def _is_better_allowed(row: dict, best: dict) -> bool:
    return (
        float(row["coverage"]),
        -int(row["errors"]),
        int(row["entry_predictions"]),
        int(row["not_entry_predictions"]),
    ) > (
        float(best["coverage"]),
        -int(best["errors"]),
        int(best["entry_predictions"]),
        int(best["not_entry_predictions"]),
    )


def _is_better_any(row: dict, best: dict) -> bool:
    return (
        -int(row["errors"]),
        float(row["coverage"]),
        int(row["entry_predictions"]),
        int(row["not_entry_predictions"]),
    ) > (
        -int(best["errors"]),
        float(best["coverage"]),
        int(best["entry_predictions"]),
        int(best["not_entry_predictions"]),
    )


def _without_policy(row: dict) -> dict:
    return {key: value for key, value in row.items() if key != "policy"}


def _latency_report(
    *,
    model_payload: dict,
    samples: list[dict],
    features: np.ndarray,
    policy: dict[str, float],
    frame_width: int,
    frame_height: int,
    limit: int,
) -> dict[str, float | int]:
    model = model_payload["model"]
    sample_subset = samples[: min(limit, len(samples))]
    feature_subset = features[: min(limit, features.shape[0])]
    if not sample_subset or feature_subset.size == 0:
        return {
            "samples": 0,
            "feature_ms_per_track": 0.0,
            "single_predict_policy_ms_per_track": 0.0,
            "batch_predict_policy_ms_per_track": 0.0,
        }

    started = time.perf_counter()
    for sample in sample_subset:
        features_from_sample(sample, frame_width=frame_width, frame_height=frame_height)
    feature_seconds = time.perf_counter() - started

    model.predict_proba(feature_subset[:1])
    started = time.perf_counter()
    for row in feature_subset:
        probability = model.predict_proba(row.reshape(1, -1))[:, 1]
        hybrid_policy_report([1], probability, row.reshape(1, -1), **policy)
    single_seconds = time.perf_counter() - started

    started = time.perf_counter()
    probabilities = model.predict_proba(feature_subset)[:, 1]
    hybrid_policy_report(np.ones(feature_subset.shape[0], dtype=np.int64), probabilities, feature_subset, **policy)
    batch_seconds = time.perf_counter() - started

    count = len(sample_subset)
    return {
        "samples": count,
        "feature_ms_per_track": round((feature_seconds / max(1, count)) * 1000.0, 6),
        "single_predict_policy_ms_per_track": round((single_seconds / max(1, count)) * 1000.0, 6),
        "batch_predict_policy_ms_per_track": round((batch_seconds / max(1, feature_subset.shape[0])) * 1000.0, 6),
    }


def _production_ready(eval_report: dict | None, latency_report: dict[str, float | int]) -> bool:
    if eval_report is None:
        return False
    return (
        int(eval_report["entry_false"]) == 0
        and int(eval_report["not_entry_false"]) == 0
        and float(eval_report["coverage"]) >= 0.80
        and float(latency_report["single_predict_policy_ms_per_track"]) <= 1.0
    )


if __name__ == "__main__":
    main()
