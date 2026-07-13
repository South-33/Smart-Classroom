from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import joblib
from sklearn.metrics import classification_report, confusion_matrix


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from smartcampus.entry_classifier import (  # noqa: E402
    confidence_band_report,
    hybrid_policy_report,
    hybrid_policy_predictions,
    load_samples_jsonl,
    matrix_from_samples,
    policy_from_payload,
    strict_threshold_scan,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an entry/not-entry classifier on bbox sequence samples.")
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "output" / "entry_classifier" / "entry_classifier.joblib")
    parser.add_argument("--samples", type=Path, default=PROJECT_ROOT / "output" / "entry_classifier_dataset" / "samples.jsonl")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "output" / "entry_classifier" / "eval_report.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_payload = joblib.load(args.model)
    samples = load_samples_jsonl(args.samples)
    features, y_true_array = matrix_from_samples(
        samples,
        frame_width=int(model_payload.get("frame_width") or 1280),
        frame_height=int(model_payload.get("frame_height") or 720),
    )
    probabilities = model_payload["model"].predict_proba(features)[:, 1]
    policy = policy_from_payload(model_payload)
    rows = []
    y_pred = []
    for sample, probability, expected in zip(samples, probabilities, y_true_array):
        predicted = 1 if probability >= args.threshold else 0
        y_pred.append(predicted)
        rows.append(
            {
                "sample_id": sample.get("sample_id"),
                "label": sample.get("label"),
                "negative_subtype": sample.get("negative_subtype"),
                "entry_probability": round(probability, 5),
                "predicted": "entry" if predicted else "not_entry",
            }
        )
    y_true = y_true_array.tolist()
    policy_predictions = hybrid_policy_predictions(features, probabilities, **policy)
    report = {
        "threshold": args.threshold,
        "accuracy": round(sum(1 for left, right in zip(y_true, y_pred) if left == right) / max(1, len(y_true)), 4),
        "confusion_matrix_not_entry_entry": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "classification_report": classification_report(y_true, y_pred, target_names=["not_entry", "entry"], output_dict=True, zero_division=0),
        "confidence_band_report": confidence_band_report(y_true, probabilities),
        "strict_threshold_scan": strict_threshold_scan(y_true, probabilities),
        "hybrid_policy_report": hybrid_policy_report(y_true, probabilities, features, **policy),
        "breakdown": _breakdown(samples, y_true, y_pred, policy_predictions.tolist()),
        "pending_candidate_report": _pending_candidate_report(samples, y_true, probabilities, threshold=0.25),
        "recommended_policy": {
            **policy,
            "behavior": "emit entry/not_entry only outside the confidence band; otherwise return unknown",
        },
        "rows": rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"evaluated {len(samples)} samples | accuracy={report['accuracy']} "
        f"confusion={report['confusion_matrix_not_entry_entry']} report={args.report}"
    )


def _breakdown(samples: list[dict], y_true: list[int], y_pred: list[int], policy_predictions: list[int]) -> dict:
    result = {}
    for field in ("camera_profile", "camera_slot", "fps", "path_type"):
        groups: dict[str, list[int]] = {}
        for index, sample in enumerate(samples):
            key = str((sample.get("params") or {}).get(field, "unknown"))
            groups.setdefault(key, []).append(index)
        result[field] = {}
        for key, indices in sorted(groups.items()):
            decided = [index for index in indices if policy_predictions[index] >= 0]
            result[field][key] = {
                "count": len(indices),
                "raw_errors": sum(y_pred[index] != y_true[index] for index in indices),
                "raw_accuracy": round(sum(y_pred[index] == y_true[index] for index in indices) / len(indices), 6),
                "policy_decided": len(decided),
                "policy_coverage": round(len(decided) / len(indices), 6),
                "policy_errors": sum(policy_predictions[index] != y_true[index] for index in decided),
            }
    return result


def _pending_candidate_report(samples: list[dict], y_true: list[int], probabilities, *, threshold: float) -> dict:
    result = {"threshold": threshold, "camera_profiles": {}}
    profiles = sorted({str((sample.get("params") or {}).get("camera_profile", "unknown")) for sample in samples})
    for profile in profiles:
        indices = [
            index
            for index, sample in enumerate(samples)
            if str((sample.get("params") or {}).get("camera_profile", "unknown")) == profile
        ]
        positives = [index for index in indices if y_true[index] == 1]
        negatives = [index for index in indices if y_true[index] == 0]
        result["camera_profiles"][profile] = {
            "entry_count": len(positives),
            "entry_candidate_recall": round(
                sum(float(probabilities[index]) >= threshold for index in positives) / max(1, len(positives)), 6
            ),
            "not_entry_count": len(negatives),
            "not_entry_candidate_rate": round(
                sum(float(probabilities[index]) >= threshold for index in negatives) / max(1, len(negatives)), 6
            ),
        }
    return result


if __name__ == "__main__":
    main()
