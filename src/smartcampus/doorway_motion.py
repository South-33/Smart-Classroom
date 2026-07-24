from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .doorway_sim import INSIDE_MOTION_LABELS, OUTSIDE_MOTION_LABELS
from .entry_classifier import FEATURE_NAMES, features_from_sample


ROLE_LABELS: dict[str, tuple[str, ...]] = {
    "hall_facing": OUTSIDE_MOTION_LABELS,
    "inside_facing": INSIDE_MOTION_LABELS,
}
UNKNOWN_BY_ROLE = {
    "hall_facing": "outside_unknown",
    "inside_facing": "inside_unknown",
}
ACTION_LABEL_BY_ROLE = {
    "hall_facing": "outside_approach",
    "inside_facing": "inside_arrival_away",
}


@dataclass(slots=True, frozen=True)
class MotionPrediction:
    label: str
    confidence: float
    raw_label: str
    probabilities: dict[str, float]
    reason: str


@dataclass(slots=True, frozen=True)
class MotionClassifierResult:
    role: str
    model_path: Path
    report_path: Path
    accuracy: float
    action_precision: float
    action_recall: float
    decision_threshold: float


class OnnxMotionClassifier:
    """Small CPU inference wrapper for one camera-role motion model."""

    def __init__(self, model_path: Path | str) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        self.session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        metadata = self.session.get_modelmeta().custom_metadata_map
        self.role = str(metadata["smartcampus_model_role"])
        self.labels = tuple(json.loads(metadata["smartcampus_motion_labels"]))
        self.unknown_label = str(metadata["smartcampus_unknown_label"])
        self.action_label = str(metadata["smartcampus_action_label"])
        self.decision_threshold = float(metadata["smartcampus_decision_threshold"])
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, sample: dict) -> MotionPrediction:
        features = features_from_sample(sample).reshape(1, -1).astype(np.float32, copy=False)
        expected_shape = self.session.get_inputs()[0].shape
        if len(expected_shape) >= 2 and isinstance(expected_shape[1], int) and expected_shape[1] > 0:
            expected_dim = int(expected_shape[1])
            if features.shape[1] > expected_dim:
                features = features[:, :expected_dim]
            elif features.shape[1] < expected_dim:
                raise RuntimeError(
                    f"Motion classifier feature dimension mismatch: runtime feature count {features.shape[1]} "
                    f"is less than model input dimension {expected_dim}."
                )
        outputs = self.session.run(None, {self.input_name: features})
        probabilities_array = next(
            np.asarray(output, dtype=np.float64)[0]
            for output in outputs
            if np.asarray(output).ndim == 2 and np.asarray(output).shape[1] == len(self.labels)
        )
        raw_index = int(np.argmax(probabilities_array))
        raw_label = self.labels[raw_index]
        raw_confidence = float(probabilities_array[raw_index])
        action_probability = float(probabilities_array[self.labels.index(self.action_label)])
        label, confidence, reason = _apply_action_gate(
            raw_label=raw_label,
            raw_confidence=raw_confidence,
            action_label=self.action_label,
            action_probability=action_probability,
            unknown_label=self.unknown_label,
            threshold=self.decision_threshold,
        )
        return MotionPrediction(
            label=label,
            confidence=confidence,
            raw_label=raw_label,
            probabilities={
                name: float(probabilities_array[index])
                for index, name in enumerate(self.labels)
            },
            reason=reason,
        )


def motion_matrix_from_samples(
    samples: Iterable[dict],
    *,
    role: str,
) -> tuple[np.ndarray, np.ndarray]:
    labels = ROLE_LABELS.get(role)
    if labels is None:
        raise ValueError(f"unsupported doorway camera role: {role}")
    label_to_index = {label: index for index, label in enumerate(labels)}
    rows: list[np.ndarray] = []
    targets: list[int] = []
    for sample in samples:
        params = _sample_params(sample)
        if str(params.get("camera_role") or "") != role:
            continue
        motion_label = str(params.get("motion_label") or UNKNOWN_BY_ROLE[role])
        if motion_label not in label_to_index:
            continue
        rows.append(features_from_sample(sample))
        targets.append(label_to_index[motion_label])
    if not rows:
        raise ValueError(f"no {role} motion samples were supplied")
    return np.vstack(rows).astype(np.float32), np.asarray(targets, dtype=np.int64)


def train_motion_classifier(
    train_samples: Sequence[dict],
    validation_samples: Sequence[dict],
    *,
    role: str,
    model_path: Path,
    report_path: Path,
    seed: int = 31,
) -> MotionClassifierResult:
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import classification_report, confusion_matrix

    labels = ROLE_LABELS.get(role)
    if labels is None:
        raise ValueError(f"unsupported doorway camera role: {role}")
    x_train, y_train = motion_matrix_from_samples(train_samples, role=role)
    x_validation, y_validation = motion_matrix_from_samples(validation_samples, role=role)
    if set(y_train.tolist()) != set(range(len(labels))):
        missing = [labels[index] for index in range(len(labels)) if index not in set(y_train.tolist())]
        raise ValueError(f"training data is missing {role} labels: {missing}")

    model = HistGradientBoostingClassifier(
        learning_rate=0.055,
        max_iter=180,
        max_leaf_nodes=23,
        min_samples_leaf=18,
        l2_regularization=0.18,
        random_state=seed,
    )
    model.fit(x_train, y_train)
    probabilities = np.asarray(model.predict_proba(x_validation), dtype=np.float64)
    raw_predictions = np.argmax(probabilities, axis=1).astype(np.int64)
    threshold = _strict_action_threshold(
        y_validation,
        probabilities,
        action_index=labels.index(ACTION_LABEL_BY_ROLE[role]),
    )
    predictions = _thresholded_predictions(
        probabilities,
        threshold=threshold,
        unknown_index=labels.index(UNKNOWN_BY_ROLE[role]),
        action_index=labels.index(ACTION_LABEL_BY_ROLE[role]),
    )
    action_index = labels.index(ACTION_LABEL_BY_ROLE[role])
    true_action = y_validation == action_index
    predicted_action = predictions == action_index
    action_true_positive = int(np.sum(true_action & predicted_action))
    action_false_positive = int(np.sum(~true_action & predicted_action))
    action_false_negative = int(np.sum(true_action & ~predicted_action))
    action_precision = action_true_positive / max(1, action_true_positive + action_false_positive)
    action_recall = action_true_positive / max(1, action_true_positive + action_false_negative)
    accuracy = float(np.mean(predictions == y_validation))

    report = {
        "role": role,
        "labels": list(labels),
        "action_label": ACTION_LABEL_BY_ROLE[role],
        "unknown_label": UNKNOWN_BY_ROLE[role],
        "decision_threshold": threshold,
        "validation_accuracy_with_abstention": accuracy,
        "validation_raw_accuracy": float(np.mean(raw_predictions == y_validation)),
        "action_precision": action_precision,
        "action_recall": action_recall,
        "action_true_positive": action_true_positive,
        "action_false_positive": action_false_positive,
        "action_false_negative": action_false_negative,
        "confusion_matrix": confusion_matrix(
            y_validation,
            predictions,
            labels=list(range(len(labels))),
        ).tolist(),
        "classification_report": classification_report(
            y_validation,
            predictions,
            labels=list(range(len(labels))),
            target_names=list(labels),
            output_dict=True,
            zero_division=0,
        ),
        "train_count": int(len(y_train)),
        "validation_count": int(len(y_validation)),
        "feature_names": list(FEATURE_NAMES),
        "training_seed": seed,
        "acceptance": {
            "action_false_positives_required": 0,
            "track_loss_alone_may_confirm_entry": False,
            "final_entry_requires_paired_camera_evidence": True,
        },
    }
    payload = {
        "model": model,
        "role": role,
        "labels": labels,
        "unknown_label": UNKNOWN_BY_ROLE[role],
        "action_label": ACTION_LABEL_BY_ROLE[role],
        "decision_threshold": threshold,
        "feature_names": FEATURE_NAMES,
        "training_seed": seed,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, model_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return MotionClassifierResult(
        role=role,
        model_path=model_path,
        report_path=report_path,
        accuracy=accuracy,
        action_precision=action_precision,
        action_recall=action_recall,
        decision_threshold=threshold,
    )


def predict_motion(model_payload: dict, sample: dict) -> MotionPrediction:
    role = str(model_payload["role"])
    labels = tuple(str(label) for label in model_payload["labels"])
    unknown = str(model_payload.get("unknown_label") or UNKNOWN_BY_ROLE[role])
    threshold = float(model_payload.get("decision_threshold", 1.0))
    features = features_from_sample(sample).reshape(1, -1)
    probabilities_array = np.asarray(model_payload["model"].predict_proba(features)[0], dtype=np.float64)
    raw_index = int(np.argmax(probabilities_array))
    raw_label = labels[raw_index]
    raw_confidence = float(probabilities_array[raw_index])
    action_label = ACTION_LABEL_BY_ROLE[role]
    action_probability = float(probabilities_array[labels.index(action_label)])
    label, confidence, reason = _apply_action_gate(
        raw_label=raw_label,
        raw_confidence=raw_confidence,
        action_label=action_label,
        action_probability=action_probability,
        unknown_label=unknown,
        threshold=threshold,
    )
    probabilities = {name: float(probabilities_array[index]) for index, name in enumerate(labels)}
    return MotionPrediction(
        label=label,
        confidence=confidence,
        raw_label=raw_label,
        probabilities=probabilities,
        reason=reason,
    )


def calibrate_paired_thresholds(
    outside_model_payload: dict,
    inside_model_payload: dict,
    episodes: Sequence[object],
    *,
    minimum_threshold: float = 0.01,
) -> dict:
    """Calibrate the only decision that counts: approach plus inside arrival.

    Hall-side action evidence is intentionally provisional. This search keeps
    the individual role models useful while choosing the lowest-loss pair of
    thresholds that produces no final false entries on independent episodes.
    """

    if not episodes:
        raise ValueError("paired calibration requires at least one episode")
    outside_samples = [_episode_sample(episode, "outside_sample") for episode in episodes]
    inside_samples = [_episode_sample(episode, "inside_sample") for episode in episodes]
    truth = np.asarray([_episode_label(episode) == "entry" for episode in episodes], dtype=bool)
    observable_truth = truth & np.asarray(
        [
            _sample_params(outside).get("motion_label") == "outside_approach"
            and _sample_params(inside).get("motion_label") == "inside_arrival_away"
            for outside, inside in zip(outside_samples, inside_samples)
        ],
        dtype=bool,
    )
    outside_scores = _raw_action_scores(outside_model_payload, outside_samples)
    inside_scores = _raw_action_scores(inside_model_payload, inside_samples)

    minimum_threshold = float(np.clip(minimum_threshold, 0.0, 1.0))
    outside_candidates = {minimum_threshold}
    outside_candidates.update(
        float(np.nextafter(score, np.inf))
        for score in outside_scores[~truth]
        if score >= minimum_threshold and score < 1.0
    )
    best: tuple[int, float, float] | None = None
    best_thresholds = (1.0, 1.0)
    best_prediction = np.zeros_like(truth)
    for outside_threshold in sorted(outside_candidates):
        outside_positive = outside_scores >= outside_threshold
        conflicting_inside_scores = inside_scores[
            (~truth) & outside_positive
        ]
        inside_threshold = minimum_threshold
        if conflicting_inside_scores.size:
            inside_threshold = float(np.nextafter(np.max(conflicting_inside_scores), np.inf))
        if inside_threshold > 1.0:
            continue
        predicted = (
            outside_positive & (inside_scores >= inside_threshold)
        )
        false_positives = int(np.sum(predicted & ~truth))
        if false_positives:
            continue
        true_positives = int(np.sum(predicted & truth))
        # Prefer recall first, then the less restrictive combined threshold.
        objective = (true_positives, -(outside_threshold + inside_threshold), -inside_threshold)
        if best is None or objective > best:
            best = objective
            best_thresholds = (outside_threshold, inside_threshold)
            best_prediction = predicted
    if best is None:
        raise RuntimeError("no zero-false-positive paired threshold was found")

    report = _paired_evaluation_report(
        episodes,
        truth=truth,
        observable_truth=observable_truth,
        predicted=best_prediction,
    )
    report.update(
        {
            "outside_threshold": best_thresholds[0],
            "inside_threshold": best_thresholds[1],
            "calibration": "maximize physical recall subject to zero paired false positives",
        }
    )
    return report


def evaluate_paired_thresholds(
    outside_model_payload: dict,
    inside_model_payload: dict,
    episodes: Sequence[object],
    *,
    outside_threshold: float,
    inside_threshold: float,
) -> dict:
    if not episodes:
        raise ValueError("paired evaluation requires at least one episode")
    outside_samples = [_episode_sample(episode, "outside_sample") for episode in episodes]
    inside_samples = [_episode_sample(episode, "inside_sample") for episode in episodes]
    truth = np.asarray([_episode_label(episode) == "entry" for episode in episodes], dtype=bool)
    observable_truth = truth & np.asarray(
        [
            _sample_params(outside).get("motion_label") == "outside_approach"
            and _sample_params(inside).get("motion_label") == "inside_arrival_away"
            for outside, inside in zip(outside_samples, inside_samples)
        ],
        dtype=bool,
    )
    outside_scores = _raw_action_scores(outside_model_payload, outside_samples)
    inside_scores = _raw_action_scores(inside_model_payload, inside_samples)
    predicted = (outside_scores >= float(outside_threshold)) & (
        inside_scores >= float(inside_threshold)
    )
    report = _paired_evaluation_report(
        episodes,
        truth=truth,
        observable_truth=observable_truth,
        predicted=predicted,
    )
    report.update(
        {
            "outside_threshold": float(outside_threshold),
            "inside_threshold": float(inside_threshold),
        }
    )
    return report


def _paired_evaluation_report(
    episodes: Sequence[object],
    *,
    truth: np.ndarray,
    observable_truth: np.ndarray,
    predicted: np.ndarray,
) -> dict:
    true_positive_count = int(np.sum(truth))
    true_positives = int(np.sum(predicted & truth))
    false_positives = int(np.sum(predicted & ~truth))
    false_negatives = int(np.sum(~predicted & truth))
    observable_entries = int(np.sum(observable_truth))
    observable_true_positives = int(np.sum(predicted & observable_truth))
    per_route: dict[str, dict[str, int | float]] = {}
    per_effective_fps: dict[str, dict[str, int | float]] = {}
    per_dropout: dict[str, dict[str, int | float]] = {}
    for index, (episode, expected, predicted_value) in enumerate(zip(episodes, truth, predicted)):
        route = _episode_path_type(episode)
        outside_params = _sample_params(_episode_sample(episode, "outside_sample"))
        inside_params = _sample_params(_episode_sample(episode, "inside_sample"))
        effective_fps = min(
            float(outside_params.get("fps") or 0.0),
            float(inside_params.get("fps") or 0.0),
        )
        dropout_key = (
            "forced_track_loss"
            if bool(outside_params.get("forced_tail_dropout"))
            or bool(inside_params.get("forced_tail_dropout"))
            else "complete_track"
        )
        for buckets, key in (
            (per_route, route),
            (per_effective_fps, f"{effective_fps:g}"),
            (per_dropout, dropout_key),
        ):
            _record_paired_outcome(
                buckets.setdefault(key, _empty_paired_bucket()),
                expected=bool(expected),
                observable=bool(observable_truth[index]),
                predicted=bool(predicted_value),
            )
    for buckets in (per_route, per_effective_fps, per_dropout):
        for bucket in buckets.values():
            _finalize_paired_bucket(bucket)
    return {
        "samples": len(episodes),
        "entries": true_positive_count,
        "not_entries": int(len(episodes) - true_positive_count),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": true_positives / max(1, true_positives + false_positives),
        "physical_recall": true_positives / max(1, true_positive_count),
        "observable_entries": observable_entries,
        "unobservable_entries": true_positive_count - observable_entries,
        "observable_true_positives": observable_true_positives,
        "observable_recall": observable_true_positives / max(1, observable_entries),
        "scene_observable_coverage": observable_entries / max(1, true_positive_count),
        "per_route": per_route,
        "per_effective_fps": per_effective_fps,
        "per_dropout": per_dropout,
    }


def _empty_paired_bucket() -> dict[str, int | float]:
    return {
        "samples": 0,
        "entries": 0,
        "observable_entries": 0,
        "confirmed": 0,
        "true_positives": 0,
        "observable_true_positives": 0,
        "false_entries": 0,
    }


def _record_paired_outcome(
    bucket: dict[str, int | float],
    *,
    expected: bool,
    observable: bool,
    predicted: bool,
) -> None:
    bucket["samples"] += 1
    bucket["entries"] += int(expected)
    bucket["observable_entries"] += int(observable)
    bucket["confirmed"] += int(predicted)
    bucket["true_positives"] += int(predicted and expected)
    bucket["observable_true_positives"] += int(predicted and observable)
    bucket["false_entries"] += int(predicted and not expected)


def _finalize_paired_bucket(bucket: dict[str, int | float]) -> None:
    entries = int(bucket["entries"])
    observable_entries = int(bucket["observable_entries"])
    true_positives = int(bucket["true_positives"])
    observable_true_positives = int(bucket["observable_true_positives"])
    false_entries = int(bucket["false_entries"])
    bucket["precision"] = true_positives / max(1, true_positives + false_entries)
    bucket["physical_recall"] = true_positives / max(1, entries)
    bucket["observable_recall"] = observable_true_positives / max(1, observable_entries)


def _strict_action_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    action_index: int,
) -> float:
    """Choose the lowest validation threshold with zero false action positives."""

    raw_predictions = np.argmax(probabilities, axis=1)
    action_probabilities = probabilities[:, action_index]
    candidates = sorted({0.5, 0.75, 0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, *action_probabilities.tolist()})
    for threshold in candidates:
        predicted_action = (raw_predictions == action_index) & (action_probabilities >= threshold)
        false_positives = int(np.sum(predicted_action & (labels != action_index)))
        if false_positives == 0:
            return float(min(0.999999, max(0.5, threshold)))
    return 0.999999


def _thresholded_predictions(
    probabilities: np.ndarray,
    *,
    threshold: float,
    unknown_index: int,
    action_index: int,
) -> np.ndarray:
    predictions = np.argmax(probabilities, axis=1).astype(np.int64)
    action_confidence = probabilities[:, action_index]
    predictions[(predictions == action_index) & (action_confidence < threshold)] = unknown_index
    return predictions


def _sample_params(sample: object) -> dict:
    if isinstance(sample, dict):
        params = sample.get("params")
    else:
        params = getattr(sample, "params", None)
    return params if isinstance(params, dict) else {}


def _raw_action_scores(model_payload: dict, samples: Sequence[dict]) -> np.ndarray:
    role = str(model_payload["role"])
    labels = tuple(str(label) for label in model_payload["labels"])
    action_index = labels.index(ACTION_LABEL_BY_ROLE[role])
    features = np.vstack([features_from_sample(sample) for sample in samples]).astype(np.float32)
    probabilities = np.asarray(model_payload["model"].predict_proba(features), dtype=np.float64)
    return probabilities[:, action_index]


def _apply_action_gate(
    *,
    raw_label: str,
    raw_confidence: float,
    action_label: str,
    action_probability: float,
    unknown_label: str,
    threshold: float,
) -> tuple[str, float, str]:
    if action_probability >= threshold:
        return (
            action_label,
            action_probability,
            f"{action_label} score {action_probability:.3f} at threshold {threshold:.3f}",
        )
    if raw_label == action_label:
        return (
            unknown_label,
            action_probability,
            f"abstained: {action_label} score {action_probability:.3f} below {threshold:.3f}",
        )
    return raw_label, raw_confidence, f"{raw_label} at {raw_confidence:.3f}"


def _episode_sample(episode: object, name: str) -> dict:
    sample = episode[name] if isinstance(episode, dict) else getattr(episode, name)
    if isinstance(sample, dict):
        return sample
    from .doorway_sim import sample_to_dict

    return sample_to_dict(sample)


def _episode_label(episode: object) -> str:
    return str(episode["label"] if isinstance(episode, dict) else getattr(episode, "label"))


def _episode_path_type(episode: object) -> str:
    return str(episode["path_type"] if isinstance(episode, dict) else getattr(episode, "path_type"))
