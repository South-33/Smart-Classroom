from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from smartcampus.doorway_motion import motion_matrix_from_samples  # noqa: E402
from smartcampus.entry_classifier import FEATURE_NAMES, load_samples_jsonl  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export one role-specific doorway motion model to ONNX.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=5000)
    parser.add_argument("--max-absolute-error", type=float, default=0.03)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import onnx
    import onnxruntime as ort
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    payload = joblib.load(args.model)
    if tuple(payload.get("feature_names") or ()) != FEATURE_NAMES:
        raise ValueError("motion model feature order does not match runtime")
    role = str(payload["role"])
    labels = tuple(str(label) for label in payload["labels"])
    model = payload["model"]
    # skl2onnx 1.20 can pass bool flags for an ONNX integer-list attribute.
    # ONNX 1.20 validates it strictly, so normalize only during conversion.
    original_make_attribute = onnx.helper.make_attribute

    def compatible_make_attribute(key, value, *attribute_args, **attribute_kwargs):
        if isinstance(value, (list, tuple)) and any(
            isinstance(item, (bool, np.bool_)) for item in value
        ):
            value = [int(item) if isinstance(item, (bool, np.bool_)) else item for item in value]
        return original_make_attribute(key, value, *attribute_args, **attribute_kwargs)

    onnx.helper.make_attribute = compatible_make_attribute
    try:
        converted = convert_sklearn(
            model,
            name=f"SmartCampus {role} doorway motion",
            initial_types=[("features", FloatTensorType([None, len(FEATURE_NAMES)]))],
            options={id(model): {"zipmap": False}},
            target_opset=17,
        )
    finally:
        onnx.helper.make_attribute = original_make_attribute
    metadata = {
        "smartcampus_model_role": role,
        "smartcampus_motion_labels": json.dumps(labels),
        "smartcampus_unknown_label": str(payload["unknown_label"]),
        "smartcampus_action_label": str(payload["action_label"]),
        "smartcampus_decision_threshold": str(float(payload["decision_threshold"])),
        "smartcampus_feature_names": json.dumps(FEATURE_NAMES),
    }
    for key, value in metadata.items():
        item = converted.metadata_props.add()
        item.key = key
        item.value = value
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(converted, args.output)
    onnx.checker.check_model(converted)

    samples = load_samples_jsonl(args.samples)[: args.max_samples]
    features, _ = motion_matrix_from_samples(samples, role=role)
    sklearn_probabilities = np.asarray(model.predict_proba(features), dtype=np.float64)
    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    outputs = session.run(None, {session.get_inputs()[0].name: features})
    onnx_probabilities = next(
        np.asarray(output, dtype=np.float64)
        for output in outputs
        if np.asarray(output).ndim == 2 and np.asarray(output).shape[1] == len(labels)
    )
    absolute_error = np.abs(sklearn_probabilities - onnx_probabilities)
    max_error = float(np.max(absolute_error)) if absolute_error.size else 0.0
    disagreements = int(
        np.sum(np.argmax(sklearn_probabilities, axis=1) != np.argmax(onnx_probabilities, axis=1))
    )
    action_index = labels.index(str(payload["action_label"]))
    threshold = float(payload["decision_threshold"])
    sklearn_actions = sklearn_probabilities[:, action_index] >= threshold
    onnx_actions = onnx_probabilities[:, action_index] >= threshold
    action_gate_disagreements = int(np.sum(sklearn_actions != onnx_actions))
    passed = (
        max_error <= args.max_absolute_error
        and disagreements == 0
        and action_gate_disagreements == 0
    )
    report = {
        "role": role,
        "labels": list(labels),
        "samples": len(samples),
        "onnx_size_bytes": args.output.stat().st_size,
        "max_absolute_probability_error": max_error,
        "label_disagreements": disagreements,
        "action_gate_threshold": threshold,
        "action_gate_disagreements": action_gate_disagreements,
        "passed": passed,
        "metadata": metadata,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"{role}: max_error={max_error:.3g} label_disagreements={disagreements} "
        f"action_gate_disagreements={action_gate_disagreements} passed={passed}"
    )
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
