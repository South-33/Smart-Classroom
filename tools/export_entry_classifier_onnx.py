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

from smartcampus.entry_classifier import FEATURE_NAMES, load_samples_jsonl, matrix_from_samples  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a trained doorway entry classifier to ONNX and verify probability parity."
    )
    parser.add_argument("--model", type=Path, required=True, help="Tuned joblib model bundle.")
    parser.add_argument("--samples", type=Path, required=True, help="Independent samples.jsonl used for parity.")
    parser.add_argument("--output", type=Path, required=True, help="Destination ONNX model.")
    parser.add_argument("--report", type=Path, required=True, help="Destination JSON parity report.")
    parser.add_argument("--max-samples", type=int, default=5000)
    parser.add_argument("--max-absolute-error", type=float, default=1e-5)
    return parser.parse_args()


def _probability_matrix(outputs: list[np.ndarray]) -> np.ndarray:
    for output in outputs:
        values = np.asarray(output)
        if values.ndim == 2 and values.shape[1] >= 2:
            return values.astype(np.float64, copy=False)
    raise RuntimeError("ONNX model did not return a two-column probability matrix")


def main() -> None:
    args = parse_args()
    if args.max_samples < 1:
        raise ValueError("--max-samples must be at least 1")

    try:
        import onnx
        import onnxruntime as ort
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType
    except ImportError as exc:
        raise SystemExit(
            "ONNX export dependencies are missing; install the modeling extra with "
            "`pip install -e .[modeling]`."
        ) from exc

    payload = joblib.load(args.model)
    model = payload["model"]
    feature_names = tuple(payload.get("feature_names") or FEATURE_NAMES)
    if feature_names != FEATURE_NAMES:
        raise ValueError("model feature order does not match the current runtime feature contract")

    # skl2onnx 1.20 can pass bool flags for an ONNX integer-list attribute.
    # ONNX 1.20 validates that type strictly, so normalize only those flags while
    # constructing the graph and immediately restore the public helper.
    original_make_attribute = onnx.helper.make_attribute

    def compatible_make_attribute(key, value, *attribute_args, **attribute_kwargs):
        if isinstance(value, (list, tuple)) and any(isinstance(item, (bool, np.bool_)) for item in value):
            value = [int(item) if isinstance(item, (bool, np.bool_)) else item for item in value]
        return original_make_attribute(key, value, *attribute_args, **attribute_kwargs)

    onnx.helper.make_attribute = compatible_make_attribute
    try:
        converted = convert_sklearn(
            model,
            name="SmartCampus inside-camera entry classifier",
            initial_types=[("features", FloatTensorType([None, len(feature_names)]))],
            options={id(model): {"zipmap": False}},
            target_opset=17,
        )
    finally:
        onnx.helper.make_attribute = original_make_attribute
    metadata = {
        "smartcampus_model_role": "inside_facing_entry_evidence",
        "smartcampus_feature_count": str(len(feature_names)),
        "smartcampus_feature_names": json.dumps(feature_names),
        "smartcampus_entry_threshold": str(float(payload.get("recommended_entry_threshold", 0.5))),
        "smartcampus_entry_min_visible_tail_ratio": str(
            float(payload.get("recommended_entry_min_visible_tail_ratio", 0.2))
        ),
        "smartcampus_entry_min_peak_area": str(float(payload.get("recommended_entry_min_peak_area", 0.04))),
    }
    for key, value in metadata.items():
        item = converted.metadata_props.add()
        item.key = key
        item.value = value

    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(converted, args.output)
    onnx.checker.check_model(converted)

    samples = load_samples_jsonl(args.samples)[: args.max_samples]
    features, _ = matrix_from_samples(
        samples,
        frame_width=int(payload.get("frame_width") or 1280),
        frame_height=int(payload.get("frame_height") or 720),
    )
    features = features.astype(np.float32, copy=False)
    sklearn_probabilities = np.asarray(model.predict_proba(features), dtype=np.float64)
    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    outputs = session.run(None, {session.get_inputs()[0].name: features})
    onnx_probabilities = _probability_matrix(outputs)

    absolute_errors = np.abs(sklearn_probabilities - onnx_probabilities)
    max_error = float(np.max(absolute_errors)) if absolute_errors.size else 0.0
    mean_error = float(np.mean(absolute_errors)) if absolute_errors.size else 0.0
    label_disagreements = int(
        np.sum(np.argmax(sklearn_probabilities, axis=1) != np.argmax(onnx_probabilities, axis=1))
    )
    passed = max_error <= args.max_absolute_error and label_disagreements == 0
    report = {
        "source_model": str(args.model.resolve()),
        "onnx_model": str(args.output.resolve()),
        "samples": str(args.samples.resolve()),
        "sample_count": len(samples),
        "feature_count": len(feature_names),
        "onnx_size_bytes": args.output.stat().st_size,
        "max_absolute_probability_error": max_error,
        "mean_absolute_probability_error": mean_error,
        "label_disagreements": label_disagreements,
        "max_allowed_absolute_error": args.max_absolute_error,
        "passed": passed,
        "metadata": metadata,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"exported {args.output} | samples={len(samples)} max_error={max_error:.3g} "
        f"label_disagreements={label_disagreements} passed={passed}"
    )
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
