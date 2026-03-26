"""
tools/test_antispoof.py — debug harness for the anti-spoof pipeline.

Given a saved frame (image file) and a face bbox, runs the exact same
crop → preprocess → ONNX → interpret path as the live pipeline and prints:
  - Model name / path
  - Exact crop saved to disk
  - Raw ONNX output vector
  - Live probability / Spoof probability
  - Final decision

Usage:
    python tools/test_antispoof.py \\
        --image path/to/frame.jpg \\
        --bbox 120 80 300 310       # x1 y1 x2 y2 in pixel coords \\
        [--model path/to/model.onnx]  # default: data/models/antispoof.onnx \\
        [--expand 1.5]                # bbox expansion factor \\
        [--threshold 0.5]             # live threshold \\
        [--save-crop output/crop.jpg] # save pre-resize crop here

This makes it trivial to catch class-order or normalisation bugs by
inspecting exactly what the model received and what it returned.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Anti-spoof debug harness — inspect crop, raw output, and decision"
    )
    parser.add_argument("--image", required=True, help="Input frame image file")
    parser.add_argument(
        "--bbox", nargs=4, type=int, metavar=("X1", "Y1", "X2", "Y2"),
        required=True, help="Face bounding box in pixel coords: x1 y1 x2 y2"
    )
    parser.add_argument(
        "--model", default=None,
        help="ONNX model path (default: data/models/antispoof.onnx)"
    )
    parser.add_argument("--expand", type=float, default=1.5, help="BBox expansion factor")
    parser.add_argument("--threshold", type=float, default=0.5, help="Live threshold [0–1]")
    parser.add_argument("--save-crop", default=None, help="Save the pre-resize crop here")
    args = parser.parse_args()

    import cv2
    import numpy as np

    # ── Load image ────────────────────────────────────────────────────────────
    try:
        from PIL import Image
        pil_img = Image.open(args.image).convert('RGB')
        frame = np.array(pil_img)[:, :, ::-1]  # RGB to BGR for cv2
    except Exception as e:
        print(f"ERROR: Cannot open image: {args.image} ({e})", file=sys.stderr)
        sys.exit(1)
    h, w = frame.shape[:2]
    print(f"\n{'='*60}")
    print(f"  Anti-Spoof Debug Harness")
    print(f"{'='*60}")
    print(f"  Frame       : {args.image}  ({w}×{h})")
    print(f"  BBox        : {args.bbox}")
    print(f"  Expand      : {args.expand}")
    print(f"  Threshold   : {args.threshold}")

    # ── Resolve model ─────────────────────────────────────────────────────────
    if args.model:
        model_path = Path(args.model)
    else:
        model_path = _PROJECT_ROOT / "data" / "models" / "antispoof.onnx"
    if not model_path.exists():
        print(f"ERROR: Model not found: {model_path}", file=sys.stderr)
        sys.exit(1)
    print(f"  Model       : {model_path}")

    # ── Build adapter — same logic as the pipeline ────────────────────────────
    from smartcampus.config import LivenessConfig
    from smartcampus.liveness import _build_adapter, _detect_model_family

    config = LivenessConfig()  # defaults
    family = _detect_model_family(model_path)
    adapter = _build_adapter(model_path, config)
    print(f"  Model family: {family}  (adapter: {type(adapter).__name__})")

    # ── Load ONNX session ─────────────────────────────────────────────────────
    import onnxruntime as ort

    sess = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )
    input_name = sess.get_inputs()[0].name
    output_names = [o.name for o in sess.get_outputs()]
    input_shape  = sess.get_inputs()[0].shape
    output_shape = sess.get_outputs()[0].shape
    print(f"  Input name  : {input_name}  shape={input_shape}")
    print(f"  Output names: {output_names}  shape={output_shape}")

    # ── Crop ──────────────────────────────────────────────────────────────────
    bbox = tuple(args.bbox)  # (x1, y1, x2, y2)
    crop_bgr = adapter.crop(frame, bbox, args.expand)
    if crop_bgr is None or crop_bgr.size == 0:
        print("\nERROR: Crop returned None/empty — check bbox and image size.", file=sys.stderr)
        sys.exit(1)

    crop_shape = crop_bgr.shape
    print(f"\n  Crop shape (before resize): {crop_shape}  (H×W×C)")

    if args.save_crop:
        save_path = Path(args.save_crop)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), crop_bgr)
        print(f"  Crop saved  : {save_path}")
    else:
        # Auto-save to output/antispoof_debug/ with a descriptive name
        debug_dir = _PROJECT_ROOT / "output" / "antispoof_debug"
        debug_dir.mkdir(parents=True, exist_ok=True)
        auto_path = debug_dir / f"test_{family}_{crop_shape[1]}x{crop_shape[0]}.jpg"
        cv2.imwrite(str(auto_path), crop_bgr)
        print(f"  Crop saved  : {auto_path}  (auto)")

    # ── Preprocess ───────────────────────────────────────────────────────────
    size = 128
    tensor = adapter.preprocess(crop_bgr, size)
    print(f"  Tensor shape: {tensor.shape}  dtype={tensor.dtype}")
    print(f"  Tensor stats: min={tensor.min():.4f}  max={tensor.max():.4f}  "
          f"mean={tensor.mean():.4f}")

    # ── ONNX forward ──────────────────────────────────────────────────────────
    raw_out = sess.run(None, {input_name: tensor})
    raw_vec = np.asarray(raw_out[0]).flatten()
    print(f"\n  Raw ONNX output vector: {np.round(raw_vec, 5).tolist()}")
    print(f"  Output sum (1.0 = already-softmax): {raw_vec.sum():.6f}")

    # ── Interpret ─────────────────────────────────────────────────────────────
    live_prob = adapter.interpret(raw_vec)
    spoof_prob = 1.0 - live_prob
    decision = "LIVE ✓" if live_prob >= args.threshold else "SPOOF ✗"

    print(f"\n  Live probability : {live_prob:.4f}")
    print(f"  Spoof probability: {spoof_prob:.4f}")
    print(f"  Threshold        : {args.threshold}")
    print(f"  Decision         : {decision}")
    print(f"\n{'='*60}\n")

    # ── Per-adapter notes ─────────────────────────────────────────────────────
    from smartcampus.liveness import FaceNoxAdapter, MN3Adapter, GenericAdapter

    if isinstance(adapter, FaceNoxAdapter):
        print("  [FaceNox] Class order: index 0 = real/live, index 1 = spoof")
        print("  [FaceNox] Preprocessing: /255 only, no mean/std")
        print("  [FaceNox] Crop: square-expand + reflect-pad")
    elif isinstance(adapter, MN3Adapter):
        print("  [MN3] Class order: index 0 = real/live, index 1 = spoof")
        print("  [MN3] Preprocessing: (x/255 - CelebA-Spoof mean) / std")
        print("  [MN3] Crop: rectangular expand + clamp")
        print("  [MN3] ⚠️  ONNX EXPORT IS UNVALIDATED — architecture may mismatch")
    else:
        print(f"  [Generic] live_index={config.antispoof_live_index}")
    print()


if __name__ == "__main__":
    main()
