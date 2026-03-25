"""
Export the kprokofi MobileNetV3 anti-spoofing model to ONNX format.

This gives better cross-domain generalization than the default MiniFASNetV2-SE
model because it was trained on the full CelebA-Spoof dataset (625k images) with
a stronger MobileNetV3-Large backbone.

Usage:
    # 1. Download the pretrained weights from Google Drive:
    #    https://drive.google.com/drive/folders/1A6wa3AlrdjyNPkXT81knIzXxR7SAYm1q
    #    Get: MobileNet3.pth.tar  (pick large / width_mult 1.0 if available)
    #
    # 2. Run this script:
    #    python tools/export_antispoof_mn3.py --weights /path/to/MobileNet3.pth.tar
    #
    # 3. Point your config at the exported model:
    #    { "liveness": { "antispoof_model_path": "data/models/antispoof_mn3.onnx" } }
    #
    # Normalization used during training (already set as defaults in LivenessConfig):
    #   mean = [0.5931, 0.4690, 0.4229]   (RGB, 0-1 range)
    #   std  = [0.2471, 0.2214, 0.2157]
    #   input_size = 128
    #   live_index = 1  (class 0 = spoof, class 1 = real)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))


def build_model() -> "torch.nn.Module":  # type: ignore[name-defined]
    """
    Build the MobileNetV3-Large head matching the kprokofi training config.
    Uses torchvision's MobileNetV3-Large with a 2-class classification head
    replacing the default 1000-class ImageNet head.
    """
    import torch
    import torchvision.models as models

    model = models.mobilenet_v3_large(weights=None)
    # Replace classifier: original (1280 → 1000), replace with (1280 → 2)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = torch.nn.Linear(in_features, 2)
    return model


def export(weights_path: Path, output_path: Path) -> None:
    import torch

    print(f"Loading weights from: {weights_path}")
    model = build_model()

    checkpoint = torch.load(str(weights_path), map_location="cpu")
    # kprokofi saves state_dict under "state_dict" key in a pth.tar
    state_dict = checkpoint.get("state_dict", checkpoint)
    # Strip DataParallel "module." prefix if present
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  Warning — missing keys ({len(missing)}): {missing[:5]} ...")
    if unexpected:
        print(f"  Warning — unexpected keys ({len(unexpected)}): {unexpected[:5]} ...")

    model.eval()
    dummy = torch.zeros(1, 3, 128, 128)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Exporting ONNX to: {output_path}")
    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        export_params=True,
        opset_version=17,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )

    # Quick sanity check via ONNX Runtime
    try:
        import onnxruntime as ort
        import numpy as np

        sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
        out = sess.run(None, {"input": np.zeros((1, 3, 128, 128), dtype=np.float32)})
        probs = out[0][0]
        print(f"  Sanity check passed — dummy output: spoof={probs[0]:.4f}  live={probs[1]:.4f}")
    except Exception as exc:
        print(f"  Sanity check skipped: {exc}")

    print("\nDone. Update your config:")
    print(f'  {{ "liveness": {{ "antispoof_model_path": "{output_path.relative_to(_PROJECT_ROOT)}" }} }}')


def main() -> None:
    parser = argparse.ArgumentParser(description="Export kprokofi MN3 anti-spoof model to ONNX")
    parser.add_argument(
        "--weights", required=True,
        help="Path to MobileNet3.pth.tar downloaded from the kprokofi Google Drive"
    )
    parser.add_argument(
        "--output", default=str(_PROJECT_ROOT / "data" / "models" / "antispoof_mn3.onnx"),
        help="Output ONNX path (default: data/models/antispoof_mn3.onnx)"
    )
    args = parser.parse_args()
    export(Path(args.weights), Path(args.output))


if __name__ == "__main__":
    main()
