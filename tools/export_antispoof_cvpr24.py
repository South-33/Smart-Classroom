"""
Export the official CVPR 2024 face anti-spoofing baseline to ONNX.

Supported today:
  - resnet50 + full_resnet50.pth

Why this script exists:
  The official repo's generic export helper assumes a backbone whose forward()
  returns logits directly. Their ResNet50 returns (features, logits), so we wrap
  it explicitly and export a clean 2-class softmax ONNX for SmartCampus2.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_resnet50(repo_root: Path, weights_path: Path) -> "torch.nn.Module":  # type: ignore[name-defined]
    import torch

    sys.path.insert(0, str(repo_root / "nets"))
    import resnet as cvpr_resnet  # type: ignore[import]

    model = cvpr_resnet.resnet50(num_classes=2)
    state_dict = torch.load(str(weights_path), map_location="cpu")
    if "state_dict_ema" in state_dict and state_dict["state_dict_ema"] is not None:
        state_dict = state_dict["state_dict_ema"]
    elif "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    for key in list(state_dict.keys()):
        if key.startswith("module.module."):
            state_dict[key[len("module.module."):]] = state_dict.pop(key)
        elif key.startswith("module."):
            state_dict[key[len("module."):]] = state_dict.pop(key)

    model.load_state_dict(state_dict, strict=True)
    return model.eval()


def export_resnet50(repo_root: Path, weights_path: Path, output_path: Path) -> None:
    import onnxruntime as ort
    import torch

    base_model = _load_resnet50(repo_root, weights_path)

    class ExportWrapper(torch.nn.Module):
        def __init__(self, base: "torch.nn.Module") -> None:  # type: ignore[name-defined]
            super().__init__()
            self.base = base
            self.softmax = torch.nn.Softmax(dim=-1)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":  # type: ignore[name-defined]
            out = self.base(x)
            if isinstance(out, tuple):
                out = out[1]
            return self.softmax(out)

    wrapped = ExportWrapper(base_model).eval()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dummy = torch.zeros(1, 3, 224, 224)
    torch.onnx.export(
        wrapped,
        dummy,
        str(output_path),
        export_params=True,
        opset_version=17,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        dynamo=False,
    )

    with torch.no_grad():
        pt_out = wrapped(dummy).numpy()
    sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {sess.get_inputs()[0].name: dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))

    print(f"Exported: {output_path}")
    print(f"Validation max abs diff: {max_diff:.2e}")
    print("Class order: live=0, spoof=1")
    print("Preprocess: RGB, resize 224x224, ImageNet mean/std")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the official CVPR24 ResNet50 PAD model to ONNX")
    parser.add_argument(
        "--repo",
        default=str(_PROJECT_ROOT / "tmp" / "cvpr24_fas"),
        help="Path to a local clone of the official CVPR24 repo",
    )
    parser.add_argument(
        "--weights",
        default=str(_PROJECT_ROOT / "tmp" / "cvpr24_fas" / "full_resnet50.pth"),
        help="Path to full_resnet50.pth",
    )
    parser.add_argument(
        "--output",
        default=str(_PROJECT_ROOT / "data" / "models" / "full_resnet50.onnx"),
        help="Output ONNX path",
    )
    args = parser.parse_args()

    export_resnet50(
        repo_root=Path(args.repo),
        weights_path=Path(args.weights),
        output_path=Path(args.output),
    )


if __name__ == "__main__":
    main()
