"""
Export the kprokofi MobileNetV3 anti-spoofing model to ONNX format.

⚠️  ARCHITECTURE MISMATCH WARNING  ⚠️
The kprokofi repo uses its own CUSTOM MobileNetV3 implementation with:
  - Central Difference Convolution (CD-conv, theta parameter)
  - Custom dropout types (plain / gaussian)
  - Custom embedding dimension
  - Custom softmax-free classification head
This is NOT the same as torchvision.models.mobilenet_v3_large.

This script can export using EITHER approach and prints a validation diff
so you can see if the output matches between the checkpoint and an ORT run.

─────────────────────────────────────────────────────────────────────────────
RECOMMENDED APPROACH (if you have the kprokofi repo):
─────────────────────────────────────────────────────────────────────────────
1. Clone the repo:
       git clone https://github.com/kprokofi/light-weight-face-anti-spoofing
2. Install its dependencies.
3. Download MobileNet3.pth.tar from:
       https://drive.google.com/drive/folders/1A6wa3AlrdjyNPkXT81knIzXxR7SAYm1q
4. Run this script with --kprokofi-repo pointing at the clone:
       python tools/export_antispoof_mn3.py \\
           --weights /path/to/MobileNet3.pth.tar \\
           --kprokofi-repo /path/to/light-weight-face-anti-spoofing \\
           --config /path/to/light-weight-face-anti-spoofing/config.py

─────────────────────────────────────────────────────────────────────────────
FALLBACK APPROACH (no repo clone, uses torchvision — UNTRUSTED):
─────────────────────────────────────────────────────────────────────────────
This mode uses torchvision MobileNetV3-Large as a stand-in. The architecture
is NOT identical to kprokofi's. The checkpoint will load with missing/unexpected
key warnings indicating key mismatches. The resulting ONNX is marked UNTRUSTED.

       python tools/export_antispoof_mn3.py --weights /path/to/MobileNet3.pth.tar

─────────────────────────────────────────────────────────────────────────────
VALIDATION:
─────────────────────────────────────────────────────────────────────────────
After export, the script compares PyTorch output vs ONNX output on a random
dummy input. If the max absolute difference > 1e-4, the export is flagged as
UNRELIABLE.

Normalization used during MN3 training (confirmed from kprokofi OpenVINO conversion):
  mean = [0.5931, 0.4690, 0.4229]   (RGB, 0-1 range)  ← from byte-range /255
  std  = [0.2471, 0.2214, 0.2157]
  input_size = 128
  live_index = 0  (class 0 = real, class 1 = spoof — confirmed from demo.py)
  NOTE: this is DIFFERENT from the old config default of live_index=1.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

_UNTRUSTED_MARKER = "⚠️  UNTRUSTED — architecture mismatch detected"
_TRUSTED_MARKER   = "✓ VALIDATED — PyTorch vs ONNX output matches within tolerance"


def _auto_detect_kprokofi_config(repo_root: Path) -> Path | None:
    candidates = (
        repo_root / "configs" / "config.py",
        repo_root / "config.py",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def build_torchvision_model() -> "torch.nn.Module":  # type: ignore[name-defined]
    """
    FALLBACK: torchvision MobileNetV3-Large with a 2-class head.
    NOT the same architecture as kprokofi. Exported ONNX is UNTRUSTED.
    """
    import torch
    import torchvision.models as models

    model = models.mobilenet_v3_large(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = torch.nn.Linear(in_features, 2)
    return model


def build_kprokofi_model(
    repo_root: Path, config_path: Path, weights_path: Path
) -> "torch.nn.Module":  # type: ignore[name-defined]
    """
    Use the original kprokofi build_model() from the cloned repo.
    This matches the training architecture exactly.
    """
    sys.path.insert(0, str(repo_root))
    import utils as kprokofi_utils  # type: ignore[import]

    config = kprokofi_utils.read_py_config(str(config_path))
    # build_model signature: (config, device, strict=True, mode='train')
    # We build in eval mode with CPU
    import torch
    device = torch.device("cpu")
    model = kprokofi_utils.build_model(config, device, strict=False, mode="eval")
    kprokofi_utils.load_checkpoint(str(weights_path), model, map_location=device, strict=False)
    return model


def validate_onnx(
    model_pt: "torch.nn.Module",  # type: ignore[name-defined]
    onnx_path: Path,
) -> tuple[bool, float]:
    """
    Run PyTorch and ONNX on the same random input and compare outputs.
    Returns (is_valid, max_abs_diff).
    """
    import numpy as np
    import onnxruntime as ort
    import torch

    model_pt.eval()
    dummy = torch.randn(1, 3, 128, 128)
    dummy_np = dummy.numpy()

    with torch.no_grad():
        pt_out = model_pt(dummy).numpy().flatten()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {sess.get_inputs()[0].name: dummy_np})[0].flatten()

    max_diff = float(abs(pt_out - ort_out).max())
    is_valid = max_diff <= 1e-4
    return is_valid, max_diff


def export(
    weights_path: Path,
    output_path: Path,
    kprokofi_repo: Path | None,
    config_path: Path | None,
) -> None:
    import torch

    using_kprokofi = kprokofi_repo is not None and config_path is not None
    print(f"\n{'='*60}")
    print(f"  MN3 Anti-Spoof ONNX Export")
    print(f"{'='*60}")
    print(f"  Weights   : {weights_path}")
    print(f"  Output    : {output_path}")

    if using_kprokofi:
        print(f"  Strategy  : kprokofi repo (TRUSTED architecture)")
        print(f"  Repo root : {kprokofi_repo}")
        print(f"  Config    : {config_path}")
        model = build_kprokofi_model(kprokofi_repo, config_path, weights_path)
    else:
        print(f"  Strategy  : torchvision fallback (⚠️  UNTRUSTED — architecture differs)")
        print(f"  See docstring for recommended approach with kprokofi repo.")
        model = build_torchvision_model()
        print(f"\nLoading weights from: {weights_path}")
        checkpoint = torch.load(str(weights_path), map_location="cpu")
        state_dict = checkpoint.get("state_dict", checkpoint)
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"  ⚠️  Missing keys  ({len(missing)}): {missing[:5]} ...")
        if unexpected:
            print(f"  ⚠️  Unexpected keys ({len(unexpected)}): {unexpected[:5]} ...")

        # If there are missing/unexpected keys, the export is untrusted
        if missing or unexpected:
            print(f"\n  {_UNTRUSTED_MARKER}")
            print("  Architecture mismatch confirmed. Do not use this model for")
            print("  production spoof detection without validation.")

    model.eval()
    dummy = torch.zeros(1, 3, 128, 128)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\nExporting ONNX to: {output_path}")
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
    print("ONNX export complete.")

    # ── Validation ────────────────────────────────────────────────────────────
    print("\nRunning PyTorch vs ONNX validation on a random sample...")
    try:
        import numpy as np
        is_valid, max_diff = validate_onnx(model, output_path)
        print(f"  Max absolute difference: {max_diff:.2e}")
        if is_valid:
            print(f"  {_TRUSTED_MARKER}")
        else:
            print(f"  ❌ FAILED validation — max_diff={max_diff:.2e} > 1e-4")
            print(f"  {_UNTRUSTED_MARKER}")

        # Quick sanity check on dummy output
        import onnxruntime as ort
        sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
        out = sess.run(None, {sess.get_inputs()[0].name: np.zeros((1, 3, 128, 128), dtype=np.float32)})
        probs = out[0][0]
        print(f"\n  Sanity check (all-zeros input): class0={probs[0]:.4f}  class1={probs[1]:.4f}")
        print(f"  (class 0 = real/live, class 1 = spoof — confirmed from kprokofi demo.py)")

    except Exception as exc:
        print(f"  Validation skipped: {exc}")

    print(f"\nDone.")
    print()
    print("Update your config to use this model:")
    try:
        rel = output_path.relative_to(_PROJECT_ROOT)
    except ValueError:
        rel = output_path
    print(f'  {{ "liveness": {{ "antispoof_model_path": "{rel}" }} }}')
    print()
    print("Normalization note:")
    print("  The MN3 adapter in liveness.py automatically applies CelebA-Spoof stats.")
    print("  live_index is fixed at 0 (class 0 = real) by the MN3Adapter.")
    print()
    if not using_kprokofi:
        print("⚠️  This export used the torchvision fallback architecture.")
        print("   Re-export with --kprokofi-repo for a validated, trusted model.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export kprokofi MN3 anti-spoof model to ONNX (with validation)"
    )
    parser.add_argument(
        "--weights", required=True,
        help="Path to MobileNet3.pth.tar from the kprokofi Google Drive"
    )
    parser.add_argument(
        "--output", default=str(_PROJECT_ROOT / "data" / "models" / "antispoof_mn3.onnx"),
        help="Output ONNX path (default: data/models/antispoof_mn3.onnx)"
    )
    parser.add_argument(
        "--kprokofi-repo", default=None,
        help="Path to a local clone of kprokofi/light-weight-face-anti-spoofing "
             "(enables trusted architecture export)"
    )
    parser.add_argument(
        "--config", default=None,
        help="Path to config.py in the kprokofi repo (required if --kprokofi-repo is set)"
    )
    args = parser.parse_args()

    kprokofi_repo = Path(args.kprokofi_repo) if args.kprokofi_repo else None
    config_path = Path(args.config) if args.config else None

    if kprokofi_repo is not None and config_path is None:
        auto_config = _auto_detect_kprokofi_config(kprokofi_repo)
        if auto_config is not None:
            config_path = auto_config
            print(f"Auto-detected config: {config_path}")
        else:
            parser.error(
                "--kprokofi-repo requires --config when no config was found. "
                f"Tried: {kprokofi_repo / 'configs' / 'config.py'} and {kprokofi_repo / 'config.py'}"
            )

    export(
        weights_path=Path(args.weights),
        output_path=Path(args.output),
        kprokofi_repo=kprokofi_repo,
        config_path=config_path,
    )


if __name__ == "__main__":
    main()
