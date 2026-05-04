from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check whether SmartCampus inference runtimes can see GPU acceleration."
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Report runtime state but do not fail when CUDA providers are missing.",
    )
    args = parser.parse_args()

    try:
        import onnxruntime as ort
    except Exception as exc:
        print(f"ONNX Runtime import failed: {exc}", file=sys.stderr)
        return 2

    try:
        import torch
    except Exception as exc:
        print(f"PyTorch import failed: {exc}", file=sys.stderr)
        return 2

    providers = ort.get_available_providers()
    torch_cuda = bool(torch.cuda.is_available())
    torch_device = torch.cuda.get_device_name(0) if torch_cuda else None
    has_ort_cuda = "CUDAExecutionProvider" in providers
    has_ort_trt = "TensorrtExecutionProvider" in providers

    print(f"python: {sys.executable}")
    print(f"onnxruntime: {ort.__version__} ({ort.__file__})")
    print(f"onnxruntime providers: {providers}")
    print(f"torch: {torch.__version__}")
    print(f"torch cuda: {torch_cuda}" + (f" ({torch_device})" if torch_device else ""))

    if args.allow_cpu:
        return 0

    failures: list[str] = []
    if not torch_cuda:
        failures.append("PyTorch CUDA is unavailable.")
    if not has_ort_cuda:
        failures.append("ONNX Runtime CUDAExecutionProvider is unavailable.")

    if failures:
        print()
        print("Acceleration check failed:", file=sys.stderr)
        for failure in failures:
            print(f"- {failure}", file=sys.stderr)
        print(
            "Install/import onnxruntime-gpu instead of the CPU onnxruntime package, "
            "or rerun with --allow-cpu for intentional CPU-only diagnostics.",
            file=sys.stderr,
        )
        return 1

    if has_ort_trt:
        print("status: GPU acceleration available; TensorRT provider is also visible.")
    else:
        print("status: GPU acceleration available.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
