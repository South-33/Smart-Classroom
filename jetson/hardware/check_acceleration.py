from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "pipeline" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.logging_config import preload_onnxruntime  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check whether SmartCampus inference runtimes can see GPU acceleration."
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Report runtime state but do not fail when CUDA providers are missing.",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    parser.add_argument("--json-output", type=Path, help="Optional path to write the JSON report.")
    parser.add_argument(
        "--require-trt",
        action="store_true",
        help="Also fail when ONNX Runtime cannot see TensorrtExecutionProvider.",
    )
    args = parser.parse_args()

    try:
        ort = preload_onnxruntime()
    except Exception as exc:
        _emit_failure("ONNX Runtime import failed", str(exc), args.json, args.json_output)
        return 2

    try:
        import torch
    except Exception as exc:
        _emit_failure("PyTorch import failed", str(exc), args.json, args.json_output)
        return 2

    providers = ort.get_available_providers()
    torch_cuda = bool(torch.cuda.is_available())
    torch_device = torch.cuda.get_device_name(0) if torch_cuda else None
    has_ort_cuda = "CUDAExecutionProvider" in providers
    has_ort_trt = "TensorrtExecutionProvider" in providers
    report: dict[str, Any] = {
        "python": sys.executable,
        "platform": {
            "machine": platform.machine(),
            "system": platform.system(),
            "platform": platform.platform(),
            "is_aarch64": platform.machine().lower() in {"aarch64", "arm64"},
        },
        "onnxruntime": {
            "version": ort.__version__,
            "file": ort.__file__,
            "providers": providers,
            "has_cuda_provider": has_ort_cuda,
            "has_tensorrt_provider": has_ort_trt,
        },
        "torch": {
            "version": torch.__version__,
            "cuda_available": torch_cuda,
            "cuda_device": torch_device,
            "torch_cuda_version": getattr(torch.version, "cuda", None),
        },
    }

    if args.allow_cpu:
        report["status"] = "ok"
        report["message"] = "Runtime state reported; CPU fallback allowed."
        _emit_report(report, args.json, args.json_output)
        return 0

    failures: list[str] = []
    if not torch_cuda:
        failures.append("PyTorch CUDA is unavailable.")
    if not has_ort_cuda:
        failures.append("ONNX Runtime CUDAExecutionProvider is unavailable.")
    if args.require_trt and not has_ort_trt:
        failures.append("ONNX Runtime TensorrtExecutionProvider is unavailable.")

    if failures:
        report["status"] = "failed"
        report["failures"] = failures
        report["hint"] = _install_hint(report["platform"]["is_aarch64"])
        _emit_report(report, args.json, args.json_output, failed=True)
        return 1

    if has_ort_trt:
        report["status"] = "ok"
        report["message"] = "GPU acceleration available; TensorRT provider is also visible."
    else:
        report["status"] = "ok"
        report["message"] = "GPU acceleration available."
    _emit_report(report, args.json, args.json_output)
    return 0


def _install_hint(is_aarch64: bool) -> str:
    if is_aarch64:
        return (
            "On Jetson/ARM64, install JetPack-matched PyTorch and ONNX Runtime builds; "
            "do not assume the generic x86_64 onnxruntime-gpu wheel is correct. "
            "Rerun with --allow-cpu only for intentional CPU diagnostics."
        )
    return (
        "Install/import onnxruntime-gpu instead of the CPU onnxruntime package, "
        "or rerun with --allow-cpu for intentional CPU-only diagnostics."
    )


def _write_json_output(path: Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _emit_failure(title: str, detail: str, as_json: bool, json_output: Path | None) -> None:
    payload = {"status": "failed", "error": title, "detail": detail}
    _write_json_output(json_output, payload)
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"{title}: {detail}", file=sys.stderr)


def _emit_report(report: dict[str, Any], as_json: bool, json_output: Path | None, *, failed: bool = False) -> None:
    _write_json_output(json_output, report)
    if as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return

    stream = sys.stderr if failed else sys.stdout
    print(f"python: {report['python']}", file=stream)
    print(
        f"platform: {report['platform']['platform']} ({report['platform']['machine']})",
        file=stream,
    )
    print(
        f"onnxruntime: {report['onnxruntime']['version']} ({report['onnxruntime']['file']})",
        file=stream,
    )
    print(f"onnxruntime providers: {report['onnxruntime']['providers']}", file=stream)
    print(f"torch: {report['torch']['version']}", file=stream)
    cuda_suffix = f" ({report['torch']['cuda_device']})" if report["torch"]["cuda_device"] else ""
    print(f"torch cuda: {report['torch']['cuda_available']}{cuda_suffix}", file=stream)
    if failed:
        print("", file=stream)
        print("Acceleration check failed:", file=stream)
        for failure in report.get("failures", []):
            print(f"- {failure}", file=stream)
        print(report["hint"], file=stream)
    else:
        print(f"status: {report['message']}", file=stream)


if __name__ == "__main__":
    raise SystemExit(main())
