"""Verify the exact Python and NVIDIA runtime qualified for production."""

from __future__ import annotations

import argparse
import importlib
from importlib import metadata
import json
import platform
import re
import sys
from pathlib import Path
from typing import Any, Mapping


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONTRACT_PATH = ROOT_DIR / "jetson" / "runtime-contract.json"
L4T_RELEASE_PATH = Path("/etc/nv_tegra_release")
GSTREAMER_PATTERN = re.compile(r"GStreamer:\s+YES\s+\(([^)]+)\)")
L4T_PATTERN = re.compile(r"R(?P<major>\d+).*REVISION:\s*(?P<revision>[0-9.]+)")


def _module_version(name: str) -> str:
    module = importlib.import_module(name)
    return str(module.__version__)


def _l4t_release(path: Path = L4T_RELEASE_PATH) -> str | None:
    try:
        first_line = path.read_text(encoding="utf-8").splitlines()[0]
    except (FileNotFoundError, OSError, IndexError):
        return None
    match = L4T_PATTERN.search(first_line)
    if match is None:
        return None
    return f"{match.group('major')}.{match.group('revision')}"


def collect_environment(
    project_distribution: str = "smartcampus-edge",
    forbidden_distributions: tuple[str, ...] = (),
    package_names: tuple[str, ...] = (
        "insightface",
        "lap",
        "numpy",
        "onnxruntime",
        "PySide6",
        "scipy",
        "tensorrt",
        "torch",
        "torchvision",
        "ultralytics",
    ),
) -> dict[str, Any]:
    errors: dict[str, str] = {}
    package_versions: dict[str, str | None] = {}
    for name in package_names:
        try:
            package_versions[name] = _module_version(name)
        except Exception as exc:  # pragma: no cover - exercised on the Jetson
            package_versions[name] = None
            errors[name] = f"{type(exc).__name__}: {exc}"

    opencv: dict[str, Any] = {"version": None, "path": None, "gstreamer": None}
    try:
        cv2 = importlib.import_module("cv2")
        build_match = GSTREAMER_PATTERN.search(cv2.getBuildInformation())
        opencv = {
            "version": str(cv2.__version__),
            "path": str(Path(cv2.__file__).resolve()),
            "gstreamer": None if build_match is None else build_match.group(1),
        }
    except Exception as exc:  # pragma: no cover - exercised on the Jetson
        errors["opencv"] = f"{type(exc).__name__}: {exc}"

    providers: list[str] = []
    try:
        providers = list(importlib.import_module("onnxruntime").get_available_providers())
    except Exception as exc:  # pragma: no cover - exercised on the Jetson
        errors["onnxruntime_providers"] = f"{type(exc).__name__}: {exc}"

    torch_cuda_available: bool | None = None
    torch_cuda_version: str | None = None
    try:
        torch = importlib.import_module("torch")
        torch_cuda_available = bool(torch.cuda.is_available())
        torch_cuda_version = getattr(torch.version, "cuda", None)
    except Exception as exc:  # pragma: no cover - exercised on the Jetson
        errors["torch_cuda"] = f"{type(exc).__name__}: {exc}"

    project_version: str | None = None
    try:
        project_version = metadata.version(project_distribution)
    except metadata.PackageNotFoundError:
        errors[project_distribution] = "distribution metadata is not installed"

    forbidden_found: dict[str, str] = {}
    for distribution in forbidden_distributions:
        try:
            forbidden_found[distribution] = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            continue

    return {
        "machine": platform.machine(),
        "python": platform.python_version(),
        "in_virtualenv": sys.prefix != sys.base_prefix,
        "l4t_release": _l4t_release(),
        "project_version": project_version,
        "forbidden_distributions": forbidden_found,
        "cuda": {
            "torch_available": torch_cuda_available,
            "torch_version": torch_cuda_version,
        },
        "packages": package_versions,
        "opencv": opencv,
        "onnxruntime_providers": providers,
        "errors": errors,
    }


def compare_environment(
    actual: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> list[str]:
    failures: list[str] = []

    for key in ("machine", "python", "l4t_release"):
        expected = contract.get(key)
        observed = actual.get(key)
        if observed != expected:
            failures.append(f"{key}: expected {expected!r}, found {observed!r}")

    if actual.get("in_virtualenv") is not True:
        failures.append("python: production commands must run inside the project virtualenv")

    forbidden_found = actual.get("forbidden_distributions")
    forbidden_found = forbidden_found if isinstance(forbidden_found, Mapping) else {}
    for distribution in contract.get("forbidden_distributions") or ():
        if distribution in forbidden_found:
            failures.append(
                f"legacy distribution {distribution}=={forbidden_found[distribution]} is still installed"
            )

    expected_cuda = contract.get("cuda")
    expected_cuda = expected_cuda if isinstance(expected_cuda, Mapping) else {}
    actual_cuda = actual.get("cuda")
    actual_cuda = actual_cuda if isinstance(actual_cuda, Mapping) else {}
    for key, expected in expected_cuda.items():
        observed = actual_cuda.get(key)
        if observed != expected:
            failures.append(f"cuda {key}: expected {expected!r}, found {observed!r}")

    project = contract.get("project")
    project = project if isinstance(project, Mapping) else {}
    expected_project_version = project.get("version")
    if actual.get("project_version") != expected_project_version:
        failures.append(
            "project metadata: expected "
            f"{project.get('distribution')}=={expected_project_version}, "
            f"found {actual.get('project_version')!r}"
        )

    expected_packages = contract.get("packages")
    expected_packages = expected_packages if isinstance(expected_packages, Mapping) else {}
    actual_packages = actual.get("packages")
    actual_packages = actual_packages if isinstance(actual_packages, Mapping) else {}
    for name, expected in expected_packages.items():
        observed = actual_packages.get(name)
        if observed != expected:
            failures.append(f"{name}: expected {expected!r}, found {observed!r}")

    expected_opencv = contract.get("opencv")
    expected_opencv = expected_opencv if isinstance(expected_opencv, Mapping) else {}
    actual_opencv = actual.get("opencv")
    actual_opencv = actual_opencv if isinstance(actual_opencv, Mapping) else {}
    for key in ("version", "gstreamer"):
        expected = expected_opencv.get(key)
        observed = actual_opencv.get(key)
        if observed != expected:
            failures.append(f"opencv {key}: expected {expected!r}, found {observed!r}")
    expected_prefix = str(expected_opencv.get("path_prefix") or "")
    observed_path = str(actual_opencv.get("path") or "")
    if expected_prefix and not observed_path.startswith(expected_prefix):
        failures.append(
            f"opencv path: expected prefix {expected_prefix!r}, found {observed_path!r}"
        )

    required_providers = set(contract.get("required_onnxruntime_providers") or ())
    actual_providers = set(actual.get("onnxruntime_providers") or ())
    missing_providers = sorted(required_providers - actual_providers)
    if missing_providers:
        failures.append(
            "onnxruntime providers: missing " + ", ".join(missing_providers)
        )

    for name, detail in sorted((actual.get("errors") or {}).items()):
        failures.append(f"{name}: {detail}")
    return failures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify the production Jetson runtime against its qualified manifest."
    )
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT_PATH)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    contract = json.loads(args.contract.read_text(encoding="utf-8"))
    project = contract.get("project")
    project = project if isinstance(project, Mapping) else {}
    actual = collect_environment(
        str(project.get("distribution") or "smartcampus-edge"),
        tuple(str(value) for value in contract.get("forbidden_distributions") or ()),
        tuple(str(value) for value in (contract.get("packages") or {}).keys()),
    )
    failures = compare_environment(actual, contract)
    report = {
        "status": "failed" if failures else "ok",
        "contract": str(args.contract),
        "actual": actual,
        "failures": failures,
    }
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    elif failures:
        print("Jetson runtime contract failed:", file=sys.stderr)
        for failure in failures:
            print(f"- {failure}", file=sys.stderr)
    else:
        print(
            "Jetson runtime contract: PASS "
            f"(L4T {actual['l4t_release']}, Python {actual['python']})"
        )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
