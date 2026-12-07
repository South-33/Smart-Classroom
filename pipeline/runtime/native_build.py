"""Shared hash-addressed C++17 native library builder for pipeline stages."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Sequence


def find_cxx_compiler(label: str) -> str:
    configured = os.environ.get("CXX", "").strip()
    candidates = [configured] if configured else []
    candidates.append("g++")
    for candidate in candidates:
        if path := shutil.which(candidate):
            return path
    raise RuntimeError(f"{label} requires g++ or CXX")


def native_source_key(
    source: Path,
    *,
    abi_version: int,
    extra_compile_flags: Sequence[str] = (),
    extra_link_flags: Sequence[str] = (),
) -> str:
    digest = hashlib.sha256()
    digest.update(source.read_bytes())
    digest.update(f"abi={abi_version}\n".encode())
    digest.update(sys.platform.encode())
    digest.update(platform.machine().encode())
    if extra_compile_flags or extra_link_flags:
        digest.update((" ".join((*extra_compile_flags, *extra_link_flags)) + "\n").encode())
    return digest.hexdigest()[:20]


def build_native_library(
    *,
    source: Path,
    output_dir: Path,
    prefix: str,
    abi_version: int,
    label: str,
    linux_only: bool = False,
    extra_compile_flags: Sequence[str] = (),
    extra_link_flags: Sequence[str] = (),
    arm64_native: bool = False,
) -> Path:
    """Compile a source-hashed shared library atomically if not already cached."""
    if linux_only and not sys.platform.startswith("linux"):
        raise RuntimeError(f"{label} is qualified only on Linux")
    extension = ".dll" if sys.platform == "win32" else ".so"
    key = native_source_key(
        source,
        abi_version=abi_version,
        extra_compile_flags=extra_compile_flags,
        extra_link_flags=extra_link_flags,
    )
    output = output_dir / f"{prefix}-{key}{extension}"
    if output.is_file():
        return output
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + f".tmp-{os.getpid()}")
    command = [
        find_cxx_compiler(label),
        "-O3",
        "-std=c++17",
        "-DNDEBUG",
        *extra_compile_flags,
    ]
    if sys.platform == "win32":
        command.extend(("-shared", "-static"))
    else:
        command.extend(("-fPIC", "-shared"))
    if arm64_native and platform.machine().lower() in {"aarch64", "arm64"}:
        command.append("-mcpu=native")
    command.extend((str(source), "-o", str(temporary), *extra_link_flags))
    try:
        completed = subprocess.run(command, check=False, capture_output=True, text=True)
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()
            raise RuntimeError(
                f"{label} build failed"
                + (f": {detail}" if detail else f" (exit {completed.returncode})")
            )
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output
