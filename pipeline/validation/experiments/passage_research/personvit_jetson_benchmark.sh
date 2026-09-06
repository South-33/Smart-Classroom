#!/usr/bin/env bash
set -euo pipefail

python - <<'PY'
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import time

import numpy as np

from pipeline.validation.run_workload_profile import _EngineGuard
from smartcampus.person.archive.personvit_encoder import PersonViTEncoder


ROOT = Path.cwd()
MODEL = ROOT / "output/soma_personvit/personvit_vits16_ain_unified_aug_n.onnx"
OUTPUT = ROOT / "output/experiments/passage_research/personvit_jetson_benchmark_v1.json"
EXPECTED_SHA256 = "2349528f4c97d519a80f99ff4d8950993de7f2e37801d4c3bc8a445448b37d23"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def nrestarts() -> int:
    completed = subprocess.run(
        ["systemctl", "--user", "show", "smartcampus-engine.service", "-p", "NRestarts", "--value"],
        capture_output=True,
        check=False,
        text=True,
        timeout=5.0,
    )
    try:
        return int(completed.stdout.strip())
    except ValueError:
        return -1


def engine_active() -> bool:
    return subprocess.run(
        ["systemctl", "--user", "is-active", "--quiet", "smartcampus-engine.service"],
        check=False,
        timeout=5.0,
    ).returncode == 0


def rss_mib() -> float:
    # Linux ru_maxrss is KiB.
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def mem_available_mib() -> float:
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return float(line.split()[1]) / 1024.0
    raise RuntimeError("MemAvailable missing from /proc/meminfo")


def tegrastats_once() -> str | None:
    try:
        completed = subprocess.run(
            ["tegrastats", "--interval", "100", "--count", "1"],
            capture_output=True,
            check=False,
            text=True,
            timeout=3.0,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = (completed.stdout or completed.stderr).strip()
    return text or None


def summary(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "p50": float(np.quantile(arr, 0.50)),
        "p90": float(np.quantile(arr, 0.90)),
        "p95": float(np.quantile(arr, 0.95)),
        "p99": float(np.quantile(arr, 0.99)),
        "max": float(arr.max()),
    }


model_sha = sha256(MODEL)
if model_sha != EXPECTED_SHA256:
    raise RuntimeError(f"model sha mismatch: {model_sha}")

before_restarts = nrestarts()
was_active = engine_active()
if not was_active:
    raise RuntimeError("production engine was not active before the benchmark")

result: dict[str, object] = {
    "schema_version": 1,
    "benchmark_id": "personvit_jetson_benchmark_v1",
    "model": {"path": str(MODEL.relative_to(ROOT)), "sha256": model_sha, "bytes": MODEL.stat().st_size},
    "engine": {"active_before": was_active, "nrestarts_before": before_restarts},
}

with _EngineGuard(manage_engine=True) as guard:
    if engine_active():
        raise RuntimeError("engine guard did not stop the engine")
    rss_before = rss_mib()
    mem_before = mem_available_mib()
    tegra_before = tegrastats_once()

    init_started = time.perf_counter()
    encoder = PersonViTEncoder(MODEL)
    init_ms = (time.perf_counter() - init_started) * 1000.0
    rss_after_init = rss_mib()
    mem_after_init = mem_available_mib()
    tegra_after_init = tegrastats_once()

    if "CUDAExecutionProvider" not in encoder.providers_active:
        raise RuntimeError(f"CUDA provider not active: {encoder.providers_active}")

    rng = np.random.default_rng(20260906)
    frame = rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
    detections = np.asarray(
        [
            [520.0, 600.0, 300.0, 700.0],
            [960.0, 570.0, 280.0, 650.0],
            [1350.0, 560.0, 260.0, 620.0],
            [1650.0, 590.0, 220.0, 580.0],
        ],
        dtype=np.float32,
    )

    batches: dict[str, object] = {}
    for batch_size in (1, 2, 4):
        batch = detections[:batch_size]
        for _ in range(10):
            encoder(frame, batch)
        end_to_end_ms: list[float] = []
        inference_ms: list[float] = []
        for _ in range(80):
            started = time.perf_counter()
            embeddings = encoder(frame, batch)
            end_to_end_ms.append((time.perf_counter() - started) * 1000.0)
            inference_ms.append(float(encoder.last_inference_ms))
            if len(embeddings) != batch_size:
                raise RuntimeError("embedding batch size mismatch")
        batches[str(batch_size)] = {
            "calls": len(end_to_end_ms),
            "images_per_call": batch_size,
            "end_to_end_ms": summary(end_to_end_ms),
            "onnx_inference_ms": summary(inference_ms),
        }

    rss_after_benchmark = rss_mib()
    mem_after_benchmark = mem_available_mib()
    tegra_after_benchmark = tegrastats_once()
    result.update(
        {
            "encoder": encoder.metadata,
            "session_init_ms": init_ms,
            "resource": {
                "rss_before_mib": rss_before,
                "rss_after_init_mib": rss_after_init,
                "rss_after_benchmark_mib": rss_after_benchmark,
                "rss_increase_mib": rss_after_benchmark - rss_before,
                "mem_available_before_mib": mem_before,
                "mem_available_after_init_mib": mem_after_init,
                "mem_available_after_benchmark_mib": mem_after_benchmark,
                "system_ram_used_increase_mib": mem_before - mem_after_benchmark,
                "tegrastats_before": tegra_before,
                "tegrastats_after_init": tegra_after_init,
                "tegrastats_after_benchmark": tegra_after_benchmark,
            },
            "batches": batches,
            "guard": {"was_active": guard.was_active},
        }
    )

after_restarts = nrestarts()
active_after = engine_active()
result["engine"] = {
    **result["engine"],
    "active_after": active_after,
    "nrestarts_after": after_restarts,
    "nrestarts_delta": after_restarts - before_restarts if min(before_restarts, after_restarts) >= 0 else None,
}
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, indent=2))

if not active_after:
    raise RuntimeError("engine did not restore active")
if before_restarts >= 0 and after_restarts != before_restarts:
    raise RuntimeError(f"engine NRestarts changed: {before_restarts} -> {after_restarts}")
PY
