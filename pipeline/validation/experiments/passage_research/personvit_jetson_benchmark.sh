#!/usr/bin/env bash
set -euo pipefail

# Jetson-only microbenchmark for the exact production PersonViT TensorRT path.
# It deliberately stops the production engine because TensorRT/PyTorch CUDA
# timings are not trustworthy when they contend with the live inference loop.
# _EngineGuard restores the engine even when this benchmark raises.
python - <<'PY'
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import resource
import subprocess
import time

import numpy as np

from pipeline.validation.run_workload_profile import _EngineGuard
from smartcampus.passage.personvit_tensorrt import TensorRTPersonViT, engine_manifest_path
from smartcampus.system_resources import jetson_power_snapshot, jetson_thermal_snapshot


ROOT = Path.cwd()
CONFIG = ROOT / "config.json"
OUTPUT = ROOT / "output/experiments/passage_research/personvit_jetson_benchmark_v2.json"
EXPECTED_MODEL_SHA256 = "2349528f4c97d519a80f99ff4d8950993de7f2e37801d4c3bc8a445448b37d23"
WARMUP_CALLS = 12
MEASURED_CALLS = 100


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


config = json.loads(CONFIG.read_text(encoding="utf-8"))
passage = config.get("passage") or {}
if not bool(passage.get("enabled")):
    raise RuntimeError("production passage is disabled")
model = (ROOT / str(passage["personvit_model_path"])).resolve()
engine = (ROOT / str(passage["personvit_engine_path"])).resolve()
manifest = engine_manifest_path(engine)
model_sha = sha256(model)
if model_sha != EXPECTED_MODEL_SHA256:
    raise RuntimeError(f"model sha mismatch: {model_sha}")

before_restarts = nrestarts()
was_active = engine_active()
if not was_active:
    raise RuntimeError("production engine was not active before the benchmark")

result: dict[str, object] = {
    "schema_version": 2,
    "benchmark_id": "personvit_jetson_benchmark_v2_production_tensorrt",
    "purpose": "measure the exact production PersonViT TensorRT runner by supported batch size",
    "model": {"path": str(model.relative_to(ROOT)), "sha256": model_sha, "bytes": model.stat().st_size},
    "engine_artifact": {
        "path": str(engine.relative_to(ROOT)),
        "sha256": sha256(engine),
        "bytes": engine.stat().st_size,
        "manifest_path": str(manifest.relative_to(ROOT)),
        "manifest_sha256": sha256(manifest),
    },
    "production_config": {"path": "config.json", "sha256": sha256(CONFIG)},
    "engine_service": {"active_before": was_active, "nrestarts_before": before_restarts},
    "method": {
        "warmup_calls_per_batch": WARMUP_CALLS,
        "measured_calls_per_batch": MEASURED_CALLS,
        "batch_sizes": list(range(1, 9)),
        "input": "deterministic uint8 BGR 1920x1080 frame with eight fixed person boxes; production crop() then production embed_crops()",
    },
}

with _EngineGuard(manage_engine=True) as guard:
    if engine_active():
        raise RuntimeError("engine guard did not stop the engine")
    rss_before = rss_mib()
    power_before = jetson_power_snapshot()
    thermal_before = jetson_thermal_snapshot()

    init_started = time.perf_counter()
    runner = TensorRTPersonViT(engine, model)
    init_ms = (time.perf_counter() - init_started) * 1000.0

    rng = np.random.default_rng(20260910)
    frame = rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
    boxes = [
        (40, 280, 250, 1010),
        (270, 310, 490, 1020),
        (500, 260, 730, 1000),
        (740, 300, 960, 1030),
        (970, 290, 1180, 1015),
        (1190, 270, 1400, 1005),
        (1410, 300, 1630, 1025),
        (1640, 280, 1880, 1010),
    ]

    batches: dict[str, object] = {}
    for batch_size in range(1, 9):
        active_boxes = boxes[:batch_size]
        for _ in range(WARMUP_CALLS):
            crops = [runner.crop(frame, box) for box in active_boxes]
            runner.embed_crops(crops)

        crop_ms: list[float] = []
        embed_wall_ms: list[float] = []
        tensorrt_ms: list[float] = []
        total_ms: list[float] = []
        for _ in range(MEASURED_CALLS):
            total_started = time.perf_counter()
            crop_started = time.perf_counter()
            crops = [runner.crop(frame, box) for box in active_boxes]
            crop_ms.append((time.perf_counter() - crop_started) * 1000.0)
            embed_started = time.perf_counter()
            embeddings = runner.embed_crops(crops)
            embed_wall_ms.append((time.perf_counter() - embed_started) * 1000.0)
            tensorrt_ms.append(float(runner.last_inference_ms))
            total_ms.append((time.perf_counter() - total_started) * 1000.0)
            if len(embeddings) != batch_size:
                raise RuntimeError("embedding batch size mismatch")
        batches[str(batch_size)] = {
            "calls": MEASURED_CALLS,
            "images_per_call": batch_size,
            "crop_ms": summary(crop_ms),
            "embed_wall_ms": summary(embed_wall_ms),
            "tensorrt_stream_ms": summary(tensorrt_ms),
            "crop_plus_embed_wall_ms": summary(total_ms),
        }

    result.update(
        {
            "runner": {
                "runtime_name": runner.runtime_name,
                "init_ms": init_ms,
                "inference_calls_after_measurement": runner.inference_calls,
                "inference_images_after_measurement": runner.inference_images,
            },
            "resource": {
                "rss_before_mib": rss_before,
                "rss_after_mib": rss_mib(),
                "power_before": power_before,
                "power_after": jetson_power_snapshot(),
                "thermal_before": thermal_before,
                "thermal_after": jetson_thermal_snapshot(),
            },
            "batches": batches,
            "guard": {"was_active": guard.was_active},
        }
    )
    runner.close()

after_restarts = nrestarts()
active_after = engine_active()
result["engine_service"] = {
    **result["engine_service"],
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
