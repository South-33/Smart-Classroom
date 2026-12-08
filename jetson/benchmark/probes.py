"""Calibrated synthetic interference ('bubble') and causal stage-delay probes.

Inspired by Bubble-Up / Bubble-Flux and Coz causal profiling: instead of
guessing how a new model, background worker, memory footprint, or stage
optimization affects a live 30 FPS Jetson pipeline, inject calibrated real
hardware pressure on the actual Orin Nano SoC and measure the impact.
"""
from __future__ import annotations

import json
import math
import threading
import time
from typing import Any, Callable


PROBE_KINDS = ("gpu", "cpu", "emc", "ram", "delay")
ABLATION_SUBSYSTEMS = ("recording", "preview", "passage", "pad", "face_id")


def parse_ablation_list(raw: str | list[str] | tuple[str, ...] | None) -> list[str]:
    """Normalize and validate subsystem ablation names."""
    if not raw:
        return []
    if isinstance(raw, str):
        items = [part.strip().lower() for part in raw.replace(",", " ").split() if part.strip()]
    else:
        items = [str(part).strip().lower() for part in raw if str(part).strip()]
    unknown = [item for item in items if item not in ABLATION_SUBSYSTEMS]
    if unknown:
        raise ValueError(
            f"Unknown --disable subsystem(s): {', '.join(unknown)}. "
            f"Supported: {', '.join(ABLATION_SUBSYSTEMS)}"
        )
    return sorted(set(items))


def _parse_scalar(raw: str) -> Any:
    text = raw.strip()
    if text.lower() in {"true", "false"}:
        return text.lower() == "true"
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def parse_probe_spec(raw: str | dict[str, Any]) -> dict[str, Any]:
    """Parse a probe spec from JSON or concise CLI form 'kind:k=v,k=v'."""
    if isinstance(raw, dict):
        return dict(raw)
    text = str(raw).strip()
    if not text:
        raise ValueError("Probe specification cannot be empty")
    if text.startswith("{"):
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("JSON probe specification must be an object")
        return parsed
    kind, sep, rest = text.partition(":")
    spec: dict[str, Any] = {"kind": kind.strip().lower()}
    if sep and rest.strip():
        # Accept comma, semicolon, or whitespace separators (PowerShell joins unquoted commas with spaces).
        for pair in rest.replace(",", " ").replace(";", " ").split():
            key, eq, value = pair.partition("=")
            if not eq or not key.strip():
                raise ValueError(f"Invalid probe parameter '{pair}'; expected key=value")
            k = key.strip()
            v = value.strip()
            if k == "phases":
                spec[k] = [item.strip() for item in v.replace("+", "|").split("|") if item.strip()]
            else:
                spec[k] = _parse_scalar(v)
    return spec


def validate_probes(
    raw_probes: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None,
    valid_phases: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Validate and normalize probe definitions before starting a hardware run."""
    if not raw_probes:
        return []
    normalized: list[dict[str, Any]] = []
    for index, entry in enumerate(raw_probes):
        spec = parse_probe_spec(entry)
        kind = str(spec.get("kind", "")).strip().lower()
        if kind not in PROBE_KINDS:
            raise ValueError(
                f"Probe #{index + 1} has unknown kind '{kind}'. "
                f"Supported: {', '.join(PROBE_KINDS)}"
            )
        phases = spec.get("phases")
        if phases is not None:
            if isinstance(phases, str):
                phases = [item.strip() for item in phases.replace(",", " ").split() if item.strip()]
            if not isinstance(phases, list) or not phases or not all(isinstance(p, str) and p for p in phases):
                raise ValueError(f"Probe #{index + 1} phases must be a nonempty list of phase names")
            if valid_phases is not None:
                unknown = [p for p in phases if p not in valid_phases]
                if unknown:
                    raise ValueError(f"Probe #{index + 1} references unknown phase(s): {', '.join(unknown)}")
            phases = sorted(set(phases))

        clean: dict[str, Any] = {"kind": kind}
        if phases is not None:
            clean["phases"] = phases

        def _pos_float(key: str, default: float, *, maximum: float) -> float:
            val = float(spec.get(key, default))
            if not math.isfinite(val) or val <= 0 or val > maximum:
                raise ValueError(f"Probe '{kind}' {key} must be in (0, {maximum}]")
            return round(val, 4)

        if kind == "gpu":
            dur = _pos_float("duration_ms", 3.0, maximum=500.0)
            period = _pos_float("period_ms", max(33.333, dur), maximum=5000.0)
            if period < dur:
                raise ValueError("GPU probe period_ms cannot be smaller than duration_ms")
            clean["duration_ms"] = dur
            clean["period_ms"] = period
        elif kind == "cpu":
            threads = int(spec.get("threads", 1))
            if threads < 1 or threads > 6:
                raise ValueError("CPU probe threads must be between 1 and 6")
            clean["threads"] = threads
            clean["duty_percent"] = _pos_float("duty_percent", 50.0, maximum=100.0)
            clean["period_ms"] = _pos_float("period_ms", 20.0, maximum=1000.0)
        elif kind == "emc":
            buffer_mb = int(spec.get("buffer_mb", 32))
            if buffer_mb < 4 or buffer_mb > 512:
                raise ValueError("EMC probe buffer_mb must be between 4 and 512")
            clean["buffer_mb"] = buffer_mb
            clean["duty_percent"] = _pos_float("duty_percent", 50.0, maximum=100.0)
            clean["period_ms"] = _pos_float("period_ms", 20.0, maximum=1000.0)
        elif kind == "ram":
            mb = int(spec.get("mb", 256))
            if mb < 16 or mb > 4096:
                raise ValueError("RAM probe mb must be between 16 and 4096")
            clean["mb"] = mb
        elif kind == "delay":
            stage = str(spec.get("stage", "")).strip()
            if not stage:
                raise ValueError("Delay probe requires a nonempty 'stage' name")
            clean["stage"] = stage
            clean["delay_ms"] = _pos_float("delay_ms", 2.0, maximum=200.0)
        normalized.append(clean)
    return normalized


class ProbeController:
    """Runs calibrated hardware interference bubbles and tracks causal delays."""

    def __init__(
        self,
        probes: list[dict[str, Any]],
        phase_getter: Callable[[], str],
        *,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.specs = list(probes)
        self._phase_getter = phase_getter
        self._stop = stop_event if stop_event is not None else threading.Event()
        self._threads: list[threading.Thread] = []
        self._lock = threading.Lock()
        self._stats: list[dict[str, Any]] = [
            {"spec": spec, "bursts": 0, "total_work_ms": 0.0, "bytes_copied": 0, "calibration": None, "error": None}
            for spec in self.specs
        ]
        self._delay_map: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        for idx, spec in enumerate(self.specs):
            if spec["kind"] == "delay":
                self._delay_map.setdefault(spec["stage"], []).append((idx, spec))

    def _is_active(self, spec: dict[str, Any]) -> bool:
        phase = self._phase_getter()
        if phase == "warmup":
            return False
        wanted = spec.get("phases")
        return True if wanted is None else phase in wanted

    def maybe_delay_stage(self, stage: str) -> None:
        """Apply any active Coz-style causal delay registered for ``stage``."""
        entries = self._delay_map.get(stage)
        if not entries:
            return
        for idx, spec in entries:
            if not self._is_active(spec):
                continue
            target_s = spec["delay_ms"] / 1000.0
            t0 = time.perf_counter()
            if target_s >= 0.002:
                time.sleep(target_s - 0.0005)
            while (time.perf_counter() - t0) < target_s:
                pass
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self._stats[idx]["bursts"] += 1
                self._stats[idx]["total_work_ms"] += elapsed_ms

    def start(self) -> None:
        for idx, spec in enumerate(self.specs):
            kind = spec["kind"]
            if kind == "delay":
                continue
            if kind == "cpu":
                for worker_i in range(spec["threads"]):
                    t = threading.Thread(
                        target=self._run_cpu_bubble,
                        args=(idx, spec),
                        name=f"probe-cpu-{idx}-{worker_i}",
                        daemon=True,
                    )
                    self._threads.append(t)
                    t.start()
            elif kind == "emc":
                t = threading.Thread(
                    target=self._run_emc_bubble,
                    args=(idx, spec),
                    name=f"probe-emc-{idx}",
                    daemon=True,
                )
                self._threads.append(t)
                t.start()
            elif kind == "ram":
                t = threading.Thread(
                    target=self._run_ram_bubble,
                    args=(idx, spec),
                    name=f"probe-ram-{idx}",
                    daemon=True,
                )
                self._threads.append(t)
                t.start()
            elif kind == "gpu":
                t = threading.Thread(
                    target=self._run_gpu_bubble,
                    args=(idx, spec),
                    name=f"probe-gpu-{idx}",
                    daemon=True,
                )
                self._threads.append(t)
                t.start()

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=5.0)
        self._threads.clear()

    def __enter__(self) -> "ProbeController":
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    def _run_cpu_bubble(self, idx: int, spec: dict[str, Any]) -> None:
        import numpy as np

        period_s = spec["period_ms"] / 1000.0
        busy_s = period_s * (spec["duty_percent"] / 100.0)
        idle_s = max(0.0, period_s - busy_s)
        # Small L1-resident matrix multiply releases the Python GIL in C/BLAS
        # so we measure real CPU core contention, not Python GIL contention.
        a = np.ones((64, 64), dtype=np.float32)
        b = np.ones((64, 64), dtype=np.float32)
        out = np.empty((64, 64), dtype=np.float32)
        while not self._stop.is_set():
            if not self._is_active(spec):
                self._stop.wait(0.05)
                continue
            t0 = time.perf_counter()
            while (time.perf_counter() - t0) < busy_s and not self._stop.is_set():
                np.matmul(a, b, out=out)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self._stats[idx]["bursts"] += 1
                self._stats[idx]["total_work_ms"] += elapsed_ms
            if idle_s > 0:
                self._stop.wait(idle_s)

    def _run_emc_bubble(self, idx: int, spec: dict[str, Any]) -> None:
        import numpy as np

        half_bytes = (spec["buffer_mb"] // 2) * 1024 * 1024
        src = np.ones(half_bytes, dtype=np.uint8)
        dst = np.empty(half_bytes, dtype=np.uint8)
        period_s = spec["period_ms"] / 1000.0
        busy_s = period_s * (spec["duty_percent"] / 100.0)
        idle_s = max(0.0, period_s - busy_s)
        chunk = min(half_bytes, 4 * 1024 * 1024)
        offset = 0
        while not self._stop.is_set():
            if not self._is_active(spec):
                self._stop.wait(0.05)
                continue
            t0 = time.perf_counter()
            copied = 0
            while (time.perf_counter() - t0) < busy_s and not self._stop.is_set():
                end = offset + chunk
                if end > half_bytes:
                    offset = 0
                    end = chunk
                np.copyto(dst[offset:end], src[offset:end])
                copied += (end - offset) * 2
                offset = end
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self._stats[idx]["bursts"] += 1
                self._stats[idx]["total_work_ms"] += elapsed_ms
                self._stats[idx]["bytes_copied"] += copied
            if idle_s > 0:
                self._stop.wait(idle_s)

    def _run_ram_bubble(self, idx: int, spec: dict[str, Any]) -> None:
        import numpy as np

        target_bytes = spec["mb"] * 1024 * 1024
        held: Any | None = None
        while not self._stop.is_set():
            active = self._is_active(spec)
            if active and held is None:
                t0 = time.perf_counter()
                # Releases the GIL in C while faulting every physical page.
                held = np.ones(target_bytes, dtype=np.uint8)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                with self._lock:
                    self._stats[idx]["bursts"] += 1
                    self._stats[idx]["total_work_ms"] += elapsed_ms
            elif not active and held is not None:
                held = None
            self._stop.wait(0.025)
        held = None

    def _run_gpu_bubble(self, idx: int, spec: dict[str, Any]) -> None:
        try:
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is not available for GPU probe")
            stream = torch.cuda.Stream()
            dim = 512
            with torch.cuda.stream(stream):
                a = torch.randn((dim, dim), dtype=torch.float16, device="cuda")
                b = torch.randn((dim, dim), dtype=torch.float16, device="cuda")
                for _ in range(3):
                    _ = torch.mm(a, b)
                stream.synchronize()
                t0 = time.perf_counter()
                cal_iters = 8
                for _ in range(cal_iters):
                    _ = torch.mm(a, b)
                stream.synchronize()
                unit_ms = max(0.05, ((time.perf_counter() - t0) * 1000.0) / cal_iters)
                reps = max(1, int(round(spec["duration_ms"] / unit_ms)))
                with self._lock:
                    self._stats[idx]["calibration"] = {
                        "matmul_dim": dim,
                        "unit_ms": round(unit_ms, 4),
                        "reps_per_burst": reps,
                    }
            period_s = spec["period_ms"] / 1000.0
            while not self._stop.is_set():
                if not self._is_active(spec):
                    self._stop.wait(0.05)
                    continue
                t0 = time.perf_counter()
                with torch.cuda.stream(stream):
                    for _ in range(reps):
                        _ = torch.mm(a, b)
                stream.synchronize()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                with self._lock:
                    self._stats[idx]["bursts"] += 1
                    self._stats[idx]["total_work_ms"] += elapsed_ms
                remaining = period_s - (time.perf_counter() - t0)
                if remaining > 0:
                    self._stop.wait(remaining)
        except Exception as exc:
            with self._lock:
                self._stats[idx]["error"] = f"{type(exc).__name__}: {exc}"

    def summary(self) -> list[dict[str, Any]]:
        with self._lock:
            output = []
            for row in self._stats:
                bursts = row["bursts"]
                total_ms = row["total_work_ms"]
                item: dict[str, Any] = {
                    **row["spec"],
                    "bursts": bursts,
                    "mean_burst_ms": round(total_ms / bursts, 3) if bursts > 0 else None,
                    "total_work_ms": round(total_ms, 2),
                }
                if row["bytes_copied"] > 0 and total_ms > 0:
                    item["achieved_dram_gb_s"] = round(
                        (row["bytes_copied"] / 1e9) / (total_ms / 1000.0), 3
                    )
                if row["calibration"] is not None:
                    item["calibration"] = row["calibration"]
                if row["error"] is not None:
                    item["error"] = row["error"]
                output.append(item)
            return output
