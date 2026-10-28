"""Synthetic scene demand through the real engine and appliance clients."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, replace
import functools
import gc
import hashlib
import http.client
import importlib.metadata
import json
import math
import os
from pathlib import Path
import queue
import re
import signal
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any
from urllib.request import urlopen

import numpy as np

from pipeline.runtime.config import DEFAULT_TOPDOWN_POSE_ENGINE_BATCH, load_production_config
from pipeline.preview.ipc import default_ipc_dir, read_status
from pipeline.runtime.timing_trace import stage_marker


PAUSED_UNITS = [
    f"smartcampus-{name}.service"
    for name in ("engine", "recorder", "media", "remote", "shared")
]
PASSIVE_UNITS = [
    f"smartcampus-{name}.service"
    for name in ("terminal", "telemetry")
]
UNITS = [*PAUSED_UNITS, *PASSIVE_UNITS]
SERVICE_USER_ENV = "SMARTCAMPUS_BENCHMARK_SERVICE_USER"
CLIENT_RESOURCE_PROPERTIES = (
    "MemoryHigh",
    "MemoryMax",
    "MemorySwapMax",
    "TasksMax",
    "CPUQuota",
    "CPUWeight",
    "IOWeight",
    "Nice",
    "CPUSchedulingPolicy",
    "IOSchedulingClass",
    "OOMScoreAdjust",
    "KillMode",
    "TimeoutStopSec",
)

# Capacity runs count every unit of work but record only part of the
# high-frequency stage timeline. Detector/pose/PAD/face-ID stay fully traced
# because their per-phase execution is part of workload coverage. This keeps
# one benchmark method useful for diagnosis without making trace serialization
# the capacity limit it is meant to measure.
TRACE_SAMPLE_EVERY = 8
FULL_TRACE_STAGES = frozenset({"detector", "pose", "face_id", "pad", "model_batch"})


class _SyntheticEnrollmentFrames:
    """Reuse seeded enrollment pixels instead of timing random-image allocation.

    The benchmark is intended to exercise production pose/AdaFace/admission/save
    work, not NumPy random filling. One independent texture per maximum pose lane
    keeps simultaneously submitted B4 frames non-overlapping. Later batches use
    full-width rolling row views, which remain C-contiguous and allocation-free.
    """

    _HEIGHT = 384
    _WIDTH = 640
    _CHANNELS = 3
    _ROW_STEP = 97  # Coprime with 384, so a lane repeats only after 384 batches.

    def __init__(
        self,
        seed: int,
        *,
        lanes: int = DEFAULT_TOPDOWN_POSE_ENGINE_BATCH,
    ) -> None:
        if lanes < 1:
            raise ValueError("synthetic enrollment lanes must be positive")
        rng = np.random.default_rng(int(seed))
        base = rng.integers(
            55,
            190,
            size=(lanes, self._HEIGHT, self._WIDTH, self._CHANNELS),
            dtype=np.uint8,
        )
        # Duplicate rows once so every rolling full-height window is a
        # C-contiguous view; no per-request pixel copy or RNG fill is needed.
        self._rows = np.concatenate((base, base), axis=1)
        self._lanes = int(lanes)
        self._batch_index = 0

    def take(self, count: int) -> list[np.ndarray]:
        requested = int(count)
        if not 1 <= requested <= self._lanes:
            raise ValueError(
                f"synthetic enrollment batch {requested} exceeds {self._lanes} lanes"
            )
        offset = (self._batch_index * self._ROW_STEP) % self._HEIGHT
        self._batch_index += 1
        return [
            self._rows[lane, offset : offset + self._HEIGHT]
            for lane in range(requested)
        ]


def _clock_anchor(label: str) -> dict[str, int | str]:
    """Bind benchmark monotonic clocks to UTC without pretending they are UTC."""
    perf_before = time.perf_counter_ns()
    monotonic_before = time.monotonic_ns()
    utc_ns = time.time_ns()
    monotonic_after = time.monotonic_ns()
    perf_after = time.perf_counter_ns()
    return {
        "label": label,
        "utc_ns": utc_ns,
        "perf_counter_ns": (perf_before + perf_after) // 2,
        "perf_counter_uncertainty_ns": perf_after - perf_before,
        "monotonic_ns": (monotonic_before + monotonic_after) // 2,
        "monotonic_uncertainty_ns": monotonic_after - monotonic_before,
    }


def _user_manager_command(tool: str, *args: str) -> list[str]:
    """Address the installed user manager during a privileged diagnostic run."""
    command = [tool, "--user"]
    service_user = os.environ.get(SERVICE_USER_ENV, "").strip()
    if service_user:
        if not re.fullmatch(r"[a-z_][a-z0-9_-]*[$]?", service_user):
            raise ValueError(f"Invalid {SERVICE_USER_ENV}: {service_user!r}")
        if getattr(os, "geteuid", lambda: 1)() != 0:
            raise RuntimeError(f"{SERVICE_USER_ENV} is only valid for a privileged diagnostic run")
        command.append(f"--machine={service_user}@.host")
    command.extend(args)
    return command


@contextmanager
def device_lock(root: Path | None = None):
    """Two benchmark commands must not share cameras or restore each other."""
    import fcntl
    path = Path.home()/".local/state/smartcampus/benchmark.lock"
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another benchmark is using the Jetson. Wait for it to finish.") from exc
        if root is not None:
            handle.seek(0)
            previous = handle.read().strip()
            if previous:
                state_path = Path(previous)/"services.json"
                if state_path.is_file() and not json.loads(state_path.read_text()).get("restored"):
                    raise RuntimeError(f"An interrupted run needs recovery. Run benchmark recover {previous}")
            handle.seek(0)
            handle.truncate()
            handle.write(str(root))
            handle.flush()
        yield


def _service_resource_properties(unit: str) -> dict[str, str]:
    """Read installed resource and shutdown controls the benchmark can reproduce."""
    service_user = os.environ.get(SERVICE_USER_ENV, "").strip()
    if service_user:
        details = subprocess.check_output(
            _user_manager_command(
                "systemctl",
                "show",
                "-p",
                "FragmentPath",
                "-p",
                "DropInPaths",
                unit,
            ),
            text=True,
        )
        paths: list[Path] = []
        for line in details.splitlines():
            key, separator, value = line.partition("=")
            if not separator or not value:
                continue
            if key == "FragmentPath":
                paths.append(Path(value))
            elif key == "DropInPaths":
                paths.extend(Path(path) for path in shlex.split(value))
        text = "\n".join(path.read_text(encoding="utf-8") for path in paths)
    else:
        text = subprocess.check_output(
            _user_manager_command("systemctl", "cat", unit),
            text=True,
        )
    properties: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "[")):
            continue
        key, separator, value = stripped.partition("=")
        if separator and key in CLIENT_RESOURCE_PROPERTIES and value:
            properties[key] = value
    return properties


def _installed_service_environment(name: str, unit: str) -> list[str]:
    declared = subprocess.check_output(
        _user_manager_command("systemctl", "show", "--value", "-p", "Environment", unit)
    ).decode()
    entries = shlex.split(declared)
    if name == "remote":
        env_path = Path.home() / ".config" / "smartcampus" / f"{name}.env"
        entries += subprocess.check_output(
            [
                "bash",
                "-c",
                'set -a; [ ! -f "$1" ] || source "$1"; env -0',
                "benchmark",
                str(env_path),
            ]
        ).decode().split("\0")
    return entries


def service_settings() -> dict:
    """Read allowed compute settings, never service credentials."""
    from ui.dashboard.terminal.power import DisplayPower

    settings = {}
    for name in ("engine", "recorder", "media", "remote"):
        unit = f"smartcampus-{name}.service"
        pid = int(subprocess.check_output(
            _user_manager_command("systemctl", "show", "--value", "-p", "MainPID", unit)
        ))
        source = "running process"
        if pid > 0:
            try:
                entries = Path(f"/proc/{pid}/environ").read_bytes().decode().split("\0")
                nice = os.getpriority(os.PRIO_PROCESS, pid)
            except (OSError, UnicodeError):
                entries = _installed_service_environment(name, unit)
                nice = int(
                    subprocess.check_output(
                        _user_manager_command("systemctl", "show", "--value", "-p", "Nice", unit)
                    )
                )
                source = "installed launch settings (process environment unreadable)"
        else:
            entries = _installed_service_environment(name, unit)
            nice = int(
                subprocess.check_output(
                    _user_manager_command("systemctl", "show", "--value", "-p", "Nice", unit)
                )
            )
            source = "installed launch settings"
        values = {}
        for item in entries:
            key, _, value = item.partition("=")
            if key.startswith("SMARTCAMPUS_JETSON_") or key in {
                "MALLOC_ARENA_MAX", "PYTORCH_CUDA_ALLOC_CONF"} or (
                    name == "media" and key in {"DISPLAY", "XAUTHORITY"}
                ):
                values[key] = value
        settings[name] = {
            "environment": values,
            "nice": nice,
            "systemd_properties": _service_resource_properties(unit),
            "source": source,
        }
    try:
        display = DisplayPower().snapshot()
        settings["display_power"] = {key: display[key] for key in ("mode", "idle_seconds")}
        if "schedule" in display:
            settings["display_power"]["schedule"] = display["schedule"]
    except (OSError, ValueError, RuntimeError):
        settings["display_power"] = {"mode": "unavailable", "idle_seconds": None}
    return settings


def client_worker_command(
    *,
    kind: str,
    settings: dict,
    unit: str,
    config: Path,
    root: Path,
    ipc: Path,
    port: int,
) -> list[str]:
    """Launch a benchmark client with the installed service resource policy."""
    repo = Path(__file__).resolve().parents[2]
    command = _user_manager_command(
        "systemd-run",
        "--wait",
        "--collect",
        "--pipe",
        "--quiet",
        f"--unit={unit}",
        f"--working-directory={repo}",
    )
    command.extend(
        f"--property={key}={value}"
        for key, value in settings[kind]["systemd_properties"].items()
    )
    command.extend(
        [
            sys.executable,
            "-m",
            "jetson.benchmark",
            "_worker",
            kind,
            str(config),
            str(root),
            str(ipc),
            str(port),
        ]
    )
    return command


def stop_appliance_clients(
    children: list[subprocess.Popen],
    client_units: list[str],
) -> list[int]:
    """Ask benchmark clients to exit cleanly before systemd enforces stop timeouts.

    The recorder may need several seconds to drain its bounded writer queue and
    close fragmented MP4 handles.  Sending its normal SIGTERM first keeps the
    engine IPC alive and lets that existing cleanup finish without starting the
    unit's TimeoutStopSec countdown.  ``systemctl stop`` remains the bounded
    fallback for a client that does not exit on its own.
    """

    for unit in reversed(client_units):
        subprocess.run(
            _user_manager_command(
                "systemctl", "kill", "--signal=SIGTERM", "--kill-whom=main", unit
            ),
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    for child, unit in zip(children, client_units, strict=True):
        try:
            child.wait(timeout=15)
            continue
        except subprocess.TimeoutExpired:
            pass
        subprocess.run(
            _user_manager_command("systemctl", "stop", unit),
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
    return [child.returncode for child in children]


def _serve_remote_until_shutdown(server: Any, shutdown_requested: threading.Event) -> None:
    """Let the benchmark process own SIGTERM instead of Uvicorn owning it."""
    failures: list[BaseException] = []

    def serve() -> None:
        try:
            server.serve_forever()
        except BaseException as exc:
            failures.append(exc)

    thread = threading.Thread(target=serve, name="benchmark-remote-server")
    thread.start()
    while thread.is_alive() and not shutdown_requested.wait(.1):
        pass
    if thread.is_alive():
        server.shutdown()
        thread.join(timeout=5)
    if thread.is_alive():
        server.shutdown(force=True)
        thread.join(timeout=5)
    if thread.is_alive():
        raise RuntimeError("Benchmark remote server did not stop")
    if failures:
        raise failures[0]


def process_identity(pid: int) -> int | None:
    try:
        value = Path(f"/proc/{pid}/stat").read_text()
        return int(value[value.rindex(")")+2:].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def recover(root: Path) -> None:
    state = json.loads((root/"services.json").read_text())
    if state.get("restored"):
        return
    if state["boot_id"] != Path("/proc/sys/kernel/random/boot_id").read_text().strip():
        raise RuntimeError("Device rebooted. Inspect current services before applying old run state.")
    pid = state["pid"]
    if process_identity(pid) is not None:
        raise RuntimeError("The recorded process ID is in use. Stop the running benchmark or inspect the device first.")
    if not set(state["active"]) <= set(UNITS):
        raise ValueError("Recovery state contains an unknown pilot service")
    runtime_masked_units = state.get("runtime_masked_units", [])
    if any(unit not in UNITS[:3] for unit in runtime_masked_units):
        raise ValueError("Recovery state contains an unknown runtime-masked pilot service")
    clients = state.get("client_units", [])
    if any(not re.fullmatch(r"smartcampus-benchmark-(recorder|remote)-[0-9a-f]{12}\.service", unit) for unit in clients):
        raise ValueError("Recovery state contains an unknown benchmark client")
    # Camera workers and systemd-run wrappers inherit this dedicated group.
    # A group cannot be reused while its orphan workers still occupy it.
    try:
        os.killpg(pid, signal.SIGTERM)
        time.sleep(2)
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    # Transient services belong to systemd and survive the controller's group.
    for unit in reversed(clients):
        subprocess.run(_user_manager_command("systemctl", "stop", unit), check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    services = PilotServices(root/"services.json")
    services.state = state
    services.active = state["active"]
    services.restore()


class PilotServices:
    """Remember service state before changes and restore it on every normal exit."""
    def __init__(self, state_path: Path) -> None:
        self.state_path = state_path
        self.active: list[str] = []
        self.state: dict = {}

    def save(self) -> None:
        temporary = self.state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.state, indent=2))
        temporary.replace(self.state_path)

    def register_client(self, unit: str) -> None:
        self.state.setdefault("client_units", []).append(unit)
        self.save()

    def __enter__(self):
        for unit in UNITS:
            if subprocess.run(
                _user_manager_command("systemctl", "is-active", "--quiet", unit)
            ).returncode == 0:
                self.active.append(unit)
        if os.getpgrp() != os.getpid():
            raise RuntimeError("Start the benchmark through its CLI so it owns a separate process group")
        self.state = {"active":self.active,"restored":False, "pid":os.getpid(),
            "start_ticks":process_identity(os.getpid()),
            "boot_id":Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "runtime_masked_units":[]}
        self.save()
        try:
            # These remain real service processes and consume the benchmark IPC.
            # Terminal Wants=engine can start the pilot even when terminal is
            # already active. Start clients first, then pause all pilot writers.
            subprocess.run(_user_manager_command("systemctl", "start", *PASSIVE_UNITS), check=True)
            subprocess.run(_user_manager_command("systemctl", "stop", *PAUSED_UNITS), check=True)
            # Recovery timers, terminal dependencies, or another service action
            # must not reactivate a production IPC/camera owner while the
            # benchmark owns the physical cameras. Runtime masks disappear on
            # reboot and are explicitly removed by normal or interrupted-run
            # recovery before the original service state is restored.
            # Save recovery intent before systemctl, which can mask only some
            # units before failing or being interrupted.
            self.state["runtime_masked_units"] = list(PAUSED_UNITS)
            self.save()
            subprocess.run(
                _user_manager_command("systemctl", "mask", "--runtime", *PAUSED_UNITS),
                check=True,
            )
            if any(subprocess.run(
                _user_manager_command("systemctl", "is-active", "--quiet", unit)
            ).returncode == 0
                   for unit in PAUSED_UNITS):
                raise RuntimeError("A pilot writer is still active; cameras cannot be shared with the benchmark")
        except BaseException:
            self.restore()
            raise
        return self

    def restore(self) -> None:
        results = []
        runtime_masked_units = list(self.state.get("runtime_masked_units", []))
        if runtime_masked_units:
            unmask = subprocess.run(
                _user_manager_command("systemctl", "unmask", *runtime_masked_units),
            ).returncode
            results.append(unmask)
            if unmask == 0:
                self.state["runtime_masked_units"] = []
                self.save()
        # Start first: client Wants dependencies can activate an unwanted
        # engine. Stop previously inactive units after all starts have settled.
        for action, units in (("start",self.active),("stop",[unit for unit in UNITS if unit not in self.active])):
            if units:
                results.append(subprocess.run(
                    _user_manager_command("systemctl", action, *units)
                ).returncode)
        restored = all(code == 0 for code in results)
        observed = [unit for unit in UNITS if subprocess.run(
            _user_manager_command("systemctl", "is-active", "--quiet", unit)
        ).returncode == 0]
        restored = restored and set(observed) == set(self.active)
        self.state["restored"] = restored
        self.save()
        if not restored:
            raise RuntimeError(f"Could not restore all pilot services; recovery state: {self.state_path}")

    def __exit__(self, *_args):
        self.restore()


class Trace:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.events: queue.Queue = queue.Queue(maxsize=10000)
        self.stop = threading.Event()
        self.counts: Counter = Counter()
        self.sample_calls: Counter = Counter()
        self.count_lock = threading.Lock()
        self._gc_callback = None
        self._gc_events: list[dict] = []
        self.thread = threading.Thread(target=self._write, name="benchmark-trace", daemon=True)
        self.thread.start()

    def put(self, event: dict) -> None:
        event["pid"] = os.getpid()
        event["tid"] = threading.get_native_id()
        start = event.get("start")
        if isinstance(start, dict) and "wall_ns" in start:
            event["work_id"] = f"{event['pid']}:{event['tid']}:{start['wall_ns']}"
        try:
            self.events.put_nowait(event)
        except queue.Full:
            self.add("trace_drops")

    def add(self, name: str, count: int = 1) -> None:
        with self.count_lock:
            self.counts[name] += count

    def should_measure(self, stage: str, *, scope: object | None = None) -> bool:
        """Return whether this call gets stage timestamps and a trace row."""
        if stage in FULL_TRACE_STAGES:
            return True
        key = stage if scope is None else (stage, scope)
        call = self.sample_calls[key]
        self.sample_calls[key] = call + 1
        return call % TRACE_SAMPLE_EVERY == 0

    def measurement_method(self) -> dict[str, object]:
        gpu_timing_requested = os.environ.get("SMARTCAMPUS_BENCHMARK_GPU_TIMING") == "1"
        return {
            "stage_trace": "sampled",
            "deferred_job_lifecycle": "complete_recorded_events" if os.environ.get("SMARTCAMPUS_BENCHMARK_JOB_TRACE") == "1" else "disabled",
            "stage_interval_scope": "wrapped_production_call",
            "sample_every_calls": TRACE_SAMPLE_EVERY,
            "fully_traced_stages": sorted(FULL_TRACE_STAGES),
            "counts": "complete even when stage intervals are sampled",
            # Keep the historical detector key so old comparison tooling and
            # saved runs stay readable. New runs state the complete scope too.
            "detector_gpu_events_requested": gpu_timing_requested,
            "gpu_timing_stages": ["detector", "pose"] if gpu_timing_requested else [],
            "python_gc": "generation_2_collections" if self._gc_callback is not None else "not_observed",
        }

    def observe_gc(self, scene: Any) -> None:
        """Retain full Python collection pauses without locks in GC callbacks."""
        started = None

        def observe(action, info):
            nonlocal started
            if info["generation"] != 2:
                return
            if action == "start":
                first = stage_marker()
                trigger_stack = []
                frame = sys._getframe().f_back
                while frame is not None and len(trigger_stack) < 8:
                    trigger_stack.append({
                        "file": frame.f_code.co_filename,
                        "line": frame.f_lineno,
                        "function": frame.f_code.co_name,
                    })
                    frame = frame.f_back
                # Keep code locations only: retaining frames would itself
                # retain runtime objects and change collection behavior.
                started = first, scene.phase()["name"], trigger_stack
            elif action == "stop" and started is not None:
                first, phase, trigger_stack = started
                started = None
                last = stage_marker()
                pid, tid = os.getpid(), threading.get_native_id()
                # GC can interrupt a thread while it holds our queue/count
                # mutex. Retain these rare events locally; close writes them
                # after the regular writer exits, with their original clocks.
                self._gc_events.append({
                    "stage": "python_gc", "phase": phase,
                    "start": first, "end": last, "count": 1,
                    "intervals_sampled": False,
                    "pid": pid, "tid": tid,
                    "work_id": f"{pid}:{tid}:{first['wall_ns']}",
                    "thread_name": threading.current_thread().name,
                    "generation": 2, "collected": info["collected"],
                    "uncollectable": info["uncollectable"],
                    "trigger_stack": trigger_stack,
                })

        self._gc_callback = observe
        gc.callbacks.append(observe)

    def snapshot(self) -> dict:
        with self.count_lock:
            return dict(self.counts)

    def _write(self) -> None:
        with (self.root / "stages.jsonl").open("w", encoding="utf-8") as handle:
            while not self.stop.is_set() or not self.events.empty():
                try:
                    event = self.events.get(timeout=.1)
                except queue.Empty:
                    continue
                handle.write(json.dumps(event, separators=(",", ":")) + "\n")

    def close(self) -> None:
        if self._gc_callback is not None:
            gc.callbacks.remove(self._gc_callback)
            self._gc_callback = None
        self.stop.set()
        self.thread.join()
        with (self.root / "stages.jsonl").open("a", encoding="utf-8") as handle:
            for event in self._gc_events:
                handle.write(json.dumps(event, separators=(",", ":")) + "\n")
        self.add("python_gc", len(self._gc_events))


class Scene:
    def __init__(self, definition: dict, trace: Trace) -> None:
        self.definition, self.trace = definition, trace
        self.warmup_phase = {
            **next((phase for phase in definition["phases"] if phase["name"] == "normal"), definition["phases"][0]),
            "name": "warmup",
        }
        self.started: float | None = None
        self.textures: dict[tuple[int, ...], np.ndarray] = {}
        self.geometry_layouts: dict[tuple[int, ...], tuple[np.ndarray, ...]] = {}
        self.model_inputs = threading.local()
        self.rng = np.random.default_rng(definition["seed"])
        self.lock = threading.Lock()
        self.enrollment_frames: set[int] = set()

    def start_when_ready(self, status: dict, run_id: str, now: float) -> None:
        if self.started is not None or status.get("engine_run_id") != run_id:
            return
        streams = status.get("streams", {})
        for slot in ("A", "B"):
            stream = streams.get(slot, {})
            age = stream.get("capture_health", {}).get("latest_frame_age_ms")
            if stream.get("processed", {}).get("current_2s", 0) <= 0 or age is None or age >= 1000:
                return
        self.started = now + self.definition["warmup_seconds"]

    def phase(self) -> dict:
        if self.started is None or time.monotonic() < self.started:
            return self.warmup_phase
        index = int(max(0, time.monotonic() - self.started) / self.definition["phase_seconds"])
        return self.definition["phases"][min(index, len(self.definition["phases"]) - 1)]

    def frame(self, original: np.ndarray, captured_at: float) -> np.ndarray:
        should_measure = getattr(self.trace, "should_measure", None)
        measured = True if should_measure is None else should_measure("scene_input")
        started = stage_marker() if measured else None
        shape = original.shape
        with self.lock:
            if shape not in self.textures:
                # Each camera shape has its own seed; thread order does not
                # change the input. Cameras with equal shape share the texture.
                rng = np.random.default_rng([self.definition["seed"], *shape])
                texture = rng.integers(55, 190, size=shape, dtype=np.uint8)
                # Duplicate rows, not columns. A full-width row window remains
                # C-contiguous and therefore preserves the real camera-buffer
                # layout contract without copying a full frame every tick.
                self.textures[shape] = np.concatenate((texture, texture), axis=0)
        # Physical acquisition/decode/copy ran before this transform. Moving
        # texture prevents the darkness gate and static-video compression shortcut.
        elapsed = captured_at - (self.started or captured_at)
        # A window into the repeated texture has exactly the rolled pixels,
        # without copying a full native frame on every camera tick. Keeping
        # the full row width means the returned view is C-contiguous, matching
        # production BGR and native-YUYV camera frames.
        offset = shape[0] - int(elapsed * 30) % shape[0]
        frame = self.textures[shape][offset:offset + shape[0], :]
        add = getattr(self.trace, "add", None)
        if add is not None:
            add("scene_input")
        if started is not None:
            self.trace.put({"stage": "scene_input", "phase": self.phase()["name"], "start": started, "end": stage_marker(), "count": 1})
        return frame

    def geometry(self, shape: tuple[int, int], count: int, faces: int, *, keypoints: bool = True):
        height, width = shape
        key = (height, width, count, faces)
        if key not in self.geometry_layouts:
            columns = min(8, max(1, count))
            rows = max(1, math.ceil(count / columns))
            x = np.array([8 + (i % columns) * (width - 75) / max(1, columns - 1) for i in range(count)])
            y = np.array([5 + (i // columns) * (height - 145) / max(1, rows - 1) for i in range(count)])
            boxes = np.column_stack((x, y, x + 58, np.minimum(height - 1, y + 135)))
            points = np.empty((count, 17, 3))
            points[:, :, 0] = [29, 41, 17, 51, 7] + [29] * 12
            points[:, :, 1] = y[:, None] + np.array([22, 17, 17, 20, 20] + [60] * 12)
            points[:, :, 2] = .9
            points[:faces, :5, 2] = .99
            points[faces:, :5, 2] = 0
            self.geometry_layouts[key] = (x, boxes, points)
        base_x, base_boxes, base_points = self.geometry_layouts[key]
        now = time.monotonic()
        elapsed = now - (self.started or now)
        x = base_x + np.fromiter((math.sin(elapsed * .8 + i) * 3 for i in range(count)), float, count)
        boxes = base_boxes.copy()
        boxes[:, 0], boxes[:, 2] = x, np.minimum(width - 1, x + 58)
        points = None
        if keypoints:
            points = base_points.copy()
            points[:, :, 0] += x[:, None]
            points = points.astype(np.float32)
        return boxes.astype(np.float32), points

    def model_rows(self, output, *_args):
        """Seed copied model rows before production filters and decodes them."""
        buffer, batches = output
        frames = getattr(self.model_inputs, "frames", None)
        if frames is None:
            raise RuntimeError(
                "benchmark model-row adapter is missing scoped input geometry"
            )
        enrollment_tail = int(
            getattr(self.model_inputs, "enrollment_tail", 0) or 0
        )
        phase = self.phase()
        for index, (rows, frame) in enumerate(zip(batches, frames, strict=True)):
            pose = rows.shape[1] != 6
            if rows.shape[1] not in (6, 57):
                raise ValueError(f"Unsupported synthetic model row width: {rows.shape[1]}")
            with self.lock:
                enrollment = pose and (
                    id(frame) in self.enrollment_frames
                    or (
                        enrollment_tail > 0
                        and index >= len(batches) - enrollment_tail
                    )
                )
            count = 1 if enrollment else phase["people"]
            faces = 1 if enrollment else phase["faces"]
            if count > len(rows):
                raise ValueError(f"Scene needs {count} people; model output holds {len(rows)}")
            boxes, points = self.geometry(frame.shape[:2], count, faces, keypoints=pose)
            rows.fill(0)
            rows[:count, :4] = boxes
            rows[:count, 4] = .99 if pose else .95
            if pose:
                rows[:count, 6:] = points.reshape(count, 51)
        return buffer, batches


def wrap(
    trace: Trace,
    scene: Scene,
    owner: Any,
    method: str,
    stage: str,
    adapter=None,
    context=None,
    after_context=None,
    on_finish=None,
    sample_scope=None,
) -> None:
    original = getattr(owner, method)

    @functools.wraps(original)
    def call(*args, **kwargs):
        work_context = {} if context is None else context(*args, **kwargs)
        scope = None if sample_scope is None else sample_scope(*args, **kwargs)
        measured = (
            trace.should_measure(stage)
            if scope is None
            else trace.should_measure(stage, scope=scope)
        )
        gpu_graph_stage = stage in {"detector", "pose"}
        graphs = getattr(owner, "_cuda_graphs", None) if gpu_graph_stage else None
        previous_gpu_measure = getattr(graphs, "measure_gpu_execution", False)
        gpu_sampled = bool(
            graphs is not None
            and measured
            and os.environ.get("SMARTCAMPUS_BENCHMARK_GPU_TIMING") == "1"
            and trace.should_measure(f"{stage}_gpu_execution")
        )
        if graphs is not None:
            graphs.last_gpu_execution_ms = None
            graphs.last_gpu_input_wait_ms = None
            graphs.measure_gpu_execution = gpu_sampled
        forensic_setter = (
            getattr(owner, "set_forensic_trace", None)
            if stage == "detector"
            else None
        )
        previous_forensic = bool(getattr(owner, "forensic_trace_enabled", False))
        if gpu_sampled and callable(forensic_setter):
            forensic_setter(True)
        scoped_inputs = stage in {"detector", "pose"}
        count = len(args[0]) if args and isinstance(args[0], (list, tuple)) else 1
        previous = getattr(scene.model_inputs, "frames", None)
        previous_enrollment_tail = getattr(
            scene.model_inputs, "enrollment_tail", 0
        )
        if scoped_inputs:
            scoped_frames = args[0] if args else None
            enrollment_tail = 0
            if stage == "pose" and scoped_frames is None:
                model_input = kwargs.get("model_input")
                batch_size = int(getattr(model_input, "shape", [0])[0])
                width, height = owner.input_size
                proxy = SimpleNamespace(shape=(int(height), int(width), 3))
                scoped_frames = [proxy] * batch_size
                enrollment_tail = int(
                    getattr(
                        scene.model_inputs,
                        "pending_enrollment_tail",
                        0,
                    )
                    or 0
                )
            scene.model_inputs.frames = scoped_frames
            scene.model_inputs.enrollment_tail = enrollment_tail
            count = len(scoped_frames)
        start = (
            stage_marker(scheduler_detail=gpu_sampled)
            if measured
            else None
        )
        end = None
        try:
            output = original(*args, **kwargs)
            if start is not None:
                end = stage_marker(scheduler_detail=gpu_sampled)
            if start is not None and after_context is not None:
                extra_context = after_context(output, *args, **kwargs)
                if extra_context:
                    work_context.update(extra_context)
        finally:
            if on_finish is not None:
                on_finish()
            if graphs is not None:
                graphs.measure_gpu_execution = previous_gpu_measure
            if gpu_sampled and callable(forensic_setter):
                forensic_setter(previous_forensic)
            if scoped_inputs:
                scene.model_inputs.frames = previous
                scene.model_inputs.enrollment_tail = previous_enrollment_tail
                if stage == "pose":
                    scene.model_inputs.pending_enrollment_tail = 0
                    scene.model_inputs.pending_pose_camera_indices = None
        count = work_context.get("count", count)
        trace.add(stage, count)
        event = None if start is None else {
            "stage": stage, "phase": scene.phase()["name"],
            "start": start,
            "end": end,
            "count": count,
            "intervals_sampled": stage not in FULL_TRACE_STAGES,
            **work_context,
        }
        if event is not None and gpu_graph_stage and gpu_sampled:
            gpu_ms = getattr(graphs, "last_gpu_execution_ms", None)
            if isinstance(gpu_ms, (int, float)) and gpu_ms >= 0:
                event["gpu_execution_ms"] = float(gpu_ms)
            wait_ms = getattr(graphs, "last_gpu_input_wait_ms", None)
            if isinstance(wait_ms, (int, float)) and wait_ms >= 0:
                event["gpu_input_wait_ms"] = float(wait_ms)
            completion_wait = getattr(graphs, "last_gpu_completion_wait", None)
            if isinstance(completion_wait, dict):
                event["gpu_completion_wait"] = dict(completion_wait)
            if (
                stage == "pose"
                and isinstance(output, tuple)
                and len(output) >= 4
                and all(isinstance(value, (int, float)) for value in output[1:4])
            ):
                event["pose_breakdown_ms"] = {
                    "preprocess": float(output[1]),
                    "inference": float(output[2]),
                    "postprocess": float(output[3]),
                }
        if event is not None and stage == "detector" and gpu_sampled:
            breakdown = getattr(owner, "last_predict_breakdown_ms", None)
            if isinstance(breakdown, dict):
                event["detector_breakdown_ms"] = {
                    key: float(value)
                    for key, value in breakdown.items()
                    if isinstance(value, (int, float)) and value >= 0
                }
            timeline = getattr(owner, "last_predict_timeline", None)
            if isinstance(timeline, dict):
                interval_names = {
                    "preprocess": ("predict_start", "preprocess_end"),
                    "inference": ("preprocess_end", "inference_end"),
                    "postprocess": ("inference_end", "postprocess_end"),
                    "output_copy": ("inference_end", "output_copy_end"),
                    "rows_decode": ("output_copy_end", "postprocess_end"),
                }
                host_intervals = {}
                for name, (start_name, end_name) in interval_names.items():
                    interval_start = timeline.get(start_name)
                    interval_end = timeline.get(end_name)
                    if not isinstance(interval_start, dict) or not isinstance(interval_end, dict):
                        continue
                    wall_ms = (
                        interval_end["wall_ns"] - interval_start["wall_ns"]
                    ) / 1_000_000.0
                    thread_cpu_ms = (
                        interval_end["thread_cpu_ns"]
                        - interval_start["thread_cpu_ns"]
                    ) / 1_000_000.0
                    detail = {
                        "wall_ms": wall_ms,
                        "thread_cpu_ms": thread_cpu_ms,
                        "off_cpu_ms": wall_ms - thread_cpu_ms,
                        "cpu_core_start": interval_start.get("cpu_core"),
                        "cpu_core_end": interval_end.get("cpu_core"),
                    }
                    for key in (
                        "voluntary_context_switches",
                        "involuntary_context_switches",
                    ):
                        if key in interval_start and key in interval_end:
                            detail[key] = interval_end[key] - interval_start[key]
                    if (
                        "sched_runqueue_wait_ns" in interval_start
                        and "sched_runqueue_wait_ns" in interval_end
                    ):
                        detail["runqueue_wait_ms"] = (
                            interval_end["sched_runqueue_wait_ns"]
                            - interval_start["sched_runqueue_wait_ns"]
                        ) / 1_000_000.0
                    host_intervals[name] = detail
                if host_intervals:
                    event["detector_host_intervals"] = host_intervals
        if event is not None and stage == "face_crop":
            # A face-acquisition call is only an attempt. Count usable source
            # geometry separately from PAD and face-ID model items that ran.
            if isinstance(output, list):
                event["usable_crop"] = sum(
                    int(
                        isinstance(item, tuple)
                        and bool(item)
                        and item[0] is not None
                    )
                    for item in output
                )
            else:
                event["usable_crop"] = int(
                    isinstance(output, tuple) and output and output[0] is not None
                )
        if event is not None and stage == "enrollment_capacity":
            scheduler = owner.scheduler
            elapsed = time.monotonic()-scheduler._last_dispatch_at if scheduler._last_dispatch_at is not None else 0
            event.update({"camera_count":args[0], "capacity":output,"tail_seconds":owner._pose_tail_seconds,
                "remaining_seconds":1/min(scheduler.nominal_fps.values())-elapsed,
                "camera_waiting":scheduler.has_waiting_frame(),
                "pending_pad":sum(s.recognition.pending_anti_spoof_count() for s in owner.streams.values()),
                "pending_id":sum(s.recognition.approved_face_count() for s in owner.streams.values())})
        if event is not None and stage == "gpu_capacity":
            event.update({"capacity":output,"runner":type(args[0]).__name__,
                          "batch_seconds":dict(args[0].batch_seconds)})
        if event is not None:
            trace.put(event)
        if adapter is not None:
            replacement_stage = f"synthetic_{stage}"
            replacement_measured = trace.should_measure(replacement_stage)
            replacement_started = stage_marker() if replacement_measured else None
            output = adapter(output, *args, **kwargs)
            trace.add(replacement_stage,count)
            if replacement_started is not None:
                trace.put({"stage":replacement_stage,"phase":scene.phase()["name"],
                           "start":replacement_started,"end":stage_marker(),"count":count})
        return output

    setattr(owner, method, call)


def install_scene(engine, scene: Scene, trace: Trace) -> None:
    from pipeline.runtime import engine as engine_module
    from pipeline.runtime import tensorrt_graph
    from pipeline.recognition.anti_spoof import AntiSpoofResult
    from .job_trace import install_enrollment_jobs, install_face_jobs
    job_trace_enabled = os.environ.get("SMARTCAMPUS_BENCHMARK_JOB_TRACE") == "1"
    if job_trace_enabled:
        install_enrollment_jobs(engine.gpu_queue, trace, scene, run_id=engine.run_id)
    dispatch_context = {}
    def frame_context(*_args, **_kwargs):
        nonlocal dispatch_context
        packets = engine._inflight_packets
        dispatch_context = {
            "count": len(packets),
            "dispatch_id": f"{engine.run_id}:{engine.batch_count+1}",
            "frame_ids": [f"{engine.run_id}:{packet.slot_id}:{packet.frame_index}" for packet in packets],
            "captured_monotonic_ns": [int(packet.captured_at*1e9) for packet in packets],
            "inference_enabled": [packet.inference_enabled for packet in packets],
            "frame_context_scope": "Camera dispatch context; enrollment inputs are not frame-ID tagged",
        }
        return dispatch_context

    def model_context(*_args, **_kwargs):
        # The model-batch owner publishes its immutable snapshot once. Pose's
        # worker reads the same snapshot while its parent waits for completion.
        # Keep the actual model item count; mixed pose can include enrollment.
        return {key: value for key, value in dispatch_context.items() if key != "count"}

    def pose_context(_frames=None, *, model_input=None):
        result = model_context()
        if job_trace_enabled:
            result["enrollment_gpu_job_id"] = getattr(scene, "active_enrollment_gpu_job_id", None)
            result["enrollment_request_id"] = getattr(scene, "active_enrollment_request_id", None)
        indices = getattr(scene.model_inputs, "pending_pose_camera_indices", None)
        if indices is None and model_input is not None:
            base = getattr(engine.tracker.base, "last_prepared_model_input", None)
            if base is not None and callable(getattr(model_input, "data_ptr", None)):
                stride = base.stride(0)*base.element_size()
                offset = model_input.data_ptr()-base.data_ptr()
                if stride and offset >= 0 and offset % stride == 0:
                    first, count = offset//stride, int(model_input.shape[0])
                    if first+count <= int(base.shape[0]):
                        indices = list(range(first, first+count))
        active = [index for index, enabled in enumerate(result.get("inference_enabled", [])) if enabled]
        selected = [active[index] for index in indices] if indices is not None and all(0 <= index < len(active) for index in indices) else None
        for field in ("frame_ids", "captured_monotonic_ns", "inference_enabled"):
            result[field] = [result[field][index] for index in selected] if selected is not None else None
        result["frame_context_scope"] = "Selected camera pose inputs; enrollment inputs are not frame-ID tagged" if selected is not None else "Dispatch context only; pose input mapping unknown"
        result["enrollment_items"] = int(getattr(scene.model_inputs, "pending_enrollment_tail", 0) or 0) if selected is not None else None
        return result

    def finish_dispatch():
        nonlocal dispatch_context
        dispatch_context = {}

    wrap(trace, scene, engine_module, "process_model_batch", "model_batch", context=frame_context, on_finish=finish_dispatch)
    wrap(trace, scene, tensorrt_graph, "copy_to_reusable_cpu", "model_output_copy", scene.model_rows)
    wrap(trace, scene, engine.tracker.base, "predict_prepared_frames", "detector", context=model_context)
    original_finish_detector_prefetch = getattr(
        engine.tracker.base,
        "finish_prelaunched_frames",
        None,
    )
    if callable(original_finish_detector_prefetch):
        @functools.wraps(original_finish_detector_prefetch)
        def finish_detector_prefetch(prefetch):
            previous = getattr(scene.model_inputs, "frames", None)
            previous_enrollment_tail = getattr(
                scene.model_inputs,
                "enrollment_tail",
                0,
            )
            scene.model_inputs.frames = list(prefetch.model_frames)
            scene.model_inputs.enrollment_tail = 0
            try:
                return original_finish_detector_prefetch(prefetch)
            finally:
                scene.model_inputs.frames = previous
                scene.model_inputs.enrollment_tail = previous_enrollment_tail

        engine.tracker.base.finish_prelaunched_frames = finish_detector_prefetch
    wrap(trace, scene, engine.tracker.base, "_update_tracker", "tracking_cpu")
    original_prepare_mixed_input = engine.tracker.pose.prepare_mixed_input

    @functools.wraps(original_prepare_mixed_input)
    def prepare_mixed_input(shared_input, camera_indices, enrollment_frames):
        scene.model_inputs.pending_enrollment_tail = len(enrollment_frames)
        scene.model_inputs.pending_pose_camera_indices = list(camera_indices)
        return original_prepare_mixed_input(
            shared_input,
            camera_indices,
            enrollment_frames,
        )

    engine.tracker.pose.prepare_mixed_input = prepare_mixed_input
    if callable(getattr(engine.tracker.pose, "prelaunch_shared_tensor", None)):
        wrap(
            trace,
            scene,
            engine.tracker.pose,
            "prelaunch_shared_tensor",
            "pose_prelaunch",
            context=model_context,
        )
    wrap(trace, scene, engine.tracker.pose, "infer_frames", "pose", context=pose_context)
    wrap(trace, scene, engine.tracker, "track_frames", "tracking_and_pose")
    wrap(trace, scene, engine, "_enrollment_pose_capacity", "enrollment_capacity")
    wrap(trace, scene, engine, "_gpu_batch_capacity", "gpu_capacity")
    engine.tracker.enrollment_pose_capacity = engine._enrollment_pose_capacity
    face_jobs = {}
    for slot_id, stream in engine.streams.items():
        if job_trace_enabled:
            face_jobs[slot_id] = install_face_jobs(stream.recognition, trace, scene,
                                                         run_id=engine.run_id, slot=slot_id)
        # ``face_crop`` is the historical acquisition-attempt trace name. The
        # live pose path now separates geometry from pixel materialization, so
        # trace the geometry decision that owns eligibility and queue admission.
        face_geometry = stream.recognition_face_embedder
        if callable(getattr(face_geometry, "geometry_for_tracks", None)):
            wrap(trace, scene, face_geometry, "geometry_for_tracks", "face_crop")
        else:
            wrap(trace, scene, face_geometry, "geometry_for_track", "face_crop")
        # Synthetic lighting must not drive real shutter/gain changes. Keep
        # production metering and decisions; simulate only device readback.
        capture = stream.capture
        original_read = capture.read_control
        values = {}

        def write_control(name, value, *, trusted=False, values=values):
            values[name] = value
            trace.add("exposure_commands")
            return value

        def read_control(name, values=values, original=original_read):
            return values[name] if name in values else original(name)

        capture.write_control = write_control
        capture.read_control = read_control
        def exposure_after_context(
            _output,
            frame,
            snapshots,
            *_args,
            exposure=stream.exposure,
            **_kwargs,
        ):
            from pipeline.cameras.adaptive_exposure import (
                _inside_metering_regions,
            )

            telemetry = exposure.telemetry()
            metering_source = telemetry.get("adaptive_exposure_source")
            metering_roi_count = telemetry.get("adaptive_exposure_roi_count")
            close_face_count = None
            if bool(getattr(exposure, "_inside_policy", False)):
                metering_source, regions = _inside_metering_regions(
                    frame.shape,
                    snapshots,
                    exposure.config,
                )
                metering_roi_count = len(regions)
                close_face_count = sum(
                    exposure._inside_face_is_close(frame.shape, (region,))
                    for region in regions
                )
            return {
                "exposure_metering_source": metering_source,
                "exposure_control_source": telemetry.get("adaptive_exposure_source"),
                "exposure_decision": telemetry.get("adaptive_exposure_decision"),
                "exposure_roi_count": metering_roi_count,
                "exposure_close_face_count": close_face_count,
            }

        wrap(
            trace,
            scene,
            stream.exposure,
            "update",
            "exposure_decision",
            context=lambda *_args, slot_id=slot_id, **_kwargs: {"slot_id": slot_id},
            after_context=exposure_after_context,
            sample_scope=lambda *_args, slot_id=slot_id, **_kwargs: slot_id,
        )
    def model_job_context(lane):
        def context(items, *_args, **_kwargs):
            # Identity joins are made by exact submitted object identity, not by
            # track ID or CUDA time overlap. Enrollment items have null owners.
            return {"job_ids": [next((links[lane][id(item)] for links in face_jobs.values()
                                      if id(item) in links[lane]), None) for item in items],
                    "enrollment_gpu_job_id": getattr(scene, "active_enrollment_gpu_job_id", None),
                    "enrollment_request_id": getattr(scene, "active_enrollment_request_id", None),
                    "job_context_scope": "Exact benchmark-submitted PAD/identity inputs; null is unlinked"}
        return context

    wrap(trace, scene, engine.face_embedder, "embed_detections_batch", "face_id",
         context=model_job_context("identity") if job_trace_enabled else None)
    if engine.anti_spoof is not None:
        # Run real PAD compute; control only its semantic result so PAD rejection
        # cannot silently remove face-ID load from a synthetic stress phase.
        wrap(trace, scene, engine.anti_spoof, "predict_batch", "pad",
             lambda output, *_: [AntiSpoofResult(.5,.5,1) for _ in output],
             context=model_job_context("pad") if job_trace_enabled else None)
    if engine.passage_worker is not None:
        wrap(trace, scene, engine.passage_worker, "submit", "passage_submit")
    from pipeline.preview import publish as preview
    from pipeline.recording import publish as recording
    wrap(trace, scene, preview, "annotate_preview", "preview_overlay")
    wrap(trace, scene, preview, "resize_preview", "preview_resize")
    wrap(trace, scene, recording, "resize_preview", "recording_resize")
    for publisher, stage in ((engine.preview,"preview_ipc"),(engine.recording_preview,"recording_ipc")):
        if publisher is not None:
            for writer in publisher.writers.values():
                def output_context(_frame, *, frame_index, captured_at_ns, metadata=None, writer=writer, stage=stage):
                    key = ((metadata or {}).get("frame_key") if stage == "recording_ipc" else
                           f"{engine.run_id}:{writer.slot_id}:{frame_index}")
                    return {"source_frame_id": key, "source_captured_monotonic_ns": int(captured_at_ns),
                            "dispatch_id": (metadata or {}).get("dispatch_id"),
                            "recording_available": (metadata or {}).get("recording_available")}
                wrap(trace, scene, writer, "publish", stage,
                     context=output_context if job_trace_enabled else None)


@contextmanager
def recorder_io_probe(root: Path):
    """Attribute recorder Python work without changing production ownership."""
    from pipeline.recording import ipc as recording_ipc
    from pipeline.recording import recorder as recording_recorder
    from pipeline.recording import writer as recording_writer

    io_samples: list[dict[str, Any]] = []
    original_write = recording_writer.FragmentedVideoWriter.write
    original_fsync = os.fsync
    original_read = recording_ipc.RecordingStreamReader.read
    original_track_metadata = recording_recorder.AutomaticRecorder._track_metadata
    original_submit = recording_writer.DualPreviewRecorder.submit
    original_review_observe = recording_writer.RecordingReviewSummary.observe

    def timed_call(operation: str, function, *args, **kwargs):
        wall_started_ns = time.monotonic_ns()
        cpu_started_ns = time.thread_time_ns()
        try:
            return function(*args, **kwargs)
        finally:
            io_samples.append({
                "operation": operation,
                "thread_name": threading.current_thread().name,
                "wall_started_ns": wall_started_ns,
                "wall_ns": time.monotonic_ns() - wall_started_ns,
                "thread_cpu_ns": time.thread_time_ns() - cpu_started_ns,
            })

    def measured_read(reader, *args, **kwargs):
        wall_started_ns = time.monotonic_ns()
        cpu_started_ns = time.thread_time_ns()
        item = None
        try:
            item = original_read(reader, *args, **kwargs)
            return item
        finally:
            sample = {
                "operation": "recording_stream_read",
                "thread_name": threading.current_thread().name,
                "wall_started_ns": wall_started_ns,
                "wall_ns": time.monotonic_ns() - wall_started_ns,
                "thread_cpu_ns": time.thread_time_ns() - cpu_started_ns,
            }
            frame = getattr(item, "frame", None)
            if frame is not None:
                sample["bytes"] = int(getattr(frame, "nbytes", 0))
            io_samples.append(sample)

    def measured_track_metadata(recorder, *args, **kwargs):
        return timed_call(
            "track_metadata",
            original_track_metadata,
            recorder,
            *args,
            **kwargs,
        )

    def measured_submit(recorder, *args, **kwargs):
        return timed_call(
            "recorder_submit",
            original_submit,
            recorder,
            *args,
            **kwargs,
        )

    def measured_review_observe(summary, *args, **kwargs):
        return timed_call(
            "review_summary_observe",
            original_review_observe,
            summary,
            *args,
            **kwargs,
        )

    def measured_write(video_writer, frame):
        wall_started_ns = time.monotonic_ns()
        cpu_started_ns = time.thread_time_ns()
        try:
            return original_write(video_writer, frame)
        finally:
            io_samples.append({
                "operation": "encoder_pipe_write",
                "thread_name": threading.current_thread().name,
                "wall_started_ns": wall_started_ns,
                "wall_ns": time.monotonic_ns() - wall_started_ns,
                "thread_cpu_ns": time.thread_time_ns() - cpu_started_ns,
                "path": str(video_writer.path),
                "bytes": int(getattr(frame, "nbytes", 0)),
            })

    def measured_fsync(fd: int) -> None:
        wall_started_ns = time.monotonic_ns()
        cpu_started_ns = time.thread_time_ns()
        try:
            return original_fsync(fd)
        finally:
            try:
                target = os.readlink(f"/proc/self/fd/{fd}")
            except OSError:
                target = None
            io_samples.append({
                "operation": "fsync",
                "thread_name": threading.current_thread().name,
                "wall_started_ns": wall_started_ns,
                "wall_ns": time.monotonic_ns() - wall_started_ns,
                "thread_cpu_ns": time.thread_time_ns() - cpu_started_ns,
                "path": target,
            })

    recording_writer.FragmentedVideoWriter.write = measured_write
    recording_ipc.RecordingStreamReader.read = measured_read
    recording_recorder.AutomaticRecorder._track_metadata = measured_track_metadata
    recording_writer.DualPreviewRecorder.submit = measured_submit
    recording_writer.RecordingReviewSummary.observe = measured_review_observe
    os.fsync = measured_fsync
    try:
        yield
    finally:
        recording_writer.FragmentedVideoWriter.write = original_write
        recording_ipc.RecordingStreamReader.read = original_read
        recording_recorder.AutomaticRecorder._track_metadata = original_track_metadata
        recording_writer.DualPreviewRecorder.submit = original_submit
        recording_writer.RecordingReviewSummary.observe = original_review_observe
        os.fsync = original_fsync
        summary = {}
        for operation in (
            "recording_stream_read",
            "track_metadata",
            "recorder_submit",
            "review_summary_observe",
            "encoder_pipe_write",
            "fsync",
        ):
            rows = [sample for sample in io_samples if sample["operation"] == operation]
            wall_ms = sorted(sample["wall_ns"] / 1e6 for sample in rows)
            cpu_ms = [sample["thread_cpu_ns"] / 1e6 for sample in rows]
            if not rows:
                summary[operation] = {"count": 0}
                continue
            p95_index = min(len(wall_ms) - 1, round((len(wall_ms) - 1) * 0.95))
            summary[operation] = {
                "count": len(rows),
                "thread_counts": {
                    name: sum(1 for sample in rows if sample.get("thread_name") == name)
                    for name in sorted({str(sample.get("thread_name")) for sample in rows})
                },
                "wall_total_ms": sum(wall_ms),
                "wall_p50_ms": wall_ms[(len(wall_ms) - 1) // 2],
                "wall_p95_ms": wall_ms[p95_index],
                "wall_max_ms": wall_ms[-1],
                "thread_cpu_total_ms": sum(cpu_ms),
                "off_cpu_total_ms": max(0.0, sum(wall_ms) - sum(cpu_ms)),
            }
        (root/"recorder-io.json").write_text(json.dumps({
            "schema_version": 3,
            "observer": "benchmark recorder Python method timing",
            "warning": "Observer timing changes recorder execution cost; do not use this run as a capacity comparison.",
            "summary": summary,
            "samples": io_samples,
        }, separators=(",", ":")))


def worker(kind: str, config: Path, root: Path, ipc: Path, port: int) -> None:
    settings = json.loads((root/"service-settings.json").read_text())[kind]
    os.environ.update(settings["environment"])
    os.nice(settings["nice"]-os.getpriority(os.PRIO_PROCESS, 0))
    selected = load_production_config(config)
    if kind == "recorder":
        from pipeline.recording.policy import AutomaticRecordingPolicy
        from pipeline.recording.recorder import AutomaticRecorder

        policy = replace(AutomaticRecordingPolicy.from_config(config), root=root/"recordings")
        recorder = AutomaticRecorder(policy=policy, ipc_dir=ipc, status_path=root/"recorder.json")
        signal.signal(signal.SIGTERM, recorder.request_stop)
        if os.environ.get("SMARTCAMPUS_BENCHMARK_RECORDER_IO_TIMING") == "1":
            with recorder_io_probe(root):
                recorder.run()
        else:
            recorder.run()
    elif kind == "media":
        from ui.dashboard.server.media import RemotePreviewEncoder

        media = RemotePreviewEncoder(
            ipc_dir=ipc,
            fps=selected.preview.fps,
            video_bitrate_kbps=selected.preview.video_bitrate_kbps,
        )
        shutdown_requested = threading.Event()
        signal.signal(signal.SIGTERM, lambda *_: shutdown_requested.set())
        media.start()
        try:
            while not shutdown_requested.wait(1.0):
                pass
        finally:
            media.close()
    else:
        from ui.dashboard.server.server import RemoteServer
        server = RemoteServer(host="127.0.0.1",port=port,ipc_dir=ipc,
            attendance_path=root/"attendance.sqlite",recordings_root=root/"recordings",
            recorder_status_path=root/"recorder.json",room_controller=None,
            door_access_path=root/"door.json")
        shutdown_requested = threading.Event()
        signal.signal(signal.SIGTERM, lambda *_: shutdown_requested.set())
        _serve_remote_until_shutdown(server, shutdown_requested)


def enrollment_request_schedule(definition: dict) -> list[dict]:
    """Return deterministic enrollment request slots for this run.

    The default 30-second workload preserves the historical accepted demand:
    13/3/3/2 requests in enrollment_only/enrollment/busy/overload. A shortened
    diagnostic run keeps the same nominal cadence and includes only slots that
    actually fall inside the shortened phase, rather than compressing all work
    into a smaller window.
    """

    phase_seconds = float(definition["phase_seconds"])
    nominal_phase_seconds = float(
        definition.get("nominal_phase_seconds", phase_seconds)
    )
    schedule: list[dict] = []
    for phase_index, phase in enumerate(definition["phases"]):
        requests = int(phase.get("enrollment_requests", 0) or 0)
        images = int(phase.get("enrollment_images", 0) or 0)
        if requests <= 0 or images <= 0:
            continue
        period = nominal_phase_seconds / requests
        for request_index in range(requests):
            phase_offset = request_index * period
            if phase_offset >= phase_seconds:
                continue
            schedule.append(
                {
                    "phase": str(phase["name"]),
                    "phase_index": phase_index,
                    "request_index": request_index,
                    "images": images,
                    "offset_seconds": phase_index * phase_seconds + phase_offset,
                }
            )
    return schedule


def expected_enrollment_work(definition: dict) -> dict:
    schedule = enrollment_request_schedule(definition)
    by_phase: dict[str, dict[str, int]] = {}
    for item in schedule:
        phase = by_phase.setdefault(
            item["phase"],
            {"requests": 0, "images": 0},
        )
        phase["requests"] += 1
        phase["images"] += int(item["images"])
    return {
        "requests": len(schedule),
        "images": sum(int(item["images"]) for item in schedule),
        "by_phase": by_phase,
    }


def enroll(engine, scene: Scene, trace: Trace, stop: threading.Event, errors: list[str]) -> None:
    """Exercise production preparation, the shared GPU queue and local save.

    Remote download/claim/watch costs are deliberately outside this local benchmark.
    One bounded request runs at a time, as in the selected enrollment policy.
    """
    from pipeline.runtime.gpu_queue import EnrollmentEmbedderProxy
    from pipeline.recognition.pose_face_crop import PoseEnrollmentDetector
    try:
        while scene.started is None and not stop.wait(.1):
            pass
        if stop.is_set():
            return
        stream = next(iter(engine.streams.values()))
        detector = PoseEnrollmentDetector(engine.tracker.pose, engine.config.face,
            stream.recognition_face_embedder.calibration,
            person_confidence=engine.config.model.person_confidence)

        def prepare(frames):
            prepared = detector.prepare_detection_batch(frames)
            with scene.lock:
                scene.enrollment_frames.update(id(frame) for frame in prepared)
            return prepared

        def finish(frames, prepared, outputs):
            try:
                return detector.finish_prepared_detection_batch(frames, prepared, outputs)
            finally:
                with scene.lock:
                    scene.enrollment_frames.difference_update(id(frame) for frame in prepared)

        proxy = EnrollmentEmbedderProxy(engine.face_embedder.backend_id, engine.gpu_queue,
            max_embedding_batch_size=getattr(engine.face_embedder,"max_embedding_batch_size",None),
            max_detection_batch_size=detector.max_detection_batch_size,
            detection_preparer=prepare, detection_finisher=finish)
        wrap(trace, scene, detector, "prepare_detection_batch", "enrollment_prepare")
        wrap(trace, scene, detector, "finish_prepared_detection_batch", "enrollment_crop")
        request_sequence = 0
        job_trace_enabled = os.environ.get("SMARTCAMPUS_BENCHMARK_JOB_TRACE") == "1"
        schedule = enrollment_request_schedule(scene.definition)
        synthetic_frames = _SyntheticEnrollmentFrames(
            scene.definition["seed"] + 1,
            lanes=proxy.max_detection_batch_size,
        )
        for scheduled in schedule:
            if stop.is_set():
                break
            due_at = float(scene.started) + float(scheduled["offset_seconds"])
            wait_seconds = due_at - time.monotonic()
            if wait_seconds > 0 and stop.wait(wait_seconds):
                break
            amount = int(scheduled["images"])
            started = stage_marker()
            request_phase = str(scheduled["phase"])
            schedule_delay_ms = max(0.0, (time.monotonic() - due_at) * 1000.0)
            request_sequence += 1
            request_id = f"{engine.run_id}:enrollment-request:{request_sequence}" if job_trace_enabled else None
            if request_id is not None:
                scene.active_enrollment_request_id = request_id
            trace.add("enrollment_requested", amount)
            embeddings = []
            timed_out = False
            interrupted = False
            for offset in range(0, amount, proxy.max_detection_batch_size):
                frames = synthetic_frames.take(
                    min(proxy.max_detection_batch_size, amount - offset)
                )
                try:
                    candidates = proxy.detect_best_batch(frames)
                    detections = [detection for detection, _ in candidates if detection is not None]
                    trace.add("enrollment_crop_rejections", len(frames)-len(detections))
                    if detections:
                        observations = proxy.embed_detections_batch(detections)
                        embeddings.extend(observation.embedding for observation in observations)
                except TimeoutError:
                    trace.add("enrollment_timeouts")
                    timed_out = True
                    break
                except RuntimeError:
                    if not stop.is_set():
                        raise
                    interrupted = True
                    break
            completed = bool(embeddings) and not timed_out and not interrupted
            if completed:
                with engine._registry_lock:
                    engine.enrollment_store.delete("benchmark-student")
                    engine.enrollment_store.add("benchmark-student", embeddings, engine.face_embedder.backend_id)
                    engine.registry.save(engine.registry_path)
                trace.add("enrollment_completed", len(embeddings))
            trace.put({"stage":"enrollment_request", "phase":request_phase,
                       "request_id":request_id,
                       "request_index":int(scheduled["request_index"]),
                       "scheduled_offset_seconds":float(scheduled["offset_seconds"]),
                       "schedule_delay_ms":schedule_delay_ms,
                       "finished_phase":scene.phase()["name"],"requested":amount,"timed_out":timed_out,
                       "interrupted":interrupted,"completed_embeddings":len(embeddings),
                       "start":started, "end":stage_marker(), "count":len(embeddings) if completed else 0})
            if request_id is not None and getattr(scene, "active_enrollment_request_id", None) == request_id:
                scene.active_enrollment_request_id = None
    except BaseException as exc:
        if hasattr(scene, "active_enrollment_request_id"):
            scene.active_enrollment_request_id = None
        if not stop.is_set():
            errors.append(f"Enrollment: {type(exc).__name__}: {exc}")
            engine.request_stop()


def viewer(url: str, slot: str, viewer_index: int, scene: Scene, stop: threading.Event, trace: Trace) -> None:
    from ui.dashboard.server.protocol import (
        STREAM_HEADER,
        STREAM_MAGIC,
        STREAM_VERSION,
        VIDEO_PACKET_FRAGMENT,
        VIDEO_PACKET_INIT,
        VIDEO_STREAM_HEADER,
        VIDEO_STREAM_MAGIC,
        VIDEO_STREAM_VERSION,
        read_exact,
    )
    while not stop.is_set():
        try:
            with urlopen(url,timeout=2) as response:
                video_init_seen = False
                while not stop.is_set():
                    if slot == "TERMINAL":
                        fields = STREAM_HEADER.unpack(read_exact(response, STREAM_HEADER.size))
                        if fields[0:2] != (STREAM_MAGIC, STREAM_VERSION) or not 0 < fields[-1] <= 4*1024*1024:
                            raise ValueError("Invalid preview frame")
                        read_exact(response, fields[-1])
                        sequence = fields[2]
                        frame_index = fields[3]
                        captured_at_ns = fields[4]
                        frame_count = 1
                        packet_bytes = fields[-1] + STREAM_HEADER.size
                    else:
                        fields = VIDEO_STREAM_HEADER.unpack(read_exact(response, VIDEO_STREAM_HEADER.size))
                        if fields[0:2] != (VIDEO_STREAM_MAGIC, VIDEO_STREAM_VERSION) or not 0 < fields[-1] <= 4*1024*1024:
                            raise ValueError("Invalid video packet")
                        read_exact(response, fields[-1])
                        if fields[2] == VIDEO_PACKET_INIT:
                            if fields[3] != 0 or fields[-2] != 0:
                                raise ValueError("Invalid video init packet")
                            video_init_seen = True
                            trace.add("preview_bytes", fields[-1] + VIDEO_STREAM_HEADER.size)
                            continue
                        if fields[2] != VIDEO_PACKET_FRAGMENT or not video_init_seen or fields[-2] <= 0:
                            raise ValueError("Invalid video fragment")
                        sequence = fields[3]
                        frame_index = fields[4]
                        captured_at_ns = fields[5]
                        frame_count = fields[-2]
                        packet_bytes = fields[-1] + VIDEO_STREAM_HEADER.size
                    received = stage_marker()
                    trace.put({"stage":"preview_delivery","phase":scene.phase()["name"],
                               "slot":slot,"viewer":viewer_index,"sequence":sequence,"frame_index":frame_index,
                               "source_captured_monotonic_ns":captured_at_ns,
                               "bytes":packet_bytes,
                               "source_age_ms":(time.monotonic_ns()-captured_at_ns)/1e6 if captured_at_ns else None,
                               "start":received,"end":received,"count":frame_count})
                    for _ in range(frame_count):
                        trace.add(f"preview_frames_{slot}")
                    trace.add("preview_bytes", packet_bytes)
        except (OSError, ValueError, EOFError, http.client.HTTPException) as exc:
            if stop.is_set():
                break
            trace.add(f"preview_errors_{type(exc).__name__}")
            failed = stage_marker()
            trace.put({"stage":"client_failure","phase":scene.phase()["name"],
                       "client":"preview","slot":slot,"viewer":viewer_index,
                       "error":type(exc).__name__,"start":failed,"end":failed,"count":1})
            stop.wait(.1)


def check_oc3_increase(
    baseline: int | None,
    current: int | None,
    *,
    allow_increase: bool = False,
) -> int:
    """Require a readable OC3 counter and optionally advance after a trip."""
    if baseline is None or current is None:
        raise RuntimeError("OC3 hardware overcurrent counter unavailable during benchmark")
    if current > baseline:
        if allow_increase:
            return current
        raise RuntimeError(
            f"OC3 hardware overcurrent increased during benchmark: {baseline} -> {current}; "
            "fixed-profile comparison stopped. Use --allow-oc3-fallback for a stress/recovery study."
        )
    return baseline


def read_oc3_counters(paths: tuple[Path, ...]) -> int:
    if not paths:
        raise RuntimeError("OC3 hardware overcurrent counter unavailable during benchmark")
    try:
        return sum(int(path.read_text(encoding="utf-8").strip()) for path in paths)
    except (OSError, ValueError) as exc:
        raise RuntimeError("OC3 hardware overcurrent counter unavailable during benchmark") from exc


def benchmark_process_roles(engine: Any) -> dict[int, str]:
    """Name benchmark-owned worker processes without extra device I/O.

    The process sampler intentionally reads only ``/proc/*/stat``.  Keep that
    cheap census, but attach roles from process objects the benchmark already
    owns so several hot ``python`` children are not ambiguous in reports.
    Camera readers can restart, so resolve their current child PID on every
    slow sample under the capture worker's existing reader lock.
    """

    roles = {os.getpid(): "engine"}
    for slot_id, stream in getattr(engine, "streams", {}).items():
        capture = getattr(stream, "capture", None)
        if capture is None:
            continue
        lock = getattr(capture, "_reader_lock", None)
        if lock is None:
            continue
        with lock:
            reader = getattr(capture, "_reader", None)
            process = getattr(reader, "_process", None)
            pid = getattr(process, "pid", None)
        if isinstance(pid, int) and pid > 0:
            roles[pid] = f"camera_{slot_id}"

    passage = getattr(engine, "passage_worker", None)
    process = getattr(passage, "_process", None)
    pid = getattr(process, "pid", None)
    if isinstance(pid, int) and pid > 0:
        roles[pid] = "passage"
    return roles


def monitor(engine, scene: Scene, trace: Trace, root: Path, port: int, stop: threading.Event,
            children: list, errors: list[str], allow_oc3_fallback: bool = False,
            client_units: list[str] | None = None) -> None:
    from pipeline.runtime.system_resources import system_memory_snapshot, jetson_clock_snapshot, jetson_thermal_snapshot, jetson_power_snapshot
    from pipeline.recording.status import read_recorder_status
    from jetson.deploy.soak import _process_cpu_snapshot, _process_cpu_delta
    from jetson.benchmark.process_cpu_probe import cgroup_sample, unit_control_group
    viewers: dict[tuple[str, int], tuple[threading.Event, threading.Thread]] = {}
    previous_cpu = None
    previous_processes = _process_cpu_snapshot()
    previous_at = time.monotonic()
    next_sample = previous_at
    # Model and viewer events carry their own precise clocks. Do not spend
    # every 100-ms device reading parsing and serializing the full live status.
    slow_at = previous_at - 1.0
    clocks, thermal, power, process_cpu = {}, {}, {}, []
    previous_sampler_cost = None
    previous_status_cost = None
    service_groups: dict[str, tuple[str, str]] = {}
    previous_service_samples: dict[str, tuple[int, float]] = {}
    reported_phase: str | None = None
    started_at = previous_at
    cpu_path = Path("/proc/stat")
    gpu_path = Path("/sys/devices/platform/17000000.gpu/load")
    try:
      oc3_baseline = jetson_thermal_snapshot().get("oc3_count")
      check_oc3_increase(oc3_baseline, oc3_baseline)
      oc3_paths = tuple(sorted(Path("/sys/class/hwmon").glob("hwmon*/oc3_event_cnt")))
      oc3_baseline = check_oc3_increase(
          oc3_baseline,
          read_oc3_counters(oc3_paths),
          allow_increase=allow_oc3_fallback,
      )
      with (root/"resources.jsonl").open("w",encoding="utf-8") as handle, \
           (root/"status.jsonl").open("w",encoding="utf-8") as status_handle:
        while not stop.is_set():
            sampler_wall_started = time.perf_counter_ns()
            sampler_cpu_started = time.thread_time_ns()
            oc3_current = read_oc3_counters(oc3_paths)
            oc3_read_end = time.perf_counter_ns()
            oc3_baseline = check_oc3_increase(
                oc3_baseline,
                oc3_current,
                allow_increase=allow_oc3_fallback,
            )
            now = time.monotonic()
            failed = [child.returncode for child in children if child.poll() is not None]
            if failed:
                raise RuntimeError(f"Appliance client exited early: {failed}. Read recorder.log and remote.log.")
            if scene.started is None and now-started_at > 180:
                raise TimeoutError("Production initialization and fresh frames from both cameras did not arrive within 180 seconds")
            phase = scene.phase()
            if scene.started is not None and reported_phase != phase["name"]:
                print(
                    f"Phase started: {phase['name']}; people/faces per camera="
                    f"{phase['people']}/{phase['faces']}; camera/LCD viewers="
                    f"{phase['viewers']}/{phase.get('lcd_viewers', 0)}",
                    flush=True,
                )
                reported_phase = phase["name"]
            remote_launched = client_units is None or any("-remote-" in unit for unit in client_units)
            wanted = {(slot, index) for slot, count in (
                ("A", phase["viewers"]), ("B", phase["viewers"]),
                ("TERMINAL", phase.get("lcd_viewers", 0)),
            ) for index in range(count) if remote_launched}
            for key in viewers.keys() - wanted:
                event, thread = viewers.pop(key); event.set(); thread.join(timeout=3)
            for slot, index in sorted(wanted - viewers.keys()):
                event = threading.Event()
                thread = threading.Thread(target=viewer,args=(f"http://127.0.0.1:{port}/api/v1/stream/{slot}",slot,index,scene,event,trace),daemon=True)
                viewers[slot, index] = (event,thread); thread.start()
            values = [int(v) for v in cpu_path.read_text().splitlines()[0].split()[1:9]]
            idle, total = sum(values[3:5]), sum(values)
            cpu = None
            if previous_cpu and total > previous_cpu[1]:
                cpu = 100 * (1-(idle-previous_cpu[0])/(total-previous_cpu[1]))
            previous_cpu = idle,total
            try:
                gpu = int(gpu_path.read_text()) / 10
            except (OSError,ValueError):
                gpu = None
            memory = system_memory_snapshot()
            row = {"wall_ns":time.perf_counter_ns(),"phase":phase["name"],"cpu_percent":cpu,
                   "gpu_percent":gpu,"memory":memory,
                   "oc3_count":oc3_current,"oc3_read_start_wall_ns":sampler_wall_started,
                   "oc3_read_end_wall_ns":oc3_read_end,
                   "sampler_cost_previous":previous_sampler_cost}
            handle.write(json.dumps(row,separators=(",",":"))+"\n")
            previous_sampler_cost = {
                "wall_ms":(time.perf_counter_ns()-sampler_wall_started)/1e6,
                "thread_cpu_ms":(time.thread_time_ns()-sampler_cpu_started)/1e6,
            }
            if now-slow_at >= 1:
                status_wall_started = time.perf_counter_ns()
                status_cpu_started = time.thread_time_ns()
                status = read_status(ipc_dir=engine.ipc_dir,max_age_seconds=5) or {}
                scene.start_when_ready(status, engine.run_id, now)
                phase = scene.phase()
                if scene.started is not None and now >= scene.started and status.get("engine_run_id") != engine.run_id:
                    raise RuntimeError("Engine status is missing or belongs to another run. Check camera and service ownership.")
                processes = _process_cpu_snapshot()
                processes_at = time.monotonic()
                process_cpu = _process_cpu_delta(previous_processes, processes, processes_at-previous_at)
                process_roles = benchmark_process_roles(engine)
                for process in process_cpu:
                    role = process_roles.get(process.get("pid"))
                    if role is not None:
                        process["role"] = role
                previous_processes, previous_at = processes, processes_at
                service_units = {
                    "media": "smartcampus-media.service",
                    "shared": "smartcampus-shared.service",
                    "terminal": "smartcampus-terminal.service",
                    "telemetry": "smartcampus-telemetry.service",
                }
                for unit in client_units or ():
                    if "-recorder-" in unit:
                        service_units["recorder"] = unit
                    elif "-media-" in unit:
                        service_units["media"] = unit
                    elif "-remote-" in unit:
                        service_units["remote"] = unit
                service_cgroups = []
                for label, unit in service_units.items():
                    known = service_groups.get(label)
                    if known is None or known[0] != unit:
                        group = unit_control_group(unit, manager_command=_user_manager_command("systemctl"))
                        if group is None:
                            continue
                        known = (unit, group)
                        service_groups[label] = known
                    sample = cgroup_sample(known[1])
                    if sample is None:
                        continue
                    usage_usec, memory_bytes = sample
                    previous = previous_service_samples.get(label)
                    previous_service_samples[label] = (usage_usec, processes_at)
                    if previous is None or processes_at <= previous[1] or usage_usec < previous[0]:
                        continue
                    cpu_percent = (
                        (usage_usec - previous[0])
                        / 1_000_000.0
                        / (processes_at - previous[1])
                        * 100.0
                    )
                    service_cgroups.append({
                        "service": label,
                        "unit": unit,
                        "cpu_percent_one_core": round(cpu_percent, 2),
                        "memory_mib": round(memory_bytes / (1024 * 1024), 1),
                    })
                clocks, thermal, power = jetson_clock_snapshot(), jetson_thermal_snapshot(), jetson_power_snapshot()
                oc3_baseline = check_oc3_increase(
                    oc3_baseline,
                    thermal.get("oc3_count"),
                    allow_increase=allow_oc3_fallback,
                )
                slow_at = processes_at
                recorder = read_recorder_status(path=root/"recorder.json", max_age_seconds=5)
                status_row = {"wall_ns":time.perf_counter_ns(),"phase":phase["name"],
                    "clocks":clocks,"thermal":thermal,"power":power,
                    "process_cpu":process_cpu,"slow_resources_at_ns":int(slow_at*1e9),
                    "service_cgroups":service_cgroups,
                    "status_published_at_ns":status.get("published_at_monotonic_ns"),
                    "status_run_id":status.get("engine_run_id"),
                    "streams":{
                        slot:{key:stream.get(key) for key in (
                            "processed", "capture_health", "stages", "frame_index",
                            "recognition_progress",
                            "detector_signal", "last_bottom_contact_at_ns",
                        )}
                        for slot,stream in status.get("streams",{}).items()
                    },
                    "global_stages":status.get("health",{}).get("global_stages",{}),
                    "performance":{key:status.get("health",{}).get(key) for key in (
                        "performance_profile_active", "performance_gpu_profile", "performance_oc3_fallback_mhz",
                    )},
                    "passage":status.get("passage",{}),"recorder":recorder,
                    "counters":trace.snapshot(),"status_sampler_cost_previous":previous_status_cost}
                status_handle.write(json.dumps(status_row,separators=(",",":"))+"\n")
                status_handle.flush();handle.flush()
                previous_status_cost = {
                    "wall_ms":(time.perf_counter_ns()-status_wall_started)/1e6,
                    "thread_cpu_ms":(time.thread_time_ns()-status_cpu_started)/1e6,
                }
            if scene.started is not None and time.monotonic()-scene.started >= len(scene.definition["phases"])*scene.definition["phase_seconds"]:
                trace.add("completed_runs")
                engine.request_stop(); break
            next_sample += scene.definition["sample_ms"] / 1000
            stop.wait(max(0,next_sample-time.monotonic()))
            next_sample = max(next_sample,time.monotonic())
    except BaseException as exc:
        errors.append(f"Monitor: {type(exc).__name__}: {exc}")
        stop.set()
        engine.request_stop()
    finally:
        for event,thread in viewers.values():
            event.set();thread.join(timeout=3)


def client_queries(engine, scene: Scene, trace: Trace, port: int, stop: threading.Event,
                   errors: list[str]) -> None:
    routes = ("status", "attendance") + (
        ("display",) if any(phase.get("lcd_viewers", 0) for phase in scene.definition["phases"]) else ()
    )
    try:
        while not stop.is_set():
            now = time.monotonic()
            if engine.attendance is not None:
                # Run the real journal, using synthetic identity observations.
                for index in range(scene.phase()["faces"]):
                    accepted = engine.attendance.record_presence(label=f"benchmark-{index}", camera_role="inside",
                        track_id=index, timestamp_ms=now*1000, confidence=.9)
                    trace.add("attendance_events", int(accepted))
            for route in routes:
                try:
                    with urlopen(f"http://127.0.0.1:{port}/api/v1/{route}",timeout=1) as response:
                        payload_bytes = response.read()
                    trace.add(f"http_{route}")
                    if route == "display":
                        marker = stage_marker()
                        trace.put({"stage": "display_power_sample", "phase": scene.phase()["name"],
                                   "start": marker, "end": marker, "count": 1,
                                   "display_power": json.loads(payload_bytes)})
                    if route == "status":
                        payload = json.loads(payload_bytes)
                        remote_transport = payload.get("remote_transport")
                        if isinstance(remote_transport, dict):
                            marker = stage_marker()
                            trace.put({
                                "stage":"remote_transport_sample",
                                "phase":scene.phase()["name"],
                                "start":marker,
                                "end":marker,
                                "count":1,
                                "remote_transport":remote_transport,
                            })
                except OSError as exc:
                    trace.add(f"http_{route}_failures")
                    failed = stage_marker()
                    trace.put({"stage":"client_failure","phase":scene.phase()["name"],
                               "client":route,"error":type(exc).__name__,
                               "start":failed,"end":failed,"count":1})
            stop.wait(1)
    except BaseException as exc:
        errors.append(f"Client queries: {type(exc).__name__}: {exc}")
        engine.request_stop()


def benchmark_source_files(repo: Path, config: Path) -> list[Path]:
    """Include the actual launcher; prune inactive trials and generated trees."""
    from pipeline.runtime.runtime_provenance import EXCLUDED_SOURCE_DIRS

    files = [config]
    if sys.argv[0] not in {"", "-", "-c"}:
        files.append(Path(sys.argv[0]))
    for owner in (repo/"jetson/benchmark", repo/"jetson/deploy", repo/"ui/dashboard/server", repo/"ui/dashboard/terminal"):
        for directory, directories, names in os.walk(
            owner, onerror=lambda error: files.append(Path(error.filename)),
        ):
            directories[:] = [name for name in directories if name not in EXCLUDED_SOURCE_DIRS]
            files.extend(Path(directory)/name for name in names if name.endswith(".py"))
    return files


def run(
    config: Path,
    root: Path,
    definition: dict,
    *,
    performance_overrides: dict[str, str] | None = None,
    allow_oc3_fallback: bool = False,
    recorder_io_timing: bool = False,
) -> dict:
    from pipeline.runtime.runtime_provenance import build_runtime_provenance, ArtifactSpec
    from pipeline.recording.status import read_recorder_status
    from pipeline.recording.policy import AutomaticRecordingPolicy
    if not Path("/etc/nv_tegra_release").is_file():
        raise RuntimeError("Run appliance measurements on the Jetson. Report and compare work on the laptop.")
    selected = load_production_config(config)
    for profile in selected.app.camera.profiles.values():
        if profile.forced_fps != 30:
            raise ValueError("The benchmark requires 30-FPS capture on both cameras")
    root.mkdir(parents=True,exist_ok=False)
    settings = service_settings()
    # Attribute remote-preview CPU without changing the production service.
    # The benchmark already polls remote status once per second; timing only
    # adds two cheap thread CPU reads around existing camera/LCD work.
    settings["media"]["environment"]["SMARTCAMPUS_BENCHMARK_REMOTE_CPU_TIMING"] = "1"
    if recorder_io_timing:
        settings["recorder"]["environment"]["SMARTCAMPUS_BENCHMARK_RECORDER_IO_TIMING"] = "1"
    overrides = dict(performance_overrides or {})
    allowed_override_keys = {
        "SMARTCAMPUS_JETSON_GPU_PROFILE",
        "SMARTCAMPUS_JETSON_CPU_MAX_KHZ",
    }
    unexpected = sorted(set(overrides) - allowed_override_keys)
    if unexpected:
        raise ValueError(
            "Unsupported benchmark performance override(s): " + ", ".join(unexpected)
        )
    if overrides:
        settings["engine"]["environment"].update(overrides)
        settings["engine"]["benchmark_overrides"] = overrides
    (root/"service-settings.json").write_text(json.dumps(settings,indent=2))
    policy = AutomaticRecordingPolicy.from_config(config)
    free_bytes = shutil.disk_usage(root).free
    duration = definition["warmup_seconds"] + len(definition["phases"]) * definition["phase_seconds"]
    # Complete 230-second runs used about 0.5 GiB including traces. Allow twice
    # that footprint, scaled with duration, above the recorder's cleanup trigger.
    estimated_bytes = int(1024**3 * max(1.0, duration / 230.0))
    required_free = policy.recording_reserve_bytes + policy.recording_working_bytes // 2 + estimated_bytes
    (root/"recording-preflight.json").write_text(json.dumps({
        "free_bytes":free_bytes,"reserve_bytes":policy.recording_reserve_bytes,
        "estimated_run_bytes":estimated_bytes,"required_free_bytes":required_free,
        "settings":policy.payload(),
    },indent=2))
    if not policy.enabled:
        raise RuntimeError("Recording is disabled. A full-device benchmark needs the selected recorder enabled.")
    if free_bytes <= required_free:
        raise RuntimeError(
            f"Benchmark recording space: {free_bytes / 1024**3:.2f} GiB free; "
            f"need more than {required_free / 1024**3:.2f} GiB "
            f"({(required_free - free_bytes) / 1024**3:.2f} GiB short). "
            "Use 'dev.ps1 jetson benchmark collect <saved-run>' to verify a laptop "
            "copy before releasing synthetic device evidence, or let normal archive "
            f"maintenance refill working room. Details: {root / 'recording-preflight.json'}"
        )
    os.environ.update(settings["engine"]["environment"])
    os.nice(settings["engine"]["nice"]-os.getpriority(os.PRIO_PROCESS, 0))
    from pipeline.runtime.engine import ProductionEngine, CaptureWorker
    (root/"scenario.json").write_text(json.dumps(definition,indent=2))
    trace = Trace(root)
    scene = Scene(definition,trace)
    # Capture imports its preparation callable when the thread starts.
    # Wrap the owner before initialization, rather than an engine alias.
    from pipeline.detection import prepare
    wrap(trace,scene,prepare,"prepare_detector_frame","input_prepare")
    from pipeline.cameras import yuyv
    wrap(
        trace,
        scene,
        yuyv,
        "prepare_qualified_detector_frame",
        "input_prepare_yuyv",
    )
    stop = threading.Event()
    children: list[subprocess.Popen] = []
    client_units: list[str] = []
    client_exit_codes: list[int] | None = None
    watchers = []
    errors: list[str] = []
    clock_start = time.perf_counter_ns()
    clock_anchors = [_clock_anchor("benchmark_start")]
    with socket.socket() as listener:
        listener.bind(("127.0.0.1",0)); port = listener.getsockname()[1]

    def stop_clients() -> list[int]:
        nonlocal client_exit_codes
        if client_exit_codes is not None:
            return client_exit_codes
        # Keep engine IPC alive until both appliance clients have completed
        # their normal shutdown. The helper preserves the real systemd stop
        # policy as a fallback instead of racing it against recorder draining.
        client_exit_codes = stop_appliance_clients(children, client_units)
        return client_exit_codes

    class BenchmarkEngine(ProductionEngine):
        def _initialize(self):
            super()._initialize()
            install_scene(self,scene,trace)
            (root/"initial-batch-costs.json").write_text(json.dumps({"pose_seconds":self.tracker.pose.batch_seconds,
                "embedding_seconds":self.face_embedder.batch_seconds,"nominal_fps":self.scheduler.nominal_fps},indent=2))
            # Start readers after production clears its previous IPC files.
            # A reader started earlier could hold the old shared-memory file.
            for kind in ("recorder", "media", "remote"):
                unit = f"smartcampus-benchmark-{kind}-{self.run_id[:12]}.service"
                services.register_client(unit)
                with (root/f"{kind}.log").open("w") as log:
                    child = subprocess.Popen(
                        client_worker_command(
                            kind=kind,
                            settings=settings,
                            unit=unit,
                            config=config,
                            root=root,
                            ipc=self.ipc_dir,
                            port=port,
                        ),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                client_units.append(unit)
                children.append(child)
            # Poll only after the HTTP service has been launched. The monitor
            # likewise waits for its unit before starting stream viewers.
            watcher = threading.Thread(target=client_queries,args=(self,scene,trace,port,stop,errors),daemon=True)
            watchers.append(watcher); watcher.start()

        def _shutdown(self):
            # End benchmark consumers before production tears down their IPC.
            stop.set()
            for watcher in watchers:
                if watcher is not threading.current_thread():
                    watcher.join(timeout=5)
            stop_clients()
            super()._shutdown()
            for watcher in watchers:
                if watcher is not threading.current_thread():
                    watcher.join(timeout=5)

    def capture(*args, **kwargs):
        # Preserve production capture options such as the qualified native-YUYV
        # outside-camera path. The benchmark replaces only the frame transform;
        # it must not silently narrow the real CaptureWorker constructor.
        return CaptureWorker(*args, frame_transform=scene.frame, **kwargs)

    # No real identity registry, cloud enrollment or classroom actuator is used.
    for key in ("CONVEX_URL","VITE_CONVEX_URL","MODEL_WORKER_TOKEN"):
        os.environ.pop(key,None)
    engine = BenchmarkEngine(config_path=config,registry_path=root/"registry.json",attendance_path=root/"attendance.sqlite",
        ipc_dir=default_ipc_dir(),capture_factory=capture,enrollment_env_paths=[])
    result = {"purpose":"compute", "scope":"full-device synthetic scene", "source":"real camera capture and decode, then moving seeded texture",
        "sampling_schema_version":2,
        "expected_enrollment_work":expected_enrollment_work(definition),
        "synthetic_enrollment_frames": {
            "method": "preallocated_seeded_rolling_row_views",
            "shape": [
                _SyntheticEnrollmentFrames._HEIGHT,
                _SyntheticEnrollmentFrames._WIDTH,
                _SyntheticEnrollmentFrames._CHANNELS,
            ],
            "pixel_range_inclusive": [55, 189],
            "lanes": DEFAULT_TOPDOWN_POSE_ENGINE_BATCH,
            "row_step": _SyntheticEnrollmentFrames._ROW_STEP,
            "allocation_scope": "one independent texture per pose lane before scheduled enrollment work",
        },
        "semantic_replacements":["raw detector rows before production filtering","raw pose rows before production decoding","PAD classification","attendance identities", "camera exposure command readback"],
        "omitted":["external cloud download/claim/watch transport", "physical classroom actuator commands",
                   "external Wi-Fi/Tailscale delivery", "camera exposure command I/O",
                   "engine systemd cgroup resource controls; benchmark controller and engine share one process"],
        "added_costs":["seeded native-frame generation", "controlled model-output construction",
                       "sampled stage tracing", "resource sampling", "loopback viewer clients"]
                       + (["LCD power status queries"] if any(phase.get("lcd_viewers", 0) for phase in definition["phases"]) else [])
                       + (["recorder encoder-pipe/fsync observer timing"] if recorder_io_timing else []),
        "recorder_io_timing_requested": bool(recorder_io_timing),
        "clock_alignment": {
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "stage_wall_ns": "perf_counter_ns",
            "measurement_start_wall_ns": "monotonic_ns",
            "utc_clock": "time_ns",
            "anchors": clock_anchors,
        },
        "allow_oc3_fallback": bool(allow_oc3_fallback),
        "run_id":engine.run_id,"viewer_delivery_trace":True,"client_failure_trace":True,"service_settings":settings,"error":None, "errors":errors,"start_wall_ns":clock_start,
        "scenario_sha256":hashlib.sha256(json.dumps(definition,sort_keys=True).encode()).hexdigest()}
    if not any(phase.get("lcd_viewers", 0) for phase in definition["phases"]):
        result["omitted"].insert(3, "on-demand physical screen streaming")
    # Hash actual source bytes and selected artifacts once, before timing.
    repo = Path(__file__).resolve().parents[2]
    result["provenance"] = build_runtime_provenance(source_root=repo/"pipeline", repo_root=repo,
        artifacts=[ArtifactSpec(name,path) for name,path in (
            ("detector",selected.app.model.yolo_engine_path),
            ("pose",selected.app.model.topdown_pose_engine_path),
            ("face_id",selected.app.model.adaface_engine_path),
            ("pad",selected.anti_spoof.engine_path),
            ("passage",selected.passage.model_path))],
        extra_source_files=benchmark_source_files(repo, config))
    result["software"] = {"python":sys.version.split()[0],"l4t":Path("/etc/nv_tegra_release").read_text().strip()}
    for package in ("ultralytics","numpy","torch","tensorrt","onnxruntime","starlette","uvicorn"):
        try: result["software"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: result["software"][package] = None
    try:
        trace.observe_gc(scene)
        result["measurement_method"] = trace.measurement_method()
        with device_lock(root), PilotServices(root/"services.json") as services:
            try:
                for target, args in (
                    (monitor,(engine,scene,trace,root,port,stop,children,errors,allow_oc3_fallback,client_units)),
                    (enroll,(engine,scene,trace,stop,errors))):
                    watcher = threading.Thread(target=target,args=args,daemon=True)
                    watchers.append(watcher); watcher.start()
                signal.signal(signal.SIGTERM,engine.request_stop)
                signal.signal(signal.SIGINT,engine.request_stop)
                engine.run()
            finally:
                stop.set()
                for watcher in watchers:
                    watcher.join(timeout=10)
                result["client_exit_codes"] = stop_clients()
                failed_clients = [
                    code for code in result["client_exit_codes"] if code != 0
                ]
                if failed_clients:
                    errors.append(
                        "Appliance clients did not stop cleanly: "
                        f"{result['client_exit_codes']}. Read recorder.log, media.log and remote.log."
                    )
                result["recorder"] = read_recorder_status(path=root/"recorder.json")
                recorder_io_path = root/"recorder-io.json"
                if recorder_io_path.is_file():
                    recorder_io = json.loads(recorder_io_path.read_text())
                    result["recorder_io_probe"] = {
                        key: value for key, value in recorder_io.items() if key != "samples"
                    }
                    result["recorder_io_probe"]["raw_path"] = recorder_io_path.name
                result["engine_status"] = read_status(ipc_dir=engine.ipc_dir, max_age_seconds=30)
            if errors:
                raise RuntimeError("; ".join(errors))
            if not trace.counts["completed_runs"]:
                raise RuntimeError("Benchmark interrupted before all phases completed")
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        stop.set();trace.close()
        result["counts"] = trace.snapshot()
        result["settings"] = selected.raw
        result["resolved_settings"] = asdict(selected)
        result["resolved_settings"].pop("raw")
        result["measurement_start_wall_ns"] = None if scene.started is None else int(scene.started*1e9)
        if engine.tracker is not None and engine.face_embedder is not None:
            result["final_batch_costs"] = {"pose_seconds":engine.tracker.pose.batch_seconds,
                                          "embedding_seconds":engine.face_embedder.batch_seconds}
        result["end_wall_ns"] = time.perf_counter_ns()
        clock_anchors.append(_clock_anchor("benchmark_end"))
        (root/"result.json").write_text(json.dumps(result,indent=2))
    return result
