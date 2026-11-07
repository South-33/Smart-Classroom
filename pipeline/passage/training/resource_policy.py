"""Host resource policy for Passage development workloads.

Passage synthetic generation is CPU-heavy while neural optimization is CUDA-heavy.
This module keeps those phases from fighting each other or other developer tools.
It is intentionally conservative and semantics-preserving: it changes scheduling,
threading, and transfer behavior, not labels, model math, or dataset contents.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path
from typing import Iterator, Sequence


_THREAD_ENV = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
)

_DEFAULT_TRAINING_BATCH_SIZE = 16
_LOCAL_RESOURCE_PROFILE = Path(".codex/passage-resource-profile.json")


def _total_memory_bytes() -> int | None:
    if os.name == "nt":
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys)
        return None
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        pages = int(os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        return None
    return page_size * pages


def recommended_dataset_workers() -> int:
    """Return a conservative synthetic-build worker count for this host.

    On the current 6C/12T, 16 GiB developer laptop, empirical Passage builds are
    fastest at two workers; three or four workers are slower and drive memory into
    the 94-97% range.  The formula generalizes by bounding both CPU and RAM.
    """

    logical = max(1, int(os.cpu_count() or 1))
    cpu_bound = max(1, logical // 4)
    total_memory = _total_memory_bytes()
    if total_memory is None:
        memory_bound = 2
    else:
        memory_gib = total_memory / float(1 << 30)
        # Windows exposes the installed 16 GB machine as about 15.2 GiB. Seven
        # GiB of physical RAM per worker is conservative enough to leave room
        # for the parent, CUDA driver, browser, and cached examples while still
        # selecting the empirically fastest two-worker profile on that host.
        memory_bound = max(1, int(memory_gib // 7.0))
    return max(1, min(4, cpu_bound, memory_bound))


def recommended_training_batch_size(root: Path | None = None) -> int:
    """Return the local measured training batch when one is configured.

    Batch size is part of a scientific training protocol, so explicit CLI values
    always win.  The machine-local profile is only a default for new work and is
    intentionally ignored by Git under ``.codex/``.
    """

    override = os.environ.get("SMARTCAMPUS_PASSAGE_BATCH_SIZE")
    if override is not None:
        try:
            value = int(override)
        except ValueError as exc:
            raise ValueError(
                "SMARTCAMPUS_PASSAGE_BATCH_SIZE must be a positive integer"
            ) from exc
        if value < 1:
            raise ValueError(
                "SMARTCAMPUS_PASSAGE_BATCH_SIZE must be a positive integer"
            )
        return value

    if root is None:
        root = Path(__file__).resolve().parents[3]
    profile_path = root / _LOCAL_RESOURCE_PROFILE
    if profile_path.is_file():
        try:
            profile = json.loads(profile_path.read_text(encoding="utf-8-sig"))
            value = int(profile.get("training_batch_size", 0))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            value = 0
        if value > 0:
            return value
    return _DEFAULT_TRAINING_BATCH_SIZE


def configure_development_environment() -> None:
    """Apply low-contention defaults before torch/numpy worker imports."""

    for variable in _THREAD_ENV:
        os.environ.setdefault(variable, "1")
    os.environ.setdefault("MALLOC_ARENA_MAX", "2")
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "garbage_collection_threshold:0.80,max_split_size_mb:128",
    )


def initialize_cpu_worker() -> None:
    """Keep each synthetic worker single-threaded and low priority."""

    configure_development_environment()
    for variable in _THREAD_ENV:
        os.environ[variable] = "1"
    try:
        import torch

        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    except Exception:
        pass
    try:
        import cv2

        cv2.setNumThreads(1)
    except Exception:
        pass
    lower_current_process_priority()


def lower_current_process_priority() -> None:
    """Yield to interactive apps while still using otherwise-idle CPU capacity."""

    if os.name == "nt":
        below_normal_priority_class = 0x00004000
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.kernel32.SetPriorityClass(handle, below_normal_priority_class)
        return
    try:
        os.nice(5)
    except (AttributeError, OSError):
        pass


def with_default_dataset_workers(args: Sequence[str]) -> list[str]:
    """Inject the measured host default unless the caller chose explicitly."""

    resolved = list(args)
    if "--dataset-workers" not in resolved:
        override = os.environ.get("SMARTCAMPUS_PASSAGE_DATASET_WORKERS")
        workers = int(override) if override else recommended_dataset_workers()
        resolved.extend(("--dataset-workers", str(workers)))
    return resolved


def with_default_training_batch_size(
    args: Sequence[str], *, root: Path | None = None
) -> list[str]:
    """Inject the measured local batch unless the caller froze one explicitly."""

    resolved = list(args)
    if "--batch-size" not in resolved:
        resolved.extend(
            ("--batch-size", str(recommended_training_batch_size(root)))
        )
    return resolved


def resource_summary() -> dict[str, object]:
    memory = _total_memory_bytes()
    return {
        "logical_cpu_count": int(os.cpu_count() or 1),
        "total_memory_gib": None if memory is None else round(memory / float(1 << 30), 2),
        "recommended_dataset_workers": recommended_dataset_workers(),
        "recommended_training_batch_size": recommended_training_batch_size(),
        "thread_env": {name: os.environ.get(name) for name in _THREAD_ENV},
    }


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        # `os.kill(pid, 0)` is a Unix liveness idiom.  CPython's Windows
        # implementation can leave the caller with a non-zero process exit
        # status even though signal zero did not terminate it, which made a
        # successful pytest process look failed after probing its own lock.
        # Query the process handle without sending any signal instead.
        process_query_limited_information = 0x1000
        still_active = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(
            process_query_limited_information,
            False,
            int(pid),
        )
        if not handle:
            # Access denied still proves that the PID exists; invalid or stale
            # PIDs report a different error.
            return int(kernel32.GetLastError()) == 5
        try:
            exit_code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return True
            return int(exit_code.value) == still_active
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


@contextmanager
def exclusive_heavy_job(root: Path, *, action: str) -> Iterator[None]:
    """Prevent concurrent Passage train/bench jobs from exhausting a laptop."""

    if os.environ.get("SMARTCAMPUS_PASSAGE_ALLOW_CONCURRENT") == "1":
        yield
        return
    lock_path = root / ".codex" / "passage-heavy-job.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"pid": os.getpid(), "action": str(action)}
    for _attempt in range(2):
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                current = json.loads(lock_path.read_text(encoding="utf-8"))
                current_pid = int(current.get("pid", -1))
            except Exception:
                current_pid = -1
            if _pid_is_alive(current_pid):
                raise RuntimeError(
                    "another heavy Passage job is already running; wait for it to finish "
                    "instead of launching concurrent train/bench workloads"
                )
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass
            continue
        else:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            break
    else:
        raise RuntimeError("could not acquire Passage heavy-job lock")
    try:
        yield
    finally:
        try:
            current = json.loads(lock_path.read_text(encoding="utf-8"))
        except Exception:
            current = {}
        if int(current.get("pid", -1)) == os.getpid():
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass


def print_resource_summary() -> None:
    print(json.dumps({"phase": "host_resource_policy", **resource_summary()}), flush=True)
