"""Optional external Python sampling; raw profiles remain available offline."""
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import re
import subprocess
import time


def summarize(root: Path, limit: int = 8, *, thread: str | None = None) -> dict:
    path = root / "python.speedscope.json"
    data = json.loads(path.read_text())
    metadata_path = root / "result.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    source_root = (metadata.get("python_profile", {}).get("source_root") or "").replace("\\", "/").rstrip("/")
    frames = data["shared"]["frames"]
    source_files = [frame.get("file", "").replace("\\", "/") for frame in frames]
    project_frames = {
        index for index, file in enumerate(source_files)
        if source_root and file.startswith(source_root + "/")
        and not file.startswith(source_root + "/.venv/")
        and "/site-packages/" not in file
    }
    selected = [profile for profile in data["profiles"] if thread is None or thread in profile.get("name", "")]
    callers, leaves, all_leaves = Counter(), Counter(), Counter()
    samples = project_samples = 0
    for profile in selected:
        for stack in profile["samples"]:
            samples += 1
            project = [index for index in stack if index in project_frames]
            if stack:
                all_leaves[stack[-1]] += 1
            if project:
                project_samples += 1
                callers.update(set(project))
                if stack:
                    leaves[stack[-1]] += 1

    def rows(counts):
        result = []
        for index, count in counts.most_common(limit):
            frame = frames[index]
            normalized = source_files[index]
            parts = normalized.split("/")
            display = normalized[len(source_root)+1:] if source_root and normalized.startswith(source_root + "/") else "/".join(parts[-3:])
            result.append([frame["name"], display, frame.get("line"), count])
        return result

    log = root / "python-collector.log"
    counts = re.search(r"Samples: (\d+) Errors: (\d+)", log.read_text(errors="replace")) if log.exists() else None
    return {"samples": samples, "profiles": len(selected), "project_samples": project_samples,
            "thread_filter": thread,
            "selected_profile_names": [profile.get("name") for profile in selected],
            "available_profiles": [{"name": profile.get("name"), "samples": len(profile["samples"])} for profile in data["profiles"]],
            "collector_reported_samples": int(counts[1]) if counts else None,
            "read_errors": int(counts[2]) if counts else None,
            "columns": ["function", "file", "line", "stack_observations"],
            "project_source_root": source_root or None, "project_callers": rows(callers),
            "project_leaf_functions": rows(leaves), "leaf_functions": rows(all_leaves),
            "project_callers_truncated": len(callers) > limit,
            "project_leaf_functions_truncated": len(leaves) > limit,
            "leaf_functions_truncated": len(all_leaves) > limit,
            "limits": "Sampled Python stacks, not CPU percentages, exact call durations or a lossless timeline. "
                      "Nonblocking reads can be inconsistent. Project rows use the recorded source root and overlap; all leaf rows are separate. "
                      "Framework/out-of-project observations stay visible and in raw evidence. Profile thread labels can use pthread IDs, not native TIDs; "
                      "do not join them to scheduler threads. Speedscope weights do not preserve source timestamps."}


@contextmanager
def sample(root: Path, pid: int, executable: str):
    metadata = {"pid": pid, "rate_hz": 49, "nonblocking": True, "source_root": str(Path(__file__).resolve().parents[2]),
                "version": subprocess.check_output([executable, "--version"], text=True).strip(),
                "start_monotonic_ns": time.monotonic_ns(), "errors": []}
    with (root / "python-collector.log").open("w") as log:
        process = subprocess.Popen([
            "sudo", "-n", executable, "record", "--pid", str(pid), "--rate", "49",
            "--nonblocking", "--threads", "--format", "speedscope",
            "--output", str(root / "python.speedscope.json"),
        ], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            yield metadata
        finally:
            if process.poll() is None:
                # This group owns only the diagnostic child, never the target service.
                subprocess.run(["sudo", "-n", "kill", "-INT", "--", str(-process.pid)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            try:
                metadata["exit"] = process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                subprocess.run(["sudo", "-n", "kill", "-KILL", "--", str(-process.pid)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                metadata["exit"] = process.wait()
                metadata["errors"].append("Python collector did not close gracefully")
            metadata["end_monotonic_ns"] = time.monotonic_ns()
            if metadata["exit"] != 0:
                metadata["errors"].append("Python collector exited unsuccessfully; inspect python-collector.log")

    try:
        summary = summarize(root)
        metadata.update(samples=summary["samples"], read_errors=summary["read_errors"])
        if not metadata["samples"]:
            metadata["errors"].append("Python collector produced no stack observations")
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        metadata["errors"].append(f"Python profile could not be read: {type(exc).__name__}")
