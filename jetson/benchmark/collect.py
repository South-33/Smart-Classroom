"""Save a closed run before releasing its copied generated device evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

OUTPUT = Path(__file__).resolve().parent / "output"

# These runs often anchor human comparisons or a finding. Archiving them is
# still possible by name, but never select them as routine batch candidates.
PROTECTED_NAMES = re.compile(r"(?:^|[-_])(baseline|reference|final|accepted|audit|golden|milestone|regression|failed|failure)(?:[-_]|$)", re.I)


def retention_plan(root: Path, *, keep_latest: int = 3, limit: int = 10) -> dict:
    """Propose *verified laptop collection*, never deletion of raw evidence.

    Missing or ambiguous evidence stays on the device. An accepted candidate
    is still copied and SHA-256 checked by collect.ps1 before any release.
    """
    if keep_latest < 0 or limit < 0:
        raise ValueError("Retention limits cannot be negative")
    groups: dict[str, list[dict]] = {}
    counts = {"closed_uncollected_compute": 0, "protected_error": 0,
              "protected_unknown": 0, "protected_named": 0,
              "protected_recent": 0, "archive_candidates": 0}
    if not root.is_dir():
        return {"policy": "verified-copy-only", "counts": counts, "candidates": [], "recoverable_bytes": 0}

    def metadata(path: Path) -> dict:
        try:
            content = json.loads(path.read_text(encoding="utf-8-sig"))
            return content if isinstance(content, dict) else {}
        except (OSError, ValueError):
            return {}

    for folder in root.iterdir():
        if not folder.is_dir() or folder.is_symlink() or folder.name.startswith("."):
            continue
        result = metadata(folder / "result.json")
        services = metadata(folder / "services.json")
        receipt = metadata(folder / "collection.json")
        if (result.get("scope") != "full-device synthetic scene"
                or services.get("restored") is not True or receipt.get("released") is True):
            continue
        counts["closed_uncollected_compute"] += 1
        summary = metadata(folder / "summary.json")
        if result.get("error") or summary.get("error") or summary.get("workload_complete") is False:
            counts["protected_error"] += 1
            continue
        scenario = summary.get("scenario_sha256")
        if (summary.get("workload_complete") is not True or not isinstance(scenario, str)
                or len(scenario) != 64 or summary.get("compute_target_met") is None):
            counts["protected_unknown"] += 1
            continue
        if PROTECTED_NAMES.search(folder.name):
            counts["protected_named"] += 1
            continue
        # Do not follow links or count unverifiable paths as safe candidates.
        files = list(folder.rglob("*"))
        if any(file.is_symlink() for file in files):
            counts["protected_unknown"] += 1
            continue
        recoverable = sum(
            file.stat().st_size for file in files if file.is_file()
            and file.name.endswith((".mp4", ".jsonl", ".jsonl.gz"))
        )
        if not recoverable:
            counts["protected_unknown"] += 1
            continue
        groups.setdefault(scenario, []).append({
            "name": folder.name, "recoverable_bytes": recoverable,
            "modified_ns": folder.stat().st_mtime_ns,
        })

    candidates = []
    for runs in groups.values():
        runs.sort(key=lambda item: (item["modified_ns"], item["name"]), reverse=True)
        counts["protected_recent"] += min(keep_latest, len(runs))
        candidates.extend(runs[keep_latest:])
    candidates.sort(key=lambda item: (item["modified_ns"], item["name"]))
    counts["archive_candidates"] = len(candidates)
    return {
        "policy": "verified-copy-only",
        "note": "These runs are only archive candidates. Run 'jetson benchmark collect <name>' to copy and SHA-256 verify before release. No automatic deletion is performed.",
        "keep_latest_per_scenario": keep_latest,
        "counts": counts,
        "recoverable_bytes": sum(item["recoverable_bytes"] for item in candidates),
        "candidates": [
            {"name": item["name"], "recoverable_bytes": item["recoverable_bytes"]}
            for item in candidates[:limit]
        ],
    }


def inventory(root: Path, limit: int = 5) -> dict:
    """Count saved evidence using file metadata, without reading media or trace rows.

    This is an audit, not permission to delete old scientific evidence.
    """
    totals = {"folders": 0, "closed": 0, "collected": 0,
              "uncollected_closed_compute": 0, "bytes": 0,
              "video_bytes": 0, "trace_bytes": 0, "report_bytes": 0}
    largest = []
    if not root.is_dir():
        return {**totals, "largest_uncollected_closed_compute": []}
    for folder in root.iterdir():
        if not folder.is_dir() or folder.is_symlink() or folder.name.startswith("."):
            continue
        totals["folders"] += 1
        size = 0
        for item in folder.rglob("*"):
            if not item.is_file() or item.is_symlink():
                continue
            try:
                count = item.stat().st_size
            except OSError:
                continue
            size += count
            if item.suffix.lower() == ".mp4":
                totals["video_bytes"] += count
            elif item.suffix.lower() in {".jsonl", ".pftrace", ".sqlite", ".gz"}:
                totals["trace_bytes"] += count
            elif item.name in {"report.html", "detail.html", "summary.json", "brief.json"}:
                totals["report_bytes"] += count
        totals["bytes"] += size

        def read(name: str) -> dict:
            try:
                # Windows PowerShell's collection receipt can have a UTF-8 BOM.
                data = json.loads((folder / name).read_text(encoding="utf-8-sig"))
                return data if isinstance(data, dict) else {}
            except (OSError, ValueError):
                return {}

        services = read("services.json")
        closed = services.get("restored") is True
        collected = read("collection.json").get("released") is True
        totals["closed"] += int(closed)
        totals["collected"] += int(collected)
        result = read("result.json")
        if closed and not collected and result.get("scope") == "full-device synthetic scene":
            totals["uncollected_closed_compute"] += 1
            largest.append({"name": folder.name, "bytes": size})
    largest.sort(key=lambda item: item["bytes"], reverse=True)
    return {**totals, "largest_uncollected_closed_compute": largest[:max(0, limit)]}


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def closed_run(name: str) -> Path:
    root = (OUTPUT / name).resolve()
    if root.parent != OUTPUT.resolve() or root.name.startswith("."):
        raise ValueError("Collect one run directly under jetson/benchmark/output")
    result_path = root / "result.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else {}
    if result.get("purpose") == "system_trace":
        if result.get("scope") != "whole-device system trace" or result.get("closed", result.get("complete")) is not True:
            raise ValueError("Finish the system trace and export before collecting")
        for state in root.glob("*/services.json"):
            if json.loads(state.read_text()).get("restored") is not True:
                raise ValueError("Restore the launched benchmark's services before collecting its trace")
        return root
    if json.loads((root / "services.json").read_text())["restored"] is not True:
        raise ValueError("Restore the run's services before collecting its files")
    summary_path = root / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    if summary.get("purpose") == "video":
        if summary.get("scope") != "recorded production inference":
            raise ValueError("Unknown video benchmark scope")
    elif json.loads((root / "result.json").read_text())["scope"] != "full-device synthetic scene":
        raise ValueError("Collect only isolated benchmark output files")
    return root


def save(path: Path, payload: dict) -> None:
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(payload, indent=2) + "\n")
    pending.replace(path)


def derived_reports(root: Path) -> set[str]:
    """Return root files that can be rebuilt from a saved compute run."""
    result_path = root / "result.json"
    if not result_path.is_file():
        return set()
    result = json.loads(result_path.read_text())
    if result.get("scope") == "full-device synthetic scene":
        return {"summary.json", "brief.json", "report.html", "detail.html"}
    return set()


def snapshot(name: str) -> dict:
    root = closed_run(name)
    path = root / "collection.json"
    derived = derived_reports(root)
    if path.is_symlink():
        raise ValueError("Benchmark collection cannot follow links")
    if path.exists():
        saved = json.loads(path.read_text())
        # Older receipts included generated compute reports. They can be
        # rewritten while a large evidence copy is in flight, even though the
        # raw run is unchanged. Before release starts, narrow that receipt to
        # immutable source evidence so a safe retry does not require another
        # multi-minute media transfer.
        if not saved.get("released") and not saved.get("release_started"):
            files = {
                item: digest for item, digest in saved.get("files", {}).items()
                if item not in derived
            }
            if files != saved.get("files", {}):
                saved["files"] = files
                saved["sha256"] = hashlib.sha256(
                    json.dumps(files, sort_keys=True).encode()
                ).hexdigest()
                save(path, saved)
        return saved
    files = {}
    total_bytes = 0
    for item in sorted(root.rglob("*")):
        if item.is_symlink():
            raise ValueError("Benchmark collection cannot follow links")
        relative = item.relative_to(root).as_posix()
        if (item.is_file() and item != path.with_suffix(".json.tmp")
                and relative not in derived):
            files[relative] = file_sha(item)
            total_bytes += item.stat().st_size
    payload = {"files": files, "sha256": hashlib.sha256(
        json.dumps(files, sort_keys=True).encode()).hexdigest(), "released": False,
        "total_bytes": total_bytes}
    save(path, payload)
    return payload


def release(name: str, expected_sha: str) -> dict:
    root = closed_run(name)
    path = root / "collection.json"
    if path.is_symlink():
        raise ValueError("Benchmark collection cannot follow links")
    saved = json.loads(path.read_text())
    digest = hashlib.sha256(json.dumps(saved["files"], sort_keys=True).encode()).hexdigest()
    if expected_sha != saved["sha256"] or expected_sha != digest:
        raise ValueError("Collection receipt does not match the verified laptop copy")
    if saved["released"]:
        return saved
    result_path = root / "result.json"
    observing = result_path.exists() and json.loads(result_path.read_text()).get("purpose") == "system_trace"
    synthetic_roots = []
    if observing:
        for result_file in root.glob("*/result.json"):
            if json.loads(result_file.read_text()).get("scope") == "full-device synthetic scene":
                synthetic_roots.append(result_file.parent)
    removable = []
    for name, expected in saved["files"].items():
        item = (root / name).resolve()
        if root not in item.parents or item != root / name:
            raise ValueError("Collection file is outside its run")
        # A generic launched program can own durable media/observations. Its
        # file suffix does not establish the synthetic benchmark contract.
        trace_artifact = observing and item.parent == root and item.name in {
            "system.pftrace", "system.sqlite", "hardware.jsonl", "kernel.jsonl"}
        synthetic = any(owner in item.parents for owner in synthetic_roots)
        disposable = trace_artifact or ((not observing or synthetic) and item.name.endswith((".mp4", ".jsonl", ".jsonl.gz")))
        if not item.exists() and saved.get("release_started") and disposable:
            continue  # Resume after an interrupted release of a verified copy.
        if file_sha(item) != expected:
            raise ValueError(f"Saved run changed before collection: {name}")
        if disposable:
            removable.append(item)
    saved["release_started"] = True
    save(path, saved)
    for item in removable:
        item.unlink()
    saved["released"] = True
    save(path, saved)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Internal device half of benchmark collect")
    parser.add_argument("action", choices=("snapshot", "release"))
    parser.add_argument("run")
    parser.add_argument("sha256", nargs="?")
    args = parser.parse_args()
    print(json.dumps(snapshot(args.run) if args.action == "snapshot" else release(args.run, args.sha256)))


if __name__ == "__main__":
    main()
