"""Keep compact synthetic results and collect selected raw diagnostics."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil

OUTPUT = Path(__file__).resolve().parent / "output"


def discard_synthetic_bulk(root: Path) -> dict:
    """Delete disposable fake video and gzip-compress raw telemetry for compact retention."""
    root = Path(root).absolute()
    owner = OUTPUT.resolve()
    if root != root.resolve() or owner not in root.parents:
        raise ValueError("Synthetic cleanup must stay inside benchmark output without links")
    result = json.loads((root / "result.json").read_text())
    services = json.loads((root / "services.json").read_text())
    if result.get("scope") != "full-device synthetic scene" or services.get("restored") is not True:
        raise ValueError("Discard only a closed, restored synthetic run")
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    if not isinstance(summary, dict) or not summary:
        raise ValueError("Save a readable summary before discarding synthetic bulk")
    # Delete multi-hundred-MB disposable fake media and regenerable detail HTML;
    # compress structured telemetry in place so query/detail work stays available.
    disposable_media = {"camera_a.mp4", "camera_b.mp4", "detail.html"}
    compressible_logs = {
        "resources.jsonl", "status.jsonl", "stages.jsonl",
        "samples.jsonl", "timing.jsonl", "hardware.jsonl", "kernel.jsonl",
    }
    delete_files = [
        path for path in root.rglob("*")
        if path.is_file() and not path.is_symlink() and path == path.resolve()
        and path.name.removesuffix(".gz") in disposable_media
    ]
    compress_files = [
        path for path in root.rglob("*")
        if path.is_file() and not path.is_symlink() and path == path.resolve()
        and path.name in compressible_logs
    ]
    marker = root / "discarded.json"
    if not delete_files and not compress_files and marker.exists():
        return json.loads(marker.read_text())
    receipt = {
        "policy": "compact-telemetry-retained",
        "files": len(delete_files) + len(compress_files),
        "deleted_files": len(delete_files),
        "compressed_files": len(compress_files),
        "bytes": sum(path.stat().st_size for path in delete_files),
        "complete": False,
    }
    save(marker, receipt)
    reclaimed = receipt["bytes"]
    for path in delete_files:
        path.unlink()
    for path in compress_files:
        raw_size = path.stat().st_size
        gz_path = path.with_suffix(path.suffix + ".gz")
        tmp_path = path.with_suffix(path.suffix + ".gz.tmp")
        with path.open("rb") as src, gzip.open(tmp_path, "wb", compresslevel=6) as dst:
            shutil.copyfileobj(src, dst)
        tmp_path.replace(gz_path)
        path.unlink()
        reclaimed += max(0, raw_size - gz_path.stat().st_size)
    receipt["bytes"] = reclaimed
    receipt["complete"] = True
    save(marker, receipt)
    return receipt


def inventory(root: Path, limit: int = 5) -> dict:
    """Count saved evidence using file metadata, without reading media or trace rows.

    This is an audit, not permission to delete old scientific evidence.
    """
    totals = {"folders": 0, "closed": 0, "collected": 0, "compacted": 0,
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
        compacted = (folder / "discarded.json").is_file()
        totals["compacted"] += int(compacted)
        result = read("result.json")
        if closed and not collected and not compacted and result.get("scope") == "full-device synthetic scene":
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
    if (root / "discarded.json").exists():
        raise ValueError("Synthetic bulk was discarded; use the saved compact results")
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
