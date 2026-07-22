from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.runtime import SmartCampusRuntime  # noqa: E402
from smartcampus.system_resources import system_memory_snapshot  # noqa: E402


def run_pair(
    config_path: Path,
    camera_a: int,
    camera_b: int,
    *,
    duration_seconds: float,
    poll_seconds: float,
) -> dict:
    config_payload = json.loads(config_path.read_text(encoding="utf-8"))
    samples: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="smartcampus-live-pair-") as temp_dir:
        temp_root = Path(temp_dir)
        runtime = SmartCampusRuntime(
            jobs_dir=temp_root / "jobs",
            benchmarks_dir=temp_root / "benchmarks",
            runtime_dir=temp_root / "runtime",
            config_path=config_path,
        )
        jobs = runtime.create_camera_job_pair(
            {"A": int(camera_a), "B": int(camera_b)},
            config_payload,
        )["jobs"]
        deadline = time.monotonic() + duration_seconds
        try:
            while time.monotonic() < deadline:
                payloads = {
                    slot_id: runtime.get_job(str(job["job_id"]))
                    for slot_id, job in jobs.items()
                }
                samples.append(
                    {
                        "elapsed_seconds": round(duration_seconds - max(0.0, deadline - time.monotonic()), 3),
                        "memory": system_memory_snapshot(),
                        "jobs": {
                            slot_id: {
                                "status": payload.get("status"),
                                "error": payload.get("error"),
                                "metrics": payload.get("metrics") or {},
                            }
                            for slot_id, payload in payloads.items()
                        },
                    }
                )
                if any(payload.get("status") == "failed" for payload in payloads.values()):
                    break
                time.sleep(poll_seconds)
        finally:
            for job in jobs.values():
                try:
                    runtime.stop_job(str(job["job_id"]))
                except Exception:
                    pass
    return {
        "camera_indices": {"A": int(camera_a), "B": int(camera_b)},
        "config_path": str(config_path),
        "samples": samples,
        "final": samples[-1] if samples else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the real paired live-camera pipeline and memory use.")
    parser.add_argument("--camera-a", type=int, required=True)
    parser.add_argument("--camera-b", type=int, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--duration-seconds", type=float, default=30.0)
    parser.add_argument("--poll-seconds", type=float, default=0.25)
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "output" / "live_camera_pair_benchmark.json")
    args = parser.parse_args()
    if args.duration_seconds <= 0 or args.poll_seconds <= 0:
        parser.error("duration and poll interval must be positive")
    if args.config is None:
        from smartcampus.desktop import resolve_desktop_config_path

        config_path = resolve_desktop_config_path()
    else:
        config_path = args.config.resolve()
    result = run_pair(
        config_path,
        args.camera_a,
        args.camera_b,
        duration_seconds=args.duration_seconds,
        poll_seconds=args.poll_seconds,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    final = result.get("final") or {}
    print(json.dumps(final, indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
