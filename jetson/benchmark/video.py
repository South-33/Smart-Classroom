"""Replay a frozen recording selection; no synthetic outputs or accuracy claims."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

from .collect import file_sha

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = Path(__file__).parent / "data" / "real-recordings-20261008.json"


def selected_windows(manifest: Path, case: str | None = None) -> list[dict]:
    definition = json.loads(manifest.read_text(encoding="utf-8-sig"))
    windows = definition["selected_pair_windows"]
    if case is not None:
        windows = [window for window in windows if window["case_id"] == case]
    if not windows:
        raise ValueError("No selected recording windows match this case")
    names = set()
    for window in windows:
        name = window["case_id"]
        if not name or Path(name).name != name or name in {".", ".."} or name in names:
            raise ValueError("Case names must be unique directory names")
        names.add(name)
        source = (ROOT / window["source_directory"]).resolve()
        if not source.is_relative_to((ROOT / "pipeline/production/recording/data").resolve()):
            raise ValueError("Recording sources must stay with the recording owner")
        for filename, expected in window["source_file_hashes"].items():
            path = (source / filename).resolve()
            if path.parent != source or file_sha(path) != expected["sha256"]:
                raise ValueError(f"Recording hash mismatch or invalid source path: {name}/{filename}")
        bounds = window["window"]
        first, last = bounds["first_video_index"], bounds["last_video_index_inclusive"]
        if first < 0 or last < first or last - first + 1 != bounds["pair_count"]:
            raise ValueError(f"Invalid frame bounds: {name}")
    return windows


def run_video(manifest: Path, output: Path, config: Path, registry: Path,
              case: str | None = None) -> dict:
    from .run import device_lock, PilotServices, service_settings

    # Verify data before pausing the pilot. No source file is edited or copied.
    windows = selected_windows(manifest, case)
    settings = service_settings()
    output.mkdir(parents=True, exist_ok=False)
    environment = os.environ.copy()
    environment.update(settings["engine"]["environment"])
    summary = {
        "purpose": "video", "scope": "recorded production inference",
        "manifest_sha256": file_sha(manifest), "windows": [],
        "quality_scored": False, "completed": False, "services_restored": False,
        "limits": [
            "No crossing or identity truth labels: observations are not accuracy scores.",
            "Recorded 960x540 pixels at 2 or 15 FPS are not original 30 FPS camera input.",
            "Offline replay omits live capture queues, exposure, previews, recording and attendance writes.",
            "Passage inference is not run by this replay; use existing Passage recording evaluation separately.",
            "Replay throughput includes decoding and is not full-device capacity.",
        ],
    }
    try:
        with device_lock(output), PilotServices(output / "services.json") as services:
            for window in windows:
                name = window["case_id"]
                source = ROOT / window["source_directory"]
                bounds = window["window"]
                result_path = output / f"{name}.json"
                command = [sys.executable, "-m", "pipeline.passage.benchmark.replay",
                           str(source / "camera_a.mp4"), str(source / "camera_b.mp4"),
                           "--config", str(config), "--registry", str(registry),
                           "--sample-fps", "0", "--warmup-pairs", "0",
                           "--first-video-index", str(bounds["first_video_index"]),
                           "--last-video-index-inclusive", str(bounds["last_video_index_inclusive"]),
                           "--timing-jsonl", str(source / "timing.jsonl"),
                           "--pair-log", str(output / f"{name}.jsonl"),
                           "--output", str(result_path), "--summary-only"]
                with (output / f"{name}.log").open("w", encoding="utf-8") as log:
                    subprocess.run(command, cwd=ROOT, env=environment, stdout=log,
                                   stderr=subprocess.STDOUT, check=True)
                result = json.loads(result_path.read_text())
                if not result["completed_normally"] or result["timed_pairs"] != bounds["pair_count"]:
                    raise RuntimeError(f"Replay did not complete the selected window: {name}")
                summary["windows"].append({"case": name, "pairs": result["timed_pairs"],
                                           "report": result_path.name,
                                           "truth_status": window.get("truth_status")})
                print(f"Video window {name}: {result['timed_pairs']} pairs completed", flush=True)
            summary["completed"] = True
        summary["services_restored"] = services.state["restored"]
    finally:
        state_path = output / "services.json"
        if state_path.exists():
            summary["services_restored"] = json.loads(state_path.read_text()).get("restored", False)
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
