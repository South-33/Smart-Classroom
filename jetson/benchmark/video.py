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


def _identity_summary(result: dict) -> dict | None:
    outcomes = result.get("identity_outcomes")
    if not isinstance(outcomes, dict):
        return None
    keys = (
        "candidate_label_frame_counts",
        "accepted_label_frame_counts",
        "target_candidate_frames_by_stream",
        "target_accepted_frames_by_stream",
        "target_candidate_track_counts_by_stream",
        "target_accepted_track_counts_by_stream",
        "target_first_acceptances",
        "timeline_count",
    )
    return {key: outcomes.get(key) for key in keys}


def score_reviewed_crossings(window: dict, result: dict) -> dict | None:
    """Reuse existing review truth and scoring, limited to complete window intervals."""
    from pipeline.recording.timing import load_timing_rows
    from pipeline.passage.benchmark.installed_evaluation import (
        map_reviewed_intervals_to_capture_time, _score_settled_events,
    )
    from pipeline.passage.training.runtime_replay import settled_events_from_snapshot

    manifest_path = ROOT / "pipeline/passage/review/labels/passage_current_real_benchmark.json"
    if not manifest_path.is_file() or not result.get("passage", {}).get("enabled"):
        return None
    suite = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    session = next((s for s in suite["sessions"] if s["session_id"] == window["session_id"]), None)
    if session is None:
        return None
    truth_path = ROOT / session["ground_truth"]
    truth = json.loads(truth_path.read_text(encoding="utf-8-sig"))
    source = ROOT / window["source_directory"]
    recording = json.loads((source / "manifest.json").read_text(encoding="utf-8-sig"))
    roles = {slot: camera["role"].removesuffix("_cam") for slot, camera in recording["cameras"].items()}
    for slot, role in roles.items():
        video_name = recording["videos"][slot]
        if truth["source_videos"][role]["sha256"] != window["source_file_hashes"][video_name]["sha256"]:
            raise ValueError("Reviewed truth does not match the selected source videos")
    if truth["timebase"]["mode"] != "paired_media_time":
        return None  # A different review clock needs its existing owner, not a guess.
    rows = load_timing_rows(source, recording)
    first = window["window"]["first_video_index"]
    last = window["window"]["last_video_index_inclusive"]
    by_index = {row["video_index"]: row for row in rows}
    origin = min(camera["source_offset_ms"] for camera in by_index[first]["cameras"].values())
    inside_slot = next(slot for slot, role in roles.items() if role == "inside")
    frame_times = [(by_index[index]["cameras"][inside_slot]["source_offset_ms"] - origin) / 1000
                   for index in range(len(rows))]
    fps = float(truth["source_videos"]["inside"]["fps"])
    omitted_events = 0
    for key in ("events", "hard_negative_intervals", "reviewed_intervals"):
        intervals = truth.get(key) or []
        complete = [row for row in intervals if row["start_seconds"] * fps >= first
                    and row["end_seconds"] * fps <= last]
        if key == "events":
            omitted_events = len(intervals) - len(complete)
        truth[key] = complete
    truth = map_reviewed_intervals_to_capture_time(truth, frame_times)
    events = settled_events_from_snapshot(result["passage"], stream_id=window["session_id"])
    return {
        "scope": "Reviewed crossings within this fixed window; empty initial Passage history",
        "truth_sha256": file_sha(truth_path),
        "omitted_events_outside_or_clipped": omitted_events,
        "has_reviewed_coverage": bool(truth["events"] or truth["hard_negative_intervals"]),
        "metrics": _score_settled_events(events, truth),
        "identity_scored": False,
    }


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
        if not source.is_relative_to((ROOT / "pipeline/recording/data").resolve()):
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


def run_video(
    manifest: Path,
    output: Path,
    config: Path,
    registry: Path,
    case: str | None = None,
    target_label: str | None = None,
) -> dict:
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
        "target_label": target_label,
        "identity_accounting_enabled": target_label is not None,
        "quality_scored": False, "completed": False, "services_restored": False,
        "limits": [
            "Crossings are scored only on existing reviewed intervals; named identity truth is absent.",
            "Recorded 960x540 pixels at 2 or 15 FPS are not original 30 FPS camera input.",
            "Offline replay omits live capture queues, exposure, previews, recording and attendance writes.",
            "Passage uses the selected production model on every saved pair; live queue lag/drops are not reproduced.",
            "Each window starts with empty Passage history and ends without fabricated future frames.",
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
                if target_label is not None:
                    command.extend(["--target-label", target_label])
                with (output / f"{name}.log").open("w", encoding="utf-8") as log:
                    subprocess.run(command, cwd=ROOT, env=environment, stdout=log,
                                   stderr=subprocess.STDOUT, check=True)
                result = json.loads(result_path.read_text(encoding="utf-8"))
                if not result["completed_normally"] or result["timed_pairs"] != bounds["pair_count"]:
                    raise RuntimeError(f"Replay did not complete the selected window: {name}")
                crossing_quality = score_reviewed_crossings(window, result)
                if crossing_quality is not None:
                    result["crossing_quality"] = crossing_quality
                    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                    summary["quality_scored"] |= crossing_quality["has_reviewed_coverage"]
                summary["windows"].append({"case": name, "pairs": result["timed_pairs"],
                                           "report": result_path.name,
                                           "candidate_capture": result.get("candidate_capture"),
                                           "identity_outcomes": _identity_summary(result),
                                           "passage": {key: result.get("passage", {}).get(key) for key in
                                                       ("enabled", "model_sha256", "sample_total", "event_history_total")},
                                           "crossing_quality": None if crossing_quality is None else {
                                               "has_reviewed_coverage": crossing_quality["has_reviewed_coverage"],
                                               "omitted_events_outside_or_clipped": crossing_quality["omitted_events_outside_or_clipped"],
                                               "metrics": {key: crossing_quality["metrics"][key] for key in
                                                           ("tp", "fp", "fn", "truth_events", "unlabelled_emitted_events")},
                                           },
                                           "truth_status": window.get("truth_status")})
                print(f"Video window {name}: {result['timed_pairs']} pairs completed", flush=True)
            summary["completed"] = True
        summary["services_restored"] = services.state["restored"]
    finally:
        state_path = output / "services.json"
        if state_path.exists():
            summary["services_restored"] = json.loads(state_path.read_text(encoding="utf-8")).get("restored", False)
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
