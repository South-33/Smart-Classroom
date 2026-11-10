"""Score only prediction-blind, provisionally observed real non-crossing spans.

The source-frame windows were committed before any model results were opened.
These 6 FPS human-observed intervals are not fully reviewed native-footage
negatives and cannot establish false positives or real-school precision.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pipeline.passage.experiment.local_motion_transfer import (
    fine_motion_gate, fine_motion_head, fine_settlement,
    geometry_adaptive_gate, motion_tape, real_entry_probe,
)


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
FREEZE = RECEIPTS / "historical-real-classroom-negatives-source-freeze-20261110.json"
SELECTION = RECEIPTS / "historical-october-local-paired-video-selection-20261110.json"
FINE_PLAN = RECEIPTS / "spatial-resolution-independent-plan-20261110.json"
GEOMETRY_PLAN = RECEIPTS / "geometry-adaptive-successor-plan-20261110.json"
MODEL_DIR = Path(fine_motion_head.__file__).parent
RECORDINGS = ROOT / "pipeline/recording/data"


def in_interval(events: list[dict], window: dict) -> list[dict]:
    low = float(window["source_start_seconds"]) * 1000.
    high = float(window["source_end_seconds"]) * 1000.
    return [dict(row) for row in events
            if low <= float(row["timestamp_ms"]) <= high]


def score(output: Path) -> dict:
    if output.exists():
        raise FileExistsError("already opened real diagnostic is immutable")
    freeze = json.loads(FREEZE.read_bytes())
    selection = json.loads(SELECTION.read_bytes())
    if (freeze.get("kind") !=
            "source_only_real_classroom_negative_observation_freeze_v1"
        or freeze.get("source_selection_sha256") != motion_tape.digest(SELECTION)
        or freeze.get("model_predictions_opened_before_freeze") is not False
        or freeze.get("qualified_hard_negative_minutes") != 0.
        or freeze.get("potential_false_event_diagnostic_only") is not True
        or freeze.get("scoring_policy") != {
            "models": ["fine-spatial-v1", "geometry-adaptive-v1"],
            "entry_threshold": .95, "exit_threshold": .95,
            "refractory_ms": 400, "episode": "two active, two quiet",
            "event_time_bounds": "closed source-time intervals, no events exported elsewhere"}
        or len(freeze.get("windows", [])) != 2):
        raise ValueError("cannot evaluate unfrozen real-video source or claim full negatives")
    sid = freeze["session_id"]
    records = {row["session_id"]: row for row in selection["sessions"]}
    if selection["model_predictions_opened"] is not False or sid not in records:
        raise ValueError("unverified source-only-selected October session")
    record = records[sid]
    folder = RECORDINGS / sid
    videos = {"outside": "camera_b.mp4", "inside": "camera_a.mp4"}
    if (real_entry_probe.digest(folder / "manifest.json") != freeze["manifest_sha256"]
        or freeze["manifest_sha256"] != record["manifest_sha256"]
        or real_entry_probe.digest(folder / "timing.jsonl") !=
            freeze["source_timing_sha256"]
        or any(real_entry_probe.digest(folder / filename) !=
               freeze["source_video_sha256"][role]
               for role, filename in videos.items())):
        raise AssertionError("model input differs from independently reviewed RGB")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    frames = int(freeze["paired_source_frames"])
    fps = float(freeze["declared_codec_fps"])
    if (manifest["state"] != "complete" or manifest["dropped_pairs"] != 0
        or frames != manifest["paired_samples"]
        or frames != record["paired_samples"]
        or fps != record["source_fps_declared"]):
        raise AssertionError("paired source clock is not complete")
    timing = real_entry_probe.audit_timing(folder, frames)
    if timing != freeze["per_camera_source_clock_audit"]:
        raise AssertionError("source camera clock changed after blind review")
    for w in freeze["windows"]:
        if (int(w["start_frame"]) != round(w["source_start_seconds"] * fps)
            or int(w["end_frame"]) != round(w["source_end_seconds"] * fps)
            or not 0 <= w["start_frame"] <= w["end_frame"] < frames
            or w["visual_decision"] != "no crossing observed in sampled video"):
            raise ValueError("window evidence is not source-frame bound")
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prior = fine_motion_gate._load_frozen(
        MODEL_DIR / "fine-spatial-v1", FINE_PLAN, device)
    adapted, adapted_meta = geometry_adaptive_gate.load_new_models(
        GEOMETRY_PLAN, device)
    if {d: v["threshold"] for d, v in prior.items()} != {"entry": .95, "exit": .95}:
        raise AssertionError("original frozen confidence thresholds changed")
    flow = real_entry_probe.decode_fine_flow(folder, frames, fps)
    windows, times, _ = fine_motion_head.make_fine_windows(flow, fps, [])
    scene = fine_motion_head.FineScene(
        sid, "real_source_only", motion_tape.digest(SELECTION), fps, [],
        windows, times, np.zeros(len(times), dtype=np.float32))
    models = {
        "fine-spatial-v1": {d: m["model"] for d, m in prior.items()},
        "geometry-adaptive-v1": adapted,
    }
    outputs = {}
    for kind, heads in models.items():
        scores = {direction: fine_motion_head.predict(model, scene, device)
                  for direction, model in heads.items()}
        events = fine_settlement.settle_both(
            times, scores["entry"], scores["exit"], fps,
            entry_threshold=.95, exit_threshold=.95)
        inspected = []
        for frozen_window in freeze["windows"]:
            low, high = (float(frozen_window["source_start_seconds"]) * 1000,
                         float(frozen_window["source_end_seconds"]) * 1000)
            mask = (times >= low) & (times <= high)
            if not mask.any():
                raise ValueError("window has no source-clock model ticks")
            bounded_events = in_interval(events, frozen_window)
            inspected.append(dict(
                start_frame=frozen_window["start_frame"],
                end_frame=frozen_window["end_frame"],
                output_event_count=len(bounded_events),
                output_events=bounded_events,
                max_entry_score=round(float(scores["entry"][mask].max()), 6),
                max_exit_score=round(float(scores["exit"][mask].max()), 6),
            ))
        outputs[kind] = inspected
        print(kind, [w["output_event_count"] for w in inspected], flush=True)
    report = dict(
        kind="source_bound_real_classroom_provisional_negative_event_diagnostic_v1",
        blind_review_freeze_sha256=motion_tape.digest(FREEZE),
        source_selection_sha256=motion_tape.digest(SELECTION),
        scorer_code_sha256=motion_tape.digest(Path(__file__)),
        source_frame_count=frames,
        camera_cadence=timing,
        original_model_sha256s={d: prior[d]["model_sha256"] for d in ("entry", "exit")},
        adaptive_model_sha256s=adapted_meta["candidate_model_sha256s"],
        fixed_thresholds={"entry": .95, "exit": .95},
        fixed_refractory_ms=400.,
        outputs_in_reviewed_windows=outputs,
        model_predictions_outside_frozen_intervals_exported=False,
        source_session_now_consumed_for_independent_review=True,
        reviewed_full_native_video=False,
        official_hard_negative_minutes=0.,
        actual_false_positives_not_established=True,
        real_precision_recall_not_established=True,
        production_action="none_keep_P065",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True)+"\n",
                      encoding="utf-8", newline="\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True, type=Path)
    args = parser.parse_args()
    score(args.result)
