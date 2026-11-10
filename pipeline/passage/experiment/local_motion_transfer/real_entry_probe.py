"""Source-bound real-video probe of a frozen synthetic RGB-flow model.

Only score the two entry intervals frozen from pixels before model inspection.
Unreviewed recording spans do not yield false-positive or recall credit.
No fitting or threshold selection is permitted on real inputs.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.passage.experiment.local_motion_transfer import (
    fine_motion_gate, fine_motion_head, fine_settlement, spatial_tape,
)


ROOT = Path(__file__).resolve().parents[4]
RECORDINGS = ROOT / "pipeline/recording/data"
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
SELECTION = RECEIPTS / "historical-october-local-paired-video-selection-20261110.json"
FREEZE = RECEIPTS / "historical-real-visible-entry-probe-freeze-20261110.json"
MODEL = Path(fine_motion_head.__file__).parent / "fine-spatial-v1"
MODEL_PLAN = RECEIPTS / "spatial-resolution-independent-plan-20261110.json"
CAMERAS = ("camera_b.mp4", "camera_a.mp4")  # outside, inside


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def decode_fine_flow(folder: Path, expected: int, fps: float) -> np.ndarray:
    captures = [cv2.VideoCapture(str(folder / file)) for file in CAMERAS]
    try:
        if not all(cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS) - fps) < 0.1
                   for cap in captures):
            raise ValueError("the paired source video or its frame rate is unavailable")
        if any(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != expected for cap in captures):
            raise ValueError("the paired source videos do not have the frozen frame count")
        flow = np.zeros((expected, 2, *spatial_tape.FINE_GRID, 6), dtype=np.float32)
        previous = [None, None]
        for frame in range(expected):
            for camera, cap in enumerate(captures):
                ok, image = cap.read()
                if not ok:
                    raise ValueError(f"source decode stopped at frame {frame}")
                if previous[camera] is not None:
                    _, flow[frame, camera] = spatial_tape.fields_on_grids(
                        previous[camera], image)
                previous[camera] = image
        if any(cap.read()[0] for cap in captures):
            raise ValueError("unfrozen extra frames in source video")
        return flow
    finally:
        for cap in captures:
            cap.release()


def match_probe(events: list[dict], probe: dict, margin_ms: float) -> list[dict]:
    lower, upper = probe["physical_transfer_interval_ms"]
    return [e for e in events if e["direction"] == probe["direction"]
            and lower - margin_ms <= e["timestamp_ms"] <= upper + margin_ms]


def audit_timing(folder: Path, n: int) -> dict:
    """Read physical camera-frame keys, not the video's constant codec FPS."""
    rows = [json.loads(line) for line in (folder / "timing.jsonl").read_text(
        encoding="utf-8").splitlines() if line]
    if len(rows) != n or any(row["sample_index"] != i or
                             row["video_index"] != i for i, row in enumerate(rows)):
        raise ValueError("incomplete source-frame timing ledger")
    result = {}
    for camera in ("A", "B"):
        stamps = np.asarray([r["cameras"][camera]["source_offset_ms"]
                             for r in rows], dtype=np.float64)
        keys = [r["cameras"][camera]["frame_key"] for r in rows]
        gaps = np.diff(stamps)
        if (len(set(keys)) != n or not np.isfinite(stamps).all() or
            not (gaps > 0).all()):
            raise ValueError("repeated, unordered or missing physical camera frames")
        result[camera] = dict(distinct_frames=n,
                              worst_source_gap_ms=round(float(gaps.max()), 3),
                              min_pairwise_source_fps=round(float(1000/gaps.max()), 3))
    return result


def run(output: Path) -> dict:
    if output.exists():
        raise FileExistsError("a model-opened diagnostic may not be overwritten")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    if (freeze.get("kind") != "source_only_historical_real_visible_transfer_probe_freeze_v1"
        or freeze.get("source_selection_sha256") != digest(SELECTION)
        or freeze.get("model_predictions_opened_before_freeze") is not False
        or freeze.get("real_accuracy_claim_allowed") is not False
        or len(freeze.get("probes", [])) != 2
        or selection.get("model_predictions_opened") is not False
        or freeze["matching_policy"]["directional_thresholds"] !=
            {"entry": .95, "exit": .95}
        or freeze["matching_policy"]["refractory_ms"] != 400):
        raise ValueError("real probe is not independently frozen")
    rows_by_id = {row["session_id"]: row for row in selection["sessions"]}
    if len(rows_by_id) != 6:
        raise ValueError("the original six-source selection is incomplete")
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = fine_motion_gate._load_frozen(MODEL, MODEL_PLAN, device)
    if {d: m["threshold"] for d, m in models.items()} != {"entry": .95, "exit": .95}:
        raise AssertionError("frozen model thresholds have changed")
    evaluated = []
    for probe in freeze["probes"]:
        sid = probe["session_id"]
        row = rows_by_id[sid]
        folder = RECORDINGS / sid
        if (digest(folder / "manifest.json") != probe["source_manifest_sha256"]
            or any(digest(folder / file) != probe["source_mp4_sha256"][role]
                   for file, role in zip(CAMERAS, ("outside", "inside"), strict=True))
            or probe["source_manifest_sha256"] != row["manifest_sha256"]):
            raise AssertionError("model input differs from the reviewed frozen RGB")
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if (manifest["state"] != "complete" or manifest["dropped_pairs"] != 0
            or manifest["paired_samples"] != row["paired_samples"]):
            raise ValueError("source is not a complete paired video")
        fps = float(row["source_fps_declared"])
        timing = audit_timing(folder, int(row["paired_samples"]))
        flow = decode_fine_flow(folder, row["paired_samples"], fps)
        windows, times, _ = fine_motion_head.make_fine_windows(flow, fps, [])
        prediction = {}
        for direction, bound in models.items():
            prediction[direction] = fine_motion_head.predict(
                bound["model"], fine_motion_head.FineScene(
                    sid, "real", digest(SELECTION), fps, [], windows, times,
                    np.zeros(len(times), dtype=np.float32)), device)
        events = fine_settlement.settle_both(
            times, prediction["entry"], prediction["exit"], fps,
            entry_threshold=.95, exit_threshold=.95)
        matches = match_probe(events, probe, 750.)
        lo, hi = probe["physical_transfer_interval_ms"]
        scored_ticks = (times >= lo-750) & (times <= hi+750)
        evaluated.append(dict(session_id=sid, probe_direction=probe["direction"],
                              physical_interval_ms=[lo, hi],
                              inspected_source_frames=[probe["last_outside_visible_frame"],
                                                       probe["first_inside_visible_frame"]],
                              source_frame_audit=timing,
                              matched=bool(matches), matched_events=matches,
                              maximum_entry_posterior_in_window=round(float(
                                  prediction["entry"][scored_ticks].max()), 6)))
        print(f"{sid}: visible-entry matched={bool(matches)}, "
              f"peak={evaluated[-1]['maximum_entry_posterior_in_window']:.6f}", flush=True)
    passed = all(row["matched"] for row in evaluated)
    report = dict(kind="frozen_spatial_flow_historical_real_entry_presence_probe_v1",
                  source_review_freeze_sha256=digest(FREEZE),
                  source_selection_sha256=digest(SELECTION),
                  scorer_code_sha256=digest(Path(__file__)),
                  frozen_model_sha256s={d: m["model_sha256"] for d, m in models.items()},
                  model_metadata_sha256=digest(MODEL.with_suffix(".json")),
                  fixed_thresholds={"entry": .95, "exit": .95},
                  fixed_refractory_ms=400,
                  two_visible_entries_matched=passed,
                  probe_count=len(evaluated), evaluated=evaluated,
                  model_predictions_opened_after_source_review=True,
                  not_accuracy_metrics="Non-exhaustive source inspection; do not score FP, recall or precision",
                  unreviewed_predictions_exported=False,
                  consumed_real_sessions=[r["session_id"] for r in evaluated],
                  training_or_selection_on_real_allowed=False,
                  november_fresh_clock_cohort_still_blind=True,
                  production_action="none_keep_P065")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n",
                      encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.result)
    print(f"real visible-entry diagnostic: {sum(r['matched'] for r in result['evaluated'])}/"
          f"{result['probe_count']} frozen source-only probes matched")
