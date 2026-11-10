"""Replay frozen anonymous flow heads only against prior reviewed entry brackets.

This is a small source-bound historical transfer-presence diagnostic, not
exhaustive labeling. No unreviewed model events may leave this process.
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
MODELS = Path(fine_motion_head.__file__).parent
SELECTION = RECEIPTS / "historical-october-local-paired-video-selection-20261110.json"
FREEZE = RECEIPTS / "historical-real-three-entry-source-freeze-20261110.json"


def presence_in_brackets(events: list[dict], probes: list[dict]) -> list[dict]:
    """One model event can credit at most one frozen physical transfer."""
    taken = set()
    outcomes = []
    for probe in probes:
        lo, hi = probe["physical_transfer_interval_ms"]
        middle = (float(lo) + float(hi)) / 2
        candidates = sorted(
            ((abs(float(row["timestamp_ms"]) - middle), i, row)
             for i, row in enumerate(events)
             if row["direction"] == probe["direction"]
             and lo <= float(row["timestamp_ms"]) <= hi),
            key=lambda record: (record[0], record[1]),
        )
        chosen = next(((i, row) for _, i, row in candidates if i not in taken), None)
        if chosen is not None:
            taken.add(chosen[0])
        outcomes.append(dict(
            probe_id=probe["probe_id"],
            source_interval_ms=[lo, hi],
            found_settled_event=chosen is not None,
            matched_event=(dict(chosen[1]) if chosen is not None else None),
            all_in_bracket_event_count=len(candidates),
        ))
    return outcomes


def score(output: Path) -> dict:
    if output.exists():
        raise FileExistsError("prediction-opened real source score must remain immutable")
    freeze = json.loads(FREEZE.read_bytes())
    selection = json.loads(SELECTION.read_bytes())
    expected_policy = dict(
        models=["fine-spatial-v1", "geometry-adaptive-v1"],
        entry_threshold=.95, exit_threshold=.95, refractory_ms=400,
        matching="unique direction-matched event in non-overlapping closed time bracket, no event reused")
    if (freeze.get("kind") != "source_only_historical_three_entry_visual_transfer_freeze_v1"
        or freeze.get("source_selection_sha256") != motion_tape.digest(SELECTION)
        or freeze.get("model_predictions_opened_before_freeze") is not False
        or freeze.get("no_model_based_selection") is not True
        or freeze.get("scoring_policy") != expected_policy
        or freeze.get("real_precision_recall_claim_allowed") is not False
        or freeze.get("official_qualified_crossings") != 0
        or len(freeze.get("probes", [])) != 3
        or [row["probe_id"] for row in freeze["probes"]] != ["entry_1", "entry_2", "entry_3"]
        or selection.get("model_predictions_opened") is not False):
        raise ValueError("historical source truth was not frozen before model inspection")
    for i, row in enumerate(freeze["probes"]):
        lo, hi = row["physical_transfer_interval_ms"]
        if (row["direction"] != "entry" or not 0 <= lo < hi < 20800
            or (i and lo <= freeze["probes"][i-1]["physical_transfer_interval_ms"][1])):
            raise ValueError("three independent non-overlapping source-frame entry brackets required")
    sid = freeze["source_session_id"]
    selected = next((s for s in selection["sessions"] if s["session_id"] == sid), None)
    if selected is None:
        raise ValueError("October source was not selected without prediction access")
    folder = ROOT / "pipeline/recording/data" / sid
    if (real_entry_probe.digest(folder / "manifest.json") != freeze["manifest_sha256"]
        or selected["manifest_sha256"] != freeze["manifest_sha256"]
        or real_entry_probe.digest(folder / "camera_a.mp4") != freeze["rgb_sha256"]["inside"]
        or real_entry_probe.digest(folder / "camera_b.mp4") != freeze["rgb_sha256"]["outside"]
        or real_entry_probe.digest(folder / "timing.jsonl") != freeze["timing_sha256"]):
        raise AssertionError("source video or timestamp ledger differs from blind review")
    manifest = json.loads((folder / "manifest.json").read_bytes())
    frames = freeze["paired_source_frames"]
    fps = freeze["source_fps_declared"]
    if (frames != selected["paired_samples"] or frames != manifest["paired_samples"]
        or manifest["state"] != "complete" or manifest["dropped_pairs"] != 0
        or selected["source_fps_declared"] != fps
        or manifest["target_fps"] != fps
        or real_entry_probe.audit_timing(folder, frames) != freeze["camera_frame_clock_audit"]):
        raise AssertionError("incomplete or changed physical camera frames")
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    original = fine_motion_gate._load_frozen(
        MODELS / "fine-spatial-v1",
        RECEIPTS / "spatial-resolution-independent-plan-20261110.json", device)
    adapted, meta = geometry_adaptive_gate.load_new_models(
        RECEIPTS / "geometry-adaptive-successor-plan-20261110.json", device)
    if {d: row["threshold"] for d, row in original.items()} != {"entry": .95, "exit": .95}:
        raise AssertionError("frozen original model policy changed")
    flow = real_entry_probe.decode_fine_flow(folder, frames, fps)
    windows, times, _ = fine_motion_head.make_fine_windows(flow, fps, [])
    scene = fine_motion_head.FineScene(
        sid, "historical", motion_tape.digest(SELECTION), fps, [],
        windows, times, np.zeros(len(times), dtype=np.float32))
    output_per_model = {}
    for name, models in (
        ("fine-spatial-v1", {d: m["model"] for d, m in original.items()}),
        ("geometry-adaptive-v1", adapted),
    ):
        scores = {d: fine_motion_head.predict(model, scene, device)
                  for d, model in models.items()}
        events = fine_settlement.settle_both(
            times, scores["entry"], scores["exit"], fps,
            entry_threshold=.95, exit_threshold=.95)
        matched = presence_in_brackets(events, freeze["probes"])
        for probe, row in zip(freeze["probes"], matched, strict=True):
            lo, hi = probe["physical_transfer_interval_ms"]
            tmask = (times >= lo) & (times <= hi)
            if not tmask.any():
                raise ValueError("frozen transfer bracket has no model source clock frames")
            row["peak_entry_score_in_bracket"] = round(float(scores["entry"][tmask].max()), 6)
            row["peak_exit_score_in_bracket"] = round(float(scores["exit"][tmask].max()), 6)
        output_per_model[name] = matched
        print(name, "matched visual entry brackets",
              sum(row["found_settled_event"] for row in matched), "of 3", flush=True)
    report = dict(
        kind="historical_three_frozen_real_entry_presence_diagnostic_v1",
        source_review_freeze_sha256=motion_tape.digest(FREEZE),
        source_selection_sha256=motion_tape.digest(SELECTION),
        scorer_code_sha256=motion_tape.digest(Path(__file__)),
        source_timing_sha256=freeze["timing_sha256"],
        original_model_sha256s={d: original[d]["model_sha256"] for d in ("entry", "exit")},
        adaptive_model_sha256s=meta["candidate_model_sha256s"],
        confidence_thresholds={"entry": .95, "exit": .95},
        refractory_ms=400.,
        source_frame_count=frames, camera_frame_clock_audit=freeze["camera_frame_clock_audit"],
        frozen_visual_entry_probes=3,
        bounded_model_results=output_per_model,
        outside_bracket_predictions_exported=False,
        reviewed_other_crossings_in_same_clip=False,
        full_session_negative_label_available=False,
        source_session_now_consumed_for_independent_claims=True,
        real_accuracy_or_recall_claim_allowed=False,
        official_qualified_crossings=0, official_qualified_hard_negative_minutes=0.,
        production_action="none_keep_P065",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True)+"\n",
                      encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True, type=Path)
    args = parser.parse_args()
    score(args.result)


if __name__ == "__main__":
    main()
