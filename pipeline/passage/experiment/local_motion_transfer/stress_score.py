"""Single-use, source-bound stress audit of frozen entry-only RGB challenger.

The target is *entry*, so physical exits in control arms are wrong-direction
controls, not missed entries. This does not measure exit recall or school
performance. Do not select/tune a model on these scored stress scenes.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from pipeline.passage.benchmark.synthetic_actor_credit import credit_events
from pipeline.passage.experiment.local_motion_transfer import temporal_net
from pipeline.passage.experiment.local_motion_transfer.motion_tape import digest


def audit(source_file: Path, tape_dir: Path, model_path: Path,
          result_path: Path) -> dict:
    if result_path.exists():
        raise FileExistsError("independent stress outcome cannot be overwritten")
    source_raw = source_file.read_bytes()
    source = json.loads(source_raw)
    if source.get("kind") != "synthetic_doorway_flow_source_freeze_v1":
        raise ValueError("unrecognized frozen physical source")
    if len(source["groups"]) != 6 or any(g["split"] != "holdout"
                                             for g in source["groups"]):
        raise ValueError("not the complete frozen six-pair stress suite")

    frozen = json.loads(model_path.with_suffix(".json").read_text(encoding="utf-8"))
    if digest(model_path) != frozen["model_sha256"] or (
        frozen["code_sha256"] != digest(Path(temporal_net.__file__))
    ) or frozen.get("holdout_opened"):
        raise AssertionError("unfrozen challenger or code")
    if (frozen.get("reserved_future_source_plan_sha256") is not None and
        source.get("source_render_plan_sha256") !=
            frozen["reserved_future_source_plan_sha256"]):
        raise AssertionError("the weights are not bound to this reserved source plan")
    tape_meta = json.loads((tape_dir / "manifest.json").read_text(encoding="utf-8"))
    if tape_meta["source_sha256"] != sha256(source_raw).hexdigest():
        raise AssertionError("source RGB motion tape is not this freeze")
    scenes = temporal_net.load_scenes([(source_file, tape_dir)])
    if len(scenes) != 12:
        raise AssertionError("stress source pairs are incomplete")

    device = torch.device("cpu")
    model = temporal_net.CausalMotionNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device,
                                     weights_only=True))
    model.eval()
    groups = {g["name"]: g for g in source["groups"]}
    totals = {key: 0 for key in ("tp", "fp", "fn")}
    control_false_entries = {"retreat": 0, "exit": 0}
    rows = []
    for scene in scenes:
        scores = temporal_net.probabilities(model, scene, device)
        events = temporal_net.emit(
            scene.times, scores, float(frozen["threshold"]), fps=scene.fps,
        )
        group = groups[scene.family]
        # The committed architecture predicts entries only. A real physical
        # exit is a prohibited entry event, but not an entry recall target.
        entry_truth = [truth for truth in scene.truth
                       if truth["direction"] == "entry"]
        credit = credit_events(events, entry_truth)
        for key in totals:
            totals[key] += credit[key]
        if scene.arm == "control":
            control_false_entries[group["control_type"]] += credit["fp"]
        rows.append(dict(family=scene.family, arm=scene.arm,
                         control_type=group["control_type"],
                         all_physical_truth=scene.truth,
                         evaluated_entry_truth=entry_truth,
                         scores=[round(float(v), 6) for v in scores],
                         times_ms=[round(float(v), 6) for v in scene.times],
                         events=events, credit=credit))
    report = dict(kind="independent_goal_walk_rgb_entry_motion_stress_gate_v1",
                  model_sha256=digest(model_path),
                  model_code_sha256=frozen["code_sha256"],
                  selected_threshold=frozen["threshold"],
                  source_sha256=sha256(source_raw).hexdigest(),
                  tape_sha256=digest(tape_dir / "manifest.json"),
                  counts_entry_only=totals,
                  false_entry_events_on_controls=control_false_entries,
                  physically_real_exit_controls=sum(
                      g["control_type"] == "exit" for g in source["groups"]),
                  rows=rows, no_model_selection_allowed=True,
                  synthetic_result_only=True,
                  reviewed_school_accuracy_claim_allowed=False,
                  production_action="none_keep_P065")
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--tape", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.source, args.tape, args.model, args.result)
    print(json.dumps({"counts_entry_only": result["counts_entry_only"],
                      "false_entry_events_on_controls": result["false_entry_events_on_controls"],
                      "physically_real_exit_controls": result["physically_real_exit_controls"]},
                     sort_keys=True))


if __name__ == "__main__":
    main()
