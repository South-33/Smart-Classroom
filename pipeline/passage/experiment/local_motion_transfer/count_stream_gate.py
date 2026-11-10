"""One independent gate for a frozen joint physical-event density head.

All ten predeclared positive/control pairs are scored with fixed model weights,
threshold and settlement. Source truth is used only for event credit, never as
an inference feature or to revise the threshold.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from pipeline.passage.benchmark.synthetic_actor_credit import credit_events
from pipeline.passage.experiment.local_motion_transfer import (
    count_stream_head as head, motion_tape, temporal_net,
)


def score(plan_path: Path, source_path: Path, tape_dir: Path,
          model_path: Path, result_path: Path) -> dict:
    if result_path.exists():
        raise FileExistsError("independent event score is immutable")
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    if (plan.get("kind") != "independent_two_way_physical_source_plan_v1" or
        len(plan["cases"]) != 10 or
        plan.get("training_or_threshold_selection_allowed") is not False or
        plan.get("predeclared_synthetic_gate") != {"min_tp": 25, "max_fp": 0}):
        raise ValueError("invalid precommitted physical count gate")
    source_bytes = source_path.read_bytes()
    source = json.loads(source_bytes)
    if (source.get("kind") != "synthetic_doorway_flow_source_freeze_v1" or
        source.get("source_render_plan_sha256") != sha256(plan_bytes).hexdigest()):
        raise ValueError("rendered physical source does not match predeclared plan")
    metadata = json.loads(model_path.with_suffix(".json").read_text(encoding="utf-8"))
    if (metadata.get("kind") != "frozen_joint_two_way_density_head_v1" or
        metadata.get("development_passed") is not True or
        metadata.get("reserved_holdout_opened") is not False or
        metadata.get("frozen_reserved_plan_sha256") != sha256(plan_bytes).hexdigest() or
        metadata.get("model_sha256") != motion_tape.digest(model_path) or
        metadata.get("model_code_sha256") != motion_tape.digest(Path(head.__file__)) or
        metadata.get("encoder_code_sha256") != motion_tape.digest(Path(temporal_net.__file__)) or
        metadata.get("selected_threshold") not in head.THRESHOLDS):
        raise ValueError("model is not a development-qualified frozen count head")
    tape = json.loads((tape_dir / "manifest.json").read_text(encoding="utf-8"))
    if (tape.get("kind") != "causal_camera_local_rgb_motion_tape_v1" or
        tape.get("split") != "holdout" or
        tape.get("source_sha256") != sha256(source_bytes).hexdigest() or
        tape.get("feature_code_sha256") != motion_tape.digest(Path(motion_tape.__file__))):
        raise ValueError("motion tape not bound to frozen RGB source")
    groups = {g["name"]: g for g in source["groups"]}
    if (len(groups) != 10 or
        set(groups) != {case["name"] for case in plan["cases"]} or
        any(g["split"] != "holdout" for g in groups.values())):
        raise ValueError("incomplete frozen physical groups")
    expected = {(name, arm) for name in groups for arm in ("positive", "control")}
    records = {(r["family"], r["arm"]): r for r in tape["records"]}
    if len(records) != len(tape["records"]) or set(records) != expected:
        raise ValueError("all twenty paired motion scenes are required")

    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = head.new_model().to(device)
    model.load_state_dict(torch.load(model_path, weights_only=True, map_location=device))
    model.eval()
    rows = []
    for key in sorted(expected):
        record = records[key]
        arm = groups[key[0]]["arms"][key[1]]
        file = tape_dir / record["file"]
        if (motion_tape.digest(file) != record["sha256"] or
            record["rgb_sha256"] != arm["frames_sha256"]):
            raise AssertionError("physical source motion hash changed")
        with np.load(file, allow_pickle=False) as archive:
            flow = archive["flow"]
        if len(flow) != arm["source_frames"]:
            raise AssertionError("physical source clock incomplete")
        windows, times, _ = temporal_net.make_windows(flow, arm["fps"], [])
        scene = temporal_net.Scene(key[0], key[1], tape["source_sha256"],
                                   "holdout", arm["fps"], [], windows,
                                   times, np.zeros(len(times)))
        values = head.predict(model, scene, device)
        events = head.emit_density(times, values, metadata["selected_threshold"],
                                   fps=arm["fps"])
        truth = arm["truth_events"]
        credit = credit_events(events, truth)
        rows.append(dict(family=key[0], arm=key[1], physical_truth=truth,
                         events=events, credit=credit,
                         times_ms=[round(float(t), 6) for t in times],
                         entry_scores=[round(float(x), 6) for x in values[:, 0]],
                         exit_scores=[round(float(x), 6) for x in values[:, 1]]))
        print(f"{key[0]}/{key[1]}: {credit['tp']} TP {credit['fp']} FP {credit['fn']} FN",
              flush=True)
    counts = {key: sum(row["credit"][key] for row in rows)
              for key in ("tp", "fp", "fn")}
    required = plan["predeclared_synthetic_gate"]
    report = dict(kind="independent_joint_two_way_density_actor_time_gate_v1",
                  frozen_plan_sha256=sha256(plan_bytes).hexdigest(),
                  source_sha256=sha256(source_bytes).hexdigest(),
                  tape_manifest_sha256=motion_tape.digest(tape_dir / "manifest.json"),
                  model_sha256=metadata["model_sha256"],
                  model_metadata_sha256=motion_tape.digest(model_path.with_suffix(".json")),
                  scoring_code_sha256=motion_tape.digest(Path(__file__)),
                  fixed_threshold=metadata["selected_threshold"],
                  count_policy=dict(refractory_ms=head.REFRACTORY_MS,
                                    min_active_frames=head.MIN_ACTIVE_FRAMES,
                                    min_quiet_frames=head.MIN_QUIET_FRAMES),
                  frozen_selection=required, counts=counts,
                  gate_passed=counts["tp"] >= required["min_tp"] and
                              counts["fp"] <= required["max_fp"],
                  model_selection_allowed=False,
                  real_school_accuracy_claim_allowed=False,
                  production_action="none_keep_P065", rows=rows)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--tape", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--result", required=True, type=Path)
    args = parser.parse_args()
    report = score(args.plan, args.source, args.tape, args.model, args.result)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, sort_keys=True))


if __name__ == "__main__":
    main()
