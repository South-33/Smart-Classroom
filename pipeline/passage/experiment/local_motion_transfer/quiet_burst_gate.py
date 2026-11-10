"""Independent physical-event gate for frozen sparse/burst synthetic sources.

Compare the locked quiet/burst refit with the earlier frozen crowd heads on
identical RGB source frames. Neither model may use physical truth at inference,
nor may the new source adjust thresholds, weights or settlement.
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
    motion_tape, quiet_burst_fit, temporal_net, two_way_crowd_gate,
    two_way_gate,
)


MODEL_DIR = Path(__file__).resolve().parent
BENCH = Path(__file__).resolve().parents[4]/"pipeline/passage/benchmark/receipts"


def _load_candidate(model_stem: Path, plan_path: Path, device: torch.device):
    meta_path = model_stem.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if (meta.get("kind") != "quiet_burst_source_bound_refit_v1" or
        meta.get("reserved_plan_sha256") != motion_tape.digest(plan_path) or
        meta.get("code_sha256") != motion_tape.digest(Path(quiet_burst_fit.__file__)) or
        meta.get("architecture_sha256") != motion_tape.digest(Path(temporal_net.__file__)) or
        meta.get("independent_rgb_opened") is not False or
        meta.get("development_passed") is not True or
        not isinstance(meta.get("selected_thresholds"), dict)):
        raise ValueError("candidate not independently frozen after its development gate")
    models = {}
    for direction in ("entry", "exit"):
        path = model_stem.with_name(f"{model_stem.name}-{direction}.pt")
        if meta["model_sha256s"][direction] != motion_tape.digest(path):
            raise AssertionError("frozen candidate weights changed")
        model = temporal_net.CausalMotionNet().to(device)
        model.load_state_dict(torch.load(path, weights_only=True, map_location=device))
        model.eval()
        models[direction] = dict(model=model,
                                 threshold=float(meta["selected_thresholds"][direction]),
                                 model_sha256=meta["model_sha256s"][direction])
    return models


def score(plan_path: Path, source_path: Path, tape_dir: Path,
          model_stem: Path, output_path: Path):
    if output_path.exists():
        raise FileExistsError("independent quiet/burst gate receipt already exists")
    raw_plan = plan_path.read_bytes()
    plan = json.loads(raw_plan)
    if (plan.get("kind") != quiet_burst_fit.RESERVED_PLAN_KIND or
        len(plan.get("cases", [])) != 6 or
        plan.get("predeclared_gate") != dict(min_tp=14, max_fp=0) or
        plan.get("training_or_threshold_selection_allowed") is not False):
        raise ValueError("independent physical gate plan differs from precommit")
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Fail before inspecting any reserved RGB if weights or development are not frozen.
    candidate = _load_candidate(model_stem, plan_path, device)
    control = two_way_crowd_gate._load_frozen_models(
        MODEL_DIR/"crowd-refit-v1",
        BENCH/"local-motion-two-way-successor-plan-20261110.json", device)
    raw_source = source_path.read_bytes()
    source = json.loads(raw_source)
    if (source.get("kind") != "synthetic_doorway_flow_source_freeze_v1" or
        source.get("source_render_plan_sha256") != sha256(raw_plan).hexdigest() or
        {g["name"] for g in source["groups"]} != {c["name"] for c in plan["cases"]}):
        raise ValueError("RGB physical source is not the frozen selection")
    manifest_path = tape_dir/"manifest.json"
    tape = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (tape.get("kind") != "causal_camera_local_rgb_motion_tape_v1" or
        tape.get("split") != "holdout" or
        tape.get("source_sha256") != sha256(raw_source).hexdigest() or
        tape.get("feature_code_sha256") != motion_tape.digest(Path(motion_tape.__file__))):
        raise ValueError("motion features are not bound to reserved RGB source")
    groups = {g["name"]: g for g in source["groups"]}
    records = {(r["family"], r["arm"]): r for r in tape["records"]}
    expected = {(g, arm) for g in groups for arm in ("positive", "control")}
    if (len(tape["records"]) != len(expected) or set(records) != expected or
        any(g["split"] != "holdout" for g in source["groups"])):
        raise ValueError("all six complete reserved source pairs are required")
    rows = []
    for key in sorted(expected):
        record = records[key]
        arm = groups[key[0]]["arms"][key[1]]
        path = tape_dir/record["file"]
        if (motion_tape.digest(path) != record["sha256"] or
            record["rgb_sha256"] != arm["frames_sha256"]):
            raise AssertionError("frozen camera RGB or motion fields changed")
        with np.load(path, allow_pickle=False) as archive:
            flow = archive["flow"]
        if len(flow) != arm["source_frames"]:
            raise AssertionError("frozen source clock no longer matches input")
        windows, times, _ = temporal_net.make_windows(flow, arm["fps"], [])
        x = torch.from_numpy(windows).to(device)
        truth = arm["truth_events"]
        results = {}
        for name, heads in (("candidate", candidate), ("control", control)):
            with torch.inference_mode():
                predictions = {
                    direction: np.concatenate([
                        torch.sigmoid(head["model"](part)).cpu().numpy()
                        for part in x.split(64)])
                    for direction, head in heads.items()
                }
            events = two_way_gate.settled_two_way_events(
                times, predictions["entry"], predictions["exit"], arm["fps"],
                entry_threshold=heads["entry"]["threshold"],
                exit_threshold=heads["exit"]["threshold"])
            results[name] = dict(events=events, credit=credit_events(events, truth),
                                 entry_scores=[round(float(s), 6) for s in predictions["entry"]],
                                 exit_scores=[round(float(s), 6) for s in predictions["exit"]])
        rows.append(dict(family=key[0], arm=key[1], physical_truth=truth,
                         source_frames=arm["source_frames"],
                         times_ms=[round(float(t), 6) for t in times],
                         **results))
        print(f"{key[0]}/{key[1]} candidate={results['candidate']['credit']['tp']}/"
              f"{results['candidate']['credit']['fp']}/{results['candidate']['credit']['fn']} "
              f"baseline={results['control']['credit']['tp']}/"
              f"{results['control']['credit']['fp']}/{results['control']['credit']['fn']}", flush=True)
    counts = {name: {metric: sum(r[name]["credit"][metric] for r in rows)
                     for metric in ("tp", "fp", "fn")}
              for name in ("candidate", "control")}
    criterion = plan["predeclared_gate"]
    report = dict(kind="quiet_burst_independent_two_way_physical_event_gate_v1",
                  plan_sha256=sha256(raw_plan).hexdigest(),
                  source_sha256=sha256(raw_source).hexdigest(),
                  motion_manifest_sha256=motion_tape.digest(manifest_path),
                  scorer_code_sha256=motion_tape.digest(Path(__file__)),
                  candidate_models={d: h["model_sha256"] for d, h in candidate.items()},
                  control_models={d: h["model_sha256"] for d, h in control.items()},
                  candidate_thresholds={d: h["threshold"] for d, h in candidate.items()},
                  control_thresholds={d: h["threshold"] for d, h in control.items()},
                  counts=counts, frozen_gate=criterion,
                  gate_passed=(counts["candidate"]["tp"] >= criterion["min_tp"] and
                               counts["candidate"]["fp"] <= criterion["max_fp"]),
                  real_school_claim_allowed=False,
                  production_action="none_keep_P065", rows=rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--tape", required=True, type=Path)
    parser.add_argument("--model-stem", required=True, type=Path)
    parser.add_argument("--result", required=True, type=Path)
    args = parser.parse_args()
    outcome = score(args.plan, args.source, args.tape, args.model_stem, args.result)
    print(json.dumps({k: v for k, v in outcome.items() if k != "rows"}, sort_keys=True))


if __name__ == "__main__":
    main()
