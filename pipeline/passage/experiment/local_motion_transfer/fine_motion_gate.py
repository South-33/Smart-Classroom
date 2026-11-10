"""Independent physical transfer gate for finer anonymous camera-local flow.

Open exactly the precommitted quiet/burst paired RGB sources once, after the
two new model weights and thresholds have been frozen. Compare complete
settled events against the old 8x8 crowd heads on the same source frames.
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
    fine_motion_head as head, motion_tape, spatial_tape, temporal_net,
    two_way_crowd_gate, two_way_gate,
)


def _load_frozen(model_stem: Path, plan_path: Path, device: torch.device):
    metadata_path = model_stem.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (metadata.get("kind") != "frozen_spatial_fine_motion_heads_v1"
        or metadata.get("reserved_plan_sha256") != motion_tape.digest(plan_path)
        or metadata.get("fit_code_sha256") != motion_tape.digest(Path(head.__file__))
        or metadata.get("feature_code_sha256") != motion_tape.digest(Path(spatial_tape.__file__))
        or metadata.get("original_encoder_code_sha256") != motion_tape.digest(Path(temporal_net.__file__))
        or metadata.get("development_passed") is not True
        or metadata.get("holdout_opened") is not False
        or not isinstance(metadata.get("selected_thresholds"), dict)):
        raise ValueError("candidate not frozen and qualified on consumed development")
    models = {}
    for direction in ("entry", "exit"):
        path = model_stem.with_name(f"{model_stem.name}-{direction}.pt")
        if metadata["model_sha256s"][direction] != motion_tape.digest(path):
            raise AssertionError("fine frozen model weights changed")
        net = head.FineMotionNet().to(device)
        net.load_state_dict(torch.load(path, weights_only=True, map_location=device))
        net.eval()
        models[direction] = dict(model=net,
                                 threshold=float(metadata["selected_thresholds"][direction]),
                                 model_sha256=metadata["model_sha256s"][direction])
    return models


def score(plan_path: Path, source_path: Path, coarse_dir: Path,
          fine_dir: Path, model_stem: Path, result_path: Path):
    if result_path.exists():
        raise FileExistsError("independent model gate is immutable")
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    if (plan.get("kind") != "independent_quiet_burst_physical_source_plan_v1"
        or len(plan.get("cases", [])) != 6
        or plan.get("predeclared_gate") != {"min_tp": 14, "max_fp": 0}
        or plan.get("training_or_threshold_selection_allowed") is not False):
        raise ValueError("a precommitted six-family physical event plan is required")
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = _load_frozen(model_stem, plan_path, device)
    baseline = two_way_crowd_gate._load_frozen_models(
        head.MODEL_DIR/"crowd-refit-v1",
        head.RECEIPTS/"local-motion-two-way-successor-plan-20261110.json", device)
    source_bytes = source_path.read_bytes()
    source = json.loads(source_bytes)
    if (source.get("kind") != "synthetic_doorway_flow_source_freeze_v1"
        or source.get("source_render_plan_sha256") != sha256(plan_bytes).hexdigest()
        or {g["name"] for g in source["groups"]} != {c["name"] for c in plan["cases"]}):
        raise ValueError("sealed RGB source differs from selected physical families")
    meta_coarse = json.loads((coarse_dir/"manifest.json").read_text(encoding="utf-8"))
    meta_fine = json.loads((fine_dir/"manifest.json").read_text(encoding="utf-8"))
    if (meta_coarse.get("kind") != "causal_camera_local_rgb_motion_tape_v1"
        or meta_coarse.get("split") != "holdout"
        or meta_coarse.get("source_sha256") != sha256(source_bytes).hexdigest()
        or meta_coarse.get("feature_code_sha256") != motion_tape.digest(Path(motion_tape.__file__))
        or meta_fine.get("kind") != "camera_local_spatial_flow_tape_v1"
        or meta_fine.get("source_sha256") != meta_coarse["source_sha256"]
        or meta_fine.get("original_tape_manifest_sha256") != motion_tape.digest(coarse_dir/"manifest.json")
        or meta_fine.get("new_extractor_sha256") != motion_tape.digest(Path(spatial_tape.__file__))):
        raise ValueError("candidate and baseline tensors not bound to same RGB")
    groups = {g["name"]: g for g in source["groups"]}
    expected = {(name, arm) for name in groups for arm in ("positive", "control")}
    originals = {(r["family"], r["arm"]): r for r in meta_coarse["records"]}
    spatial = {(r["family"], r["arm"]): r for r in meta_fine["records"]}
    if (len(originals) != len(meta_coarse["records"]) or
        len(spatial) != len(meta_fine["records"]) or
        set(originals) != expected or set(spatial) != expected or
        any(g["split"] != "holdout" for g in source["groups"])):
        raise ValueError("complete sealed positive/control source pairs required")
    rows = []
    for key in sorted(expected):
        arm = groups[key[0]]["arms"][key[1]]
        old = originals[key]
        fine = spatial[key]
        if (fine["rgb_sha256"] != old["rgb_sha256"]
            or fine["rgb_sha256"] != arm["frames_sha256"]
            or fine["coarse_sha256"] != old["sha256"]
            or motion_tape.digest(coarse_dir/old["file"]) != old["sha256"]
            or motion_tape.digest(fine_dir/fine["file"]) != fine["sha256"]):
            raise AssertionError("paired frozen RGB and fine/coarse tape drift")
        with np.load(coarse_dir/old["file"], allow_pickle=False) as f:
            original_flow = f["flow"]
        with np.load(fine_dir/fine["file"], allow_pickle=False) as f:
            finer_flow = f["flow"]
        truth = arm["truth_events"]
        original_x, original_times, _ = temporal_net.make_windows(original_flow, arm["fps"], truth)
        spatial_x, spatial_times, _ = head.make_fine_windows(finer_flow, arm["fps"], truth)
        if (len(original_flow) != arm["source_frames"] or
            len(finer_flow) != arm["source_frames"] or
            not np.array_equal(original_times, spatial_times)):
            raise ValueError("physical camera clock differs between source grids")
        scores = {}
        for name, nets, x in (("candidate", models, spatial_x),
                              ("baseline", baseline, original_x)):
            input_tensor = torch.from_numpy(x).to(device)
            with torch.inference_mode():
                predicted = {
                    direction: np.concatenate([
                        torch.sigmoid(net["model"](part)).cpu().numpy()
                        for part in input_tensor.split(64)
                    ]) for direction, net in nets.items()
                }
            events = two_way_gate.settled_two_way_events(
                spatial_times, predicted["entry"], predicted["exit"], arm["fps"],
                entry_threshold=nets["entry"]["threshold"],
                exit_threshold=nets["exit"]["threshold"])
            scores[name] = dict(events=events, credit=credit_events(events, truth),
                                entry_scores=[round(float(v), 6) for v in predicted["entry"]],
                                exit_scores=[round(float(v), 6) for v in predicted["exit"]])
        rows.append(dict(family=key[0], arm=key[1], physical_truth=truth,
                         times_ms=[round(float(t), 6) for t in spatial_times],
                         **scores))
        print(f"{key[0]}/{key[1]} fine={scores['candidate']['credit']['tp']}/"
              f"{scores['candidate']['credit']['fp']}/{scores['candidate']['credit']['fn']} "
              f"old={scores['baseline']['credit']['tp']}/"
              f"{scores['baseline']['credit']['fp']}/{scores['baseline']['credit']['fn']}", flush=True)
    totals = {
        name: {field: sum(row[name]["credit"][field] for row in rows)
               for field in ("tp", "fp", "fn")}
        for name in ("candidate", "baseline")
    }
    criterion = plan["predeclared_gate"]
    report = dict(kind="frozen_12x16_vs_8x8_physical_transfer_gate_v1",
                  plan_sha256=sha256(plan_bytes).hexdigest(),
                  source_sha256=sha256(source_bytes).hexdigest(),
                  coarse_manifest_sha256=motion_tape.digest(coarse_dir/"manifest.json"),
                  fine_manifest_sha256=motion_tape.digest(fine_dir/"manifest.json"),
                  gate_code_sha256=motion_tape.digest(Path(__file__)),
                  model_metadata_sha256=motion_tape.digest(model_stem.with_suffix(".json")),
                  candidate_models={d: n["model_sha256"] for d, n in models.items()},
                  baseline_models={d: n["model_sha256"] for d, n in baseline.items()},
                  candidate_thresholds={d: n["threshold"] for d, n in models.items()},
                  baseline_thresholds={d: n["threshold"] for d, n in baseline.items()},
                  counts=totals, frozen_gate=criterion,
                  gate_passed=totals["candidate"]["tp"] >= criterion["min_tp"]
                    and totals["candidate"]["fp"] <= criterion["max_fp"],
                  model_selection_allowed=False, real_school_accuracy_claim_allowed=False,
                  production_action="none_keep_P065", rows=rows)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(report, sort_keys=True, indent=2)+"\n",encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--coarse-tape", type=Path, required=True)
    parser.add_argument("--fine-tape", type=Path, required=True)
    parser.add_argument("--model-stem", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    report = score(args.plan, args.source, args.coarse_tape, args.fine_tape,
                   args.model_stem, args.result)
    print(json.dumps({key: value for key, value in report.items() if key != "rows"},
                     sort_keys=True))


if __name__ == "__main__":
    main()
