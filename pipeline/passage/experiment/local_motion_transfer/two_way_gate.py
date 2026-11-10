"""Blind synthetic event gate for two previously frozen directional motion heads.

No training, threshold search, actor identity input or conflict arbitration.
The unchanged causal heads emit every event before physical actor-time credit.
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
    exit_head, motion_tape, temporal_net,
)


MODEL_DIR = Path(__file__).resolve().parent
MIN_PRESERVED_TP = 21  # 22 physical crossings across both arms of all 8 pairs
MAX_PRESERVED_FP = 0


def _load_models(device: torch.device):
    models = {}
    definitions = (("entry", "route-lift-v3.pt", "threshold"),
                   ("exit", "exit-head-v1.pt", "selected_threshold"))
    for direction, filename, threshold_field in definitions:
        path = MODEL_DIR / filename
        frozen = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if motion_tape.digest(path) != frozen["model_sha256"]:
            raise AssertionError(f"frozen {direction} weights changed")
        code_hash = motion_tape.digest(Path(temporal_net.__file__))
        architecture_sha = (frozen.get("code_sha256") if direction == "entry"
                            else frozen.get("motion_model_sha256"))
        if architecture_sha != code_hash:
            raise AssertionError("frozen temporal architecture changed")
        if direction == "exit" and (
            frozen["code_sha256"] != motion_tape.digest(Path(exit_head.__file__))
        ):
            raise AssertionError("exit settlement contract changed")
        model = temporal_net.CausalMotionNet().to(device)
        model.load_state_dict(torch.load(path, weights_only=True, map_location=device))
        model.eval()
        models[direction] = dict(model=model,
                                 threshold=float(frozen[threshold_field]),
                                 model_sha256=frozen["model_sha256"])
    return models


def settled_two_way_events(times: np.ndarray, entry: np.ndarray,
                           exit: np.ndarray, fps: float,
                           *, entry_threshold: float, exit_threshold: float):
    """No cross-direction guessing or shared identity; combine settled events."""
    events = temporal_net.emit(times, entry, entry_threshold, fps=fps)
    events += exit_head.exit_events(times, exit, exit_threshold, fps=fps)
    return sorted(events, key=lambda row: (row["timestamp_ms"], row["direction"]))


def _totals(rows: list[dict]) -> dict:
    return {field: sum(row["credit"][field] for row in rows)
            for field in ("tp", "fp", "fn")}


def score(plan_path: Path, source_path: Path,
          tape_path: Path, output_path: Path,
          *, frozen_models: dict | None = None) -> dict:
    if output_path.exists():
        raise FileExistsError("independent gate result is immutable")
    source_bytes = source_path.read_bytes()
    source = json.loads(source_bytes)
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    if (plan.get("kind") != "independent_two_way_physical_source_plan_v1" or
        source.get("source_render_plan_sha256") != sha256(plan_bytes).hexdigest()):
        raise ValueError("RGB source does not match the predeclared physical plan")
    tape = json.loads((tape_path / "manifest.json").read_text(encoding="utf-8"))
    if source.get("kind") != "synthetic_doorway_flow_source_freeze_v1" or (
        tape.get("kind") != "causal_camera_local_rgb_motion_tape_v1"
        or tape.get("split") != "holdout"
        or tape["source_sha256"] != sha256(source_bytes).hexdigest()
        or tape["feature_code_sha256"] != motion_tape.digest(Path(motion_tape.__file__))
    ):
        raise ValueError("model inputs must be bound to sealed held-out RGB sources")
    groups = {g["name"]: g for g in source["groups"]}
    if set(groups) != {row["name"] for row in plan["cases"]}:
        raise ValueError("source does not contain the frozen physical families")
    expected = {(name, arm) for name in groups for arm in ("positive", "control")}
    seen = set()
    for record in tape["records"]:
        key = (record["family"], record["arm"])
        if key in seen or key not in expected:
            raise ValueError("unexpected or duplicated source scene")
        seen.add(key)
    if seen != expected or len(groups) != len(plan["cases"]) or (
        any(g["split"] != "holdout" for g in groups.values())
    ):
        raise ValueError("all physically frozen evaluation pairs are required")

    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = _load_models(device) if frozen_models is None else frozen_models
    rows = []
    for record in tape["records"]:
        group = groups[record["family"]]
        arm = group["arms"][record["arm"]]
        file = tape_path / record["file"]
        if (motion_tape.digest(file) != record["sha256"] or
            arm["frames_sha256"] != record["rgb_sha256"]):
            raise AssertionError("source-bound motion features changed")
        with np.load(file, allow_pickle=False) as data:
            flow = data["flow"]
        if len(flow) != arm["source_frames"]:
            raise AssertionError("source clock differs from sealed render")
        truth = arm["truth_events"]
        windows, times, _ = temporal_net.make_windows(flow, arm["fps"], truth)
        x = torch.from_numpy(windows).to(device)
        scores = {}
        with torch.inference_mode():
            for direction, head in models.items():
                values = []
                for batch in x.split(64):
                    values.append(torch.sigmoid(head["model"](batch)).cpu().numpy())
                scores[direction] = np.concatenate(values)
        events = settled_two_way_events(
            times, scores["entry"], scores["exit"], arm["fps"],
            entry_threshold=models["entry"]["threshold"],
            exit_threshold=models["exit"]["threshold"],
        )
        credit = credit_events(events, truth)
        rows.append(dict(family=record["family"], arm=record["arm"],
                         physical_truth=truth, events=events, credit=credit,
                         times_ms=[round(float(t), 6) for t in times],
                         entry_scores=[round(float(s), 6) for s in scores["entry"]],
                         exit_scores=[round(float(s), 6) for s in scores["exit"]]))
        print(f"scored {record['family']}/{record['arm']}: "
              f"{credit['tp']} TP, {credit['fp']} FP, {credit['fn']} FN", flush=True)
    criterion = plan.get("predeclared_synthetic_gate",
                         dict(min_tp=MIN_PRESERVED_TP, max_fp=MAX_PRESERVED_FP))
    if set(criterion) != {"min_tp", "max_fp"}:
        raise ValueError("invalid frozen synthetic event preservation policy")
    totals = _totals(rows)
    report = dict(kind="frozen_two_way_rgb_motion_physical_event_gate_v1",
                  plan_sha256=sha256(plan_bytes).hexdigest(),
                  source_sha256=sha256(source_bytes).hexdigest(),
                  tape_manifest_sha256=motion_tape.digest(tape_path / "manifest.json"),
                  gate_code_sha256=motion_tape.digest(Path(__file__)),
                  model_sha256s={direction: head["model_sha256"]
                                 for direction, head in models.items()},
                  thresholds={direction: head["threshold"]
                              for direction, head in models.items()},
                  counts=totals,
                  positive_counts=_totals([r for r in rows if r["arm"] == "positive"]),
                  control_counts=_totals([r for r in rows if r["arm"] == "control"]),
                  predeclared_synthetic_gate=criterion,
                  gate_passed=totals["tp"] >= criterion["min_tp"]
                  and totals["fp"] <= criterion["max_fp"],
                  frozen_model_weights_and_thresholds_unchanged=True,
                  model_selection_allowed=False,
                  real_school_accuracy_claim_allowed=False,
                  production_action="none_keep_P065", rows=rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--tape", required=True, type=Path)
    parser.add_argument("--result", required=True, type=Path)
    args = parser.parse_args()
    result = score(args.plan, args.source, args.tape, args.result)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, sort_keys=True))


if __name__ == "__main__":
    main()
