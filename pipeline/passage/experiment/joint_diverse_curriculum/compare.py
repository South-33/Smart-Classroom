"""Compare three training sources using the exact historical compact field."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from pipeline.passage.benchmark.dense_endpoint_inputs import frame_inputs, pad_camera
from pipeline.passage.benchmark.freeze_guard import verify_helper_preflight
from pipeline.passage.benchmark.mask_observations import read_cache, source_rows
from pipeline.passage.experiment.joint_diverse_curriculum import compact_control as control
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import (
    FREEZE as ACQUISITION_FREEZE, OUT, P, publish, read_bound, verify_plan,
)
from pipeline.passage.training.source_binding import sha256_file

FREEZE = P / "benchmark/receipts/joint-diverse-comparison-v1-freeze-20261125.json"
ACQUISITION = OUT / "acquisition.json"
RESULT = OUT / "comparison.json"


def fresh_record(row, acquired, bindings):
    spec = read_bound(Path(row["spec_path"]), row["spec_sha256"])
    source = acquired["source"]
    if (source["spec_sha256"] != row["spec_sha256"] or
            acquired["model_sha256"] != bindings["segmenter_sha256"] or
            acquired["split"] != row["split"]):
        raise ValueError("acquisition membership or model differs")
    rows, _ = source_rows(Path(spec["output_dir"]), source["source_sha256"])
    path = Path(acquired["observation_path"])
    if sha256_file(path) != acquired["observation_sha256"]:
        raise ValueError("acquired observation bytes differ")
    with np.load(path, allow_pickle=False) as f:
        binding = json.loads(str(f["binding"].item()))
    if (binding["source_sha256"] != source["source_sha256"] or
            binding["model_sha256"] != acquired["model_sha256"] or
            binding["producer_sha256"] != bindings["dependencies"][
                "pipeline/passage/benchmark/mask_observations.py"]):
        raise ValueError("observation cache provenance differs")
    data = read_cache(path, binding, rows)
    if len(rows) != acquired["frames"] or len(data["masks"]) != acquired["mask_rows"]:
        raise ValueError("observation coverage differs")
    inputs = frame_inputs(data)
    cameras = [pad_camera(inputs, role) for role in ("inside", "outside")]
    times = cameras[0][2]
    if not torch.equal(times, cameras[1][2]) or times.tolist() != [125. * i for i in range(89)]:
        raise ValueError("paired native frame clock differs")
    width = max(c[0].shape[1] for c in cameras)
    x = torch.stack([F.pad(c[0], (0, 0, 0, width-c[0].shape[1])) for c in cameras], dim=1)
    valid = torch.stack([F.pad(c[1], (0, width-c[1].shape[1])) for c in cameras], dim=1)
    target = torch.zeros((len(times), 2), dtype=torch.long)
    events = []
    for event in row["events"]:
        k = ("entry", "exit").index(event["direction"])
        # The original target contract uses nearest native tick, ties earlier.
        distance = (times - event["timestamp_ms"]).abs()
        i = int(distance.argmin())
        if float(distance[i]) > 62.5:
            raise ValueError("event outside native clock")
        target[i, k] += 1
        events.append(dict(direction=event["direction"], truth_ms=event["timestamp_ms"]))
    if int(target.sum()) != len(events) or int(valid.sum()) != len(data["masks"]):
        raise ValueError("target or observation mass differs")
    return dict(scene=f"{row['group']}/{row['arm']}", family=row["group"],
                split=row["split"], arm=row["arm"], events=events, time=times,
                truth=dict(zip(("entry", "exit"), target.sum(0).tolist())),
                x=x, valid=valid, y=target,
                # The exact compact forward never reads grid. Preserve the
                # original fit interface without computing unused spatial features.
                grid=torch.zeros((89, 2, 384)))


def index_acquisition(plan, receipt, acquisition):
    """Check the completed manifest against the frozen scene checkpoints."""
    if acquisition["decision"] != "source_acquired" or acquisition["plan_sha256"] != receipt["plan_sha256"]:
        raise ValueError("source acquisition decision or plan differs")
    by_scene = {(r["group"], r["arm"]): r for r in acquisition["rows"]}
    expected = {(r["group"], r["arm"]) for r in plan["rows"]}
    if len(acquisition["rows"]) != len(plan["rows"]) or set(by_scene) != expected:
        raise ValueError("incomplete or duplicate acquisition")
    for row in plan["rows"]:
        acquired = by_scene[(row["group"], row["arm"])]
        checkpoint = Path(row["spec_path"]).parent / "observation.json"
        if (acquired != json.loads(checkpoint.read_bytes()) or
                acquired["split"] != row["split"] or
                acquired["source"]["spec_sha256"] != row["spec_sha256"] or
                acquired["model_sha256"] != receipt["bindings"]["segmenter_sha256"]):
            raise ValueError(f"acquisition checkpoint differs: {checkpoint}")
    return by_scene


def bound_sources(freeze):
    bindings = freeze["bindings"]
    for path, key in ((Path(control.__file__), "control_sha256"),
                      (control.FREEZE, "historical_freeze_sha256"),
                      (ACQUISITION_FREEZE, "acquisition_freeze_sha256")):
        if sha256_file(path) != bindings[key]:
            raise ValueError(f"comparison binding differs: {path}")
    receipt, plan = verify_plan()
    if bindings["control_sha256"] != receipt["bindings"]["compact_control_sha256"]:
        raise ValueError("control differs from source plan")
    previous = read_bound(control.FREEZE, bindings["historical_freeze_sha256"])["bindings"]
    if (sha256_file(P / "benchmark/endpoint_fragment_inputs.py") != previous["historical_loader_sha256"] or
            sha256_file(P / "benchmark/dense_endpoint_inputs.py") != previous["input_helper_sha256"]):
        raise ValueError("historical input loader differs")
    acquisition = read_bound(ACQUISITION, bindings["acquisition_sha256"])
    acquisition_freeze = read_bound(ACQUISITION_FREEZE, bindings["acquisition_freeze_sha256"])
    if (acquisition["bindings"]["helper_sha256"] != acquisition_freeze["bindings"]["helper_sha256"] or
            sha256_file(OUT.parent / "acquire.py") != acquisition_freeze["bindings"]["helper_sha256"]):
        raise ValueError("source acquisition binding differs")
    if len(plan["rows"]) != 144:
        raise ValueError("incomplete acquisition")
    return receipt, plan, index_acquisition(plan, receipt, acquisition)


def prepare():
    """Report readiness or publish the comparison freeze; never fit a model."""
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    if not ACQUISITION.exists():
        receipt, plan = verify_plan()
        counts = {"source": 0, "observation": 0}
        for row in plan["rows"]:
            directory = Path(row["spec_path"]).parent
            counts["source"] += (directory / "source.json").is_file()
            counts["observation"] += (directory / "observation.json").is_file()
        return dict(decision="waiting_for_acquisition", total=len(plan["rows"]),
                    checkpoint_counts=counts, plan_sha256=receipt["plan_sha256"])
    helper = Path(__file__)
    guard = verify_helper_preflight(helper, require_committed=True)
    if not guard["valid"]:
        raise ValueError(f"comparison helper preflight failed: {guard}")
    bindings = dict(helper_sha256=sha256_file(helper),
                    control_sha256=sha256_file(Path(control.__file__)),
                    historical_freeze_sha256=sha256_file(control.FREEZE),
                    acquisition_freeze_sha256=sha256_file(ACQUISITION_FREEZE),
                    acquisition_sha256=sha256_file(ACQUISITION))
    freeze = dict(kind="passage_joint_diverse_comparison_v1_freeze", date="2026-11-25",
                  bindings=bindings, helper_path=(OUT.parent / "compare.py").as_posix(),
                  result_path=RESULT.as_posix())
    receipt, _, by_scene = bound_sources(freeze)
    freeze["comparison"] = receipt["comparison"]
    freeze["scope"] = "Exact recovered compact control; three frozen training sources, same 40 validation scenes."
    # Refuse to overwrite a receipt if another preparation won the race.
    with FREEZE.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(freeze, indent=2) + "\n")
    return dict(decision="comparison_frozen", scenes=len(by_scene),
                freeze_path=FREEZE.as_posix(), freeze_sha256=sha256_file(FREEZE))


def load(freeze):
    receipt, plan, by_scene = bound_sources(freeze)
    historical = control.load()
    fresh = [fresh_record(row, by_scene[(row["group"], row["arm"])], receipt["bindings"])
             for row in plan["rows"]]
    train = [r for r in fresh if r["split"] == "train"]
    matched = [r for r in train if r["arm"] != "negative"]
    test = [r for r in fresh if r["split"] == "validation"]
    if (len(historical), len(matched), len(train), len(test)) != (96, 96, 104, 40):
        raise ValueError("frozen split sizes differ")
    if [sum(int(r["y"].sum()) for r in part) for part in (historical, train, test)] != [160, 160, 60]:
        raise ValueError("frozen target totals differ")
    records = historical + fresh
    if len({r["scene"] for r in records}) != len(records):
        raise ValueError("duplicate scene name")
    width = max(r["x"].shape[2] for r in records)
    for r in records:
        missing = width - r["x"].shape[2]
        r["x"] = F.pad(r["x"], (0, 0, 0, missing))
        r["valid"] = F.pad(r["valid"], (0, missing))
    return {"historical_96": historical, "matched_96": matched,
            "expanded_200": historical + train}, test, receipt["comparison"]["gate"]


def evaluate(rows, test, gate):
    summary = control.summarize(rows)
    events = summary["event_counts"]
    negatives = {r["scene"] for r in test if r["arm"] == "negative"}
    simultaneous = {r["scene"] for r in test if r["arm"] == "positive" and r["y"].max() == 2}
    if len(negatives) != 4 or len(simultaneous) != 1:
        raise ValueError("validation stress membership differs")
    negative_fp = sum(sum(r["counts"].values()) for r in rows if r["scene"] in negatives)
    simultaneous_tp = sum(control.match(r["target"][k], r["ends"][k], -500, 500)
                          for r in rows if r["scene"] in simultaneous for k in (0, 1))
    checks = dict(tp=events["tp"] >= gate["event_tp_min"],
                  fp=events["fp"] <= gate["event_fp_max"],
                  fn=events["fn"] <= gate["event_fn_max"],
                  exact=summary["exact"] >= gate["exact_scene_min"],
                  standalone_negative=negative_fp <= gate["standalone_negative_fp_max"],
                  simultaneous=simultaneous_tp == 2)
    return dict(**summary, standalone_negative_fp=negative_fp, simultaneous_tp=simultaneous_tp,
                checks=checks, passed=all(checks.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="report acquisition progress or freeze the comparison without fitting")
    if parser.parse_args().prepare:
        print(json.dumps(prepare(), sort_keys=True), flush=True)
        return
    if RESULT.exists():
        raise FileExistsError(RESULT)
    freeze = json.loads(FREEZE.read_bytes())
    if sha256_file(Path(__file__)) != freeze["bindings"]["helper_sha256"]:
        raise ValueError("comparison helper differs")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    arms, test, gate = load(freeze)
    binding = dict(freeze_sha256=sha256_file(FREEZE), torch=str(torch.__version__), device=str(device))
    results = {}
    for name, train in arms.items():
        directory = OUT / "comparison" / name
        directory.mkdir(parents=True, exist_ok=True)
        checkpoint = directory / "result.json"
        if checkpoint.exists():
            arm = json.loads(checkpoint.read_bytes())
            if arm["binding"] != binding or arm["name"] != name or any(
                sha256_file(Path(w["path"])) != w["sha256"] for w in arm["weights"]
            ):
                raise ValueError("comparison checkpoint binding differs")
        else:
            rates, weights = control.fit(train, test, False, directory, device)
            rows = control.score(test, rates)
            arm = dict(binding=binding, name=name, weights=weights, rows=rows)
            publish(checkpoint, arm)
        if [r["scene"] for r in arm["rows"]] != [r["scene"] for r in test]:
            raise ValueError("validation scene order differs")
        results[name] = dict(summary=evaluate(arm["rows"], test, gate),
                             checkpoint=str(checkpoint), checkpoint_sha256=sha256_file(checkpoint))
        print(name, results[name]["summary"], flush=True)
    passed = [name for name, r in results.items() if r["summary"]["passed"]]
    publish(RESULT, dict(bindings=freeze["bindings"], results=results, passed=passed,
                         decision="gate_pass_requires_independent_settled_comparison" if passed else
                         "gate_failed_change_evidence"))


if __name__ == "__main__":
    main()
