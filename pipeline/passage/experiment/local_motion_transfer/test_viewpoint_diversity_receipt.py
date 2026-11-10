"""Verify the sealed physical source without retaining its retired renderer."""

from hashlib import sha256
import json
from pathlib import Path


RECEIPTS = Path(__file__).resolve().parents[2] / "benchmark/receipts"


def test_viewpoint_diversity_plan_and_rendered_truth_remain_bound():
    plan_file = RECEIPTS / "viewpoint-diversity-source-plan-20261110.json"
    source_file = RECEIPTS / "viewpoint-diversity-source-freeze-20261110.json"
    plan = json.loads(plan_file.read_bytes())
    source = json.loads(source_file.read_bytes())

    assert source["source_render_plan_sha256"] == sha256(
        plan_file.read_bytes()).hexdigest()
    assert source["kind"] == "synthetic_doorway_flow_source_freeze_v1"
    assert len(plan["cases"]) == len(source["groups"]) == 12

    families = {group["name"]: group for group in source["groups"]}
    assert len(families) == 12
    counts = {"train": 0, "holdout": 0}
    truths = {"train": 0, "holdout": 0}
    for case in plan["cases"]:
        group = families[case["name"]]
        split = "train" if case["split"] == "train" else "holdout"
        assert group["split"] == split
        assert set(group["arms"]) == {"positive", "control"}
        counts[split] += 1
        for arm, expected in (("positive", case["positive_directions"]),
                              ("control", case["control_directions"])):
            bound = group["arms"][arm]
            assert bound["scene"] == f"{case['name']}/{arm}"
            assert sorted(event["direction"] for event in bound["truth_events"]) == sorted(expected)
            assert {event["actor_id"] for event in bound["truth_events"]} <= {"first", "second"}
            assert bound["source_frames"] > 32 and bound["fps"] == 15.0
            for key in ("manifest_sha256", "frames_sha256", "masks_sha256"):
                assert len(bytes.fromhex(bound[key])) == 32
            truths[split] += len(bound["truth_events"])

    assert counts == {"train": 8, "holdout": 4}
    assert truths == {"train": 20, "holdout": 10}
