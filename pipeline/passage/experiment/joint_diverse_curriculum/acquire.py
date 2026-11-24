"""Acquire frozen scenes, with source and perception checkpoints per scene."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from pipeline.passage.benchmark.mask_observations import observe, source_rows
from pipeline.passage.training.actor_masks import validate_visible_actor_masks
from pipeline.passage.training.classroom_scene import reference_classroom
from pipeline.passage.training.matched_curriculum_preflight import physical_events
from pipeline.passage.training.rendered_observation import discover_blender, _run_blender
from pipeline.passage.training.source_binding import sha256_file

P = Path("pipeline/passage")
OUT = P / "experiment/joint_diverse_curriculum/output"
RECEIPT = P / "benchmark/receipts/joint-diverse-curriculum-v1-plan-20261125.json"
FREEZE = P / "benchmark/receipts/joint-diverse-acquisition-v1-freeze-20261125.json"
MODEL = P / "experiment/synthetic_instance_finetune/output/train-v1/best.pt"
QUALIFICATION_GROUP = "train-29"


def read_bound(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"binding differs: {path}")
    return json.loads(raw)


def publish(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def verify_plan():
    freeze = json.loads(FREEZE.read_bytes())
    receipt = read_bound(RECEIPT, freeze["bindings"]["plan_receipt_sha256"])
    bindings = receipt["bindings"]
    for path, digest in {**bindings["dependencies"], **bindings["assets"],
                         str(MODEL): bindings["segmenter_sha256"],
                         str(OUT.parent / "plan.py"): bindings["helper_sha256"]}.items():
        if sha256_file(Path(path)) != digest:
            raise ValueError(f"frozen input differs: {path}")
    plan = read_bound(Path(receipt["plan_path"]), receipt["plan_sha256"])
    for row in plan["rows"]:
        read_bound(Path(row["spec_path"]), row["spec_sha256"])
    return receipt, plan


def validate_physical(row, spec, manifest):
    """Check actual rendered root XY and presence at every frozen clock tick."""
    if (manifest["spec_sha256"] != row["spec_sha256"] or
            manifest["fps"] != spec["fps"] or
            manifest["duration_seconds"] != spec["duration_seconds"]):
        raise ValueError("render manifest binding/clock differs")
    frames = round(spec["fps"] * spec["duration_seconds"]) + 1
    ids = [a["actor_id"] for a in spec["actors"]]
    if (manifest["source_frames"] != frames or len(manifest["samples"]) != frames or
            [a["actor_id"] for a in manifest["actors"]] != ids):
        raise ValueError("render actor or frame coverage differs")
    max_error = 0.
    actual = [{"actor_id": name, "trajectory": {"samples": []}} for name in ids]
    for i, sample in enumerate(manifest["samples"]):
        if (sample["source_frame"] != i or
                abs(sample["timestamp_ms"] - i * 1000 / spec["fps"]) > .001 or
                [a["actor_id"] for a in sample["actors"]] != ids):
            raise ValueError("render sample clock or actor order differs")
        for j, actor in enumerate(sample["actors"]):
            target = spec["actors"][j]["trajectory"]["samples"][i]
            error = math.dist(actor["root_m"][:2], target["position_m"][:2])
            if not math.isfinite(error) or error > .0001 or actor["actor_present"] != target["actor_present"]:
                raise ValueError(f"render root/presence differs at frame {i}: {ids[j]}")
            max_error = max(max_error, error)
            actual[j]["trajectory"]["samples"].append(dict(
                source_frame=i, timestamp_ms=sample["timestamp_ms"],
                actor_present=actor["actor_present"], position_m=actor["root_m"]))
    scene, _ = reference_classroom()
    events = physical_events({**spec, "actors": actual}, (scene.doorway_min_x, scene.doorway_max_x))
    expected = row["events"]
    # Match by actor and direction; a floating-point root rounding can swap
    # the order of two co-timed events.
    key = lambda e: (e["actor_id"], e["direction"], e["timestamp_ms"])
    if len(events) != len(expected) or any(
        key(a)[:2] != key(b)[:2] or abs(a["timestamp_ms"] - b["timestamp_ms"]) > 1.
        for a, b in zip(sorted(events, key=key), sorted(expected, key=key))
    ):
        raise ValueError("rendered root crossings differ from frozen truth")
    for image in manifest["images"]:
        if abs(image["timestamp_ms"] - image["source_frame"] * 1000 / spec["fps"]) > .001:
            raise ValueError("render image clock differs")
    return dict(max_root_xy_error_m=max_error, rendered_events=events)


def source_digest(folder, manifest):
    # Same byte ordering as the source-verifying observation adapter.
    digest = hashlib.sha256((folder / "render-manifest.json").read_bytes())
    for role in ("inside", "outside"):
        frames = sorted((r for r in manifest["images"] if r["role"] == role),
                        key=lambda r: r["source_frame"])
        for row in frames + [r for r in manifest["actor_masks"] if r["role"] == role]:
            digest.update((folder / row["path"]).read_bytes())
    return digest.hexdigest()


def acquire(row, model_hash, blender):
    spec_path = Path(row["spec_path"])
    spec = read_bound(spec_path, row["spec_sha256"])
    folder = Path(spec["output_dir"])
    source_path = spec_path.parent / "source.json"
    done_path = spec_path.parent / "observation.json"
    manifest_path = folder / "render-manifest.json"
    if source_path.exists():
        source = json.loads(source_path.read_bytes())
        if source["spec_sha256"] != row["spec_sha256"]:
            raise ValueError("checkpoint spec differs")
        source_rows(folder, source["source_sha256"])
    else:
        if not manifest_path.exists():
            _run_blender(blender, spec_path)
        manifest = json.loads(manifest_path.read_bytes())
        truth = validate_physical(row, spec, manifest)
        masks = validate_visible_actor_masks(folder, manifest)
        boxes = masks.pop("visible_boxes")
        visible_ids = {manifest["actors"][b["actor_index"]]["actor_id"] for b in boxes}
        if any(e["actor_id"] not in visible_ids for e in row["events"]):
            raise ValueError("crossing actor never visible in either camera")
        source = dict(spec_sha256=row["spec_sha256"], source_sha256=source_digest(folder, manifest),
                      physical=truth, masks=masks, render_seconds=manifest["total_seconds"])
        publish(source_path, source)
    if done_path.exists():
        done = json.loads(done_path.read_bytes())
        if (done["source"] != source or done["model_sha256"] != model_hash or
                sha256_file(Path(done["observation_path"])) != done["observation_sha256"]):
            raise ValueError("completed scene binding differs")
        return done
    data, _, path = observe(folder, MODEL, source["source_sha256"], model_hash)
    done = dict(group=row["group"], split=row["split"], arm=row["arm"], source=source,
                model_sha256=model_hash, observation_path=str(path), observation_sha256=sha256_file(path),
                frames=len(data["rows"]), mask_rows=len(data["masks"]))
    publish(done_path, done)
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qualify", action="store_true")
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    if args.result.exists():
        raise FileExistsError(args.result)
    receipt, plan = verify_plan()
    blender = discover_blender()
    rows = plan["rows"]
    if args.qualify:
        rows = [r for r in rows if r["group"] == QUALIFICATION_GROUP]
    else:
        qualification = json.loads((OUT / "qualification.json").read_bytes())
        if (qualification["decision"] != "qualification_pass" or
                qualification["plan_sha256"] != receipt["plan_sha256"] or
                qualification["bindings"]["helper_sha256"] != sha256_file(Path(__file__)) or
                {(r["group"], r["arm"]) for r in qualification["rows"]} !=
                {(QUALIFICATION_GROUP, a) for a in ("positive", "retreat", "counterflow")}):
            raise ValueError("qualification binding differs")
    completed = []
    for row in rows:
        print(f"acquire {row['group']}/{row['arm']}", flush=True)
        done = acquire(row, receipt["bindings"]["segmenter_sha256"], blender)
        completed.append(done)
        print(f"verified {done['frames']} frames, {done['mask_rows']} predicted masks", flush=True)
    publish(args.result, dict(plan_sha256=receipt["plan_sha256"], rows=completed,
                              bindings=dict(helper_sha256=sha256_file(Path(__file__))),
                              decision="qualification_pass" if args.qualify else "source_acquired"))


if __name__ == "__main__":
    main()
