"""Matched crossing versus continuously present same-side emergence.

An exact image alias is a counterexample, not a frequency estimate.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import LineString

from pipeline.passage.benchmark.mask_observations import source_rows
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import validate_physical, source_digest
from pipeline.passage.experiment.transfer_feasibility.local_pair_evidence import bound_bytes
from pipeline.passage.training.actor_masks import validate_visible_actor_masks
from pipeline.passage.training.classroom_scene import reference_classroom
from pipeline.passage.training.crowd_motion import walkable_floor
from pipeline.passage.training.matched_curriculum_preflight import physical_events
from pipeline.passage.training.rendered_observation import _run_blender, discover_blender
from pipeline.passage.training.source_binding import sha256_file


def same_side(spec, actor_id, join):
    """Hold an existing positive-side pose, then retain the exact suffix.

    The original phase-distance origin is retained to match material pose
    exactly. This is a static-pose control, not measured natural standing.
    """
    result = copy.deepcopy(spec)
    actor, = [a for a in result["actors"] if a["actor_id"] == actor_id]
    samples = actor["trajectory"]["samples"]
    anchor = samples[join]
    if not all(s["actor_present"] for s in samples):
        raise ValueError("actor must remain present")
    if anchor["position_m"][1] <= .2 or any(s["position_m"][1] <= 0 for s in samples[join:]):
        raise ValueError("join must be on inside")
    for s in samples[:join]:
        for key in ("position_m", "heading_xy", "path_distance_m"):
            s[key] = copy.deepcopy(anchor[key])
    actor["start_y_m"] = anchor["position_m"][1]
    return result


def clearance(spec):
    floor = walkable_floor(reference_classroom()[0])
    paths = [np.asarray([s["position_m"][:2] for s in a["trajectory"]["samples"]])
             for a in spec["actors"]]
    walls = []
    pairs = []
    for i, path in enumerate(paths):
        line = LineString(path)
        walls.append(line.distance(floor.boundary) if floor.covers(line) else 0.)
        for other in paths[:i]:
            r = path-other
            d = np.diff(r,axis=0)
            u = np.clip(-(r[:-1]*d).sum(1)/np.maximum((d*d).sum(1),1e-15),0,1)
            pairs.append(float(np.linalg.norm(r[:-1]+u[:,None]*d,axis=1).min()))
    return dict(wall_m=min(walls),pair_m=min(pairs) if pairs else None)


def pixel_difference(a,b):
    if a is None or b is None or a.shape!=b.shape:
        raise ValueError("missing or incompatible pixels")
    delta=np.abs(a.astype(np.int16)-b.astype(np.int16))
    pixels=np.any(delta!=0,axis=-1) if delta.ndim==3 else delta!=0
    return dict(changed_pixels=int(pixels.sum()),pixels=int(pixels.size),
                max_delta=int(delta.max()),sum_abs=int(delta.sum()))


def compare(base_folder, base, other_folder, other):
    old={(r["role"],r["source_frame"]):r["path"] for r in base["images"]}
    new={(r["role"],r["source_frame"]):r["path"] for r in other["images"]}
    if old.keys()!=new.keys() or len(old)!=2*base["source_frames"]:
        raise ValueError("RGB clock differs")
    rows=[]
    for role,tick in sorted(old):
        a=cv2.imread(str(base_folder/old[role,tick]),cv2.IMREAD_COLOR)
        b=cv2.imread(str(other_folder/new[role,tick]),cv2.IMREAD_COLOR)
        rows.append(dict(role=role,tick=tick,**pixel_difference(a,b)))
    return rows


def run(freeze):
    f=json.loads(freeze.read_bytes())
    if sha256_file(Path(__file__))!=f["bindings"]["helper_sha256"]:
        raise ValueError("helper binding differs")
    for path,digest in f["bindings"]["files"].items():
        if sha256_file(Path(path))!=digest:
            raise ValueError("input differs: "+path)
    base=json.loads(bound_bytes(Path(f["base_spec"]),f["bindings"]["files"][f["base_spec"]]))
    base_folder=Path(base["output_dir"])
    source_rows(base_folder,f["base_source_sha256"])
    scene,_=reference_classroom()
    door=(scene.doorway_min_x,scene.doorway_max_x)
    events=physical_events(base,door)
    if events!=f["base_events"]:
        raise ValueError("original crossing truth differs")
    spec=same_side(base,"first",f["join_tick"])
    spec["output_dir"]=str(Path(f["output"]).resolve()/"render")
    truth=physical_events(spec,door)
    if truth!=[e for e in events if e["actor_id"]!="first"]:
        raise ValueError("counterfactual truth differs")
    checks=clearance(spec)
    result=dict(freeze_sha256=sha256_file(freeze),bindings=f["bindings"],base_events=events,
                counterfactual_events=truth,clearance=checks,decision="reject_counterfactual_clearance")
    if checks["wall_m"]>=.20 and (checks["pair_m"] is None or checks["pair_m"]>=.40):
        # Replay both arms with the same current renderer. The historical
        # source used a different animation evaluator.
        control_dir=Path(f["output"])/"control"
        control_dir.mkdir(exist_ok=False)
        base["output_dir"]=str(control_dir.resolve()/"render")
        control_path=control_dir/"spec.json"
        with control_path.open("x",encoding="utf-8",newline="\n") as stream:
            stream.write(json.dumps(base,indent=2,allow_nan=False)+"\n")
        _run_blender(discover_blender(),control_path)
        base_folder=Path(base["output_dir"])
        manifest=json.loads((base_folder/"render-manifest.json").read_bytes())
        control_physical=validate_physical(dict(spec_sha256=sha256_file(control_path),events=events),base,manifest)
        control_masks=validate_visible_actor_masks(base_folder,manifest)
        control_masks.pop("visible_boxes")
        spec_path=Path(f["output"])/"spec.json"
        with spec_path.open("x",encoding="utf-8",newline="\n") as stream:
            stream.write(json.dumps(spec,indent=2,allow_nan=False)+"\n")
        _run_blender(discover_blender(),spec_path)
        folder=Path(spec["output_dir"])
        new=json.loads((folder/"render-manifest.json").read_bytes())
        physical=validate_physical(dict(spec_sha256=sha256_file(spec_path),events=truth),spec,new)
        masks=validate_visible_actor_masks(folder,new)
        masks.pop("visible_boxes")
        old_actor={r["source_frame"]:[a for a in r["actors"] if a["actor_id"]=="first"][0]
                   for r in manifest["samples"]}
        new_actor={r["source_frame"]:[a for a in r["actors"] if a["actor_id"]=="first"][0]
                   for r in new["samples"]}
        if any(old_actor[i]!=new_actor[i] for i in range(f["join_tick"],manifest["source_frames"])):
            raise ValueError("matched suffix render state differs")
        visible={}
        for name,root,m in (("base",base_folder,manifest),("same_side",folder,new)):
            visible[name]=[[r["role"],r["source_frame"]] for r in m["actor_masks"]
                           if r["actor_id"]=="first" and cv2.imread(str(root/r["path"]),cv2.IMREAD_GRAYSCALE).any()]
        rows=compare(base_folder,manifest,folder,new)
        alias=all(not r["changed_pixels"] for r in rows)
        result.update(control_spec_sha256=sha256_file(control_path),
                      control_source_sha256=source_digest(base_folder,manifest),
                      control_physical=control_physical,control_masks=control_masks,
                      historical_invisibility_reproduced=visible["base"]==[["inside",i] for i in range(49,89)],
                      counterfactual_spec_sha256=sha256_file(spec_path),
                      counterfactual_source_sha256=source_digest(folder,new),physical=physical,masks=masks,
                      visibility=visible,pixel_differences=rows,
                      exact_frames=sum(not r["changed_pixels"] for r in rows),
                      changed_prefix=sum(bool(r["changed_pixels"]) and r["tick"]<f["join_tick"] for r in rows),
                      changed_suffix=sum(bool(r["changed_pixels"]) and r["tick"]>=f["join_tick"] for r in rows),
                      decision="exact_rgb_alias" if alias else "distinct_rgb_evidence")
    with Path(f["result_path"]).open("x",encoding="utf-8",newline="\n") as stream:
        stream.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("bindings","pixel_differences","visibility")},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",type=Path,required=True)
    run(parser.parse_args().freeze)
