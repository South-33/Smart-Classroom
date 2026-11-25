"""Rigid generic sole feasibility from a measured stance, no motion correction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from pipeline.passage.experiment.contact_stepping.authored_sole_audit import longest_run
from pipeline.passage.experiment.contact_stepping.native_walk_clusters import metrics, rigid_fit, transform
from pipeline.passage.experiment.contact_stepping.notre_dame_source import markers, read
from pipeline.passage.training.source_binding import sha256_file


def plane(points):
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    origin = points.mean(axis=0)
    _, singular, vt = np.linalg.svd(points-origin, full_matrices=False)
    if singular[1] < .005:
        raise ValueError("degenerate floor")
    normal = vt[-1]
    if normal[2] < 0:
        normal = -normal
    if normal[2] < .99:
        raise ValueError("unexpected floor orientation")
    return origin, normal


def heights(points, floor):
    origin, normal = floor
    return (points-origin) @ normal


def project(points, floor):
    return points-heights(points, floor)[..., None]*floor[1]


def calibrate(data, side, floor):
    # Published marker set attaches these four landmarks to the calcaneus
    # body. Keep the distal toe out of the pose fit as a transfer witness.
    cluster = markers(data, [side+s for s in ("FCC", "FM1", "FM5")])[0]
    toe = markers(data, [side+"DP1"])[0]
    vertices = project(np.concatenate([cluster, toe]), floor)
    if (np.linalg.norm(vertices[0]-vertices[3]) < .12
            or np.linalg.norm(vertices[1]-vertices[2]) < .04):
        raise ValueError("degenerate proxy footprint")
    return cluster, toe, vertices


def measure(data, side, calibration, floor, plates, allowed, sign):
    cluster, toe, vertices = calibration
    actual = markers(data, [side+s for s in ("FCC", "FM1", "FM5")])
    pose = rigid_fit(cluster, actual)
    toe_error = np.linalg.norm(transform(toe, pose)-markers(data, [side+"DP1"]), axis=-1)
    cluster_error = np.linalg.norm(transform(cluster, pose)-actual, axis=-1)
    sole = transform(vertices, pose)
    z = heights(sole, floor)
    load = sign*data["force"][:, np.asarray(allowed)-1, :] >= 20
    active = load.any(axis=(1, 2))
    if not active.any():
        raise ValueError("missing measured support")
    if (load.any(axis=2).sum(axis=1) > 1).any():
        raise ValueError("multiple same-foot plates at marker cadence")
    # Contact against the actual loaded plate's plane, at each original
    # marker tick with at least one loaded analog sample.
    minimum = np.full(len(sole), np.nan)
    near = np.zeros(z.shape, dtype=bool)
    for index, plate in enumerate(allowed):
        mask = load[:, index].any(axis=1)
        h = heights(sole[mask], plates[plate-1])
        minimum[mask] = h.min(axis=1)
        near[mask] = (h >= -.010) & (h <= .020)
    valid = active & (minimum >= -.010) & (minimum <= .020)
    gap = active & ~valid
    # Floor-parallel displacement of the same proxy vertex, never the
    # independently selected lowest point in successive frames.
    delta = np.diff(sole, axis=0)
    tangent = delta-(delta @ floor[1])[..., None]*floor[1]
    speed = np.linalg.norm(tangent, axis=-1)*200
    shared = near[:-1] & near[1:]
    sliding = shared.any(axis=1) & np.all(~shared | (speed >= .20), axis=1)
    missing_shared = active[:-1] & active[1:] & ~shared.any(axis=1)
    penetration = z.min(axis=1) < -.010
    cluster_stats = metrics(cluster_error, .010, .015)
    toe_stats = metrics(toe_error, .020, .030)
    contact_fraction = float(valid.sum()/active.sum())
    # A ground-plane penetration longer than 100 ms is not acceptable;
    # isolated offsets also cannot exceed 20 mm.
    passed = (cluster_stats["passed"] and toe_stats["passed"]
              and contact_fraction >= .95 and longest_run(gap) < 20
              and float(z.min()) >= -.020 and longest_run(penetration) < 20
              and longest_run(sliding) < 20 and longest_run(missing_shared) < 20)
    return dict(frames=len(sole), loaded_ticks=int(active.sum()),
                loaded_analog_samples=int(load.sum()),
                cluster=cluster_stats, held_out_toe=toe_stats,
                contact_fraction=contact_fraction,
                loaded_min_height_m=float(minimum[active].min()),
                loaded_max_height_m=float(minimum[active].max()),
                ground_min_height_m=float(z.min()),
                longest_bad_contact_ticks=longest_run(gap),
                longest_penetration_ticks=longest_run(penetration),
                longest_sliding_intervals=longest_run(sliding),
                longest_missing_shared_intervals=longest_run(missing_shared),
                passed=bool(passed))


def run(freeze):
    f = json.loads(freeze.read_bytes())
    if sha256_file(Path(__file__)) != f["bindings"]["helper_sha256"]:
        raise ValueError("helper digest differs")
    for path, digest in f["bindings"]["files"].items():
        if sha256_file(Path(path)) != digest:
            raise ValueError("bound input differs: "+path)
    folder, reader = Path(f["source_folder"]), Path(f["reader_path"])
    mapping = {m.attrib["name"]: m.findtext("socket_parent_frame") for m in
               ET.parse(folder/"marker_set.xml").iter("Marker")}
    for side in ("R", "L"):
        for name in ("FCC", "FM1", "FM5", "DP1"):
            if mapping[side+name] != "/bodyset/calcn_"+side.lower():
                raise ValueError("published foot marker assignment differs")
    stance = read(folder/"eyes_closed_1.c3d", reader)
    stride = read(folder/"stride_1.c3d", reader)
    if not np.array_equal(stance["corners"], stride["corners"]):
        raise ValueError("plate geometry differs")
    corners = stance["corners"]
    floor = plane(corners)
    residual = float(np.abs(heights(corners, floor)).max())
    if residual > .015:
        raise ValueError("no common floor plane")
    plates = [plane(p) for p in corners]
    rows = {}
    for i, side in enumerate(("R", "L")):
        # First stance tick, corresponding loaded plate. No fitting to stride.
        if not (-stance["force"][0, i] >= 20).all():
            raise ValueError("calibration stance not loaded")
        calibration = calibrate(stance, side, plates[i])
        rows[side] = dict(
            reference_marker_heights_m=heights(np.concatenate(calibration[:2]), plates[i]).tolist(),
            stance=measure(stance, side, calibration, floor, plates, [i+1], -1),
            stride=measure(stride, side, calibration, floor, plates,
                           [1, 3, 4] if side == "R" else [2, 6, 5], -1))
    result = dict(freeze_sha256=sha256_file(freeze), bindings=f["bindings"],
                  floor_max_residual_m=residual, feet=rows,
                  decision="rigid_sole_proxy_pass_only" if all(
                      r[k]["passed"] for r in rows.values() for k in ("stance", "stride"))
                  else "reject_rigid_sole_proxy")
    with Path(f["result_path"]).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k: v for k, v in result.items() if k != "bindings"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    run(parser.parse_args().freeze)
