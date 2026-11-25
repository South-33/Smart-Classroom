"""Optimistic convex rigid-foot support bound, not a calibrated shoe mesh."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from shapely import distance, points
from shapely.geometry import MultiPoint, Polygon

from pipeline.passage.experiment.contact_stepping.authored_sole_audit import longest_run
from pipeline.passage.experiment.contact_stepping.c3d_source import read_trial, stance_polarity
from pipeline.passage.experiment.contact_stepping.native_walk_clusters import rigid_fit
from pipeline.passage.experiment.contact_stepping.notre_dame_cop import local_cop, plate_frame
from pipeline.passage.experiment.contact_stepping.notre_dame_sole import plane
from pipeline.passage.training.source_binding import sha256_file


def box_faces(lo, hi):
    v = np.array([[x, y, z] for x in (lo[0], hi[0])
                  for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    return [v[list(i)] for i in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
                                 (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))]


def clip(faces, n, b):
    """Intersect closed convex polyhedron with n dot x <= b."""
    if not faces:
        return []
    values = [f @ n-b for f in faces]
    if max(v.max() for v in values) <= 1e-10:
        return faces
    if min(v.min() for v in values) > 1e-10:
        return []
    output, cap = [], []
    for f, v in zip(faces, values, strict=True):
        row = []
        for i in range(len(f)):
            j = (i+1) % len(f)
            if v[i] <= 0:
                row.append(f[i])
            if (v[i] <= 0) != (v[j] <= 0):
                q = f[i]+(f[j]-f[i])*(v[i]/(v[i]-v[j]))
                row.append(q)
                cap.append(q)
        if len(row) >= 3:
            output.append(np.asarray(row))
    if cap:
        cap = np.unique(np.round(cap, 12), axis=0)
        if len(cap) >= 3:
            centered = cap-cap.mean(axis=0)
            u = np.cross(n, np.eye(3)[np.argmin(np.abs(n))])
            u /= np.linalg.norm(u)
            v = np.cross(n, u)
            output.append(cap[np.argsort(np.arctan2(centered @ v, centered @ u))])
    return output


def vertices(faces):
    return np.unique(np.round(np.concatenate(faces), 12), axis=0) if faces else np.empty((0, 3))


def floor_constraints(pose, floor, penetration):
    r, t = pose
    o, n = floor
    # (q @ R + t - o) dot n >= -penetration
    return -(r @ n), (t-o) @ n+penetration


def volume(lo, hi, constraints):
    faces = box_faces(lo, hi)
    for normals, bounds in constraints:
        for n, b in zip(normals, bounds, strict=True):
            faces = clip(faces, n, b)
            if not faces:
                return []
    return faces


def near_region(faces, r, t, center, basis, plate):
    # Local +z points down. Accept a generous slab +/-20 mm and
    # plate outline with 10 mm margin. Convexification is optimistic.
    n = r @ basis[2]
    offset = (t-center) @ basis[2]
    section = clip(clip(faces, n, .020-offset), -n, .020+offset)
    v = vertices(section)
    if not len(v):
        return None
    xy = ((v @ r+t-center) @ basis.T)[:, :2]
    region = MultiPoint(xy).convex_hull.intersection(plate)
    return None if region.is_empty else region


def measure(faces, data, pose, allowed, sign):
    r, t = pose
    rows = []
    for k in allowed:
        i = k-1
        center, basis, local = plate_frame(data["corners"][i])
        plate = Polygon(local[:, :2]).buffer(.010, join_style=2)
        w = data["analog"][:, data["plate_channels"][i], :].transpose(0, 2, 1)
        xy, load = local_cop(w, data["origins"][i], sign)
        ds, bad, empty = [], np.zeros(len(r), dtype=bool), 0
        for j in np.flatnonzero(load.any(axis=1)):
            region = near_region(faces, r[j], t[j], center, basis, plate)
            if region is None:
                empty += int(load[j].sum())
                bad[j] = True
                continue
            d = distance(points(xy[j, load[j]]), region)
            ds.extend(d.tolist())
            bad[j] = bool((d > .030).any())
        d = np.asarray(ds)
        count = int(load.sum())
        if not count:
            raise ValueError("missing loaded plate")
        fraction = float((d <= .030).sum()/count)
        rows.append(dict(plate=k, loaded_samples=count, empty_region_samples=empty,
                         within_fraction=fraction, max_distance_m=float(d.max()) if len(d) else None,
                         longest_bad_ticks=longest_run(bad),
                         passed=bool(fraction >= .95 and longest_run(bad) < 20)))
    return rows


def fit_poses(stance, stride, side):
    def foot(data):
        return data["xyz"][:, [data["labels"].index(side+s)
                               for s in ("FCC", "FM1", "FM5", "DP1")]]
    ref = foot(stance)[0]
    origin = ref[:3].mean(axis=0)
    # Center the reference to improve numerical conditioning.
    return ref-origin, [rigid_fit(ref[:3]-origin, foot(d)[:, :3]) for d in (stance, stride)]


def run(freeze):
    f = json.loads(freeze.read_bytes())
    if sha256_file(Path(__file__)) != f["bindings"]["helper_sha256"]:
        raise ValueError("helper digest differs")
    for path, digest in f["bindings"]["files"].items():
        if sha256_file(Path(path)) != digest:
            raise ValueError("bound input differs: "+path)
    folder, reader = Path(f["source_folder"]), Path(f["reader_path"])
    stance = read_trial(folder/"eyes_closed_1.c3d", reader, "notre_dame")
    stride = read_trial(folder/"stride_1.c3d", reader, "notre_dame")
    if not np.array_equal(stance["corners"], stride["corners"]):
        raise ValueError("plate geometry differs")
    floor = plane(stance["corners"])
    sign = stance_polarity(stance["vertical_force"])
    rows = {}
    for side, static_plate, walk_plates in (("R", [1], [1, 3, 4]), ("L", [2], [2, 5, 6])):
        ref, poses = fit_poses(stance, stride, side)
        lo, hi = ref.min(axis=0)-.080, ref.max(axis=0)+.080
        arms = {}
        for penetration in (.020, .010):
            constraints = [floor_constraints(p, floor, penetration) for p in poses]
            faces = volume(lo, hi, constraints)
            verts = vertices(faces)
            if not len(verts):
                raise ValueError("empty admissible foot volume")
            violation = max(float((verts @ n.T-b).max()) for n, b in constraints)
            if violation > 1e-8:
                raise ValueError("clipped vertices violate floor constraints")
            trials = dict(stance=measure(faces, stance, poses[0], static_plate, sign),
                          stride=measure(faces, stride, poses[1], walk_plates, sign))
            arms[str(penetration)] = dict(vertices=verts.tolist(), max_constraint_violation_m=violation,
                                          trials=trials, passed=all(r["passed"] for v in trials.values() for r in v))
        rows[side] = arms
    generous = all(row["0.02"]["passed"] for row in rows.values())
    strict = all(row["0.01"]["passed"] for row in rows.values())
    result = dict(freeze_sha256=sha256_file(freeze), bindings=f["bindings"], feet=rows,
                  decision=("strict_bound_pass_only" if strict else "generous_bound_pass_only"
                            if generous else "reject_bounded_rigid_support"))
    with Path(f["result_path"]).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"decision":result["decision"],"feet": {
        s: {k: {a:b for a,b in arm.items() if a!="vertices"} for k,arm in v.items()}
        for s,v in rows.items()}}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    run(parser.parse_args().freeze)
