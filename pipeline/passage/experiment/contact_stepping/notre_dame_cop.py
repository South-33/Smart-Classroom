"""Test declared type-2 force-plate COP against independent optical markers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from shapely.geometry import MultiPoint, Polygon
from shapely import points, distance

from pipeline.passage.experiment.contact_stepping.c3d_source import read_trial, stance_polarity
from pipeline.passage.training.source_binding import sha256_file


def plate_frame(corners):
    """C3D corners (+x,+y), (-x,+y), (-x,-y), (+x,-y).

    Use averaged opposing edges and a proper orthogonal frame. No orientation
    or translation is fitted to force data or the participant's markers.
    """
    c = np.asarray(corners, dtype=float)
    x = (c[0]-c[1]+c[3]-c[2])/2
    y = (c[0]-c[3]+c[1]-c[2])/2
    x /= np.linalg.norm(x)
    y -= (y @ x)*x
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    basis = np.stack([x, y, z])
    center = c.mean(axis=0)
    local = (c-center) @ basis.T
    if (not np.isfinite(basis).all() or z[2] > -.99
            or np.abs(local[:, 2]).max() > .005
            or not np.all(local[:, :2]*[[1, 1], [-1, 1], [-1, -1], [1, -1]] > 0)):
        raise ValueError("invalid type-2 plate geometry")
    return center, basis, local


def local_cop(wrench, origin, sign, threshold=50.):
    """Moment about sensor origin -> COP relative to working surface center.

    ORIGIN points from sensor origin to surface center, in plate coordinates.
    Subtract the moment from this displacement; solve Mx=y*Fz, My=-x*Fz
    at local surface z=0. Sign is only for the load gate.
    """
    f, m = wrench[..., :3], wrench[..., 3:]
    active = sign*f[..., 2] >= threshold
    shifted = m-np.cross(origin, f)
    xy = np.full((*active.shape, 2), np.nan)
    xy[active, 0] = -shifted[..., 1][active]/f[..., 2][active]
    xy[active, 1] = shifted[..., 0][active]/f[..., 2][active]
    return xy, active


def stats(d, tolerance):
    if not len(d) or not np.isfinite(d).all():
        raise ValueError("missing or invalid loaded COP samples")
    return dict(samples=len(d), p95_m=float(np.quantile(d, .95)), max_m=float(d.max()),
                within_fraction=float((d <= tolerance).mean()))


def audit(data, allowed, sign):
    rows = []
    for k, c in enumerate(data["corners"]):
        if data["plate_types"][k] != 2:
            raise ValueError("not a type-2 plate")
        center, basis, local = plate_frame(c)
        w = data["analog"][:, data["plate_channels"][k], :].transpose(0, 2, 1)
        xy, loaded = local_cop(w, data["origins"][k], sign)
        if not loaded.any():
            continue
        sides = [side for side, plates in allowed.items() if k+1 in plates]
        if len(sides) != 1:
            raise ValueError("unexpected loaded plate or ambiguous protocol")
        side = sides[0]
        foot = data["xyz"][:, [data["labels"].index(side+s) for s in
                               ("FCC", "FM1", "FM5", "DP1")]]
        foot = ((foot-center) @ basis.T)[..., :2]
        plate = Polygon(local[:, :2])
        plate_distance = distance(points(xy[loaded]), plate)
        foot_distance = []
        for i in np.flatnonzero(loaded.any(axis=1)):
            hull = MultiPoint(foot[i]).convex_hull
            foot_distance.extend(distance(points(xy[i, loaded[i]]), hull))
        plate_stats = stats(plate_distance, .010)
        foot_stats = stats(np.asarray(foot_distance), .030)
        rows.append(dict(plate_id=k+1, side=side, plate=plate_stats, foot=foot_stats,
                         passed=bool(plate_stats["within_fraction"] >= .99
                                     and foot_stats["within_fraction"] >= .95
                                     and foot_stats["max_m"] <= .10)))
    if not rows:
        raise ValueError("no loaded plates")
    return rows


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
    sign = stance_polarity(stance["vertical_force"])
    if not (np.array_equal(stance["corners"], stride["corners"])
            and np.array_equal(stance["origins"], stride["origins"])):
        raise ValueError("plate geometry differs")
    rows = dict(stance=audit(stance, {"R": [1], "L": [2]}, sign),
                stride=audit(stride, {"R": [1, 3, 4], "L": [2, 6, 5]}, sign))
    passed = len(rows["stance"]) == 2 and len(rows["stride"]) == 6 and all(
        row["passed"] for trial in rows.values() for row in trial)
    result = dict(freeze_sha256=sha256_file(freeze), bindings=f["bindings"],
                  force_sign=sign, trials=rows,
                  decision="declared_cop_proxy_pass_only" if passed else "reject_declared_cop_proxy")
    with Path(f["result_path"]).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k: v for k, v in result.items() if k != "bindings"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    run(parser.parse_args().freeze)
