"""Source-only gate for processed whole-body motion and six force plates."""
from __future__ import annotations

import argparse
from itertools import islice
import json
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import LineString, MultiPoint, Polygon

from pipeline.passage.experiment.contact_stepping.authored_motion import crossings
from pipeline.passage.experiment.contact_stepping.kawabata_source_probe import screen
from pipeline.passage.training.classroom_scene import reference_classroom
from pipeline.passage.training.crowd_motion import walkable_floor
from pipeline.passage.training.source_binding import sha256_file


def zero_based_extent(first, last, count, point_count, analog_count, data_start, file_bytes):
    """This exporter has exact zero-based header indices and a separate count."""
    first, last, count, point_count, analog_count, data_start, file_bytes = map(
        int, (first, last, count, point_count, analog_count, data_start, file_bytes))
    expected = (data_start-1)*512 + count*4*(point_count*4+analog_count)
    if first != 0 or last != count-1 or count < 2 or expected != file_bytes:
        raise ValueError("incomplete native clock or payload")
    return count


def read(path, reader):
    sys.path.insert(0, str(reader.resolve()))
    import c3d
    if c3d.__version__ != "0.6.0" or Path(c3d.__file__).resolve().parent.parent != reader.resolve():
        raise ValueError("unexpected reader")
    with path.open("rb") as stream:
        r = c3d.Reader(stream)
        labels = [str(s).strip() for s in r.point_labels]
        units = [str(s).strip() for s in r.get("ANALOG:UNITS").string_array]
        analog = [str(s).strip() for s in r.analog_labels]
        channels = r.get("FORCE_PLATFORM:CHANNEL").int16_array
        corners = r.get("FORCE_PLATFORM:CORNERS").float_array.astype(float)
        if ((r.point_rate, r.analog_rate) != (200, 1000)
                or [str(s).strip() for s in r.get("POINT:UNITS").string_array] != ["m"]
                or units != (["N"]*3+["N m"]*3)*6
                or analog != [f"{k}{i}" for i in range(1, 7) for k in ("Fx", "Fy", "Fz", "Mx", "My", "Mz")]
                or not np.array_equal(channels, np.arange(1, 37).reshape(6, 6))
                or not np.array_equal(r.get("FORCE_PLATFORM:TYPE").int16_array, [2]*6)
                or corners.shape != (6, 4, 3) or not np.isfinite(corners).all()
                or len(labels) != len(set(labels))):
            raise ValueError("unexpected C3D schema")
        h = r.header
        if (r.point_scale != -1 or h.scale_factor != -1
                or h.point_count != len(labels) or h.analog_count != 180
                or h.analog_per_frame != 5 or r.get("POINT:DATA_START").uint16_value != h.data_block
                or r.get("TRIAL:ACTUAL_START_FIELD") is not None
                or r.get("TRIAL:ACTUAL_END_FIELD") is not None
                or r.get("POINT:LONG_FRAMES") is not None):
            raise ValueError("unexpected zero-based float payload schema")
        count = zero_based_extent(h.first_frame, h.last_frame, r.get("POINT:FRAMES").uint16_value,
                                  h.point_count, h.analog_count, h.data_block, path.stat().st_size)
        frames, xyz, force = [], [], []
        # c3d 0.6.0 derives an inclusive last index from POINT:FRAMES
        # incorrectly for zero-based headers. All payload bytes are accounted for.
        for i, p, a in islice(r.read_frames(), count):
            frames.append(i)
            xyz.append(p.copy())
            force.append(a[channels[:, 2]-1].copy())
        if frames != list(range(count)) or stream.tell() != path.stat().st_size:
            raise ValueError("incomplete native clock")
    p, f = np.asarray(xyz, dtype=float), np.asarray(force, dtype=float)
    if p.shape != (len(frames), len(labels), 5) or f.shape != (len(frames), 6, 5):
        raise ValueError("unexpected frame extent")
    valid = np.isfinite(p).all(axis=-1) & (p[:, :, 3] >= 0)
    if not np.isfinite(f).all() or not valid.all():
        raise ValueError("incomplete native processed source")
    return dict(labels=labels, xyz=p[:, :, :3], force=f, corners=corners)


def markers(data, labels):
    return data["xyz"][:, [data["labels"].index(k) for k in labels]]


def root(data):
    return markers(data, ["LIAS", "RIAS", "LIPS", "RIPS"]).mean(axis=1)


def excursion_bound(xy):
    """Necessary bound for a same-side return in any fixed orientation."""
    return float(np.minimum(np.linalg.norm(xy-xy[0], axis=1),
                            np.linalg.norm(xy-xy[-1], axis=1)).max())


def contact(data, sign, allowed):
    loaded = sign*data["force"] >= 20
    possible = np.zeros((len(loaded), 6, 2), dtype=bool)
    for k, corners in enumerate(data["corners"]):
        poly = Polygon(corners[:, :2])
        if not poly.is_valid or poly.area <= 0 or np.ptp(corners[:, 2]) > .015:
            raise ValueError("invalid plate surface")
        for s, side in enumerate(("R", "L")):
            if k+1 not in allowed[s]:
                continue
            foot = markers(data, [side+t for t in ("FCC", "FM1", "FM5", "DP1")])
            for i, points in enumerate(foot):
                hull = MultiPoint(points[:, :2]).convex_hull
                possible[i, k, s] = (hull.distance(poly) <= .03
                                     and -.03 <= points[:, 2].min()-corners[:, 2].mean() <= .12)
    # Do not claim a foot assignment when two feet are plausible, or credit
    # simultaneous loaded plates to one foot.
    assigned = loaded[:, :, :, None] & possible[:, :, None, :]
    assigned &= (assigned.sum(axis=3, keepdims=True) == 1)
    assigned &= (assigned.sum(axis=1, keepdims=True) == 1)
    covered = assigned.any(axis=(1, 3))
    fraction = float(assigned.sum()/max(1, loaded.sum()))
    return dict(loaded_fraction=float(loaded.any(axis=1).mean()),
                assigned_fraction=fraction, assigned_support_fraction=float(covered.mean()),
                loaded_by_plate=loaded.sum(axis=(0, 2)).tolist(),
                assigned_by_plate_foot=assigned.sum(axis=(0, 2)).tolist(),
                passed=bool(fraction >= .95 and covered.mean() >= .90))


def stride(data, scene):
    centers = data["corners"].mean(axis=1)
    normal = centers[3, :2]-centers[0, :2]
    normal /= np.linalg.norm(normal)
    lateral = np.array([normal[1], -normal[0]])
    xy = (root(data)[:, :2]-(centers[0, :2]+centers[3, :2])/2) @ np.stack([lateral, normal], axis=1)
    events = crossings(xy, 200)
    row = dict(events=events, start_m=float(xy[0, 1]), end_m=float(xy[-1, 1]), passed=False)
    if len(events) != 1 or events[0]["direction"] != "entry":
        return row
    xy[:, 0] += (scene.doorway_min_x+scene.doorway_max_x)/2-events[0]["x_m"]
    xy[:, 1] += scene.partition_y
    path = LineString(xy)
    floor = walkable_floor(scene)
    clearance = path.distance(floor.boundary)
    t = events[0]["time_s"]
    row.update(clearance_m=float(clearance), contained=bool(floor.covers(path)),
               passed=bool(row["start_m"] <= -.35 and row["end_m"] >= .35
                           and t >= .3 and (len(xy)-1)/200-t >= .3
                           and floor.covers(path) and clearance >= .20))
    return row


def run(freeze):
    f = json.loads(freeze.read_bytes())
    if sha256_file(Path(__file__)) != f["bindings"]["helper_sha256"]:
        raise ValueError("helper digest differs")
    for path, digest in f["bindings"]["files"].items():
        if sha256_file(Path(path)) != digest:
            raise ValueError("bound input differs: "+path)
    folder, reader = Path(f["source_folder"]), Path(f["reader_path"])
    data = {name: read(folder/(name+".c3d"), reader)
            for name in ("static", "stride_1", "turn_1", "eyes_closed_1")}
    static = data["static"]
    dynamic = [data[n] for n in ("stride_1", "turn_1", "eyes_closed_1")]
    if (len(static["labels"]) != 57 or any(len(d["labels"]) != 49
            or set(d["labels"]) != set(dynamic[0]["labels"])
            or not set(d["labels"]) <= set(static["labels"])
            or not np.array_equal(d["corners"], static["corners"]) for d in dynamic)):
        raise ValueError("static/dynamic schema mismatch")
    # The protocol records the static A-pose outside the instrumented
    # walkway and uses the eyes-closed trial to establish body weight.
    total = data["eyes_closed_1"]["force"].sum(axis=1)
    sign = 1 if total.mean() > 0 else -1
    if not (sign*total.mean() > 100 and (sign*total > 100).mean() >= .95):
        raise ValueError("eyes-closed load does not establish force sign")
    scene, _ = reference_classroom()
    rows = {name: dict(frames=len(d["xyz"]), markers=len(d["labels"]),
                      seconds=(len(d["xyz"])-1)/200)
            for name, d in data.items()}
    for name, allowed in (("stride_1", ({1, 3, 4}, {2, 6, 5})),
                          ("turn_1", ({1, 3, 2}, {2, 1})),
                          ("eyes_closed_1", ({1}, {2}))):
        rows[name]["contact"] = contact(data[name], sign, allowed)
    rows["stride_1"]["geometry"] = stride(data["stride_1"], scene)
    r = root(data["turn_1"])
    bound = excursion_bound(r[:, :2])
    candidates = screen(r, scene, 200) if bound >= .55 else []
    rows["turn_1"]["geometry"] = dict(excursion_upper_bound_m=bound, candidates=candidates,
                                     passed=any(c["pass_geometry"] for c in candidates))
    r = root(data["eyes_closed_1"])[:, :2]
    extent = float(np.linalg.norm(r-r[0], axis=1).max())
    rows["eyes_closed_1"]["geometry"] = dict(max_displacement_m=extent,
                                             passed=bool(extent <= .10 and len(r) >= 2001))
    for name in ("stride_1", "turn_1", "eyes_closed_1"):
        rows[name]["passed"] = rows[name]["contact"]["passed"] and rows[name]["geometry"]["passed"]
    result = dict(freeze_sha256=sha256_file(freeze), bindings=f["bindings"], trials=rows,
                  eyes_closed_mean_load_n=float(sign*total.mean()), force_sign=sign,
                  decision="source_candidate_only" if all(rows[n]["passed"] for n in
                  ("stride_1", "turn_1", "eyes_closed_1")) else "partial_or_reject_source")
    with Path(f["result_path"]).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k: v for k, v in result.items() if k != "bindings"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    run(parser.parse_args().freeze)
